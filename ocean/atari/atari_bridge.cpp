#include "atari_bridge.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <ale/ale_interface.hpp>

using Clock = std::chrono::steady_clock;

static std::once_flag g_ale_log_once;

static inline uint64_t now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now().time_since_epoch()).count();
}

struct AreaTapQ16 {
    int start;
    int count;
    uint32_t w[8]; // scaled by 65536 (or 65536/5 for 210->84 fast path)
};

static std::vector<AreaTapQ16> build_area_taps_q16(int src_n, int dst_n, double denom_scale) {
    std::vector<AreaTapQ16> taps(dst_n);
    double scale = (double)src_n / (double)dst_n;
    for (int d = 0; d < dst_n; d++) {
        double f1 = d * scale;
        double f2 = std::min((double)src_n, (d + 1) * scale);
        int s1 = (int)std::floor(f1);
        int s2 = (int)std::ceil(f2);
        if (s2 > src_n) s2 = src_n;
        int cnt = s2 - s1;
        if (cnt > 8) cnt = 8;
        taps[d].start = s1;
        taps[d].count = cnt;
        double sum = 0.0;
        double raw_w[8] = {};
        for (int k = 0; k < cnt; k++) {
            int s = s1 + k;
            double lo = std::max(f1, (double)s);
            double hi = std::min(f2, (double)(s + 1));
            double ov = std::max(0.0, hi - lo);
            raw_w[k] = ov;
            sum += ov;
        }
        double mult = sum > 0.0 ? (65536.0 / (sum * denom_scale)) : 0.0;
        for (int k = 0; k < cnt; k++) {
            taps[d].w[k] = (uint32_t)std::llround(raw_w[k] * mult);
        }
    }
    return taps;
}

static inline void maxpool_u8(uint8_t* dst, const uint8_t* src, int n) {
    int i = 0;
#if defined(__AVX2__)
    for (; i + 32 <= n; i += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(dst + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(src + i));
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_max_epu8(a, b));
    }
#endif
    for (; i < n; i++) {
        if (src[i] > dst[i]) dst[i] = src[i];
    }
}

struct AtariCtx {
    AtariConfig cfg;
    std::string rom_path;
    std::unique_ptr<ale::ALEInterface> ale;
    std::mt19937 rng;
    std::mt19937 pool_rng;

    int raw_h;
    int raw_w;
    int raw_n;
    int obs_frame_n;
    uint8_t gray_lut[256];
    uint8_t legal_mask[18];
    int num_min_actions;
    int has_fire;

    std::vector<uint8_t> raw0;
    std::vector<uint8_t> raw1;
    std::vector<uint16_t> vtmp; // dst_h x raw_w vertical-first buffer
    std::vector<uint8_t> stack_buf;
    int stack_idx;

    std::vector<AreaTapQ16> ytaps;
    std::vector<AreaTapQ16> xtaps_div5;
    std::vector<AreaTapQ16> xtaps_q16;

    std::vector<ale::ALEState> reset_pool;

    int lives;
    int elapsed_steps;
    int game_over;
    int was_life_lost;

    int profile_on;
    AtariProfile prof;

    void capture_gray_from_raw(const uint8_t* pal_idx, uint8_t* dst) const {
        const uint8_t* lut = gray_lut;
        int n = raw_n;
        for (int i = 0; i < n; i++) {
            dst[i] = lut[pal_idx[i]];
        }
    }

    // Fused palette + optional maxpool + vertical-first INTER_AREA resize directly into dst.
    void fused_process_raw(const uint8_t* fcur, const uint8_t* fprev,
                           bool do_maxpool, uint8_t* obs_out) {
        uint64_t t0 = profile_on ? now_ns() : 0;
        const uint8_t* lut = gray_lut;
        uint8_t* slot = stack_buf.data() + stack_idx * obs_frame_n;
        int dst_h = cfg.img_h;
        int dst_w = cfg.img_w;

        if (raw_h == 210 && raw_w == 160 && dst_h == 84 && dst_w == 84) {
            // Exact 210->84 vertical: even dy=2k -> [2,2,1]/5 on rows 5k..5k+2
            //                         odd  dy=2k+1 -> [1,2,2]/5 on rows 5k+2..5k+4
            // Fuses gray LUT + optional maxpool + vertical weighted sum in L1 cache!
            uint16_t row_buf[160];
            for (int dy = 0; dy < 84; dy++) {
                int k = dy >> 1;
                int odd = dy & 1;
                int y0 = k * 5 + (odd ? 2 : 0);
                const uint8_t* a0 = fcur + y0 * 160;
                const uint8_t* a1 = a0 + 160;
                const uint8_t* a2 = a1 + 160;
                if (do_maxpool && fprev) {
                    const uint8_t* b0 = fprev + y0 * 160;
                    const uint8_t* b1 = b0 + 160;
                    const uint8_t* b2 = b1 + 160;
                    if (!odd) {
                        for (int x = 0; x < 160; x++) {
                            uint16_t v0 = std::max(lut[a0[x]], lut[b0[x]]);
                            uint16_t v1 = std::max(lut[a1[x]], lut[b1[x]]);
                            uint16_t v2 = std::max(lut[a2[x]], lut[b2[x]]);
                            row_buf[x] = (uint16_t)((v0 + v1) * 2 + v2);
                        }
                    } else {
                        for (int x = 0; x < 160; x++) {
                            uint16_t v0 = std::max(lut[a0[x]], lut[b0[x]]);
                            uint16_t v1 = std::max(lut[a1[x]], lut[b1[x]]);
                            uint16_t v2 = std::max(lut[a2[x]], lut[b2[x]]);
                            row_buf[x] = (uint16_t)(v0 + (v1 + v2) * 2);
                        }
                    }
                } else {
                    if (!odd) {
                        for (int x = 0; x < 160; x++) {
                            row_buf[x] = (uint16_t)((lut[a0[x]] + lut[a1[x]]) * 2 + lut[a2[x]]);
                        }
                    } else {
                        for (int x = 0; x < 160; x++) {
                            row_buf[x] = (uint16_t)(lut[a0[x]] + (lut[a1[x]] + lut[a2[x]]) * 2);
                        }
                    }
                }
                uint8_t* drow = slot + dy * 84;
                for (int dx = 0; dx < 84; dx++) {
                    const AreaTapQ16& tx = xtaps_div5[dx];
                    uint32_t acc = 32768u; // +0.5 in Q16
                    for (int j = 0; j < tx.count; j++) {
                        acc += (uint32_t)row_buf[tx.start + j] * tx.w[j];
                    }
                    uint32_t v = acc >> 16;
                    drow[dx] = (uint8_t)(v > 255u ? 255u : v);
                }
            }
        } else {
            // General HxW fallback (vertical-first fixed-point Q16)
            if (do_maxpool && fprev) {
                for (int i = 0; i < raw_n; i++) {
                    uint8_t g0 = lut[fcur[i]];
                    uint8_t g1 = lut[fprev[i]];
                    raw0[i] = g0 > g1 ? g0 : g1;
                }
            } else {
                capture_gray_from_raw(fcur, raw0.data());
            }
            if (dst_h == raw_h && dst_w == raw_w) {
                std::memcpy(slot, raw0.data(), raw_n);
            } else {
                for (int dy = 0; dy < dst_h; dy++) {
                    const AreaTapQ16& ty = ytaps[dy];
                    uint16_t* trow = vtmp.data() + dy * raw_w;
                    for (int x = 0; x < raw_w; x++) {
                        uint32_t acc = 32768u;
                        for (int j = 0; j < ty.count; j++) {
                            acc += (uint32_t)raw0[(ty.start + j) * raw_w + x] * ty.w[j];
                        }
                        trow[x] = (uint16_t)(acc >> 16);
                    }
                    uint8_t* drow = slot + dy * dst_w;
                    for (int dx = 0; dx < dst_w; dx++) {
                        const AreaTapQ16& tx = xtaps_q16[dx];
                        uint32_t acc = 32768u;
                        for (int j = 0; j < tx.count; j++) {
                            acc += (uint32_t)trow[tx.start + j] * tx.w[j];
                        }
                        uint32_t v = acc >> 16;
                        drow[dx] = (uint8_t)(v > 255u ? 255u : v);
                    }
                }
            }
        }

        uint64_t t1 = profile_on ? now_ns() : 0;
        stack_idx = (stack_idx + 1) % cfg.stack_num;
        if (obs_out) {
            for (int i = 0; i < cfg.stack_num; i++) {
                int s = (stack_idx + i) % cfg.stack_num;
                std::memcpy(obs_out + i * obs_frame_n,
                    stack_buf.data() + s * obs_frame_n, obs_frame_n);
            }
        }
        uint64_t t2 = profile_on ? now_ns() : 0;
        if (profile_on) {
            prof.resize_ns += t1 - t0;
            prof.stack_ns += t2 - t1;
        }
    }
};

extern "C" {

AtariCtx* atari_create(const AtariConfig* cfg) {
    std::call_once(g_ale_log_once, []() {
        ale::Logger::setMode(ale::Logger::Error);
    });
    AtariCtx* ctx = new AtariCtx();
    ctx->cfg = *cfg;
    ctx->rom_path = cfg->rom_path ? cfg->rom_path : "";
    ctx->rng.seed((uint32_t)cfg->seed);
    ctx->pool_rng.seed((uint32_t)cfg->seed ^ 0x9e3779b9u);
    ctx->profile_on = 0;
    std::memset(&ctx->prof, 0, sizeof(ctx->prof));

    ctx->ale = std::make_unique<ale::ALEInterface>();
    ctx->ale->setFloat("repeat_action_probability", cfg->repeat_action_prob);
    ctx->ale->setInt("random_seed", cfg->seed);
    ctx->ale->loadROM(ctx->rom_path);

    // Build exact 256-entry grayscale LUT matching ALE's ColourPalette
    uint8_t idx256[256];
    for (int i = 0; i < 256; i++) idx256[i] = (uint8_t)i;
    ctx->ale->theOSystem->colourPalette().applyPaletteGrayscale(ctx->gray_lut, idx256, 256);

    std::memset(ctx->legal_mask, 0, sizeof(ctx->legal_mask));
    ale::ActionVect min_acts = ctx->ale->getMinimalActionSet();
    ctx->num_min_actions = (int)min_acts.size();
    ctx->has_fire = 0;
    if (cfg->minimal_actions) {
        for (ale::Action a : min_acts) {
            int ia = (int)a;
            if (ia >= 0 && ia < 18) ctx->legal_mask[ia] = 1;
            if (a == ale::PLAYER_A_FIRE) ctx->has_fire = 1;
        }
    } else {
        std::memset(ctx->legal_mask, 1, sizeof(ctx->legal_mask));
        for (ale::Action a : min_acts) {
            if (a == ale::PLAYER_A_FIRE) ctx->has_fire = 1;
        }
    }

    const ale::ALEScreen& scr = ctx->ale->getScreen();
    ctx->raw_h = (int)scr.height();
    ctx->raw_w = (int)scr.width();
    ctx->raw_n = ctx->raw_h * ctx->raw_w;
    ctx->obs_frame_n = cfg->img_h * cfg->img_w;

    ctx->raw0.assign(ctx->raw_n, 0);
    ctx->raw1.assign(ctx->raw_n, 0);
    ctx->vtmp.assign(cfg->img_h * ctx->raw_w, 0);
    ctx->stack_buf.assign(cfg->stack_num * ctx->obs_frame_n, 0);
    ctx->stack_idx = 0;

    ctx->ytaps = build_area_taps_q16(ctx->raw_h, cfg->img_h, 1.0);
    ctx->xtaps_div5 = build_area_taps_q16(ctx->raw_w, cfg->img_w, 5.0);
    ctx->xtaps_q16 = build_area_taps_q16(ctx->raw_w, cfg->img_w, 1.0);

    ctx->lives = ctx->ale->lives();
    ctx->elapsed_steps = 0;
    ctx->game_over = 0;
    ctx->was_life_lost = 0;
    return ctx;
}

void atari_destroy(AtariCtx* ctx) {
    delete ctx;
}

void atari_reset(AtariCtx* ctx, uint8_t* obs_out) {
    uint64_t t0 = ctx->profile_on ? now_ns() : 0;

    if (ctx->cfg.reset_pool_size > 0
            && (int)ctx->reset_pool.size() >= ctx->cfg.reset_pool_size) {
        size_t idx = ctx->pool_rng() % ctx->reset_pool.size();
        ctx->ale->restoreState(ctx->reset_pool[idx]);
        ctx->ale->environment->clearStickyActions();
    } else {
        ctx->ale->reset_game();
        if (ctx->cfg.reset_pool_size > 0) {
            ctx->reset_pool.push_back(ctx->ale->cloneState(false));
        }
    }

    int fire_used = 0;
    if (ctx->cfg.fire_reset && ctx->has_fire) {
        if (ctx->cfg.fast_tia_skip) {
            ctx->ale->environment->actFastSingle(ale::PLAYER_A_FIRE, true);
        } else {
            ctx->ale->act(ale::PLAYER_A_FIRE);
        }
        fire_used = 1;
    }

    if (ctx->cfg.noop_max > 0) {
        std::uniform_int_distribution<int> dist(0, ctx->cfg.noop_max - 1);
        int noops = dist(ctx->rng) - fire_used;
        while (noops > 0) {
            if (ctx->cfg.fast_tia_skip) {
                ctx->ale->environment->actFastSingle(ale::PLAYER_A_NOOP, noops == 1);
            } else {
                ctx->ale->act(ale::PLAYER_A_NOOP);
            }
            if (ctx->ale->game_over()) {
                ctx->ale->reset_game();
            }
            noops--;
        }
    }

    std::fill(ctx->stack_buf.begin(), ctx->stack_buf.end(), 0);
    ctx->stack_idx = 0;
    const uint8_t* fcur = ctx->ale->environment->rawCurrentFrame();
    ctx->fused_process_raw(fcur, nullptr, false, obs_out);

    ctx->elapsed_steps = 0;
    ctx->game_over = 0;
    ctx->was_life_lost = 0;
    ctx->lives = ctx->ale->lives();

    if (ctx->profile_on) {
        ctx->prof.resets++;
        ctx->prof.reset_ns += now_ns() - t0;
    }
}

void atari_step(AtariCtx* ctx, int action_id, uint8_t* obs_out, AtariStepOut* out) {
    if (action_id < 0 || action_id >= 18) action_id = 0;
    ale::Action act = (ale::Action)action_id;
    int fskip = ctx->cfg.frame_skip > 0 ? ctx->cfg.frame_skip : 1;
    ale::reward_t total_r = 0;

    int prev_lives = ctx->lives;
    int vis_rendered = 0;
    for (int skip_id = fskip; skip_id > 0; skip_id--) {
        bool need_render = (skip_id <= 2) || (!ctx->cfg.maxpool && skip_id == 1);
        if (!ctx->cfg.maxpool) need_render = (skip_id == 1);
        uint64_t ta0 = ctx->profile_on ? now_ns() : 0;
        if (ctx->cfg.fast_tia_skip) {
            total_r += ctx->ale->environment->actFastSingle(act, need_render);
        } else {
            total_r += ctx->ale->act(act);
        }
        uint64_t ta1 = ctx->profile_on ? now_ns() : 0;
        if (ctx->profile_on) {
            if (need_render) ctx->prof.act_vis_ns += ta1 - ta0;
            else ctx->prof.act_skip_ns += ta1 - ta0;
        }
        if (need_render) vis_rendered++;

        ctx->game_over = ctx->ale->game_over() ? 1 : 0;
        ctx->elapsed_steps++;
        int cur_lives = ctx->ale->lives();
        ctx->was_life_lost = (cur_lives < prev_lives && cur_lives > 0) ? 1 : 0;

        if (ctx->game_over || ctx->elapsed_steps >= ctx->cfg.max_episode_steps
                || (ctx->cfg.episodic_life && ctx->was_life_lost)) {
            break;
        }
    }

    // Both previousFrameBuffer() (frame N-1) and currentFrameBuffer() (frame N)
    // live directly inside TIA with zero extra memcpy!
    const uint8_t* fcur = ctx->ale->environment->rawCurrentFrame();
    const uint8_t* fprev = (ctx->cfg.maxpool && vis_rendered >= 2)
        ? ctx->ale->environment->rawPreviousFrame() : nullptr;
    ctx->fused_process_raw(fcur, fprev, fprev != nullptr, obs_out);

    ctx->lives = ctx->ale->lives();

    int term = ctx->game_over || (ctx->cfg.episodic_life && ctx->was_life_lost);
    int trunc = (ctx->elapsed_steps >= ctx->cfg.max_episode_steps) && !term;
    float raw_r = (float)total_r;
    float r = raw_r;
    if (ctx->cfg.reward_clip) {
        if (r > 1.0f) r = 1.0f;
        if (r < -1.0f) r = -1.0f;
    }

    if (out) {
        out->reward = r;
        out->raw_reward = raw_r;
        out->terminated = term;
        out->truncated = trunc;
        out->lives = ctx->lives;
        out->episode_frames = ctx->elapsed_steps;
    }
    if (ctx->profile_on) {
        ctx->prof.steps++;
    }
}

void atari_action_mask(const AtariCtx* ctx, uint8_t* mask_out_18) {
    std::memcpy(mask_out_18, ctx->legal_mask, 18);
}

int atari_num_minimal_actions(const AtariCtx* ctx) {
    return ctx->num_min_actions;
}

void atari_screen_dims(const AtariCtx* ctx, int* h, int* w) {
    *h = ctx->raw_h;
    *w = ctx->raw_w;
}

void atari_screen_rgb(const AtariCtx* ctx, uint8_t* rgb_out) {
    std::vector<uint8_t> tmp;
    ctx->ale->getScreenRGB(tmp);
    std::memcpy(rgb_out, tmp.data(), tmp.size());
}

void atari_screen_gray_raw(const AtariCtx* ctx, uint8_t* gray_out) {
    ctx->capture_gray_from_raw(ctx->ale->environment->rawCurrentFrame(), gray_out);
}

void atari_set_profile(AtariCtx* ctx, int enabled) {
    ctx->profile_on = enabled;
}

void atari_get_profile(const AtariCtx* ctx, AtariProfile* out) {
    *out = ctx->prof;
}

void atari_reset_profile(AtariCtx* ctx) {
    std::memset(&ctx->prof, 0, sizeof(ctx->prof));
}

size_t atari_save_state(AtariCtx* ctx, uint8_t* buf, size_t cap) {
    ale::ALEState st = ctx->ale->cloneState(false);
    std::string s = st.serialize();
    if (buf && cap >= s.size()) std::memcpy(buf, s.data(), s.size());
    return s.size();
}

int atari_restore_state(AtariCtx* ctx, const uint8_t* buf, size_t len) {
    std::string s((const char*)buf, len);
    ale::ALEState st(s);
    ctx->ale->restoreState(st);
    ctx->ale->environment->clearStickyActions();
    return 1;
}

}  // extern "C"
