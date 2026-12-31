/* Deterministic single-episode NetHack visual recorder:
 * Replays any .nhtape file on CPU (ZERO GPU needed!) with full 79x21 colored
 * terminal capture + full message tap + bit-exact state-hash verification,
 * emitting a self-contained .nhrec file for nh_render.
 */
#define NH_AUDIT_HOOKS 1

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nethack.h"
#include "nh_tape_fmt.h"

#define NH_GLYPH_POT_HEALING       (NETHACK_GLYPH_OBJ_LO + 282)
#define NH_GLYPH_POT_EXTRA_HEALING (NETHACK_GLYPH_OBJ_LO + 283)
#define NH_GLYPH_POT_FULL_HEALING  (NETHACK_GLYPH_OBJ_LO + 290)

typedef struct {
    uint64_t game_seed;
    uint64_t state_hash;
    int done_seen;
    int how_done;
    char killer[96];
    /* Per-step captured messages via nethack_msg_tap */
    int step_msg_n;
    char step_msgs[NH_REC_MAX_MSGS][NH_REC_MSG_LEN];
    /* Last valid frame snapshot before terminal reset */
    NhRecFrame last_live_frame;
    /* Output frames array */
    NhRecFrame* frames;
    uint32_t n_frames;
    uint32_t cap_frames;
    /* Delta tracking for event_flags */
    int prev_hp, prev_xl, prev_ac, prev_dnum, prev_dlevel, prev_special;
    uint64_t seen_floors_bits[16];
    uint8_t seen_branches;
    int cur_verb, cur_slot, cur_dirkey;
    uint32_t decision_idx;
} RecCtx;

static unsigned char g_rec_colors[NH_GRID];
static RecCtx* g_rec = NULL;

static void rec_msg_tap(Nethack* env) {
    if (!g_rec || !env->message[0]) return;
    char buf[NH_REC_MSG_LEN];
    int n = 0;
    for (int i = 0; i < NLE_MESSAGE_SIZE && env->message[i] && n + 1 < NH_REC_MSG_LEN; i++) {
        unsigned char c = env->message[i];
        buf[n++] = (c >= 32 && c < 127) ? (char)c : ' ';
    }
    while (n > 0 && buf[n - 1] == ' ') n--;
    buf[n] = '\0';
    if (n == 0) return;
    /* Deduplicate consecutive identical messages */
    if (g_rec->step_msg_n > 0 && strcmp(g_rec->step_msgs[g_rec->step_msg_n - 1], buf) == 0) return;
    if (g_rec->step_msg_n < NH_REC_MAX_MSGS) {
        snprintf(g_rec->step_msgs[g_rec->step_msg_n++], NH_REC_MSG_LEN, "%s", buf);
    } else {
        for (int i = 1; i < NH_REC_MAX_MSGS; i++)
            memcpy(g_rec->step_msgs[i - 1], g_rec->step_msgs[i], NH_REC_MSG_LEN);
        snprintf(g_rec->step_msgs[NH_REC_MAX_MSGS - 1], NH_REC_MSG_LEN, "%s", buf);
    }
}

static inline uint64_t rec_hash_live(const Nethack* env, uint64_t h) {
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_TIME]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_X]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_Y]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_DEPTH]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_HP]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_AC]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_XP]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_SCORE]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_DNUM]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_DLEVEL]);
    return h;
}

static void rec_push_frame(RecCtx* r, const NhRecFrame* fr) {
    if (r->n_frames >= r->cap_frames) {
        uint32_t ncap = r->cap_frames ? r->cap_frames * 2 : 4096;
        r->frames = (NhRecFrame*)realloc(r->frames, (size_t)ncap * sizeof(NhRecFrame));
        assert(r->frames != NULL);
        r->cap_frames = ncap;
    }
    r->frames[r->n_frames++] = *fr;
}

static void fill_live_frame(Nethack* env, RecCtx* r, NhRecFrame* fr, int is_init) {
    memset(fr, 0, sizeof(*fr));
    fr->decision = r->decision_idx;
    fr->turn = (int32_t)env->blstats[NLE_BL_TIME];
    fr->verb = is_init ? -1 : r->cur_verb;
    fr->slot = is_init ? -1 : r->cur_slot;
    fr->dirkey = is_init ? 0 : r->cur_dirkey;
    fr->dnum = (int32_t)env->blstats[NLE_BL_DNUM];
    fr->dlevel = (int32_t)env->blstats[NLE_BL_DLEVEL];
    fr->depth = (int32_t)env->blstats[NLE_BL_DEPTH];
    fr->hp = (int32_t)env->blstats[NLE_BL_HP];
    fr->hpmax = (int32_t)env->blstats[NLE_BL_HPMAX];
    fr->ene = (int32_t)env->blstats[NLE_BL_ENE];
    fr->enemax = (int32_t)env->blstats[NLE_BL_ENEMAX];
    fr->ac = (int32_t)env->blstats[NLE_BL_AC];
    fr->xl = (int32_t)env->blstats[NLE_BL_XP];
    fr->exp = (int32_t)env->blstats[NLE_BL_EXP];
    fr->gold = (int32_t)env->blstats[NLE_BL_GOLD];
    fr->score = (int32_t)env->blstats[NLE_BL_SCORE];
    fr->hunger = (int32_t)env->blstats[NLE_BL_HUNGER];
    fr->burden = (int32_t)env->blstats[NLE_BL_CAP];
    fr->hero_x = (int32_t)env->blstats[NLE_BL_X];
    fr->hero_y = (int32_t)env->blstats[NLE_BL_Y];
    fr->special_seen = env->special_seen;
    fr->soko_floors = __builtin_popcountll(env->stats.floors_bits[NH_DNUM_SOKOBAN]);
    fr->mines_floors = __builtin_popcountll(env->stats.floors_bits[NH_DNUM_MINES]);
    fr->max_depth = env->stats.max_depth;
    fr->max_xp = env->stats.max_xp;
    fr->min_ac = env->stats.min_ac;
    fr->discoveries = env->ctx ? (nle_discoveries(env->ctx) - env->disc0) : 0;
    fr->enhances = (int32_t)env->stats.enhances;

    int probe[4] = {0, -1, -1, 0};
    if (env->ctx) nle_probe_state(env->ctx, probe);
    fr->prayer_timeout = probe[0];

    int food = 0, heal = 0;
    for (int i = 0; i < NETHACK_INV_SLOTS; i++) {
        unsigned char oc = env->inv_oclasses[i];
        if (oc >= NETHACK_NUM_OCLASSES) continue;
        int q = (int)env->inv_state[i * NLE_INV_STATE_FIELDS + 2];
        if (q <= 0) q = 1;
        if (oc == 7) food += q;
        else if (oc == 8 && env->inv_state[i * NLE_INV_STATE_FIELDS + 6]) {
            int tg = env->inv_true[i];
            if (tg == NH_GLYPH_POT_HEALING || tg == NH_GLYPH_POT_EXTRA_HEALING || tg == NH_GLYPH_POT_FULL_HEALING)
                heal += q;
        }
    }
    fr->food_units = food;
    fr->heal_pots = heal;

    int mines_m2 = !!(env->stats.floors_bits[NH_DNUM_MINES] & ~1ULL);
    int soko_s2  = !!(env->stats.floors_bits[NH_DNUM_SOKOBAN] & ~(1ULL << 3));
    NhMasteryDecomp md = nh_compute_mastery_decomp(
        fr->max_depth, fr->max_xp, fr->min_ac,
        (unsigned)fr->special_seen, mines_m2, soko_s2, fr->soko_floors, -1);
    fr->mastery = md.total;
    fr->c_explore = md.c_explore;
    fr->c_ready = md.c_ready;
    fr->c_dx = md.c_dx;
    fr->c_armor = md.c_armor;
    fr->c_branch = md.c_branch;
    fr->c_deep = md.c_deep;
    fr->balrog = nethack_balrog_progress(fr->max_depth, fr->max_xp, -1);

    memcpy(fr->chars, env->chars, NH_REC_GRID);
    memcpy(fr->colors, g_rec_colors, NH_REC_GRID);

    /* Copy messages captured during this step */
    fr->msg_count = (uint8_t)r->step_msg_n;
    for (int i = 0; i < r->step_msg_n; i++) {
        memcpy(fr->msgs[i], r->step_msgs[i], NH_REC_MSG_LEN);
    }

    /* Classify events for smart video pacing */
    uint32_t ev = NH_EV_NONE;
    if (!is_init) {
        for (int i = 0; i < r->step_msg_n; i++) {
            const char* m = r->step_msgs[i];
            if (strstr(m, "You kill ") || strstr(m, "You destroy ") || strstr(m, "is killed!"))
                ev |= NH_EV_KILL;
            if (strstr(m, "You hit ") || strstr(m, "You miss ") || strstr(m, "hits!") || strstr(m, "bites!") || strstr(m, "strikes!"))
                ev |= NH_EV_COMBAT;
        }
        if (fr->hp < r->prev_hp) {
            ev |= NH_EV_COMBAT;
            if (r->prev_hp - fr->hp >= (fr->hpmax / 5 > 3 ? fr->hpmax / 5 : 3))
                ev |= NH_EV_DAMAGE_BIG;
        }
        if (fr->hpmax > 0 && fr->hp * 4 <= fr->hpmax) ev |= NH_EV_LOW_HP;
        if (fr->xl > r->prev_xl) ev |= NH_EV_LEVEL_UP;
        if (fr->ac < r->prev_ac) ev |= NH_EV_AC_IMPROVE;
        if (fr->dnum != r->prev_dnum || fr->dlevel != r->prev_dlevel) {
            if ((unsigned)fr->dnum < 16 && fr->dlevel >= 1 && fr->dlevel <= 64) {
                uint64_t bit = 1ULL << (fr->dlevel - 1);
                if (!(r->seen_floors_bits[fr->dnum] & bit)) {
                    r->seen_floors_bits[fr->dnum] |= bit;
                    ev |= NH_EV_NEW_FLOOR;
                }
            }
            if ((unsigned)fr->dnum < 8 && !(r->seen_branches & (1u << fr->dnum))) {
                r->seen_branches |= (1u << fr->dnum);
                ev |= NH_EV_NEW_BRANCH;
            }
        }
        if (fr->special_seen != r->prev_special) ev |= NH_EV_SPECIAL;
        if (fr->verb >= NETHACK_ACT_ELBERETH && fr->verb != NETHACK_ACT_SEARCH20) {
            ev |= NH_EV_ITEM_ACTION;
        }
    } else {
        if ((unsigned)fr->dnum < 16 && fr->dlevel >= 1 && fr->dlevel <= 64)
            r->seen_floors_bits[fr->dnum] |= 1ULL << (fr->dlevel - 1);
        if ((unsigned)fr->dnum < 8)
            r->seen_branches |= (1u << fr->dnum);
    }
    fr->event_flags = ev;

    r->prev_hp = fr->hp;
    r->prev_xl = fr->xl;
    r->prev_ac = fr->ac;
    r->prev_dnum = fr->dnum;
    r->prev_dlevel = fr->dlevel;
    r->prev_special = fr->special_seen;
    r->last_live_frame = *fr;
}

/* ===== NH_AUDIT_HOOKS ===== */
static void nh_audit_on_seed(Env* env) {
    if (g_rec) env->seed = (unsigned long)g_rec->game_seed;
}

static void nh_audit_on_reset(Env* env) {
    if (!g_rec) return;
    g_rec->state_hash = rec_hash_live(env, 14695981039346656037ULL);
    g_rec->decision_idx = 0;
    NhRecFrame fr;
    fill_live_frame(env, g_rec, &fr, 1);
    rec_push_frame(g_rec, &fr);
    g_rec->step_msg_n = 0;
}

static void nh_audit_on_before_step(Env* env, int verb, int slot, int dirkey) {
    (void)env;
    if (!g_rec) return;
    g_rec->step_msg_n = 0;
    g_rec->cur_verb = verb;
    g_rec->cur_slot = slot;
    g_rec->cur_dirkey = dirkey;
    g_rec->decision_idx++;
}

static void nh_audit_on_live_step(Env* env, int verb, int bad_pick, long time_before, float reward) {
    (void)verb; (void)bad_pick; (void)time_before; (void)reward;
    if (!g_rec) return;
    if (!env->obs.done) {
        g_rec->state_hash = rec_hash_live(env, g_rec->state_hash);
        NhRecFrame fr;
        fill_live_frame(env, g_rec, &fr, 0);
        rec_push_frame(g_rec, &fr);
    }
}

static void nh_audit_on_done(Env* env, int how) {
    if (!g_rec) return;
    g_rec->done_seen = 1;
    g_rec->how_done = how;
    if (how >= 0 && how != 15 && env->ctx) {
        nle_killer_name(env->ctx, g_rec->killer, (int)sizeof(g_rec->killer));
    } else if (how == -1) {
        snprintf(g_rec->killer, sizeof(g_rec->killer), "(truncated)");
    } else if (how == 15) {
        snprintf(g_rec->killer, sizeof(g_rec->killer), "(ascended)");
    }
    if (!g_rec->killer[0]) snprintf(g_rec->killer, sizeof(g_rec->killer), "(%s)", nh_how_name(how));

    /* Emit terminal impact frame preserving the last valid map & adding death messages */
    NhRecFrame fr = g_rec->last_live_frame;
    fr.decision = g_rec->decision_idx;
    fr.verb = g_rec->cur_verb;
    fr.slot = g_rec->cur_slot;
    fr.dirkey = g_rec->cur_dirkey;
    fr.hp = (how >= 0 && how < 13) ? 0 : fr.hp;
    fr.score = (int32_t)env->prev_score;
    fr.max_depth = env->stats.max_depth;
    fr.max_xp = env->stats.max_xp;
    fr.min_ac = env->stats.min_ac;
    fr.special_seen = env->special_seen;
    fr.soko_floors = __builtin_popcountll(env->stats.floors_bits[NH_DNUM_SOKOBAN]);
    fr.mines_floors = __builtin_popcountll(env->stats.floors_bits[NH_DNUM_MINES]);
    int mines_m2 = !!(env->stats.floors_bits[NH_DNUM_MINES] & ~1ULL);
    int soko_s2  = !!(env->stats.floors_bits[NH_DNUM_SOKOBAN] & ~(1ULL << 3));
    NhMasteryDecomp md = nh_compute_mastery_decomp(
        fr.max_depth, fr.max_xp, fr.min_ac, (unsigned)fr.special_seen, mines_m2, soko_s2, fr.soko_floors, how);
    fr.mastery = md.total;
    fr.c_explore = md.c_explore; fr.c_ready = md.c_ready; fr.c_dx = md.c_dx;
    fr.c_armor = md.c_armor; fr.c_branch = md.c_branch; fr.c_deep = md.c_deep;
    fr.balrog = nethack_balrog_progress(fr.max_depth, fr.max_xp, how);
    fr.event_flags = (how == 15) ? NH_EV_ASCEND : NH_EV_DEATH;
    fr.msg_count = (uint8_t)g_rec->step_msg_n;
    for (int i = 0; i < g_rec->step_msg_n; i++) {
        memcpy(fr.msgs[i], g_rec->step_msgs[i], NH_REC_MSG_LEN);
    }
    rec_push_frame(g_rec, &fr);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <hero.nhtape> <out.nhrec>\n", argv[0]);
        return 1;
    }
    const char* tape_path = argv[1];
    const char* out_path = argv[2];

    FILE* tf = fopen(tape_path, "rb");
    if (!tf) { perror(tape_path); return 1; }
    NhTapeHeader th;
    if (fread(&th, sizeof(th), 1, tf) != 1 || th.magic != NHTAPE_MAGIC || th.version != NHTAPE_VER) {
        fprintf(stderr, "Invalid .nhtape file: %s\n", tape_path);
        fclose(tf);
        return 1;
    }
    uint8_t* actions = (uint8_t*)malloc((size_t)(th.num_steps > 0 ? th.num_steps : 1) * NH_TAPE_HEADS);
    if (th.num_steps > 0 && fread(actions, NH_TAPE_HEADS, th.num_steps, tf) != th.num_steps) {
        fprintf(stderr, "Truncated action tape: %s\n", tape_path);
        fclose(tf);
        return 1;
    }
    fclose(tf);

    RecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.game_seed = th.game_seed;
    ctx.how_done = -2;
    g_rec = &ctx;

    /* Enable visual char + color planes + full message tap (single thread, private buffers) */
    nethack_want_chars = 1;
    nethack_color_sink = g_rec_colors;
    nethack_msg_tap = rec_msg_tap;

    Nethack env;
    memset(&env, 0, sizeof(env));
    env.rng = 0;
    env.num_agents = 1;
    int act_sizes[] = ACT_SIZES;
    int act_n = 0;
    for (int i = 0; i < NUM_ATNS; i++) act_n += act_sizes[i];
    env.agents[0].observations = (unsigned char*)calloc(OBS_SIZE, 1);
    env.agents[0].action_mask = (unsigned char*)calloc((size_t)act_n, 1);
    env.agents[0].actions = (float*)calloc(NUM_ATNS, sizeof(float));
    env.agents[0].rewards = (float*)calloc(1, sizeof(float));
    env.agents[0].terminals = (float*)calloc(1, sizeof(float));

    init(&env);
    env.multi_role = (float)th.multi_role;
    env.role_valkyrie = (float)th.role_valkyrie;
    env.mask_search20 = (float)th.mask_search20;
    env.mask_run = (float)th.mask_run;
    env.pool = 0;
    env.audit_skip_reset = 1;

    nethack_sync_buffers(&env);
    nethack_do_reset(&env);

    for (uint32_t s = 0; s < th.num_steps && !ctx.done_seen; s++) {
        const uint8_t* a = actions + (size_t)s * NH_TAPE_HEADS;
        for (int h = 0; h < NH_TAPE_HEADS; h++) env.agents[0].actions[h] = (float)a[h];
        puf_step(&env);
    }

    /* Verify bit-exact replay parity against autopsy tape header! */
    int ok = 1;
    if (!ctx.done_seen) { fprintf(stderr, "[WARN] Replay did not hit terminal in %u steps\n", th.num_steps); ok = 0; }
    if (env.role_idx != th.role_idx) { fprintf(stderr, "[ERR] Role mismatch: %d vs %d\n", env.role_idx, th.role_idx); ok = 0; }
    if (ctx.state_hash != th.final_hash) {
        fprintf(stderr, "[ERR] State hash mismatch: %016llx vs %016llx\n",
                (unsigned long long)ctx.state_hash, (unsigned long long)th.final_hash);
        ok = 0;
    }
    float rec_m = ctx.n_frames > 0 ? ctx.frames[ctx.n_frames - 1].mastery : 0.0f;
    if (fabsf(rec_m - th.mastery) > 1e-2f) {
        fprintf(stderr, "[ERR] Mastery mismatch: %.4f vs %.4f\n", rec_m, th.mastery);
        ok = 0;
    }

    NhRecHeader rh;
    memset(&rh, 0, sizeof(rh));
    rh.magic = NHREC_MAGIC;
    rh.version = NHREC_VER;
    rh.num_frames = ctx.n_frames;
    rh.episode_id = th.episode_id;
    rh.game_seed = th.game_seed;
    rh.role_idx = env.role_idx;
    rh.race_idx = env.race_idx;
    rh.gend_idx = env.gend_idx;
    rh.how_done = ctx.how_done;
    rh.max_depth = env.stats.max_depth;
    rh.max_xp = env.stats.max_xp;
    rh.min_ac = env.stats.min_ac;
    rh.special_seen = env.special_seen;
    rh.soko_floors = __builtin_popcountll(env.stats.floors_bits[NH_DNUM_SOKOBAN]);
    rh.mines_floors = __builtin_popcountll(env.stats.floors_bits[NH_DNUM_MINES]);
    rh.final_score = (int32_t)env.prev_score;
    rh.final_turns = (int32_t)env.prev_time;
    rh.mastery = rec_m;
    rh.balrog = ctx.n_frames > 0 ? ctx.frames[ctx.n_frames - 1].balrog : 0.0f;
    snprintf(rh.killer, sizeof(rh.killer), "%s", ctx.killer);
    snprintf(rh.label, sizeof(rh.label), "%s", th.label);

    FILE* of = fopen(out_path, "wb");
    if (!of) { perror(out_path); return 1; }
    fwrite(&rh, sizeof(rh), 1, of);
    if (ctx.n_frames > 0) fwrite(ctx.frames, sizeof(NhRecFrame), ctx.n_frames, of);
    fclose(of);

    fprintf(stderr, "[nh_record] %s | %s -> %s | frames=%u | %s Mast=%.2f D=%d XL=%d AC=%+d Sc=%d | %s (%s)\n",
            ok ? "BIT-EXACT OK" : "MISMATCH",
            tape_path, out_path, ctx.n_frames, NH_ROLE_FULL[rh.role_idx % 13],
            rh.mastery, rh.max_depth, rh.max_xp, rh.min_ac, rh.final_score,
            nh_how_name(rh.how_done), rh.killer);

    puf_close(&env);
    free(env.agents[0].observations);
    free(env.agents[0].action_mask);
    free(env.agents[0].actions);
    free(env.agents[0].rewards);
    free(env.agents[0].terminals);
    free(actions);
    free(ctx.frames);
    return ok ? 0 : 2;
}
