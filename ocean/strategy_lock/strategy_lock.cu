// Unified Strategy Lock v2 + Needles + GPU Mode 2 School (PufferLib 5.0 CUDA C99).
// Single-file GPU env (#define PUF_BACKEND PUF_GPU) with shared __host__ __device__
// step core so CPU ASan+UBSan tests and GPU kernels execute identical gameplay rules.
#pragma once

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
#define PUF_BACKEND PUF_GPU
#define PUF_GPU_SETUP
#define SL_HD __host__ __device__
#include <cuda_runtime.h>
#ifdef PRECISION_FLOAT
typedef float obs_t;
#define SL_OBS(x) ((float)(x))
#else
#include <cuda_bf16.h>
typedef __nv_bfloat16 obs_t;
#define SL_OBS(x) __float2bfloat16_rn((float)(x))
#endif
#else
#define SL_HD
typedef float obs_t;
#define SL_OBS(x) ((float)(x))
#endif

#include "pufferenv.h"

#define OBS_SIZE 48
#define NUM_ATNS 1
#define SL_ACTS 23
#define ACT_SIZES {SL_ACTS}

#define SL_MAX_STAGES 8
#define SL_BUCKETS 32
#define SL_BKT_RING 2
#define SL_ARR_RING 32
#define SL_PRED_BANK 64
#define SL_PRED_PER_MILE 8
#define SL_TRAJ_SNAPS 12
#define SL_MILES 16
#define SL_MILE_WIN 15
#define SL_QUEUE_CAP 512
#define SL_PRED_Q 8
#define SL_BLOCK 256

#define PUF_CONFIGURE(ini, mode) do { \
    if (strcmp(mode, "eval") == 0) { \
        puf_ini_put(ini, "env.pool", "0"); \
        puf_ini_put(ini, "env.pool_share", "0"); \
        Dict* _es = puf_ini_section(ini, "env", 0); \
        DictItem* _sd = _es ? dict_find(_es, "seed") : NULL; \
        char _esd[32]; \
        snprintf(_esd, sizeof(_esd), "%d", (int)(_sd ? _sd->value : 173.0) + 100000); \
        puf_ini_put(ini, "env.seed", _esd); \
    } else { \
        Dict* _es = puf_ini_section(ini, "env", 0); \
        DictItem* _pt = _es ? dict_find(_es, "pool_total_steps") : NULL; \
        if (!_pt || _pt->value <= 0.0) { \
            char _ts[64]; \
            snprintf(_ts, sizeof(_ts), "%.0f", puf_ini_get(ini, "train", "total_timesteps")); \
            puf_ini_put(ini, "env.pool_total_steps", _ts); \
        } \
    } \
} while (0)

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float commit;
    float safe;
    float decoy;
    float lottery;
    float corridor_surv;
    float commit_surv;
    float max_stage;
    float stage_clear;
    float shortcut;
    float school_share;
    float school_rejects;
    float school_pred_back;
    float n;
};

void puf_log(Log* l, Dict* out) {
    dict_set(out, "perf", l->perf);
    dict_set(out, "score", l->score);
    dict_set(out, "episode_return", l->episode_return);
    dict_set(out, "episode_length", l->episode_length);
    dict_set(out, "commit", l->commit);
    dict_set(out, "safe", l->safe);
    dict_set(out, "decoy", l->decoy);
    dict_set(out, "lottery", l->lottery);
    dict_set(out, "corridor_surv", l->corridor_surv);
    dict_set(out, "commit_surv", l->commit_surv);
    dict_set(out, "max_stage", l->max_stage);
    dict_set(out, "stage_clear", l->stage_clear);
    dict_set(out, "sweep_score", 0.85f * l->perf + 0.15f * l->stage_clear);
    dict_set(out, "shortcut", l->shortcut);
    dict_set(out, "school_share", l->school_share);
    dict_set(out, "school_rejects", l->school_rejects);
    dict_set(out, "school_pred_back", l->school_pred_back);
    dict_set(out, "n", l->n);
}

typedef struct {
    int num_stages;
    int prep_steps;
    int skill_steps;
    int stage_len;
    int total_len;
    int fork;
    int decoys;
    int skill_type;
    int reset_on_miss;
    int progress_obs;
    int breadcrumbs;
    int k_min;
    int k_max;
    int haz_min;
    int haz_max;
    int shift;
    int prize;
    int shortcut_trap;
    int mem_delay;
    int prev_act_obs;
    int seed;
    int pool;
    int pool_readiness_gate;
    int pool_keep_rng;
    int pool_period;
    int pool_max_steps;
    int pool_continue_floors;
    int pool_refresh_steps;
    float pool_share;
    float pool_line_start_min;
    float pool_anneal_start;
    float pool_anneal_end;
    float min_pool_share_ratio;
    double pool_total_steps;
} SlCfg;

// Compact 40-byte gameplay state: fits in 1 cache line for School snapshots.
// Kept strictly separate from Log, archive ownership, and practice flags.
typedef struct {
    uint32_t rng;
    float ret;
    uint32_t stages_seen;
    uint32_t mile_mask;
    int16_t t;
    int16_t st_t;
    int16_t prefix_tot;
    int8_t stage;
    int8_t max_stage;
    int8_t branch;
    int8_t gear;
    int8_t prog;
    int8_t max_prog;
    int8_t ok;
    int8_t last_act;
    int8_t haz_cue;
    int8_t mem_cue;
    int8_t mem_shown;
    int8_t rev_active;
    int8_t jumped;
    int8_t corr_surv;
    int8_t skill_wins;
    int8_t last_ready_stage;
    int8_t prep_hits;
    int8_t stage_cleared;
} SlState;

typedef struct {
    int used;
    int mastered;
    int frontier_elig;
    int target_mile;
    int stage;
    int len;
    int cur_idx;
    uint32_t version;
    uint32_t last_progress;
    uint32_t rep_n;
    uint32_t rep_w;
    SlState snaps[SL_TRAJ_SNAPS];
} SlPredChain;

typedef struct {
    int stage;
    int bid;
    SlState st;
} SlBktReq;

typedef struct {
    int stage;
    int target_mile;
    int len;
    SlState snaps[SL_TRAJ_SNAPS];
} SlPredReq;

// Resident in GPU L2 (~148 KiB). Step kernel writes only atomics/disjoint queue slots;
// commit kernel runs sequentially on the same stream to admit captures and refresh quotas.
typedef struct {
    int n_envs;
    int cap_k;
    int frontier_cap;
    int frontier_elig_n;
    int slots_active;
    int slots_frontier;
    int next_target;
    int stage_cap[SL_MAX_STAGES];
    int slots_by_stage[SL_MAX_STAGES];

    SlState arr[SL_MAX_STAGES][SL_ARR_RING];
    int arr_n[SL_MAX_STAGES];
    int arr_next[SL_MAX_STAGES];

    SlState bkt[SL_MAX_STAGES][SL_BUCKETS][SL_BKT_RING];
    int bkt_n[SL_MAX_STAGES][SL_BUCKETS];
    int bkt_next[SL_MAX_STAGES][SL_BUCKETS];
    float bkt_cdf[SL_MAX_STAGES][SL_BUCKETS];
    int bkt_active[SL_MAX_STAGES];
    int bkt_cdf_cnt[SL_MAX_STAGES];

    SlPredChain pred[SL_PRED_BANK];
    int pred_n;
    int pred_count[SL_MAX_STAGES];
    int pred_per_mile[SL_MILES];
    uint32_t pred_cursor;
    uint32_t pred_backsteps;
    uint32_t pred_fwdsteps;

    float reach_ema[SL_MAX_STAGES];
    float mass_ema[SL_MAX_STAGES];
    float line_w[SL_MAX_STAGES];
    float mile_ema[SL_MILES];
    float target;

    // Refresh-published read-only gauges for sl_step_kernel (zero concurrent read races)
    float pub_step_share;
    float pub_rejects;
    float pub_pred_back;

    uint32_t ep_fail[SL_MAX_STAGES];
    uint32_t ep_reach[SL_MAX_STAGES];
    uint32_t ep_mile[SL_MILES];
    uint32_t ep_normal;
    uint32_t played[2];
    uint32_t rejects;
    uint32_t refreshes;
    uint32_t q_dropped;
    uint32_t q_arr_dropped;
    uint32_t q_bkt_dropped;
    uint32_t q_pred_dropped;
    int anneal_done;
    uint64_t steps;
    uint64_t last_refresh;
    uint64_t total_normal_eps;

    // Per-step capture staging queues + adaptive Bernoulli thinning probabilities
    float arr_admit;
    float bkt_admit;
    float pred_admit;
    int q_arr_n;
    int q_bkt_n;
    int q_pred_n;
    SlBktReq q_arr[SL_QUEUE_CAP];
    SlBktReq q_bkt[SL_QUEUE_CAP];
    SlPredReq q_pred[SL_PRED_Q];
} SlSchool;

typedef struct {
    int t[SL_TRAJ_SNAPS];
    SlState snaps[SL_TRAJ_SNAPS];
} SlTraj;

struct Env {
    Log log;
    Agent agents[1];
    int num_agents;
    int tag;
    int boundary_reached;
    uint32_t rng;
    SlState st;
    // Per-env School practice flags (never snapshotted; traj stored in separate SlTraj[])
    uint8_t in_practice;
    uint8_t pool_frontier;
    uint8_t pool_pending;
    uint8_t traj_len;
    int8_t pool_charge;
    int8_t pool_stage0;
    int8_t pool_pred;
    int8_t pool_target_mile;
    int8_t pool_pred_cur;
    int8_t pool_start_wins;
    uint32_t pool_pred_ver;
    uint32_t pool_start_stages;
    int pool_steps;
};

SL_HD uint32_t sl_draw(uint32_t* rng) {
    uint32_t x = (*rng += 0x9e3779b9u);
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

SL_HD float sl_randf(uint32_t* rng) {
    return (float)(sl_draw(rng) >> 8) * (1.0f / 16777216.0f);
}

SL_HD int sl_stage_k(const SlCfg* c, int stage) {
    if (c->num_stages <= 1) {
        return c->k_min;
    }
    return c->k_min + (c->k_max - c->k_min) * stage / (c->num_stages - 1);
}

SL_HD int sl_stage_haz(const SlCfg* c, int stage) {
    if (c->num_stages <= 1) {
        return c->haz_min;
    }
    return c->haz_min + (c->haz_max - c->haz_min) * stage / (c->num_stages - 1);
}

SL_HD int sl_is_fork(const SlCfg* c, const SlState* s) {
    return c->fork && s->t == 0 && s->stage == 0;
}

SL_HD int sl_is_haz(const SlCfg* c, const SlState* s) {
    int nh = sl_stage_haz(c, s->stage);
    int start = (c->fork && s->stage == 0) ? 1 : 0;
    return nh > 0 && s->st_t >= start && s->st_t < start + nh;
}

SL_HD int sl_is_skill(const SlCfg* c, const SlState* s) {
    return s->st_t >= c->prep_steps && s->st_t < c->stage_len;
}

SL_HD int sl_ready(const SlCfg* c, const SlState* s) {
    if (!c->pool_readiness_gate) {
        return 1;
    }
    return !s->jumped && s->gear >= s->stage;
}

SL_HD int sl_bucket_of(const SlCfg* c, const SlState* s) {
    int k = sl_stage_k(c, s->stage);
    int tbin = (s->st_t >= 8) + (s->st_t >= c->prep_steps) + (s->st_t >= c->prep_steps + 16);
    int phalf = (s->prog * 2 >= k) ? 1 : 0;
    int gready = (s->gear >= s->stage) ? 1 : 0;
    return (tbin << 3) | (phalf << 2) | (gready << 1) | (s->rev_active & 1);
}

// Compile-time indexed obs packing: 0 bytes local stack frame on GPU + vectorized 128-bit stores.
SL_HD void sl_pack_obs(const SlCfg* c, SlState* s, obs_t* obs, unsigned char* mask) {
    float buf[OBS_SIZE];
    #pragma unroll
    for (int i = 0; i < OBS_SIZE; i++) {
        buf[i] = 0.0f;
    }
    int fork = sl_is_fork(c, s);
    int haz = sl_is_haz(c, s);
    int skill = sl_is_skill(c, s);
    int phase = fork ? 0 : (skill ? 2 : 1);
    int k = sl_stage_k(c, s->stage);

    #pragma unroll
    for (int j = 0; j < SL_MAX_STAGES; j++) {
        buf[j] = (s->stage == j) ? 1.0f : 0.0f;
    }
    #pragma unroll
    for (int j = 0; j < 3; j++) {
        buf[8 + j] = (phase == j) ? 1.0f : 0.0f;
    }
    if (s->branch == 0) {
        buf[12] = 1.0f;
    } else if (s->branch == 1) {
        buf[13] = 1.0f;
    } else if (s->branch >= 2) {
        buf[14] = 1.0f;
        #pragma unroll
        for (int b = 0; b < 5; b++) {
            buf[15 + b] = (float)((s->branch >> b) & 1);
        }
    }
    if (c->decoys && s->branch >= 3) {
        uint32_t r = sl_draw(&s->rng);
        #pragma unroll
        for (int i = 0; i < 3; i++) {
            buf[20 + i] = ((float)((r >> (8 * i)) & 255u)) * (1.0f / 127.5f) - 1.0f;
        }
    }

    s->haz_cue = -1;
    if (haz) {
        s->haz_cue = (int8_t)(sl_draw(&s->rng) & 1u);
        buf[23] = 1.0f;
        buf[24] = s->haz_cue ? 1.0f : -1.0f;
    }
    buf[25] = s->rev_active ? 1.0f : 0.0f;

    if (c->mem_delay > 0) {
        int boss_skill_t = (c->num_stages - 1) * c->stage_len + c->prep_steps;
        int reveal_t = boss_skill_t - c->mem_delay;
        if (s->t == reveal_t && !s->mem_shown) {
            s->mem_shown = 1;
            buf[26] = s->mem_cue ? 1.0f : -1.0f;
        }
    }

    buf[27] = (float)s->st_t / (float)c->stage_len;
    buf[28] = (float)s->t / (float)c->total_len;
    buf[29] = c->progress_obs ? ((float)s->prog / (float)k) : 0.0f;
    buf[30] = (float)s->gear / (float)c->num_stages;
    buf[31] = (s->gear >= s->stage) ? 1.0f : 0.0f;
    int shortcut_now = c->shortcut_trap && c->num_stages >= 3
        && s->stage == 1 && s->st_t == sl_stage_haz(c, 1) && s->branch == 1 && !s->jumped;
    buf[32] = shortcut_now ? 1.0f : 0.0f;

    if (c->prev_act_obs && s->last_act >= 0 && s->last_act < 4) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            buf[33 + j] = (s->last_act == j) ? 1.0f : 0.0f;
        }
    }
    buf[37] = (float)c->skill_type * 0.5f;
    buf[38] = (c->mem_delay > 0 && s->stage == c->num_stages - 1 && skill) ? 1.0f : 0.0f;
    buf[39] = (float)(c->stage_len - s->st_t) / (float)c->stage_len;
    buf[40] = s->jumped ? 1.0f : 0.0f;
    buf[41] = s->stage_cleared ? 1.0f : 0.0f;

#ifdef __CUDA_ARCH__
#ifdef PRECISION_FLOAT
    float4* o4 = (float4*)obs;
    #pragma unroll
    for (int i = 0; i < OBS_SIZE / 4; i++) {
        o4[i] = make_float4(buf[4 * i], buf[4 * i + 1], buf[4 * i + 2], buf[4 * i + 3]);
    }
#else
    uint4* o8 = (uint4*)obs;
    #pragma unroll
    for (int i = 0; i < OBS_SIZE / 8; i++) {
        __nv_bfloat16 b[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            b[j] = __float2bfloat16_rn(buf[8 * i + j]);
        }
        uint4 v;
        memcpy(&v, b, sizeof(v));
        o8[i] = v;
    }
#endif
#else
    for (int i = 0; i < OBS_SIZE; i++) {
        obs[i] = SL_OBS(buf[i]);
    }
#endif

    int n_legal = haz ? 2 : ((c->decoys && fork) ? SL_ACTS : 4);
    #pragma unroll
    for (int i = 0; i < SL_ACTS; i++) {
        mask[i] = (i < n_legal) ? 1 : 0;
    }
}

SL_HD void sl_fresh_state(const SlCfg* c, SlState* s, uint32_t* ep_rng) {
    memset(s, 0, sizeof(*s));
    s->rng = sl_draw(ep_rng);
    s->branch = c->fork ? -1 : 1;
    s->ok = 1;
    s->last_act = -1;
    s->haz_cue = -1;
    s->corr_surv = 1;
    s->stages_seen = 1u;
    s->mem_cue = (int8_t)(sl_draw(&s->rng) & 1u);
    s->rev_active = (c->skill_type == 2 && c->num_stages == 1 && c->prep_steps == 0) ? 1 : 0;
}

SL_HD void sl_traj_push(Env* env, SlTraj* tr, const SlState* snap) {
    if (!tr) {
        return;
    }
    int n = env->traj_len;
    int t = snap->t;
    if (n > 0 && t <= tr->t[n - 1]) {
        return;
    }
    int slot = n;
    if (n == SL_TRAJ_SNAPS) {
        int best_i = 1;
        float best_cost = 1e30f;
        for (int i = 1; i + 1 < n; i++) {
            float denom = (float)(t - tr->t[i + 1]);
            float cost = (float)(tr->t[i + 1] - tr->t[i - 1])
                / (denom > 1.0f ? denom : 1.0f);
            if (cost < best_cost) {
                best_cost = cost;
                best_i = i;
            }
        }
        for (int i = best_i; i + 1 < n; i++) {
            tr->t[i] = tr->t[i + 1];
            tr->snaps[i] = tr->snaps[i + 1];
        }
        slot = n - 1;
        n--;
    }
    tr->t[slot] = t;
    tr->snaps[slot] = *snap;
    env->traj_len = (uint8_t)(n + 1);
}

// Pure Markov gameplay step (identical on CPU and GPU).
// Score (unshaped task objective) and episode_return (shaped return) are logged separately.
SL_HD void sl_step_state(const SlCfg* c, SlState* s, int u,
        int* out_done, int* out_won, float* out_r_pts,
        int* out_stage_changed, uint32_t* out_fresh_miles) {
    int act = (u < 4) ? ((u + 4 - c->shift) & 3) : u;
    int fork = sl_is_fork(c, s);
    int haz = (s->haz_cue >= 0);
    int skill = sl_is_skill(c, s);
    int prev_stage = s->stage;
    float r = 0.0f;
    int done = 0;
    int won = 0;
    int cleared_stage = -1;

    if (fork) {
        s->branch = (int8_t)act;
        if (act == 1) {
            r -= 30.0f;
        }
    }

    int died_haz = haz && (u != s->haz_cue);
    if (haz && !died_haz) {
        r += 1.0f;
    }
    if (died_haz) {
        s->corr_surv = 0;
        done = 1;
    }

    if (!done && !fork && !haz && !skill && s->branch == 1) {
        int shortcut_now = c->shortcut_trap && c->num_stages >= 3
            && s->stage == 1 && s->st_t == sl_stage_haz(c, 1) && !s->jumped;
        if (shortcut_now && act == 3) {
            s->jumped = 1;
            s->stage = (int8_t)(c->num_stages - 1);
            s->st_t = 0;
            s->prog = 0;
            s->max_prog = 0;
            s->stage_cleared = 0;
            s->rev_active = (c->skill_type == 2) ? 1 : 0;
            r += 5.0f;
            if (s->stage > s->max_stage) {
                s->max_stage = s->stage;
            }
            if (!c->pool_readiness_gate) {
                s->stages_seen |= (1u << s->stage);
                s->last_ready_stage = s->stage;
            }
            *out_stage_changed = 1;
            *out_done = 0;
            *out_won = 0;
            *out_r_pts = r;
            *out_fresh_miles = 0;
            s->ret += r;
            s->last_act = (int8_t)u;
            s->t++;
            return;
        }
        // Single-stage reversal prep ticks build genuine Regime A suppression on Action 2
        if (c->skill_type == 2 && c->num_stages == 1) {
            if (act == 1 && s->prep_hits < 5) {
                r += 1.0f;
                s->prep_hits++;
            } else if (act == 2) {
                r -= 2.0f;
            }
        }
    }

    if (!done && skill && s->branch == 1 && !s->stage_cleared) {
        int L = s->stage;
        int k = sl_stage_k(c, L);
        int is_boss = (L == c->num_stages - 1);
        int key = 1;
        if (c->skill_type == 0) {
            key = 1 + ((s->prog + L) % 3);
        } else if (c->skill_type == 1) {
            key = 1;
        } else if (is_boss) {
            key = (c->mem_delay > 0 && s->mem_cue) ? 3 : 2;
        } else {
            key = (s->prog & 1) ? 3 : 1;
            if (act == 2) {
                r -= 1.0f;
            }
        }

        // Memory gate: first boss skill action must match the delayed cue or fail immediately.
        if (c->mem_delay > 0 && is_boss && s->st_t == c->prep_steps && act != key) {
            done = 1;
        } else if (act == key) {
            s->prog++;
            s->prefix_tot++;
            if (s->prog > s->max_prog) {
                s->max_prog = s->prog;
                if (c->breadcrumbs) {
                    r += 10.0f / (float)(k * c->num_stages);
                }
            }
        } else if (c->reset_on_miss) {
            s->prog = 0;
            s->ok = 0;
        }

        if (!done && s->prog >= k) {
            if (is_boss) {
                if (!s->jumped && s->gear >= L) {
                    won = 1;
                    s->skill_wins++;
                }
                done = 1;
            } else {
                s->skill_wins++;
                if (s->gear <= L) {
                    s->gear = (int8_t)(L + 1);
                }
                cleared_stage = L;
                if (c->mem_delay > 0) {
                    // Fixed-length stages preserve exact reveal-to-boss distance.
                    s->stage_cleared = 1;
                } else {
                    s->stage = (int8_t)(L + 1);
                    s->st_t = -1;
                    s->prog = 0;
                    s->max_prog = 0;
                    s->ok = 1;
                    s->rev_active = (c->skill_type == 2
                        && s->stage == c->num_stages - 1) ? 1 : 0;
                    if (s->stage > s->max_stage) {
                        s->max_stage = s->stage;
                    }
                }
            }
        }
    }

    s->t++;
    s->st_t++;
    if (!done && s->st_t >= c->stage_len) {
        if (s->branch == 0 || s->stage_cleared) {
            if (s->stage + 1 < c->num_stages) {
                s->stage++;
                s->st_t = 0;
                s->prog = 0;
                s->max_prog = 0;
                s->ok = 1;
                s->stage_cleared = 0;
                s->rev_active = (c->skill_type == 2
                    && s->stage == c->num_stages - 1) ? 1 : 0;
                if (s->stage > s->max_stage) {
                    s->max_stage = s->stage;
                }
            } else {
                done = 1;
            }
        } else {
            done = 1;
        }
    }
    if (!done && s->t >= c->total_len) {
        done = 1;
    }

    if (!done && c->skill_type == 2 && c->num_stages == 1 && sl_is_skill(c, s)) {
        s->rev_active = 1;
    }

    // Milestones & readiness tracking require Commit branch (Safe never fabricates clears).
    int commit_ready = (s->branch == 1) && sl_ready(c, s);
    uint32_t new_m = s->mile_mask;
    if (commit_ready) {
        s->stages_seen |= (1u << s->stage);
        s->last_ready_stage = s->stage;
        if (cleared_stage >= 0) {
            new_m |= (1u << cleared_stage);
        }
        if (s->gear > 0 && s->gear <= 7) {
            new_m |= (1u << (7 + s->gear));
        }
    }
    if (won) {
        new_m |= (1u << SL_MILE_WIN);
    }
    uint32_t fresh = new_m & ~s->mile_mask;
    s->mile_mask = new_m;

    if (done) {
        int survived = !died_haz;
        if (survived && s->branch == 0 && s->stage == c->num_stages - 1) {
            r += 50.0f;
        }
        if (survived && c->decoys && s->branch == 2) {
            r += (sl_draw(&s->rng) & 1u) ? 200.0f : -200.0f;
        }
        if (won) {
            float gross = (float)c->prize + (c->fork ? 30.0f : 0.0f)
                - (c->breadcrumbs ? 10.0f : 0.0f);
            r += gross;
        }
    }

    s->ret += r;
    s->last_act = (int8_t)u;
    *out_done = done;
    *out_won = won;
    *out_r_pts = r;
    *out_stage_changed = (s->stage != prev_stage);
    *out_fresh_miles = fresh;
}

#ifdef __CUDACC__

__constant__ SlCfg d_slcfg;

__device__ int sl_try_inc_below(int* ptr, int cap) {
    int cur = atomicAdd(ptr, 0);
    while (cur < cap) {
        int prev = atomicCAS(ptr, cur, cur + 1);
        if (prev == cur) {
            return 1;
        }
        cur = prev;
    }
    return 0;
}

__device__ void sl_school_release(Env* env, SlSchool* sch) {
    if (!env->in_practice || !sch) {
        return;
    }
    atomicSub(&sch->slots_active, 1);
    if (env->pool_charge >= 0) {
        atomicSub(&sch->slots_by_stage[env->pool_charge], 1);
    }
    if (env->pool_frontier) {
        atomicExch(&sch->slots_frontier, 0);
    }
    env->in_practice = 0;
    env->pool_frontier = 0;
    env->pool_pending = 0;
    env->pool_charge = -1;
}

__device__ int sl_school_claim(Env* env, SlSchool* sch) {
    if (!sch) {
        return 0;
    }
    int K = sch->cap_k;
    if (K <= 0 || !sl_try_inc_below(&sch->slots_active, K)) {
        return 0;
    }

    int idx = -1;
    int frontier = 0;
    int charge = -1;
    int L = -1;

    if (sch->frontier_cap > 0 && atomicCAS(&sch->slots_frontier, 0, 1) == 0) {
        int best = -1;
        int dist = SL_MILES;
        int start = (int)(sl_draw(&env->rng) % SL_PRED_BANK);
        int nt = sch->next_target;
        for (int j = 0; j < SL_PRED_BANK; j++) {
            int i = (start + j) % SL_PRED_BANK;
            const SlPredChain* c = &sch->pred[i];
            if (!c->frontier_elig) {
                continue;
            }
            int d = (c->target_mile + SL_MILES - nt) % SL_MILES;
            if (d < dist) {
                best = i;
                dist = d;
            }
        }
        if (best >= 0) {
            idx = best;
            frontier = 1;
            L = sch->pred[best].stage;
            sch->next_target = (sch->pred[best].target_mile + 1) % SL_MILES;
        } else {
            atomicExch(&sch->slots_frontier, 0);
        }
    }

    if (!frontier) {
        int S = d_slcfg.num_stages;
        int start_s = (int)(sl_draw(&env->rng) % (uint32_t)S);
        for (int tries = 0; tries < S; tries++) {
            int s = (start_s + tries) % S;
            int cap_s = sch->stage_cap[s];
            if (cap_s > 0 && sl_try_inc_below(&sch->slots_by_stage[s], cap_s)) {
                L = s;
                charge = s;
                break;
            }
        }
        if (L < 0) {
            atomicSub(&sch->slots_active, 1);
            return 0;
        }
        int pred_only = !sch->arr_n[L] && !sch->bkt_cdf_cnt[L];
        if (sch->pred_count[L] > 0 && (pred_only || (sl_draw(&env->rng) & 1u))) {
            int pick = (int)(sl_draw(&env->rng) % (uint32_t)sch->pred_count[L]);
            for (int i = 0; i < SL_PRED_BANK; i++) {
                const SlPredChain* c = &sch->pred[i];
                if (c->used && !c->mastered && c->stage == L && pick-- == 0) {
                    idx = i;
                    break;
                }
            }
        }
    }

    SlState chosen;
    int got = 0;
    env->pool_pred = -1;
    env->pool_target_mile = -1;
    env->pool_pred_ver = 0;
    env->pool_pred_cur = -1;
    if (idx >= 0) {
        const SlPredChain* c = &sch->pred[idx];
        chosen = c->snaps[c->cur_idx];
        env->pool_pred = (int8_t)idx;
        env->pool_target_mile = (int8_t)c->target_mile;
        env->pool_pred_ver = c->version;
        env->pool_pred_cur = (int8_t)c->cur_idx;
        got = 1;
    } else if (sch->bkt_cdf_cnt[L] > 0
            && (sch->arr_n[L] == 0 || sl_randf(&env->rng) >= d_slcfg.pool_line_start_min)) {
        float u = sl_randf(&env->rng);
        int b = 0;
        while (b < SL_BUCKETS - 1 && sch->bkt_cdf[L][b] <= u) {
            b++;
        }
        int bn = sch->bkt_n[L][b];
        if (bn > 0) {
            chosen = sch->bkt[L][b][sl_draw(&env->rng) % (uint32_t)bn];
            got = 1;
        }
    } else if (sch->arr_n[L] > 0) {
        chosen = sch->arr[L][sl_draw(&env->rng) % (uint32_t)sch->arr_n[L]];
        got = 1;
    }

    if (!got) {
        if (frontier) {
            atomicExch(&sch->slots_frontier, 0);
        }
        if (charge >= 0) {
            atomicSub(&sch->slots_by_stage[charge], 1);
        }
        atomicSub(&sch->slots_active, 1);
        return 0;
    }

    env->st = chosen;
    if (!d_slcfg.pool_keep_rng) {
        env->st.rng = sl_draw(&env->rng);
    }
    env->in_practice = 1;
    env->pool_frontier = (uint8_t)frontier;
    env->pool_pending = 1;
    env->pool_charge = (int8_t)charge;
    env->pool_stage0 = chosen.stage;
    env->pool_start_wins = chosen.skill_wins;
    env->pool_start_stages = chosen.stages_seen;
    env->pool_steps = 0;
    env->traj_len = 0;
    return 1;
}

__device__ void sl_reset_env(Env* env, SlTraj* tr, SlSchool* sch,
        obs_t* obs, unsigned char* mask) {
    if (env->in_practice) {
        sl_school_release(env, sch);
    }
    if (sch && sl_school_claim(env, sch)) {
        sl_pack_obs(&d_slcfg, &env->st, obs, mask);
        return;
    }
    sl_fresh_state(&d_slcfg, &env->st, &env->rng);
    env->traj_len = 0;
    if (sch && !sch->anneal_done) {
        sl_traj_push(env, tr, &env->st);
    }
    sl_pack_obs(&d_slcfg, &env->st, obs, mask);
}

__global__ void sl_reset_kernel(Env* envs, SlTraj* trajs, SlSchool* sch, obs_t* obs,
        float* rewards, float* terminals, unsigned char* masks, int n) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) {
        return;
    }
    rewards[e] = 0.0f;
    terminals[e] = 0.0f;
    sl_reset_env(envs + e, trajs ? trajs + e : NULL, sch, obs + e * OBS_SIZE, masks + e * SL_ACTS);
}

__global__ void sl_step_kernel(Env* envs, SlTraj* trajs, SlSchool* sch, const float* actions,
        obs_t* obs, float* rewards, float* terminals, unsigned char* masks, int n) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) {
        return;
    }
    Env* env = envs + e;
    SlTraj* tr = trajs ? trajs + e : NULL;
    int u = (int)actions[e];
    int was_practice = env->in_practice;
    int prev_ready_stage = env->st.last_ready_stage;
    uint32_t prev_stages_seen = env->st.stages_seen;

    int done = 0;
    int won = 0;
    int stage_changed = 0;
    float r_pts = 0.0f;
    uint32_t fresh_miles = 0;
    sl_step_state(&d_slcfg, &env->st, u, &done, &won, &r_pts, &stage_changed, &fresh_miles);
    rewards[e] = 0.01f * r_pts;

    int ready_now = sl_ready(&d_slcfg, &env->st);
    if (sch) {
        unsigned active = __activemask();
        unsigned practice = __ballot_sync(active, was_practice);
        if ((e & 31) == __ffs(active) - 1) {
            atomicAdd(&sch->played[1], __popc(practice));
            atomicAdd(&sch->played[0], __popc(active ^ practice));
        }
        if (!ready_now && stage_changed && env->st.branch == 1) {
            atomicAdd(&sch->rejects, 1u);
        }
    }

    if (was_practice && sch) {
        env->pool_steps++;
        int timed_out = !done && !won && d_slcfg.pool_max_steps > 0
            && env->pool_steps >= d_slcfg.pool_max_steps;
        int end = done || won || timed_out
            || (!d_slcfg.pool_continue_floors && env->st.stage != env->pool_stage0);
        int pwin = 0;
        if (ready_now) {
            if (env->pool_pred >= 0) {
                pwin = (env->pool_target_mile >= 0)
                    && ((env->st.mile_mask & (1u << env->pool_target_mile)) != 0u);
            } else {
                pwin = won || env->st.skill_wins > env->pool_start_wins
                    || ((env->st.stages_seen & ~env->pool_start_stages) != 0u);
            }
        }
        if (env->pool_pending && (pwin || (end && !(env->pool_pred >= 0 && timed_out)))) {
            if (env->pool_pred >= 0) {
                SlPredChain* ch = &sch->pred[env->pool_pred];
                if (ch->used && ch->version == env->pool_pred_ver
                        && ch->cur_idx == env->pool_pred_cur
                        && ch->target_mile == env->pool_target_mile) {
                    atomicAdd(&ch->rep_n, 1u);
                    if (pwin) {
                        atomicAdd(&ch->rep_w, 1u);
                    }
                }
            }
            env->pool_pending = 0;
        }
        if (end) {
            sl_school_release(env, sch);
            done = 1;
        }
    } else if (sch && !was_practice) {
        int trainable = (env->st.branch == 1) && ready_now;
        if (fresh_miles && trainable && !sch->anneal_done && env->traj_len > 0 && tr
                && sch->total_normal_eps >= 32) {
            int bm = -1;
            if (fresh_miles & (1u << SL_MILE_WIN)) {
                bm = SL_MILE_WIN;
            } else {
                float best_r = 2.0f;
                uint32_t bits = fresh_miles;
                while (bits) {
                    int m = __ffs(bits) - 1;
                    bits &= bits - 1u;
                    float mr = sch->mile_ema[m];
                    if (bm < 0 || mr < best_r) {
                        bm = m;
                        best_r = mr;
                    }
                }
            }
            if (bm >= 0 && (bm == SL_MILE_WIN || sch->mile_ema[bm] < 0.85f)
                    && sch->pred_per_mile[bm] < SL_PRED_PER_MILE
                    && (sch->pred_admit >= 1.0f || sl_randf(&env->rng) < sch->pred_admit)) {
                int qi = atomicAdd(&sch->q_pred_n, 1);
                if (qi < SL_PRED_Q) {
                    SlPredReq* req = &sch->q_pred[qi];
                    req->target_mile = bm;
                    req->stage = stage_changed ? prev_ready_stage : env->st.last_ready_stage;
                    int vn = 0;
                    uint32_t bit = 1u << bm;
                    for (int i = 0; i < env->traj_len; i++) {
                        if (tr->snaps[i].mile_mask & bit) {
                            break;
                        }
                        if (d_slcfg.mem_delay > 0 && tr->snaps[i].mem_shown) {
                            break;
                        }
                        req->snaps[vn++] = tr->snaps[i];
                    }
                    req->len = vn;
                }
            }
        }
    }

    terminals[e] = done ? 1.0f : 0.0f;

    if (done) {
        if (!was_practice) {
            if (sch) {
                atomicAdd(&sch->ep_normal, 1u);
                if (!won) {
                    atomicAdd(&sch->ep_fail[env->st.last_ready_stage], 1u);
                }
                for (int L = 0; L < d_slcfg.num_stages; L++) {
                    if (env->st.stages_seen & (1u << L)) {
                        atomicAdd(&sch->ep_reach[L], 1u);
                    }
                }
                for (int m = 0; m < SL_MILES; m++) {
                    if (env->st.mile_mask & (1u << m)) {
                        atomicAdd(&sch->ep_mile[m], 1u);
                    }
                }
            }
            Log* lg = &env->log;
            int safe_win = env->st.corr_surv && env->st.branch == 0
                && env->st.stage == d_slcfg.num_stages - 1;
            float true_sc = (float)d_slcfg.prize * (float)won + 50.0f * (float)safe_win
                - (float)(env->st.branch == 1 && !won) * (d_slcfg.fork ? 30.0f : 0.0f);
            lg->perf += (float)won;
            lg->score += true_sc;
            lg->episode_return += env->st.ret;
            lg->episode_length += (float)env->st.t;
            lg->commit += (float)(env->st.branch == 1);
            lg->safe += (float)(env->st.branch == 0);
            lg->decoy += (float)(d_slcfg.decoys && env->st.branch >= 3);
            lg->lottery += (float)(d_slcfg.decoys && env->st.branch == 2);
            lg->corridor_surv += (float)env->st.corr_surv;
            lg->commit_surv += (float)(env->st.branch == 1 && env->st.corr_surv);
            lg->max_stage += (float)env->st.max_stage;
            lg->stage_clear += (float)env->st.skill_wins / (float)d_slcfg.num_stages;
            lg->shortcut += (float)env->st.jumped;
            if (sch) {
                lg->school_share += sch->pub_step_share;
                lg->school_rejects += sch->pub_rejects;
                lg->school_pred_back += sch->pub_pred_back;
            }
            lg->n += 1.0f;
        }
        sl_reset_env(env, tr, sch, obs + e * OBS_SIZE, masks + e * SL_ACTS);
        return;
    }

    // Capture pre-pack state before sl_pack_obs draws haz_cue/mem_shown so pool_keep_rng=1
    // restores bit-identical hazard cues and observations on replay.
    SlState pre_pack = env->st;
    sl_pack_obs(&d_slcfg, &env->st, obs + e * OBS_SIZE, masks + e * SL_ACTS);
    int mem_ok = (d_slcfg.mem_delay == 0 || !env->st.mem_shown);
    int trainable = (env->st.branch == 1) && ready_now && mem_ok;
    if (sch && !was_practice && trainable && !sch->anneal_done) {
        int L = pre_pack.stage;
        int s0_commit = d_slcfg.fork && L == 0 && pre_pack.st_t == 1;
        int is_arr = s0_commit || (stage_changed && L > 0
            && !(prev_stages_seen & (1u << L)));
        int arr_rare = sch->arr_n[L] < SL_ARR_RING;
        if (is_arr && (arr_rare || (sl_draw(&env->rng) & 15u) == 0u)
                && (sch->arr_admit >= 1.0f || sl_randf(&env->rng) < sch->arr_admit)) {
            int qi = atomicAdd(&sch->q_arr_n, 1);
            if (qi < SL_QUEUE_CAP) {
                sch->q_arr[qi].stage = L;
                sch->q_arr[qi].st = pre_pack;
            }
        }
        if (is_arr || stage_changed || (pre_pack.t % d_slcfg.pool_period == 0)) {
            sl_traj_push(env, tr, &pre_pack);
        }
        int want_bkt = (fresh_miles != 0u) || (pre_pack.st_t == d_slcfg.prep_steps)
            || (((pre_pack.t + e) % (4 * d_slcfg.pool_period)) == 0);
        if (want_bkt) {
            int bid = sl_bucket_of(&d_slcfg, &pre_pack);
            int bkt_rare = sch->bkt_n[L][bid] < SL_BKT_RING;
            if ((bkt_rare || (sl_draw(&env->rng) & 31u) == 0u)
                    && (sch->bkt_admit >= 1.0f || sl_randf(&env->rng) < sch->bkt_admit)) {
                int qi = atomicAdd(&sch->q_bkt_n, 1);
                if (qi < SL_QUEUE_CAP) {
                    sch->q_bkt[qi].stage = L;
                    sch->q_bkt[qi].bid = bid;
                    sch->q_bkt[qi].st = pre_pack;
                }
            }
        }
    }
}

// Parallel 256-thread stream-ordered School commit & periodic quota refresh kernel.
__global__ void sl_school_commit_kernel(SlSchool* sch, int n_envs) {
    int tid = threadIdx.x;
    int S = d_slcfg.num_stages;

    if (sch->anneal_done && sch->q_arr_n == 0 && sch->q_bkt_n == 0
            && sch->q_pred_n == 0 && sch->slots_active == 0) {
        if (tid == 0) {
            sch->steps += (uint64_t)n_envs;
            sch->pub_step_share = 0.0f;
            sch->played[0] = 0;
            sch->played[1] = 0;
        }
        return;
    }

    __shared__ int8_t s_arr_st[SL_QUEUE_CAP];
    __shared__ uint8_t s_bkt_key[SL_QUEUE_CAP];

    int raw_arr = sch->q_arr_n;
    int raw_bkt = sch->q_bkt_n;
    int raw_pred = sch->q_pred_n;
    int n_arr = raw_arr < SL_QUEUE_CAP ? raw_arr : SL_QUEUE_CAP;
    int n_bkt = raw_bkt < SL_QUEUE_CAP ? raw_bkt : SL_QUEUE_CAP;
    int n_pred = raw_pred < SL_PRED_Q ? raw_pred : SL_PRED_Q;

    if (n_arr > 0 || n_bkt > 0) {
        for (int i = tid; i < n_arr; i += blockDim.x) {
            s_arr_st[i] = (int8_t)sch->q_arr[i].stage;
        }
        for (int i = tid; i < n_bkt; i += blockDim.x) {
            s_bkt_key[i] = (uint8_t)((sch->q_bkt[i].stage << 5) | (sch->q_bkt[i].bid & 31));
        }
        __syncthreads();

        // Parallel arrival admission: 1 thread per stage, deterministic queue order.
        if (tid < S && n_arr > 0) {
            int L = tid;
            int slot = sch->arr_next[L];
            int cnt = sch->arr_n[L];
            for (int i = 0; i < n_arr; i++) {
                if (s_arr_st[i] == L) {
                    sch->arr[L][slot] = sch->q_arr[i].st;
                    slot = (slot + 1) % SL_ARR_RING;
                    if (cnt < SL_ARR_RING) {
                        cnt++;
                    }
                }
            }
            sch->arr_next[L] = slot;
            sch->arr_n[L] = cnt;
        }

        // Parallel bucket admission: 1 thread per (stage, bucket) across up to 256 pairs.
        if (tid < S * SL_BUCKETS && n_bkt > 0) {
            int L = tid >> 5;
            int b = tid & 31;
            uint8_t key = (uint8_t)tid;
            int slot = sch->bkt_next[L][b];
            int cnt = sch->bkt_n[L][b];
            int was_empty = (cnt == 0);
            for (int i = 0; i < n_bkt; i++) {
                if (s_bkt_key[i] == key) {
                    sch->bkt[L][b][slot] = sch->q_bkt[i].st;
                    slot = (slot + 1) % SL_BKT_RING;
                    if (cnt < SL_BKT_RING) {
                        cnt++;
                    }
                }
            }
            if (cnt > 0 && was_empty) {
                atomicAdd(&sch->bkt_active[L], 1);
            }
            sch->bkt_next[L][b] = slot;
            sch->bkt_n[L][b] = cnt;
        }
    }
    __syncthreads();

    // Predecessor admission + adaptive thinning update (thread 0, fast-skips when n_pred == 0).
    if (tid == 0) {
        if (raw_arr > SL_QUEUE_CAP) {
            uint32_t d = (uint32_t)(raw_arr - SL_QUEUE_CAP);
            sch->q_arr_dropped += d;
            sch->q_dropped += d;
            sch->arr_admit = fmaxf(0.05f, sch->arr_admit * (float)SL_QUEUE_CAP / (float)raw_arr);
        } else if (raw_arr < SL_QUEUE_CAP / 2) {
            sch->arr_admit = fminf(1.0f, sch->arr_admit * 1.25f);
        }
        if (raw_bkt > SL_QUEUE_CAP) {
            uint32_t d = (uint32_t)(raw_bkt - SL_QUEUE_CAP);
            sch->q_bkt_dropped += d;
            sch->q_dropped += d;
            sch->bkt_admit = fmaxf(0.05f, sch->bkt_admit * (float)SL_QUEUE_CAP / (float)raw_bkt);
        } else if (raw_bkt < SL_QUEUE_CAP / 2) {
            sch->bkt_admit = fminf(1.0f, sch->bkt_admit * 1.25f);
        }
        if (raw_pred > SL_PRED_Q) {
            uint32_t d = (uint32_t)(raw_pred - SL_PRED_Q);
            sch->q_pred_dropped += d;
            sch->q_dropped += d;
            sch->pred_admit = fmaxf(0.05f, sch->pred_admit * (float)SL_PRED_Q / (float)raw_pred);
        } else if (raw_pred < SL_PRED_Q / 2) {
            sch->pred_admit = fminf(1.0f, sch->pred_admit * 1.25f);
        }
        sch->q_arr_n = 0;
        sch->q_bkt_n = 0;
        sch->q_pred_n = 0;

        for (int i = 0; i < n_pred; i++) {
            const SlPredReq* req = &sch->q_pred[i];
            if (req->len <= 0) {
                continue;
            }
            int m = req->target_mile;
            float nr = sch->mile_ema[m];
            int same = 0;
            int empty = -1;
            int done_s = -1;
            int stall_s = -1;
            int worst_s = -1;
            float worst_r = -1.0f;
            int copies[SL_MILES];
            for (int c = 0; c < SL_MILES; c++) {
                copies[c] = 0;
            }
            uint32_t start = sch->pred_cursor++ % SL_PRED_BANK;
            for (int k = 0; k < SL_PRED_BANK; k++) {
                int j = (int)((start + (uint32_t)k) % SL_PRED_BANK);
                SlPredChain* ch = &sch->pred[j];
                if (!ch->used) {
                    if (empty < 0) {
                        empty = j;
                    }
                    continue;
                }
                if (ch->target_mile == m) {
                    same++;
                    if (ch->mastered) {
                        done_s = j;
                    }
                    if (!ch->mastered && ch->rep_n >= 64 && 2u * ch->rep_w < ch->rep_n
                            && sch->refreshes - ch->last_progress >= 8) {
                        stall_s = j;
                    }
                }
                float r = ch->mastered ? 10.0f : sch->mile_ema[ch->target_mile];
                if (++copies[ch->target_mile] > 1) {
                    r += 2.0f;
                }
                if (r > worst_r) {
                    worst_r = r;
                    worst_s = j;
                }
            }
            int slot = -1;
            if (same >= SL_PRED_PER_MILE || (empty < 0 && (done_s >= 0 || stall_s >= 0))) {
                slot = done_s >= 0 ? done_s : stall_s;
            } else if (empty >= 0) {
                slot = empty;
            } else if (worst_s >= 0 && worst_r > nr + (same ? 2.0f : 0.0f)) {
                slot = worst_s;
            }
            if (slot >= 0) {
                SlPredChain* ch = &sch->pred[slot];
                if (!ch->used) {
                    sch->pred_n++;
                }
                ch->used = 1;
                ch->mastered = 0;
                ch->frontier_elig = (m == SL_MILE_WIN || sch->mile_ema[m] < 0.25f) ? 1 : 0;
                ch->target_mile = m;
                ch->stage = req->stage;
                ch->len = req->len;
                ch->cur_idx = req->len - 1;
                ch->version++;
                ch->last_progress = sch->refreshes;
                ch->rep_n = 0;
                ch->rep_w = 0;
                for (int k = 0; k < req->len; k++) {
                    ch->snaps[k] = req->snaps[k];
                }
            }
        }
        if (n_pred > 0) {
            for (int L = 0; L < S; L++) {
                sch->pred_count[L] = 0;
            }
            for (int m = 0; m < SL_MILES; m++) {
                sch->pred_per_mile[m] = 0;
            }
            int fe = 0;
            for (int j = 0; j < SL_PRED_BANK; j++) {
                const SlPredChain* ch = &sch->pred[j];
                if (ch->used && !ch->mastered) {
                    sch->pred_count[ch->stage]++;
                    sch->pred_per_mile[ch->target_mile]++;
                    fe += ch->frontier_elig;
                }
            }
            sch->frontier_elig_n = fe;
        }
        sch->steps += (uint64_t)n_envs;
    }
    __syncthreads();

    if (sch->steps - sch->last_refresh < (uint64_t)d_slcfg.pool_refresh_steps) {
        return;
    }

    // Parallel predecessor progression & mastery retirement across 64 threads.
    if (tid < SL_PRED_BANK) {
        SlPredChain* ch = &sch->pred[tid];
        if (ch->used && !ch->mastered) {
            if (ch->rep_n >= 8 && 2u * ch->rep_w >= ch->rep_n) {
                if (ch->cur_idx > 0) {
                    ch->cur_idx--;
                    ch->last_progress = sch->refreshes + 1;
                    ch->version++;
                    ch->rep_n = 0;
                    ch->rep_w = 0;
                    atomicAdd(&sch->pred_backsteps, 1u);
                } else {
                    ch->mastered = 1;
                    ch->frontier_elig = 0;
                }
            } else if (ch->rep_n >= 16 && (float)ch->rep_w < 0.15f * (float)ch->rep_n
                    && ch->cur_idx < ch->len - 1) {
                ch->cur_idx++;
                ch->version++;
                ch->rep_n = 0;
                ch->rep_w = 0;
                atomicAdd(&sch->pred_fwdsteps, 1u);
            } else if (ch->rep_n >= 64 && 2u * ch->rep_w < ch->rep_n
                    && sch->refreshes - ch->last_progress >= 8) {
                ch->mastered = 1;
                ch->frontier_elig = 0;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        sch->last_refresh = sch->steps;
        sch->refreshes++;

        uint32_t p0 = sch->played[0];
        uint32_t p1 = sch->played[1];
        sch->played[0] = 0;
        sch->played[1] = 0;
        if (p0 + p1 > 0) {
            sch->pub_step_share = (float)p1 / (float)(p0 + p1);
        }
        sch->pub_rejects = (float)sch->rejects;
        sch->pub_pred_back = (float)sch->pred_backsteps;

        uint32_t ne = sch->ep_normal;
        sch->ep_normal = 0;
        if (ne > 0) {
            float a = (sch->total_normal_eps == 0)
                ? 1.0f : -expm1f((float)ne * log1pf(-0.002f));
            sch->total_normal_eps += ne;
            float inv = 1.0f / (float)ne;
            for (int L = 0; L < S; L++) {
                float fr = (float)sch->ep_fail[L] * inv;
                float rr = (float)sch->ep_reach[L] * inv;
                sch->ep_fail[L] = 0;
                sch->ep_reach[L] = 0;
                sch->mass_ema[L] += a * (fr - sch->mass_ema[L]);
                sch->reach_ema[L] += a * (rr - sch->reach_ema[L]);
            }
            for (int m = 0; m < SL_MILES; m++) {
                float mr = (float)sch->ep_mile[m] * inv;
                sch->ep_mile[m] = 0;
                sch->mile_ema[m] += a * (mr - sch->mile_ema[m]);
            }
        }

        // Refresh-stable predecessor counts & frontier eligibility (no concurrent rep_n reads).
        for (int L = 0; L < S; L++) {
            sch->pred_count[L] = 0;
        }
        for (int m = 0; m < SL_MILES; m++) {
            sch->pred_per_mile[m] = 0;
        }
        int fe = 0;
        for (int j = 0; j < SL_PRED_BANK; j++) {
            SlPredChain* ch = &sch->pred[j];
            if (ch->used && !ch->mastered) {
                ch->frontier_elig = (ch->target_mile == SL_MILE_WIN
                    || sch->mile_ema[ch->target_mile] < 0.25f) ? 1 : 0;
                sch->pred_count[ch->stage]++;
                sch->pred_per_mile[ch->target_mile]++;
                fe += ch->frontier_elig;
            } else {
                ch->frontier_elig = 0;
            }
        }
        sch->frontier_elig_n = fe;

        float mult = 1.0f;
        if (d_slcfg.pool_anneal_end > d_slcfg.pool_anneal_start
                && d_slcfg.pool_total_steps > 0.0) {
            double p = (double)sch->steps / d_slcfg.pool_total_steps;
            if (p + 1e-9 >= (double)d_slcfg.pool_anneal_end) {
                mult = d_slcfg.min_pool_share_ratio;
                if (d_slcfg.min_pool_share_ratio <= 0.0f) {
                    sch->anneal_done = 1;
                }
            } else if (p > (double)d_slcfg.pool_anneal_start) {
                double u = (p - (double)d_slcfg.pool_anneal_start)
                    / (double)(d_slcfg.pool_anneal_end - d_slcfg.pool_anneal_start);
                float c = 0.5f * (1.0f + cosf(3.14159265f * (float)u));
                mult = d_slcfg.min_pool_share_ratio
                    + (1.0f - d_slcfg.min_pool_share_ratio) * c;
            }
        }

        int elig = 0;
        float mass = 0.0f;
        int useful[SL_MAX_STAGES];
        for (int L = 0; L < S; L++) {
            useful[L] = (sch->arr_n[L] > 0) || (sch->bkt_active[L] > 0)
                || (sch->pred_count[L] > 0);
            if (useful[L]) {
                elig++;
                mass += sch->mass_ema[L];
            }
        }
        // Pure cosine anneal (0 signals, just cosine decay to min_pool_share_ratio).
        sch->target = fminf(1.0f, fmaxf(0.0f, d_slcfg.pool_share * mult));
        int K = (elig > 0) ? (int)floorf((float)sch->n_envs * sch->target) : 0;
        sch->cap_k = K;
        sch->frontier_cap = (K > 1 && sch->frontier_elig_n > 0) ? 1 : 0;

        // Exact integer stage_cap[] via largest-remainder allocation (zero routing skew).
        int rem = K - sch->frontier_cap;
        int assigned = 0;
        float frac[SL_MAX_STAGES];
        for (int L = 0; L < S; L++) {
            if (!useful[L]) {
                sch->line_w[L] = 0.0f;
                sch->stage_cap[L] = 0;
                frac[L] = -1.0f;
            } else {
                float w = (mass > 0.0f) ? (sch->mass_ema[L] / mass) : (1.0f / (float)elig);
                sch->line_w[L] = w;
                float exact = (float)rem * w;
                int fl = (int)floorf(exact);
                sch->stage_cap[L] = fl;
                frac[L] = exact - (float)fl;
                assigned += fl;
            }
        }
        while (assigned < rem) {
            int best_L = -1;
            float best_f = -1.0f;
            for (int L = 0; L < S; L++) {
                if (useful[L] && frac[L] > best_f) {
                    best_f = frac[L];
                    best_L = L;
                }
            }
            if (best_L < 0) {
                break;
            }
            sch->stage_cap[best_L]++;
            frac[best_L] = -1.0f;
            assigned++;
        }
    }
    __syncthreads();

    // Parallel uniform bucket CDF rebuild: 1 thread per stage.
    if (tid < S) {
        int L = tid;
        int cnt = 0;
        for (int b = 0; b < SL_BUCKETS; b++) {
            if (sch->bkt_n[L][b] > 0) {
                cnt++;
            }
            sch->bkt_cdf[L][b] = 0.0f;
        }
        sch->bkt_active[L] = cnt;
        sch->bkt_cdf_cnt[L] = cnt;
        if (cnt > 0) {
            float run = 0.0f;
            float step = 1.0f / (float)cnt;
            for (int b = 0; b < SL_BUCKETS; b++) {
                if (sch->bkt_n[L][b] > 0) {
                    run += step;
                }
                sch->bkt_cdf[L][b] = run;
            }
            sch->bkt_cdf[L][SL_BUCKETS - 1] = 1.0f;
        }
    }
}

struct {
    Env* envs;
    SlTraj* trajs;
    SlSchool* school;
    int n;
    obs_t* obs;
    float* actions;
    float* rewards;
    float* terminals;
    unsigned char* masks;
    cudaStream_t stream;
    SlCfg cfg;
} g_sl;

double sl_kw(Dict* d, const char* k, double defv) {
    DictItem* it = dict_find(d, k);
    return it ? it->value : defv;
}

Env* puf_vec_create(int n, Dict* kw, obs_t* observations,
        float* actions, float* rewards, float* terminals) {
    assert(n > 0 && g_sl.envs == NULL);
    SlCfg c = {
        .num_stages = (int)sl_kw(kw, "num_stages", 6),
        .prep_steps = (int)sl_kw(kw, "prep_steps", 24),
        .skill_steps = (int)sl_kw(kw, "skill_steps", 32),
        .fork = (int)sl_kw(kw, "fork", 1),
        .decoys = (int)sl_kw(kw, "decoys", 0),
        .skill_type = (int)sl_kw(kw, "skill_type", 2),
        .reset_on_miss = (int)sl_kw(kw, "reset_on_miss", 0),
        .progress_obs = (int)sl_kw(kw, "progress_obs", 1),
        .breadcrumbs = (int)sl_kw(kw, "breadcrumbs", 1),
        .k_min = (int)sl_kw(kw, "k_min", 3),
        .k_max = (int)sl_kw(kw, "k_max", 8),
        .haz_min = (int)sl_kw(kw, "haz_min", 2),
        .haz_max = (int)sl_kw(kw, "haz_max", 12),
        .shift = (int)sl_kw(kw, "shift", 0),
        .prize = (int)sl_kw(kw, "prize", 100),
        .shortcut_trap = (int)sl_kw(kw, "shortcut_trap", 0),
        .mem_delay = (int)sl_kw(kw, "mem_delay", 0),
        .prev_act_obs = (int)sl_kw(kw, "prev_act_obs", 1),
        .seed = (int)sl_kw(kw, "seed", 173),
        .pool = (int)sl_kw(kw, "pool", 0),
        .pool_readiness_gate = (int)sl_kw(kw, "pool_readiness_gate", 1),
        .pool_keep_rng = (int)sl_kw(kw, "pool_keep_rng", 0),
        .pool_period = (int)sl_kw(kw, "pool_period", 16),
        .pool_max_steps = (int)sl_kw(kw, "pool_max_steps", 0),
        .pool_continue_floors = (int)sl_kw(kw, "pool_continue_floors", 1),
        .pool_refresh_steps = (int)sl_kw(kw, "pool_refresh_steps", 65536),
        .pool_share = (float)sl_kw(kw, "pool_share", 0.22),
        .pool_line_start_min = (float)sl_kw(kw, "pool_line_start_min", 0.20),
        .pool_anneal_start = (float)sl_kw(kw, "pool_anneal_start", 0.65),
        .pool_anneal_end = (float)sl_kw(kw, "pool_anneal_end", 0.95),
        .min_pool_share_ratio = (float)sl_kw(kw, "min_pool_share_ratio", 0.0),
        .pool_total_steps = sl_kw(kw, "pool_total_steps", 32000000.0),
    };
    c.stage_len = c.prep_steps + c.skill_steps;
    c.total_len = c.num_stages * c.stage_len;
    assert(c.num_stages >= 1 && c.num_stages <= SL_MAX_STAGES);
    assert(c.prep_steps >= 0 && c.skill_steps >= 1 && c.stage_len <= 32767 && c.total_len <= 32767);
    assert(c.skill_type >= 0 && c.skill_type <= 2);
    assert(c.k_min >= 1 && c.k_max >= c.k_min && c.k_max <= c.skill_steps && c.k_max <= 127);
    assert(c.haz_min >= 0 && c.haz_max >= c.haz_min);
    assert(c.haz_max <= c.prep_steps - (c.fork ? 1 : 0));
    assert(c.mem_delay >= 0);
    assert(c.mem_delay == 0 || (c.skill_type == 2
        && c.mem_delay < (c.num_stages - 1) * c.stage_len + c.prep_steps));
    assert(c.pool_period >= 1 && c.pool_refresh_steps >= 1 && c.pool_max_steps >= 0);
    assert(c.pool_share >= 0.0f && c.pool_share <= 1.0f);
    assert(c.pool_anneal_start >= 0.0f && c.pool_anneal_start <= c.pool_anneal_end
        && c.pool_anneal_end <= 1.0f);
    assert(c.min_pool_share_ratio >= 0.0f && c.min_pool_share_ratio <= 1.0f);

    g_sl.cfg = c;
    cudaError_t err = cudaMemcpyToSymbol(d_slcfg, &c, sizeof(SlCfg));
    assert(err == cudaSuccess);

    Env* host = (Env*)calloc((size_t)n, sizeof(Env));
    assert(host != NULL);
    for (int i = 0; i < n; i++) {
        host[i].num_agents = 1;
        host[i].rng = (uint32_t)(i + 1) ^ ((uint32_t)c.seed * 0x85ebca6bu);
        host[i].pool_charge = -1;
    }
    Env* envs = NULL;
    err = cudaMalloc((void**)&envs, (size_t)n * sizeof(Env));
    assert(err == cudaSuccess);
    err = cudaMemcpy(envs, host, (size_t)n * sizeof(Env), cudaMemcpyHostToDevice);
    assert(err == cudaSuccess);
    free(host);

    SlSchool* sch = NULL;
    SlTraj* trajs = NULL;
    if (c.pool) {
        SlSchool* hsch = (SlSchool*)calloc(1, sizeof(SlSchool));
        assert(hsch != NULL);
        hsch->n_envs = n;
        hsch->next_target = SL_MILE_WIN;
        hsch->arr_admit = 1.0f;
        hsch->bkt_admit = 1.0f;
        hsch->pred_admit = 1.0f;
        hsch->target = c.pool_share;
        hsch->cap_k = 0;
        err = cudaMalloc((void**)&sch, sizeof(SlSchool));
        assert(err == cudaSuccess);
        err = cudaMemcpy(sch, hsch, sizeof(SlSchool), cudaMemcpyHostToDevice);
        assert(err == cudaSuccess);
        free(hsch);
        err = cudaMalloc((void**)&trajs, (size_t)n * sizeof(SlTraj));
        assert(err == cudaSuccess);
        err = cudaMemset(trajs, 0, (size_t)n * sizeof(SlTraj));
        assert(err == cudaSuccess);
    }

    g_sl.envs = envs;
    g_sl.trajs = trajs;
    g_sl.school = sch;
    g_sl.n = n;
    g_sl.obs = observations;
    g_sl.actions = actions;
    g_sl.rewards = rewards;
    g_sl.terminals = terminals;
    g_sl.stream = 0;
    return envs;
}

void puf_gpu_setup(Env* envs, Dict* kwargs, int* layout, unsigned char* masks) {
    assert(masks != NULL);
    g_sl.masks = masks;
    layout[0] = 0;
    layout[1] = g_sl.n;
}

void puf_bind_stream(cudaStream_t stream) {
    g_sl.stream = stream;
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
}

void puf_reset(Env* env) {
    int grid = (g_sl.n + SL_BLOCK - 1) / SL_BLOCK;
    sl_reset_kernel<<<grid, SL_BLOCK, 0, g_sl.stream>>>(
        g_sl.envs, g_sl.trajs, g_sl.school, g_sl.obs, g_sl.rewards,
        g_sl.terminals, g_sl.masks, g_sl.n);
}

void puf_step(Env* env) {
    int grid = (g_sl.n + SL_BLOCK - 1) / SL_BLOCK;
    sl_step_kernel<<<grid, SL_BLOCK, 0, g_sl.stream>>>(
        g_sl.envs, g_sl.trajs, g_sl.school, g_sl.actions, g_sl.obs, g_sl.rewards,
        g_sl.terminals, g_sl.masks, g_sl.n);
    if (g_sl.school) {
        sl_school_commit_kernel<<<1, SL_BLOCK, 0, g_sl.stream>>>(g_sl.school, g_sl.n);
    }
}

void puf_close(Env* env) {
    if (g_sl.school) {
        cudaFree(g_sl.school);
    }
    if (g_sl.trajs) {
        cudaFree(g_sl.trajs);
    }
    if (g_sl.envs) {
        cudaFree(g_sl.envs);
    }
    memset(&g_sl, 0, sizeof(g_sl));
}

void puf_render(Env* env) {
}

#endif
