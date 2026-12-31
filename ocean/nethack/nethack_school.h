#ifndef NETHACK_SCHOOL_H
#define NETHACK_SCHOOL_H

// Craftax Mode 2 School (R25 Branch-Aware + Readiness-Gated) for PufferHack (NetHack 3.6.6).
// This is the ONLY school in puffer_nethack:
//   - 32 categorical branch-aware stages (Main D1..D25+, Mines M1..M5+, Sokoban S1..S4
//     in ascending order, Quest Q1..Q3, Gehennom G1..G4, Ludios/Vlad/Planes)
//   - Readiness gate (XL >= min(12, 1 + (depth - 1) / 2)) + suspicious-jump quarantine
//     so naked XL1 Archaeologist pick-axe shaft-digging cannot pollute archives/pred/mass
//   - Normal-game one-hot failure-mass EMA charged to last readiness-qualified stage
//   - Per-buffer concurrent slot cap K = floor(buffer_size * target)
//   - Real normal-game first-entry arrivals (pool_line_start_min = 0.20)
//   - 32 uniform tactical-readiness buckets: (tbin<<3)|(healthy<<2)|(fed<<1)|equipped
//   - Backward Predecessor Replay chains on 64 public readiness-qualified milestones
//     (at most 1 rarest pred recorded per transition) + reserved frontier slot
//   - Cosine anneal of practice share to min_pool_share_ratio (0.0) + pool_max_steps drainage
//   - Full wrapper decision/scout/ledger restoration; zero hidden-state carry.

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pufferhack.h"

#define NH_SCH_STAGES 32
#define NH_SCH_BUCKETS 32
#define NH_BUCKET_RING 2
#define NH_ARR_RING 32
#define NH_PRED_BANK 96
#define NH_PRED_PER_MILE 12
#define NH_NUM_MILESTONES 64
#define NH_MILE_ASCENDED 63
#define NH_SCH_ASCENDED 15  // NetHack 3.6.6 game_end_types (hack.h)
#define NH_GRID_BYTES ((NH_GRID + 7) / 8)

// NetHack 3.6.6 dungeon.def dnum indices
#define NH_DNUM_MAIN 0
#define NH_DNUM_GEHENNOM 1
#define NH_DNUM_MINES 2
#define NH_DNUM_QUEST 3
#define NH_DNUM_SOKOBAN 4
#define NH_DNUM_LUDIOS 5
#define NH_DNUM_VLAD 6
#define NH_DNUM_PLANES 7

struct NhSnap {
    uint32_t refs;
    void* buf;
    size_t len;
    int stage;          // categorical 0..NH_SCH_STAGES-1
    // Wrapper high-water marks so inherited progress is NEVER double-paid
    long prev_score;
    long prev_exp;
    long prev_gold;
    long start_gold;
    int max_depth;
    int max_xp;
    int min_ac;
    int floors;
    NhPaid paid;
    int special_seen;
    int disc0;
    long buys;
    long enhances;
    uint64_t milestones_mask;
    unsigned long long floors_bits[16];
    // Accepted school progression ledger (R25 readiness-gated)
    unsigned long long school_floors_bits[16];
    int school_floors;
    int school_special_seen;
    uint32_t school_stages_seen;
    int last_ready_stage;
    // Full wrapper decision/mask/object memory state (P1.4 fidelity)
    unsigned long long engid_tested;
    int prev_action;
    int prev_dir;
    int enh_ready;
    int cant_hold;
    long cant_hold_t;
    int zt_n;
    int zt_verb[32], zt_slot[32], zt_dir[32], zt_cnt[32];
    long zt_x, zt_y, zt_d, zt_t;
    unsigned short obj_mem[NH_GRID];
    unsigned terr_floor;
    // Variable-length bit-packed visited-tile ledger across ALL visited floors (P1.1)
    int n_visited_floors;
    unsigned short* visited_keys;
    uint8_t* visited_bits;
};

typedef struct {
    int filled;
    uint32_t cursor;
    NhSnap* ring[NH_BUCKET_RING];
    uint32_t sel;
} NhBucket;

typedef struct {
    int used;
    int target_mile;
    int stage;          // categorical source stage of the milestone
    int len;            // 1..NH_TRAJ_SNAPS
    int cur_idx;        // walks backward len-1 -> 0 as reproduction succeeds
    uint64_t version, last_progress, dist[NH_TRAJ_SNAPS];
    uint64_t rep_n, rep_w;
    NhSnap* snaps[NH_TRAJ_SNAPS];
} NhPredChain;

// Only normal games contribute to the bottleneck distribution.
typedef struct {
    double reach[NH_SCH_STAGES], mass[NH_SCH_STAGES];
} NhRates;

struct NhSlots {
    int size;
    int active;
    int frontier;
    int next_target;
    int by_stage[NH_SCH_STAGES];
};

typedef struct {
    double share, target;      // < 0: auto-fade min(1, M)/3; > 0: base concurrent share
    double anneal_start, anneal_end, min_share_ratio;
    double line_floor, start_min;
    int max_steps, period, burst, burst_adaptive, continue_floors;
    uint64_t refresh_every;

    pthread_mutex_t lock, refresh_lock;
    uint32_t owners;
    int buffers;
    NhSlots* slots;

    // Real first-entry arrival rings per categorical stage (normal games only, stage > 0)
    NhSnap* arr[NH_SCH_STAGES][NH_ARR_RING];
    int arr_n[NH_SCH_STAGES], arr_next[NH_SCH_STAGES];
    uint64_t arr_commits;

    // Uniform 32-bucket mid-stage archive (all stages including Main D1)
    NhBucket buckets[NH_SCH_STAGES][NH_SCH_BUCKETS];
    float bucket_cdf[NH_SCH_STAGES][NH_SCH_BUCKETS];
    int bucket_active[NH_SCH_STAGES];

    // Backward predecessor chains (Craftax Mode 2)
    NhPredChain pred[NH_PRED_BANK];
    int pred_n, pred_count[NH_SCH_STAGES];
    uint32_t pred_cursor;
    uint64_t pred_recorded, pred_backsteps, pred_fwdsteps;
    uint64_t pred_att_tot, pred_win_tot;

    // Normal-game failure mass + refresh snapshot
    NhRates live, rates;
    double line_w[NH_SCH_STAGES], line_fail[NH_SCH_STAGES];
    double line_n[NH_SCH_STAGES], line_w_cnt[NH_SCH_STAGES];
    uint32_t line_att[NH_SCH_STAGES], line_win[NH_SCH_STAGES];
    uint32_t p_line_att[NH_SCH_STAGES], p_line_win[NH_SCH_STAGES];
    double bkt_n[NH_SCH_STAGES], bkt_w_cnt[NH_SCH_STAGES], bkt_fail[NH_SCH_STAGES];
    uint32_t bkt_att[NH_SCH_STAGES], bkt_win[NH_SCH_STAGES];
    uint32_t p_bkt_att[NH_SCH_STAGES], p_bkt_win[NH_SCH_STAGES];

    // Step accounting & lock-free telemetry gauges (Q1e6 fixed point)
    double step_share;
    uint64_t played[2];        // [0]=normal, [1]=practice steps since refresh
    uint64_t steps, commits, last_refresh, refreshes;
    uint64_t starts_line, starts_bucket, starts_pred;
    uint64_t normal_eps_seen, diag_normal_wins, diag_practice_wins;
    uint64_t captures, ready_rejects, jump_quarantines;
    uint32_t train_progress_q; // [0..1000000]
    uint32_t step_share_q;     // [0..1000000]
    uint32_t target_q;         // [0..1000000]
    uint32_t mass_q;           // [0..1000000]
    uint32_t pred_n_atomic;
} NhSchool;

static pthread_mutex_t g_nh_init_mu = PTHREAD_MUTEX_INITIALIZER;
static NhSchool* g_nh = NULL;
static uint32_t g_nh_mile_ema_q[NH_NUM_MILESTONES];

// Categorical branch-aware 32-stage mapping from (dnum, dlevel) (Astra R25 A).
static inline int nh_sch_stage_of(int dnum, int dlevel) {
    if (dnum == NH_DNUM_MAIN) {
        if (dlevel <= 1) return 0;
        if (dlevel <= 8) return dlevel - 1;       // 0..7: Main D1..D8
        if (dlevel <= 11) return 8;               // 8: Main D9..D11
        if (dlevel <= 15) return 9;               // 9: Main D12..D15
        if (dlevel <= 20) return 10;              // 10: Main D16..D20
        if (dlevel <= 24) return 11;              // 11: Main D21..D24
        return 12;                                // 12: Main D25+
    }
    if (dnum == NH_DNUM_MINES) {
        if (dlevel <= 1) return 13;               // 13: Mines 1
        if (dlevel == 2) return 14;               // 14: Mines 2
        if (dlevel <= 4) return 15;               // 15: Mines 3..4 (Minetown)
        return 16;                                // 16: Mines 5+ (Mines' End)
    }
    if (dnum == NH_DNUM_SOKOBAN) {
        int s = 4 - dlevel;                       // Enters at dlevel 4, ascends to 1
        if (s < 0) s = 0;
        if (s > 3) s = 3;
        return 17 + s;                            // 17..20: Soko 1..4
    }
    if (dnum == NH_DNUM_QUEST) {
        if (dlevel <= 1) return 21;               // 21: Quest entry
        if (dlevel <= 3) return 22;               // 22: Quest mid
        return 23;                                // 23: Quest deep
    }
    if (dnum == NH_DNUM_GEHENNOM) {
        if (dlevel <= 5) return 24;               // 24: Gehennom 1..5
        if (dlevel <= 10) return 25;              // 25: Gehennom 6..10
        if (dlevel <= 15) return 26;              // 26: Gehennom 11..15
        return 27;                                // 27: Gehennom 16+
    }
    if (dnum == NH_DNUM_LUDIOS) return 28;
    if (dnum == NH_DNUM_VLAD)   return 29;
    if (dnum == NH_DNUM_PLANES) return 30;
    return 31;
}

static inline const char* nh_stage_name(int st) {
    static const char* const NAMES[NH_SCH_STAGES] = {
        "D1","D2","D3","D4","D5","D6","D7","D8",
        "D9-11","D12-15","D16-20","D21-24","D25+",
        "M1","M2","M3-4","M5+",
        "S1","S2","S3","S4",
        "Q1","Q2","Q3",
        "G1","G2","G3","G4",
        "Lud","Vlad","Pln","Oth"
    };
    return ((unsigned)st < NH_SCH_STAGES) ? NAMES[st] : "?";
}

// Readiness gate (Astra R26): blocks XL1 Archaeologist pick-axe shaft-digging from
// entering deep arrivals/milestones/failure-mass while preserving legitimate digging.
static inline int nh_school_ready(int depth, int xp) {
    int d = depth < 1 ? 1 : depth;
    int min_xl = 1 + (d - 1) / 2;
    if (min_xl > 12) min_xl = 12;
    return xp >= min_xl;
}

static inline float nh_rng_f32(unsigned int* rng) {
    return (float)((double)rand_r(rng) / ((double)RAND_MAX + 1.0));
}

// True once cosine anneal has permanently reached 0 capacity (skip further captures).
static inline int nh_anneal_finished(const NhSchool* t) {
    if (!t || t->anneal_end <= t->anneal_start || t->min_share_ratio > 0.0) return 0;
    double p = (double)__atomic_load_n(&t->train_progress_q, __ATOMIC_RELAXED) * 1e-6;
    return p + 1e-9 >= t->anneal_end;
}

// Tactical-readiness 32-bucket cell hash (Astra R25 C):
//   8 * log_time_bin(0..3) + 4 * healthy + 2 * fed + equipped
static inline int nh_sch_bucket_of(int stage_steps, int hp, int hpmax, int ac,
                                   int hunger, int xp) {
    int tbin = (stage_steps >= 32) + (stage_steps >= 128) + (stage_steps >= 512);
    int healthy = (hpmax > 0 && hp * 5 >= hpmax * 3) ? 1 : 0;
    int fed = (hunger < NETHACK_HUNGER_WEAK) ? 1 : 0;
    int equipped = (ac <= 2 || xp >= 6) ? 1 : 0;
    return (tbin << 3) | (healthy << 2) | (fed << 1) | equipped;
}

// 64 public, readiness-qualified NetHack progression milestones (Astra R25 D + R26).
// Uses env->school_floors_bits & env->school_special_seen (NEVER raw max_depth).
static inline uint64_t nh_milestones_mask(const Nethack* env, int won) {
    uint64_t m = 0;
    int mx = env->stats.max_xp;
    int ac = env->stats.min_ac;
    unsigned sp = (unsigned)env->school_special_seen;

    // Bits 0..23: Actual readiness-qualified visits to Main Dungeon D2..D25
    m |= (env->school_floors_bits[NH_DNUM_MAIN] >> 1) & 0xFFFFFFULL;

    // Bits 24..28: Deep branch progression (Mines 4, Mines 7, Soko 2nd/3rd, Quest entry)
    if (env->school_floors_bits[NH_DNUM_MINES] & (1ULL << 3)) m |= 1ULL << 24;
    if (env->school_floors_bits[NH_DNUM_MINES] & (1ULL << 6)) m |= 1ULL << 25;
    int soko_cnt = __builtin_popcountll(env->school_floors_bits[NH_DNUM_SOKOBAN]);
    if (soko_cnt >= 2) m |= 1ULL << 26;
    if (soko_cnt >= 3) m |= 1ULL << 27;
    if (env->school_floors_bits[NH_DNUM_QUEST] != 0ULL) m |= 1ULL << 28;

    // Bits 29..42: XL 2..12, 14, 16, 20
    static const int xl_th[14] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20};
    for (int i = 0; i < 14; i++) {
        if (mx >= xl_th[i]) m |= 1ULL << (29 + i);
    }
    // Bits 43..50: AC <= 4, 2, 0, -2, -4, -6, -8, -10
    static const int ac_th[8] = {4, 2, 0, -2, -4, -6, -8, -10};
    for (int i = 0; i < 8; i++) {
        if (ac <= ac_th[i]) m |= 1ULL << (43 + i);
    }
    // Bits 51..58: Readiness-qualified special branches & landmarks
    if (sp & 8u)  m |= 1ULL << 51; // Gnomish Mines
    if (sp & 64u) m |= 1ULL << 52; // Minetown
    if (sp & 4u)  m |= 1ULL << 53; // Sokoban entry
    if (soko_cnt >= 4) m |= 1ULL << 54; // 4-floor Sokoban
    if (sp & 1u)  m |= 1ULL << 55; // Medusa
    if (sp & 2u)  m |= 1ULL << 56; // Castle
    if (sp & 16u) m |= 1ULL << 57; // Valley of the Dead
    if (sp & 32u) m |= 1ULL << 58; // Gehennom
    // Bits 59..62: Key competence milestones
    if (env->stats.buys >= 1) m |= 1ULL << 59;
    int disc = env->ctx ? (nle_discoveries(env->ctx) - env->disc0) : 0;
    if (disc >= 1) m |= 1ULL << 60;
    if (disc >= 5) m |= 1ULL << 61;
    if (env->stats.enhances >= 1) m |= 1ULL << 62;
    // Bit 63: Ascension (always frontier-eligible)
    if (won) m |= 1ULL << NH_MILE_ASCENDED;
    return m;
}

static inline NhSnap* nh_snap_retain(NhSnap* s) {
    if (s) __atomic_fetch_add(&s->refs, 1u, __ATOMIC_RELAXED);
    return s;
}

static inline void nh_snap_release(NhSnap* s) {
    if (!s || __atomic_sub_fetch(&s->refs, 1u, __ATOMIC_ACQ_REL)) return;
    free(s->visited_keys);
    free(s->visited_bits);
    free(s->buf);
    free(s);
}

// Capture immutable refcounted snapshot outside school lock using env->sch_buf scratch.
static NhSnap* nh_capture(Nethack* env) {
    if (!env || !env->ctx || env->obs.done) return NULL;
    size_t len = ph_ckpt_save_into((ph_game*)env->ctx, &env->sch_buf, &env->sch_cap);
    if (!len) return NULL;
    if (g_nh) __atomic_fetch_add(&g_nh->captures, 1, __ATOMIC_RELAXED);
    NhSnap* snap = (NhSnap*)calloc(1, sizeof(NhSnap));
    if (!snap) abort();
    snap->buf = malloc(len);
    if (!snap->buf) abort();
    memcpy(snap->buf, env->sch_buf, len);
    snap->refs = 1;
    snap->len = len;
    snap->stage = nh_sch_stage_of((int)(env->prev_floor >> 8), (int)(env->prev_floor & 0xFF));
    snap->prev_score = env->prev_score;
    snap->prev_exp = env->prev_exp;
    snap->prev_gold = env->prev_gold;
    snap->start_gold = env->start_gold;
    snap->max_depth = env->stats.max_depth;
    snap->max_xp = env->stats.max_xp;
    snap->min_ac = env->stats.min_ac;
    snap->floors = env->stats.floors;
    snap->paid = env->paid;
    snap->special_seen = env->special_seen;
    snap->disc0 = env->disc0;
    snap->buys = env->stats.buys;
    snap->enhances = env->stats.enhances;
    snap->milestones_mask = env->milestones_mask;
    memcpy(snap->floors_bits, env->stats.floors_bits, sizeof(snap->floors_bits));
    memcpy(snap->school_floors_bits, env->school_floors_bits, sizeof(snap->school_floors_bits));
    snap->school_floors = env->school_floors;
    snap->school_special_seen = env->school_special_seen;
    snap->school_stages_seen = env->school_stages_seen;
    snap->last_ready_stage = env->last_ready_stage;
    // Full wrapper decision/mask/object memory state (P1.4)
    snap->engid_tested = env->engid_tested;
    snap->prev_action = env->prev_action;
    snap->prev_dir = env->prev_dir;
    snap->enh_ready = env->enh_ready;
    snap->cant_hold = env->cant_hold;
    snap->cant_hold_t = env->cant_hold_t;
    snap->zt_n = env->zt_n;
    if (env->zt_n > 0) {
        int zn = env->zt_n < 32 ? env->zt_n : 32;
        snap->zt_n = zn;
        memcpy(snap->zt_verb, env->zt_verb, (size_t)zn * sizeof(int));
        memcpy(snap->zt_slot, env->zt_slot, (size_t)zn * sizeof(int));
        memcpy(snap->zt_dir, env->zt_dir, (size_t)zn * sizeof(int));
        memcpy(snap->zt_cnt, env->zt_cnt, (size_t)zn * sizeof(int));
        snap->zt_x = env->zt_x;
        snap->zt_y = env->zt_y;
        snap->zt_d = env->zt_d;
        snap->zt_t = env->zt_t;
    }
    memcpy(snap->obj_mem, env->obj_mem, sizeof(snap->obj_mem));
    snap->terr_floor = env->terr_floor;
    // Bit-pack visited-tile ledger across ALL previously visited floors (P1.1)
    int nvf = env->stats.n_visited_floors;
    if (nvf > NETHACK_MAX_DEPTH) nvf = NETHACK_MAX_DEPTH;
    snap->n_visited_floors = nvf;
    if (nvf > 0) {
        snap->visited_keys = (unsigned short*)malloc((size_t)nvf * sizeof(unsigned short));
        snap->visited_bits = (uint8_t*)calloc((size_t)nvf * NH_GRID_BYTES, 1);
        if (!snap->visited_keys || !snap->visited_bits) abort();
        memcpy(snap->visited_keys, env->stats.visited_key, (size_t)nvf * sizeof(unsigned short));
        for (int f = 0; f < nvf; f++) {
            const unsigned char* src = env->stats.visited[f];
            uint8_t* dst = snap->visited_bits + (size_t)f * NH_GRID_BYTES;
            for (int i = 0; i < NH_GRID; i++) {
                if (src[i]) dst[i >> 3] |= (uint8_t)(1u << (i & 7));
            }
        }
    }
    return snap;
}

static void nh_traj_clear(Nethack* env) {
    for (int i = 0; i < env->traj_len; i++) {
        nh_snap_release(env->traj_ring[i]);
        env->traj_ring[i] = NULL;
    }
    env->traj_len = 0;
}

// Exact Craftax log-age-gap trajectory ring compression.
// Consumes one caller-owned reference to existing_snap (or captures if NULL).
static void nh_traj_push_ex(Nethack* env, NhSnap* existing_snap, uint8_t pinned) {
    NhTrajRef* r = env->traj_ref;
    int n = env->traj_len, slot = n;
    uint64_t t = env->ep_decisions;
    if (n && !t) t = r[n - 1].t + 1;
    if (n && t <= r[n - 1].t) {
        nh_snap_release(existing_snap);
        return;
    }
    NhSnap* snap = existing_snap ? existing_snap : nh_capture(env);
    if (!snap) return;
    if (n == NH_TRAJ_SNAPS) {
        int j = -1;
        double best = INFINITY;
        for (int i = 1; i + 1 < n; i++) {
            if (r[i].pinned) continue;
            double cost = (double)(r[i + 1].t - r[i - 1].t) / (double)(t - r[i + 1].t);
            if (cost < best) {
                best = cost;
                j = i;
            }
        }
        assert(j >= 0);
        slot = r[j].slot;
        memmove(r + j, r + j + 1, (size_t)(n - j - 1) * sizeof(*r));
        n--;
    }
    nh_snap_release(env->traj_ring[slot]);
    env->traj_ring[slot] = snap;
    r[n].t = t;
    r[n].slot = (uint8_t)slot;
    r[n].pinned = pinned;
    env->traj_len = n + 1;
}

static void nh_traj_reset(Nethack* env) {
    if (!env->slots || nh_anneal_finished(g_nh)) return;
    nh_traj_clear(env);
    nh_traj_push_ex(env, NULL, 0);
}

// Categorical normal-game failure-mass EMA: one failure charged to last_ready_stage,
// explicit visited-stage bitset for reach (zero numeric ordering assumption!).
static void nh_observe(NhRates* r, int fail_stage, uint32_t stages_seen, int won) {
    double a = r->reach[0] ? 0.002 : 1.0;
    for (int L = 0; L < NH_SCH_STAGES; L++) {
        r->reach[L] += a * ((double)((stages_seen >> L) & 1u) - r->reach[L]);
        r->mass[L]  += a * ((!won && fail_stage == L) - r->mass[L]);
    }
}

static inline double nh_anneal_mult(const NhSchool* t) {
    if (t->anneal_end <= t->anneal_start) return 1.0;
    double p = (double)__atomic_load_n(&t->train_progress_q, __ATOMIC_RELAXED) * 1e-6;
    if (p <= t->anneal_start) return 1.0;
    if (p + 1e-9 >= t->anneal_end) return t->min_share_ratio;
    double u = (p - t->anneal_start) / (t->anneal_end - t->anneal_start);
    double c = 0.5 * (1.0 + cos(3.14159265358979323846 * u));
    return t->min_share_ratio + (1.0 - t->min_share_ratio) * c;
}

// Called under t->lock at refresh, on train progress update, and when stages populate.
static void nh_stage_weights(NhSchool* t) {
    bool useful[NH_SCH_STAGES];
    int eligible = 0;
    double mass = 0.0;
    for (int L = 0; L < NH_SCH_STAGES; L++) {
        useful[L] = t->arr_n[L] || t->bucket_active[L] || t->pred_count[L];
        if (useful[L]) {
            eligible++;
            mass += t->rates.mass[L];
        }
    }
    double base = t->share < 0.0 ? fmin(1.0, mass) / 3.0 : t->share;
    t->target = base * nh_anneal_mult(t);
    if (t->target < 0.0) t->target = 0.0;
    if (t->target > 1.0) t->target = 1.0;
    __atomic_store_n(&t->target_q, (uint32_t)llround(t->target * 1e6), __ATOMIC_RELAXED);
    __atomic_store_n(&t->mass_q, (uint32_t)llround(fmin(1.0, mass) * 1e6), __ATOMIC_RELAXED);
    for (int L = 0; L < NH_SCH_STAGES; L++) {
        t->line_w[L] = 0.0;
        if (!useful[L]) continue;
        double w = mass > 0.0 ? t->rates.mass[L] / mass : 1.0 / (double)eligible;
        t->line_w[L] = t->line_floor / (double)eligible + (1.0 - t->line_floor) * w;
    }
}

static inline int nh_capacity(const NhSchool* t, const NhSlots* slots) {
    return (int)floor((double)slots->size * t->target);
}

static void nh_bucket_publish(NhSchool* t, int stage, int bid, NhSnap* snap) {
    if (!t || !snap || (unsigned)stage >= NH_SCH_STAGES || (unsigned)bid >= NH_SCH_BUCKETS) {
        nh_snap_release(snap);
        return;
    }
    NhBucket* b = &t->buckets[stage][bid];
    pthread_mutex_lock(&t->lock);
    int n = b->filled;
    int slot = n < NH_BUCKET_RING ? n : (int)(b->cursor++ % NH_BUCKET_RING);
    NhSnap* old = b->ring[slot];
    b->ring[slot] = snap;
    if (n < NH_BUCKET_RING) b->filled++;
    if (!n) {
        t->bucket_active[stage]++;
        if (t->bucket_active[stage] == 1) {
            for (int i = bid; i < NH_SCH_BUCKETS; i++) t->bucket_cdf[stage][i] = 1.0f;
            nh_stage_weights(t);
        }
    }
    t->commits++;
    pthread_mutex_unlock(&t->lock);
    nh_snap_release(old);
}

static void nh_arr_publish(NhSchool* t, int stage, NhSnap* snap) {
    if (!t || !snap || stage <= 0 || stage >= NH_SCH_STAGES) {
        nh_snap_release(snap);
        return;
    }
    pthread_mutex_lock(&t->lock);
    int slot = t->arr_next[stage];
    NhSnap* old = t->arr[stage][slot];
    t->arr[stage][slot] = snap;
    t->arr_next[stage] = (slot + 1) % NH_ARR_RING;
    if (!old) {
        t->arr_n[stage]++;
        if (t->arr_n[stage] == 1) nh_stage_weights(t);
    }
    t->arr_commits++;
    pthread_mutex_unlock(&t->lock);
    nh_snap_release(old);
}

// Select the single rarest newly unlocked milestone on this transition (Astra R25 D).
static inline int nh_pick_rarest_milestone(uint64_t fresh_bits) {
    if (!fresh_bits) return -1;
    if (fresh_bits & (1ULL << NH_MILE_ASCENDED)) return NH_MILE_ASCENDED;
    int best_m = -1;
    uint32_t best_q = UINT32_MAX;
    uint64_t bits = fresh_bits;
    while (bits) {
        int m = __builtin_ctzll(bits);
        bits &= bits - 1;
        uint32_t q = __atomic_load_n(&g_nh_mile_ema_q[m], __ATOMIC_RELAXED);
        if (best_m < 0 || q < best_q) {
            best_m = m;
            best_q = q;
        }
    }
    return best_m;
}

// Exact Craftax Mode 2 predecessor chain recording & eviction.
static void nh_pred_record(NhSchool* t, Nethack* env, int mile_id, int stage) {
    if (!t || nh_anneal_finished(t) || (unsigned)mile_id >= NH_NUM_MILESTONES
            || (unsigned)stage >= NH_SCH_STAGES || env->traj_len <= 0) return;
    if (__atomic_load_n(&t->normal_eps_seen, __ATOMIC_RELAXED) < 32) return;
    float new_rate = __atomic_load_n(&g_nh_mile_ema_q[mile_id], __ATOMIC_RELAXED) * (1.0f / 1048576.0f);

    uint64_t event_t = env->ep_decisions;
    if (!event_t) event_t = env->traj_ref[env->traj_len - 1].t + 1;
    if (event_t <= env->traj_ref[env->traj_len - 1].t) return;

    // Only keep trajectory snapshots strictly before mile_id was achieved.
    int valid_n = 0;
    uint64_t bit = 1ULL << mile_id;
    for (int i = 0; i < env->traj_len; i++) {
        NhSnap* s = env->traj_ring[env->traj_ref[i].slot];
        if (!s || (s->milestones_mask & bit)) break;
        valid_n++;
    }
    if (valid_n <= 0) return;

    pthread_mutex_lock(&t->lock);
    if (new_rate >= 0.85f && t->live.mass[stage] < 0.05) {
        pthread_mutex_unlock(&t->lock);
        return;
    }
    int copies[NH_NUM_MILESTONES] = {0};
    int same_count = 0, done_slot = -1, stalled_slot = -1;
    uint64_t done_reps = 0, stalled_reps = 0;
    int empty_slot = -1, worst_slot = -1;
    float worst_rate = -1.0f;
    uint32_t start = t->pred_cursor++ % NH_PRED_BANK;
    for (int k = 0; k < NH_PRED_BANK; k++) {
        int j = (int)((start + (uint32_t)k) % NH_PRED_BANK);
        if (!t->pred[j].used) {
            if (empty_slot < 0) empty_slot = j;
            continue;
        }
        const NhPredChain* c = &t->pred[j];
        if (c->target_mile == mile_id) {
            same_count++;
            uint64_t rn = c->rep_n;
            if (c->cur_idx == 0 && rn >= 8 && c->rep_w * 2 >= rn && rn >= done_reps) {
                done_reps = rn;
                done_slot = j;
            }
            if (rn >= 64 && c->rep_w * 2 < rn
                    && t->refreshes - c->last_progress >= 8 && rn > stalled_reps) {
                stalled_reps = rn;
                stalled_slot = j;
            }
        }
        float r = __atomic_load_n(&g_nh_mile_ema_q[c->target_mile], __ATOMIC_RELAXED) * (1.0f / 1048576.0f);
        if (++copies[c->target_mile] > 1) r += 2.0f;
        if (r > worst_rate) {
            worst_rate = r;
            worst_slot = j;
        }
    }
    int slot = -1;
    if (same_count >= NH_PRED_PER_MILE || (empty_slot < 0 && (done_slot >= 0 || stalled_slot >= 0))) {
        slot = done_slot >= 0 ? done_slot : stalled_slot;
    } else if (empty_slot >= 0) {
        slot = empty_slot;
    } else if (worst_slot >= 0 && worst_rate > new_rate + (same_count ? 2.0f : 0.0f)) {
        slot = worst_slot;
    }

    NhSnap* retired[NH_TRAJ_SNAPS];
    int rcount = 0;
    if (slot >= 0) {
        NhPredChain* c = &t->pred[slot];
        for (int i = 0; i < c->len; i++) {
            retired[rcount++] = c->snaps[i];
            c->snaps[i] = NULL;
        }
        if (c->used) {
            t->pred_count[c->stage]--;
        } else {
            t->pred_n++;
            __atomic_store_n(&t->pred_n_atomic, (uint32_t)t->pred_n, __ATOMIC_RELAXED);
        }
        t->pred_count[stage]++;
        c->used = 1;
        c->target_mile = mile_id;
        c->stage = stage;
        c->version++;
        c->last_progress = t->refreshes;
        for (int i = 0; i < valid_n; i++) {
            NhTrajRef ref = env->traj_ref[i];
            c->snaps[i] = nh_snap_retain(env->traj_ring[ref.slot]);
            c->dist[i] = event_t - ref.t;
        }
        c->len = valid_n;
        c->cur_idx = valid_n - 1;  // start right before the rare milestone
        c->rep_n = 0;
        c->rep_w = 0;
        t->pred_recorded++;
        nh_stage_weights(t);
    }
    pthread_mutex_unlock(&t->lock);
    for (int i = 0; i < rcount; i++) nh_snap_release(retired[i]);
}

static void nh_rebuild_cdf(NhSchool* t) {
    t->rates = t->live;
    nh_stage_weights(t);
    for (int L = 0; L < NH_SCH_STAGES; L++) {
        double m = t->line_n[L], w = t->line_w_cnt[L];
        t->line_fail[L] = m >= 16.0 ? fmax(0.0, 1.0 - w / m) : 1.0;
        double bm = t->bkt_n[L], bw = t->bkt_w_cnt[L];
        t->bkt_fail[L] = bm >= 16.0 ? fmax(0.0, 1.0 - bw / bm) : 1.0;
    }
    // Mode 2: strictly uniform over filled buckets on each stage.
    for (int L = 0; L < NH_SCH_STAGES; L++) {
        int idx[NH_SCH_BUCKETS], n = 0;
        for (int b = 0; b < NH_SCH_BUCKETS; b++) {
            if (t->buckets[L][b].filled > 0) idx[n++] = b;
            t->bucket_cdf[L][b] = 0.0f;
        }
        t->bucket_active[L] = n;
        if (n == 0) continue;
        double run = 0.0;
        int last = idx[0];
        for (int j = 0; j < n; j++) {
            run += 1.0 / (double)n;
            int b = idx[j];
            for (int k = (j == 0 ? 0 : idx[j - 1] + 1); k <= b; k++) {
                t->bucket_cdf[L][k] = (float)(k < b ? run - 1.0 / (double)n : run);
            }
            last = b;
        }
        for (int b = last; b < NH_SCH_BUCKETS; b++) t->bucket_cdf[L][b] = 1.0f;
    }
}

// Rotate the reserved frontier slot by milestone, skipping reliably solved chains.
static int nh_frontier(NhSchool* t, NhSlots* slots, unsigned int* rng) {
    int best = -1, distance = NH_NUM_MILESTONES;
    int start = rand_r(rng) % NH_PRED_BANK;
    for (int j = 0; j < NH_PRED_BANK; j++) {
        int i = (start + j) % NH_PRED_BANK;
        const NhPredChain* c = &t->pred[i];
        if (!c->used || (!c->cur_idx && c->rep_n >= 8 && 2 * c->rep_w >= c->rep_n)) continue;
        int m = c->target_mile;
        if (m != NH_MILE_ASCENDED &&
                __atomic_load_n(&g_nh_mile_ema_q[m], __ATOMIC_RELAXED) >= 1048576u / 4) continue;
        int d = (m + NH_NUM_MILESTONES - slots->next_target) % NH_NUM_MILESTONES;
        if (d < distance) {
            best = i;
            distance = d;
        }
    }
    return best;
}

static inline double nh_kw_opt(Dict* kw, const char* key, double defval) {
    DictItem* it = dict_find(kw, key);
    return it ? it->value : defval;
}

// Caller must hold g_nh_init_mu.
static void nh_school_setup_locked(Dict* kw, int buffers, int per_buffer) {
    assert(!g_nh && buffers > 0 && per_buffer > 0);
    NhSchool* t = (NhSchool*)calloc(1, sizeof(NhSchool));
    if (!t) abort();
    t->share = nh_kw_opt(kw, "pool_share", 0.218);
    t->max_steps = (int)nh_kw_opt(kw, "pool_max_steps", 8192.0);
    t->period = (int)nh_kw_opt(kw, "pool_period", 512.0);
    t->burst = (int)nh_kw_opt(kw, "pool_burst", 0.0);
    t->burst_adaptive = (int)nh_kw_opt(kw, "pool_burst_adaptive", 0.0);
    t->continue_floors = nh_kw_opt(kw, "pool_continue_floors", 1.0) != 0.0;
    t->line_floor = nh_kw_opt(kw, "pool_line_floor", 0.0);
    t->start_min = nh_kw_opt(kw, "pool_line_start_min", 0.20);
    double ref_d = nh_kw_opt(kw, "pool_refresh_steps", (double)(1u << 20));
    t->anneal_start = nh_kw_opt(kw, "pool_anneal_start", 0.0);
    t->anneal_end = nh_kw_opt(kw, "pool_anneal_end", 0.0);
    t->min_share_ratio = nh_kw_opt(kw, "min_pool_share_ratio", 0.0);
    double reseed = nh_kw_opt(kw, "pool_reseed_prob", 0.5);

    if (!isfinite(t->share) || t->share > 1.0 || t->max_steps < 0
            || t->period < 1 || t->burst < 0 || !isfinite(ref_d) || ref_d < 1.0
            || !isfinite(t->line_floor) || t->line_floor < 0.0 || t->line_floor > 1.0
            || !isfinite(t->start_min) || t->start_min < 0.0 || t->start_min > 1.0
            || !isfinite(t->anneal_start) || t->anneal_start < 0.0 || t->anneal_start > 1.0
            || !isfinite(t->anneal_end) || t->anneal_end < 0.0 || t->anneal_end > 1.0
            || (t->anneal_end > 0.0 && t->anneal_end <= t->anneal_start)
            || !isfinite(t->min_share_ratio) || t->min_share_ratio < 0.0 || t->min_share_ratio > 1.0
            || !isfinite(reseed) || reseed < 0.0 || reseed > 1.0) {
        fprintf(stderr, "nethack school (mode 2 R25): invalid pool hyperparameters\n");
        exit(1);
    }
    t->refresh_every = (uint64_t)ref_d;

    pthread_mutex_init(&t->lock, NULL);
    pthread_mutex_init(&t->refresh_lock, NULL);
    t->buffers = buffers;
    t->owners = (uint32_t)(buffers * per_buffer);
    t->slots = (NhSlots*)calloc((size_t)buffers, sizeof(NhSlots));
    if (!t->slots) abort();
    for (int i = 0; i < buffers; i++) {
        t->slots[i].size = per_buffer;
        t->slots[i].next_target = NH_MILE_ASCENDED;
    }
    memset(g_nh_mile_ema_q, 0, sizeof(g_nh_mile_ema_q));
    nh_rebuild_cdf(t);
    g_nh = t;
    fprintf(stderr, "[nethack/school] Craftax Mode 2 R25 enabled: share=%.3f anneal=[%.2f->%.2f min=%.2f] "
            "buffers=%d apb=%d period=%d max_steps=%d burst=%d traj=%d\n",
            t->share, t->anneal_start, t->anneal_end, t->min_share_ratio,
            buffers, per_buffer, t->period, t->max_steps, t->burst, NH_TRAJ_SNAPS);
}

static void nh_school_setup(Dict* kw, int buffers, int per_buffer) {
    pthread_mutex_lock(&g_nh_init_mu);
    nh_school_setup_locked(kw, buffers, per_buffer);
    pthread_mutex_unlock(&g_nh_init_mu);
}

// Standalone fallback for unit tests calling puf_init directly without my_vec_init.
static void nh_school_attach_standalone(Nethack* env, Dict* kw) {
    pthread_mutex_lock(&g_nh_init_mu);
    if (!g_nh) {
        nh_school_setup_locked(kw, 1, 1);
        g_nh->owners = 0;
        g_nh->slots[0].size = 0;
    }
    g_nh->owners++;
    g_nh->slots[0].size++;
    env->buf_idx = 0;
    env->slots = &g_nh->slots[0];
    pthread_mutex_unlock(&g_nh_init_mu);
}

static void nh_school_release_owner(void) {
    pthread_mutex_lock(&g_nh_init_mu);
    NhSchool* t = g_nh;
    if (t && --t->owners == 0) {
        for (int b = 0; b < t->buffers; b++) {
            assert(t->slots[b].active == 0);
            assert(t->slots[b].frontier == 0);
            for (int L = 0; L < NH_SCH_STAGES; L++) {
                assert(t->slots[b].by_stage[L] == 0);
            }
        }
        for (int L = 0; L < NH_SCH_STAGES; L++) {
            for (int i = 0; i < NH_ARR_RING; i++) nh_snap_release(t->arr[L][i]);
            for (int b = 0; b < NH_SCH_BUCKETS; b++) {
                for (int r = 0; r < NH_BUCKET_RING; r++) nh_snap_release(t->buckets[L][b].ring[r]);
            }
        }
        for (int i = 0; i < NH_PRED_BANK; i++) {
            for (int s = 0; s < t->pred[i].len; s++) nh_snap_release(t->pred[i].snaps[s]);
        }
        pthread_mutex_destroy(&t->lock);
        pthread_mutex_destroy(&t->refresh_lock);
        free(t->slots);
        free(t);
        g_nh = NULL;
    }
    pthread_mutex_unlock(&g_nh_init_mu);
}

static void nh_pool_release(Nethack* env) {
    if (!env->in_practice || !env->slots || !g_nh) return;
    NhSlots* slots = env->slots;
    pthread_mutex_lock(&g_nh->lock);
    assert(slots->active > 0 && slots->by_stage[env->pool_charge] > 0);
    slots->active--;
    slots->by_stage[env->pool_charge]--;
    if (env->pool_frontier) slots->frontier = 0;
    env->pool_frontier = 0;
    env->in_practice = 0;
    env->pool_pending = 0;
    pthread_mutex_unlock(&g_nh->lock);
}

// Select and pin a restore under t->lock before committing a slot. Exact Craftax Mode 2.
static NhSnap* nh_reserve(NhSchool* t, Nethack* env) {
    NhSlots* slots = env->slots;
    int K = nh_capacity(t, slots);
    assert(!env->in_practice);
    if (slots->active >= K) return NULL;

    int idx = -1;
    if (K > 1 && !slots->frontier && t->pred_n) {
        idx = nh_frontier(t, slots, &env->rng);
    }
    bool frontier = idx >= 0;
    int L = -1;
    if (frontier) {
        L = t->pred[idx].stage;
    } else {
        double best = 0.0;
        for (int s = 0; s < NH_SCH_STAGES; s++) {
            double shortage = (double)K * t->line_w[s] - (double)slots->by_stage[s];
            if (shortage > best) {
                L = s;
                best = shortage;
            }
        }
        if (L < 0) return NULL;
        bool pred_only = !t->arr_n[L] && !t->bucket_active[L];
        if (t->pred_count[L] && (pred_only || (rand_r(&env->rng) & 1))) {
            int pick = rand_r(&env->rng) % t->pred_count[L];
            for (int i = 0; i < NH_PRED_BANK; i++) {
                if (t->pred[i].used && t->pred[i].stage == L && pick-- == 0) {
                    idx = i;
                    break;
                }
            }
        }
    }

    NhSnap* chosen = NULL;
    env->pool_bucket = -1;
    env->pool_pred = idx;
    env->pool_target_mile = -1;
    env->pool_pred_ver = 0;
    env->pool_pred_cur = -1;
    env->burst_prob = 0.0;
    if (idx >= 0) {
        NhPredChain* c = &t->pred[idx];
        chosen = c->snaps[c->cur_idx];
        env->pool_target_mile = c->target_mile;
        env->pool_pred_ver = c->version;
        env->pool_pred_cur = c->cur_idx;
        double excess = (double)c->rep_n - 2.0 * (double)c->rep_w;
        env->burst_prob = 0.5 * fmax(0.0, excess) / ((double)c->rep_n + 8.0);
    } else if (t->bucket_active[L] && (!t->arr_n[L] || nh_rng_f32(&env->rng) >= t->start_min)) {
        double u = (double)nh_rng_f32(&env->rng);
        int b = 0;
        while (b < NH_SCH_BUCKETS - 1 && t->bucket_cdf[L][b] <= u) b++;
        NhBucket* bucket = &t->buckets[L][b];
        if (!bucket->filled) return NULL;
        chosen = bucket->ring[rand_r(&env->rng) % bucket->filled];
        env->pool_bucket = b;
        env->burst_prob = 0.5 * t->bkt_fail[L] * t->bkt_fail[L];
    } else {
        if (!t->arr_n[L]) return NULL;
        chosen = t->arr[L][rand_r(&env->rng) % t->arr_n[L]];
    }
    if (!chosen) return NULL;
    nh_snap_retain(chosen);
    slots->active++;
    slots->by_stage[L]++;
    env->pool_charge = L;
    env->pool_frontier = frontier ? 1 : 0;
    env->in_practice = 1;
    if (frontier) {
        slots->frontier = 1;
        slots->next_target = (env->pool_target_mile + 1) % NH_NUM_MILESTONES;
    }
    if (idx >= 0) {
        t->starts_pred++;
    } else if (env->pool_bucket >= 0) {
        t->buckets[L][env->pool_bucket].sel++;
        t->starts_bucket++;
    } else {
        t->starts_line++;
    }
    return chosen;
}

static NhSnap* nh_pool_claim(Nethack* env) {
    if (!g_nh || !env->slots) return NULL;
    pthread_mutex_lock(&g_nh->lock);
    NhSnap* chosen = nh_reserve(g_nh, env);
    pthread_mutex_unlock(&g_nh->lock);
    return chosen;
}

// Categorical, readiness-qualified practice outcome & termination accounting (Astra R25/R26).
static int nh_pool_after_step(Nethack* env, int done, int won) {
    NhSchool* t = g_nh;
    if (!t || !env->in_practice) return done;
    env->pool_steps++;

    int timed_out = (!done && !won && env->pool_limit > 0 && env->pool_steps >= env->pool_limit);
    int end = done || won || timed_out
        || (!t->continue_floors && env->cur_stage != env->pool_stage0);
    if (won) __atomic_fetch_add(&t->diag_practice_wins, 1, __ATOMIC_RELAXED);

    int L = env->pool_stage0;
    int pred = env->pool_pred;
    int win = 0;
    if (!env->school_quarantined) {
        if (pred >= 0) {
            win = (env->pool_target_mile >= 0
                && ((env->milestones_mask & (1ULL << env->pool_target_mile)) != 0));
        } else {
            win = (env->school_floors > env->pool_start_school_floors
                || ((env->school_special_seen & ~env->pool_start_school_special) != 0)
                || ((env->school_stages_seen & ~env->pool_start_stages_seen) != 0)
                || won);
        }
    }

    if (env->pool_pending && (win || (end && !(pred >= 0 && timed_out)))) {
        pthread_mutex_lock(&t->lock);
        if (!env->pool_bursted) {
            if (pred >= 0) {
                NhPredChain* c = &t->pred[pred];
                if (c->used && c->version == env->pool_pred_ver
                        && c->cur_idx == env->pool_pred_cur
                        && c->target_mile == env->pool_target_mile) {
                    c->rep_n++;
                    c->rep_w += (uint64_t)win;
                    t->pred_att_tot++;
                    t->pred_win_tot += (uint64_t)win;
                }
            } else if (env->pool_bucket >= 0) {
                t->bkt_att[L]++;
                t->bkt_win[L] += (uint32_t)win;
            } else {
                t->line_att[L]++;
                t->line_win[L] += (uint32_t)win;
            }
        }
        pthread_mutex_unlock(&t->lock);
        env->pool_pending = 0;
    }

    if (end) {
        nh_pool_release(env);
        return 1;
    }
    return done;
}

static void nh_refresh(NhSchool* t) {
    uint64_t normal = __atomic_exchange_n(&t->played[0], 0, __ATOMIC_RELAXED);
    uint64_t practice = __atomic_exchange_n(&t->played[1], 0, __ATOMIC_RELAXED);

    pthread_mutex_lock(&t->lock);
    if (normal + practice) {
        t->step_share = (double)practice / (double)(normal + practice);
        __atomic_store_n(&t->step_share_q, (uint32_t)llround(t->step_share * 1e6), __ATOMIC_RELAXED);
    }

    for (int L = 0; L < NH_SCH_STAGES; L++) {
        uint32_t a = t->line_att[L], w = t->line_win[L];
        t->line_n[L] += (double)(uint32_t)(a - t->p_line_att[L]);
        t->line_w_cnt[L] += (double)(uint32_t)(w - t->p_line_win[L]);
        if (t->line_n[L] >= 1024.0) {
            t->line_n[L] *= 0.5;
            t->line_w_cnt[L] *= 0.5;
        }
        t->p_line_att[L] = a;
        t->p_line_win[L] = w;

        uint32_t ba = t->bkt_att[L], bw = t->bkt_win[L];
        t->bkt_n[L] += (double)(uint32_t)(ba - t->p_bkt_att[L]);
        t->bkt_w_cnt[L] += (double)(uint32_t)(bw - t->p_bkt_win[L]);
        if (t->bkt_n[L] >= 1024.0) {
            t->bkt_n[L] *= 0.5;
            t->bkt_w_cnt[L] *= 0.5;
        }
        t->p_bkt_att[L] = ba;
        t->p_bkt_win[L] = bw;
    }

    // Walk backward/forward predecessor chain cursors based on reproduction rate.
    for (int i = 0; i < NH_PRED_BANK; i++) {
        NhPredChain* c = &t->pred[i];
        if (!c->used) continue;
        uint64_t rn = c->rep_n, rw = c->rep_w;
        if (rn >= 8 && rw * 2 >= rn && c->cur_idx > 0) {
            c->cur_idx--;
            c->last_progress = t->refreshes;
            __atomic_fetch_add(&t->pred_backsteps, 1, __ATOMIC_RELAXED);
        } else if (rn >= 16 && (double)rw / (double)rn < 0.15 && c->cur_idx < c->len - 1) {
            c->cur_idx++;
            __atomic_fetch_add(&t->pred_fwdsteps, 1, __ATOMIC_RELAXED);
        } else {
            continue;
        }
        c->version++;
        c->rep_n = 0;
        c->rep_w = 0;
    }

    nh_rebuild_cdf(t);
    t->refreshes++;
    if (t->refreshes == 1 || t->refreshes % 8 == 0) {
        int b_filled = 0, arr_tot = 0, at_zero = 0;
        uint64_t max_dist = 0;
        for (int L = 0; L < NH_SCH_STAGES; L++) {
            b_filled += t->bucket_active[L];
            arr_tot += t->arr_n[L];
        }
        for (int i = 0; i < NH_PRED_BANK; i++) {
            if (!t->pred[i].used) continue;
            if (t->pred[i].dist[0] > max_dist) max_dist = t->pred[i].dist[0];
            if (t->pred[i].cur_idx == 0) at_zero++;
        }
        char top[160] = "";
        size_t used = 0;
        uint32_t shown = 0;
        for (int rank = 0; rank < 4; rank++) {
            int best = -1;
            for (int st = 0; st < NH_SCH_STAGES; st++) {
                if ((shown & (1u << st)) || t->rates.mass[st] <= 0.0) continue;
                if (best < 0 || t->rates.mass[st] > t->rates.mass[best]) best = st;
            }
            if (best < 0) break;
            shown |= 1u << best;
            used += (size_t)snprintf(top + used, sizeof(top) - used, "%s%s=%.3f",
                rank ? "," : "", nh_stage_name(best), t->rates.mass[best]);
        }
        int tot_act = 0, tot_cap = 0;
        for (int b = 0; b < t->buffers; b++) {
            tot_act += t->slots[b].active;
            tot_cap += nh_capacity(t, &t->slots[b]);
        }
        fprintf(stderr, "[nethack/school] mode=2-R25 ref=%llu steps=%llu | bkt=%d arr=%d "
                "pred=%d (rec=%llu back=%llu fwd=%llu at0=%d win=%llu/%llu maxd=%llu) | "
                "share=%.3f tgt=%.3f slots=%d/%d | cap=%llu rej=%llu q=%llu | top_mass=%s | starts L=%llu B=%llu P=%llu\n",
                (unsigned long long)t->refreshes,
                (unsigned long long)__atomic_load_n(&t->steps, __ATOMIC_RELAXED),
                b_filled, arr_tot, t->pred_n,
                (unsigned long long)t->pred_recorded,
                (unsigned long long)__atomic_load_n(&t->pred_backsteps, __ATOMIC_RELAXED),
                (unsigned long long)__atomic_load_n(&t->pred_fwdsteps, __ATOMIC_RELAXED),
                at_zero, (unsigned long long)t->pred_win_tot, (unsigned long long)t->pred_att_tot,
                (unsigned long long)max_dist,
                t->step_share, t->target, tot_act, tot_cap,
                (unsigned long long)__atomic_load_n(&t->captures, __ATOMIC_RELAXED),
                (unsigned long long)__atomic_load_n(&t->ready_rejects, __ATOMIC_RELAXED),
                (unsigned long long)__atomic_load_n(&t->jump_quarantines, __ATOMIC_RELAXED),
                used ? top : "-",
                (unsigned long long)t->starts_line,
                (unsigned long long)t->starts_bucket,
                (unsigned long long)t->starts_pred);
    }
    pthread_mutex_unlock(&t->lock);
}

static __attribute__((unused)) void nh_set_train_progress(double frac) {
    NhSchool* t = g_nh;
    if (!t) return;
    if (frac < 0.0) frac = 0.0;
    if (frac > 1.0) frac = 1.0;
    __atomic_store_n(&t->train_progress_q, (uint32_t)llround(frac * 1e6), __ATOMIC_RELAXED);
    if (t->anneal_end > t->anneal_start) {
        pthread_mutex_lock(&t->lock);
        nh_stage_weights(t);
        pthread_mutex_unlock(&t->lock);
    }
}

static __attribute__((unused)) void nh_post_step(Nethack* envs, int count) {
    NhSchool* t = g_nh;
    if (!t || count <= 0) return;
    int practice = 0;
    for (int i = 0; i < count; i++) practice += envs[i].last_was_practice;
    __atomic_fetch_add(&t->played[0], (uint64_t)(count - practice), __ATOMIC_RELAXED);
    __atomic_fetch_add(&t->played[1], (uint64_t)practice, __ATOMIC_RELAXED);
    uint64_t now = __atomic_add_fetch(&t->steps, (uint64_t)count, __ATOMIC_RELAXED);
    uint64_t last = __atomic_load_n(&t->last_refresh, __ATOMIC_RELAXED);
    if (now < last || now - last < t->refresh_every) return;
    if (pthread_mutex_trylock(&t->refresh_lock) != 0) return;
    last = __atomic_load_n(&t->last_refresh, __ATOMIC_RELAXED);
    if (now >= last && now - last >= t->refresh_every) {
        __atomic_store_n(&t->last_refresh, now, __ATOMIC_RELAXED);
        nh_refresh(t);
    }
    pthread_mutex_unlock(&t->refresh_lock);
}

#endif // NETHACK_SCHOOL_H
