// Universal Failure Rewind School (pool_mode = 4, pool_share = -1.0)
// Game-agnostic scheduler for snapshot-capable environments (Craftax, NetHack,
// Mario, Super Metroid, simulated robotics, QD). Zero game-specific failure
// classes, stage names, or reward shaping.
//
// Environment adapter contract:
//   - Capture / restore / retain / release opaque snapshot handles
//   - Feed normal-episode observations + policy actions into per-env RsObsRing
//   - Report completed normal episodes (unshaped return, success)
//   - On normal-game non-success termination, pass trajectory snapshots to rs_record_failure()
//   - On reset, call rs_reserve() -> bounded practice trial of horizon H = min(2*d, 512)
//   - On practice completion (win, death, or H-step truncation), call rs_record_outcome()
//   - On bounded-horizon survival, emit PPO truncation sentinels:
//       * terminals = -1.0f on the final live bootstrap observation s_H (keeps RNN live, zero PPO grad)
//       * terminals =  2.0f on the subsequent new episode observation s_0' (resets RNN, breaks GAE carry)

#ifndef PUFFER_REWIND_SCHOOL_H
#define PUFFER_REWIND_SCHOOL_H

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RS_MAX_CLUSTERS 64
#define RS_CHAINS_PER_CLUSTER 8
#define RS_MAX_STAGES 3
#define RS_SIMHASH_BITS 64
#define RS_HAMMING_THRESH 12
#define RS_DUP_HAMMING 4
#define RS_WINDOW_N 32
#define RS_NORMAL_HIST 1024
#define RS_OBS_RING 33
#define RS_NUM_BANDS 3
#define RS_RAW_OBS_MAX_DIM 4096
#define RS_MAX_REWIND_DIST 256ULL
#define RS_MAX_HORIZON 512ULL

typedef void* (*RsSnapRetainFn)(void* snap);
typedef void (*RsSnapReleaseFn)(void* snap);

typedef enum {
    RS_CHAIN_EMPTY = 0,
    RS_CHAIN_ACTIVE = 1,
    RS_CHAIN_GRADUATED = 2,
    RS_CHAIN_RETIRED = 3,
} RsChainState;

typedef struct {
    int obs_dim;
    int dense;               // 1 if obs_dim <= 64, else 4-bucket CountSketch
    int8_t* dense_s;         // [obs_dim * 64] if dense
    uint8_t* cs_h;           // [obs_dim * 4] bucket indices in [0..63]
    int8_t* cs_s;            // [obs_dim * 4] signs in {-1, +1}
} RsProj;

typedef struct {
    int obs_dim;
    int raw_mode;            // 1: store raw obs (memcpy/step, project only on failure); 0: 64-d sketch/step
    float* raw_buf;          // [RS_OBS_RING * obs_dim] when raw_mode == 1
    float sketch[RS_OBS_RING][RS_SIMHASH_BITS];  // used when raw_mode == 0
    int actions[RS_OBS_RING];
    uint32_t head;
    uint32_t count;
} RsObsRing;

typedef struct {
    int state;
    uint64_t sig;
    uint64_t version;                     // globally monotonic version across all chains/clusters
    uint32_t dup_seen;                    // preserved across duplicate reservoir replacements
    int len;                              // 1..RS_MAX_STAGES, ordered earliest (0) -> closest (len-1)
    int cur_idx;                          // active rewind snapshot index
    uint64_t dist[RS_MAX_STAGES];         // actual decision distance from failure (<= RS_MAX_REWIND_DIST)
    void* snaps[RS_MAX_STAGES];           // retained opaque snapshot handles
    double fail_progress;                 // original episode's unshaped progress at failure
    uint32_t att;                         // attempts at current cur_idx
    uint32_t win;                         // successes at current cur_idx
} RsChain;

typedef struct {
    int used;
    uint64_t gen;                         // globally monotonic cluster generation (prevents ABA)
    int active_chains;
    uint64_t centroid_sig;
    uint64_t chains_seen;
    uint64_t last_fail_step;
    double mass;                          // m_j = EMA[1(fail in j) * c_i] across ALL normal episodes
    // Per-distance-band consecutive 32-attempt windows for comparable-distance progress L_j
    uint32_t prev_att[RS_NUM_BANDS];
    uint32_t prev_win[RS_NUM_BANDS];
    uint32_t cur_att[RS_NUM_BANDS];
    uint32_t cur_win[RS_NUM_BANDS];
    uint8_t has_A[RS_NUM_BANDS];
    double A_band[RS_NUM_BANDS];
    uint64_t A_time[RS_NUM_BANDS];        // normal_decisions timestamp of A_band update
    double A_band_eff[RS_NUM_BANDS];      // refreshed decayed A per active band (for band-first sampling)
    double A_eff;                         // active-band weighted average A_j
    RsChain chains[RS_CHAINS_PER_CLUSTER];
} RsCluster;

typedef struct {
    int size;
    int active;
    double deficit;                       // fractional decision deficit accumulator
    uint64_t deficit_sat;                 // diagnostic count of deficit cap hits
} RsBufSlots;

typedef struct {
    void* snap;                           // caller-owned retained handle (must release!)
    int cluster_id;
    uint64_t cluster_gen;
    int chain_idx;
    int cur_idx;
    uint64_t version;
    uint64_t dist;
    uint64_t horizon;                     // H = min(2 * dist, RS_MAX_HORIZON)
    double fail_progress;
} RsReservation;

typedef struct {
    uint64_t t;                           // decision timestamp when snapshot was captured
    void* snap;                           // borrowed pointer (retained if selected)
} RsTrajItem;

typedef struct {
    RsSnapRetainFn retain_fn;
    RsSnapReleaseFn release_fn;
    RsProj proj;

    double share;                         // < 0: universal auto-fade; >= 0: fixed target share
    double s_max;                         // cap for auto-fade (0 disables school)
    uint64_t refresh_every;               // default 1M decisions

    pthread_mutex_t lock;
    int buffers;
    RsBufSlots* buf_slots;

    uint64_t next_cluster_gen;
    uint64_t next_chain_ver;
    RsCluster clusters[RS_MAX_CLUSTERS];
    int active_clusters;

    // Normal-episode return distribution & regression tracking
    double mu_slow;                       // ~8192-episode EMA
    double mu_fast;                       // ~1024-episode EMA
    uint64_t norm_eps;
    float norm_ring[RS_NORMAL_HIST];
    int norm_head;
    int norm_count;
    double q10;
    double q90;

    // Controller state
    double target;                        // smoothed practice share s
    int target_init;
    double progress_P;
    double regress_R;
    double step_share;
    uint64_t played[2];                   // [0]=normal, [1]=practice decisions since refresh
    uint64_t normal_decisions;            // cumulative normal decisions (for 10M A_j decay)
    uint64_t practice_decisions;
    uint64_t refreshes;

    // Telemetry counters
    uint64_t total_att, total_win;
    uint64_t band_att[RS_NUM_BANDS], band_win[RS_NUM_BANDS];
    uint64_t graduated, retired, backsteps, early_backsteps;
    uint64_t starts_probe, starts_progress;
    uint64_t clusters_created, clusters_evicted;
    uint64_t failures_recorded;
    uint64_t stale_outcomes;
    double prac_dur_sum;
    uint64_t prac_dur_n;
} RsSchool;

static inline uint64_t rs_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline int rs_popcount64(uint64_t x) {
    return __builtin_popcountll(x);
}

static inline int rs_dist_band(uint64_t d) {
    if (d < 64) return 0;
    if (d < 128) return 1;
    return 2;
}

static inline float rs_compress(float v) {
    // Stationary, bounded (-4, 4), zero-preserving compression across arbitrary obs scales.
    return v / (1.0f + 0.25f * fabsf(v));
}

static inline double rs_clamp(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static int rs_cmp_float(const void* a, const void* b) {
    float fa = *(const float*)a;
    float fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}

static void rs_proj_init(RsProj* p, int obs_dim) {
    memset(p, 0, sizeof(*p));
    p->obs_dim = obs_dim;
    if (obs_dim <= 0) return;
    if (obs_dim <= RS_SIMHASH_BITS) {
        p->dense = 1;
        p->dense_s = (int8_t*)malloc((size_t)obs_dim * RS_SIMHASH_BITS);
        if (!p->dense_s) abort();
        for (int i = 0; i < obs_dim; i++) {
            uint64_t h = rs_splitmix64((uint64_t)(i + 1) * 0x517cc1b727220a95ULL);
            for (int b = 0; b < RS_SIMHASH_BITS; b++) {
                p->dense_s[i * RS_SIMHASH_BITS + b] = ((h >> b) & 1ULL) ? 1 : -1;
            }
        }
    } else {
        p->dense = 0;
        p->cs_h = (uint8_t*)malloc((size_t)obs_dim * 4);
        p->cs_s = (int8_t*)malloc((size_t)obs_dim * 4);
        if (!p->cs_h || !p->cs_s) abort();
        for (int i = 0; i < obs_dim; i++) {
            uint64_t h = rs_splitmix64((uint64_t)(i + 1) * 0x9e3779b97f4a7c15ULL);
            for (int k = 0; k < 4; k++) {
                uint8_t b = (uint8_t)((k * 16) + ((h >> (k * 8)) & 15ULL));
                int8_t s = ((h >> (32 + k)) & 1ULL) ? 1 : -1;
                p->cs_h[i * 4 + k] = b;
                p->cs_s[i * 4 + k] = s;
            }
        }
    }
}

static void rs_proj_free(RsProj* p) {
    free(p->dense_s);
    free(p->cs_h);
    free(p->cs_s);
    memset(p, 0, sizeof(*p));
}

static void rs_project_obs(const RsProj* p, const float* obs, int obs_dim, float* dst) {
    memset(dst, 0, RS_SIMHASH_BITS * sizeof(float));
    if (!p || !obs || obs_dim <= 0) return;
    int d = obs_dim < p->obs_dim ? obs_dim : p->obs_dim;
    if (p->dense) {
        for (int i = 0; i < d; i++) {
            float v = obs[i];
            if (v == 0.0f) continue;
            float cv = rs_compress(v);
            const int8_t* row = p->dense_s + i * RS_SIMHASH_BITS;
            for (int b = 0; b < RS_SIMHASH_BITS; b++) {
                dst[b] += (float)row[b] * cv;
            }
        }
    } else {
        const uint8_t* ch = p->cs_h;
        const int8_t* cs = p->cs_s;
        for (int i = 0; i < d; i++) {
            float v = obs[i];
            if (v == 0.0f) continue;
            float cv = rs_compress(v);
            int base = i * 4;
            dst[ch[base + 0]] += (float)cs[base + 0] * cv;
            dst[ch[base + 1]] += (float)cs[base + 1] * cv;
            dst[ch[base + 2]] += (float)cs[base + 2] * cv;
            dst[ch[base + 3]] += (float)cs[base + 3] * cv;
        }
    }
}

static RsObsRing* rs_obs_ring_create(int obs_dim) {
    RsObsRing* r = (RsObsRing*)calloc(1, sizeof(RsObsRing));
    if (!r) abort();
    r->obs_dim = obs_dim;
    if (obs_dim > 0 && obs_dim <= RS_RAW_OBS_MAX_DIM) {
        r->raw_mode = 1;
        r->raw_buf = (float*)calloc((size_t)RS_OBS_RING * (size_t)obs_dim, sizeof(float));
        if (!r->raw_buf) abort();
    }
    return r;
}

static void rs_obs_ring_destroy(RsObsRing* r) {
    if (!r) return;
    free(r->raw_buf);
    free(r);
}

static inline void rs_obs_ring_reset(RsObsRing* r) {
    if (!r) return;
    r->head = 0;
    r->count = 0;
}

// Fast per-step push (normal episodes only): raw memcpy when obs_dim <= 4096 (projects
// ONLY the 4 lags at failure time, outside the scheduler lock!), else compact sketch.
static void rs_obs_ring_push(RsObsRing* r, const RsProj* p,
        const float* obs, int obs_dim, int policy_action) {
    if (!r || !obs || obs_dim <= 0) return;
    uint32_t slot = r->head;
    if (r->raw_mode) {
        int d = obs_dim < r->obs_dim ? obs_dim : r->obs_dim;
        float* dst = r->raw_buf + (size_t)slot * (size_t)r->obs_dim;
        memcpy(dst, obs, (size_t)d * sizeof(float));
        if (d < r->obs_dim) {
            memset(dst + d, 0, (size_t)(r->obs_dim - d) * sizeof(float));
        }
    } else {
        rs_project_obs(p, obs, obs_dim, r->sketch[slot]);
    }
    r->actions[slot] = policy_action;
    r->head = (slot + 1) % RS_OBS_RING;
    r->count++;
}

// Compute 64-bit failure signature OUTSIDE the scheduler lock from lags {1, 4, 16, 32},
// recent policy actions, terminal policy action, and normalized progress.
static uint64_t rs_compute_sig(const RsObsRing* r, const RsProj* p,
        double norm_progress, int term_policy_action) {
    float acc[RS_SIMHASH_BITS];
    memset(acc, 0, sizeof(acc));

    if (r && r->count > 0) {
        static const uint32_t lags[4] = {1, 4, 16, 32};
        static const int rots[4] = {0, 11, 23, 37};
        static const float wts[4] = {1.00f, 0.75f, 0.50f, 0.35f};
        uint32_t avail = r->count < RS_OBS_RING ? r->count : RS_OBS_RING;
        float tmp_sk[RS_SIMHASH_BITS];
        for (int k = 0; k < 4; k++) {
            uint32_t lag = lags[k] <= avail ? lags[k] : avail;
            uint32_t idx = (r->head + RS_OBS_RING - lag) % RS_OBS_RING;
            const float* sk;
            if (r->raw_mode) {
                rs_project_obs(p, r->raw_buf + (size_t)idx * (size_t)r->obs_dim, r->obs_dim, tmp_sk);
                sk = tmp_sk;
            } else {
                sk = r->sketch[idx];
            }
            float sq = 0.0f;
            for (int b = 0; b < RS_SIMHASH_BITS; b++) sq += sk[b] * sk[b];
            float inv = sq > 1e-12f ? (wts[k] / sqrtf(sq)) : 0.0f;
            int rot = rots[k];
            for (int b = 0; b < RS_SIMHASH_BITS; b++) {
                acc[(b + rot) & 63] += sk[b] * inv;
            }
        }
        // Recent policy action history (last 8 actions)
        uint32_t na = avail < 8 ? avail : 8;
        for (uint32_t k = 1; k <= na; k++) {
            uint32_t idx = (r->head + RS_OBS_RING - k) % RS_OBS_RING;
            uint64_t ah = rs_splitmix64(((uint64_t)(uint32_t)r->actions[idx] + 1ULL) * 0x100000001b3ULL
                ^ ((uint64_t)k * 0x9e3779b97f4a7c15ULL));
            float aw = 0.08f;
            for (int b = 0; b < RS_SIMHASH_BITS; b++) {
                acc[b] += (((ah >> b) & 1ULL) ? aw : -aw);
            }
        }
    }

    // Terminal policy action feature (preserved before sleep collapse & aug transforms)
    uint64_t th = rs_splitmix64(((uint64_t)(uint32_t)term_policy_action + 17ULL) * 0xbf58476d1ce4e5b9ULL);
    for (int b = 0; b < RS_SIMHASH_BITS; b++) {
        acc[b] += (((th >> b) & 1ULL) ? 0.25f : -0.25f);
    }

    // Normalized return/progress feature
    float np = (float)rs_clamp(norm_progress, -0.5, 1.5);
    for (int b = 0; b < RS_SIMHASH_BITS; b++) {
        uint64_t ph = rs_splitmix64((uint64_t)(b + 1009) * 0x94d049bb133111ebULL);
        float freq = 1.0f + (float)(ph & 7ULL) * 0.5f;
        float phase = (float)((ph >> 8) & 255ULL) * (6.2831853f / 256.0f);
        acc[b] += 0.20f * sinf(freq * np * 3.1415926f + phase);
    }

    uint64_t sig = 0;
    for (int b = 0; b < RS_SIMHASH_BITS; b++) {
        if (acc[b] >= 0.0f) sig |= (1ULL << b);
    }
    return sig;
}

static void rs_recompute_quantiles_locked(RsSchool* rs) {
    int n = rs->norm_count;
    if (n <= 0) {
        rs->q10 = 0.0;
        rs->q90 = 0.0;
        return;
    }
    float tmp[RS_NORMAL_HIST];
    memcpy(tmp, rs->norm_ring, (size_t)n * sizeof(float));
    qsort(tmp, (size_t)n, sizeof(float), rs_cmp_float);
    int i10 = (int)(0.10 * (n - 1));
    int i90 = (int)(0.90 * (n - 1));
    rs->q10 = (double)tmp[i10];
    rs->q90 = (double)tmp[i90];
}

static RsSchool* rs_create(int obs_dim, int buffers, int per_buffer,
        double share, double s_max, uint64_t refresh_every,
        RsSnapRetainFn retain_fn, RsSnapReleaseFn release_fn) {
    assert(buffers > 0 && per_buffer > 0 && retain_fn && release_fn);
    RsSchool* rs = (RsSchool*)calloc(1, sizeof(RsSchool));
    if (!rs) abort();
    rs->retain_fn = retain_fn;
    rs->release_fn = release_fn;
    rs->share = share;
    rs->s_max = s_max;
    rs->refresh_every = refresh_every > 0 ? refresh_every : (1ULL << 20);
    rs->buffers = buffers;
    rs->buf_slots = (RsBufSlots*)calloc((size_t)buffers, sizeof(RsBufSlots));
    if (!rs->buf_slots) abort();
    for (int i = 0; i < buffers; i++) {
        rs->buf_slots[i].size = per_buffer;
    }
    rs_proj_init(&rs->proj, obs_dim);
    pthread_mutex_init(&rs->lock, NULL);
    return rs;
}

static void rs_destroy(RsSchool* rs) {
    if (!rs) return;
    for (int j = 0; j < RS_MAX_CLUSTERS; j++) {
        RsCluster* cl = &rs->clusters[j];
        if (!cl->used) continue;
        for (int k = 0; k < RS_CHAINS_PER_CLUSTER; k++) {
            RsChain* ch = &cl->chains[k];
            for (int s = 0; s < ch->len; s++) {
                if (ch->snaps[s]) {
                    rs->release_fn(ch->snaps[s]);
                    ch->snaps[s] = NULL;
                }
            }
        }
    }
    pthread_mutex_destroy(&rs->lock);
    rs_proj_free(&rs->proj);
    free(rs->buf_slots);
    free(rs);
}

// Observe every completed normal episode (win or loss) for quantiles, regression R,
// and absolute failure-burden mass decay on non-failure (winning/timeout) episodes.
static void rs_observe_normal(RsSchool* rs, double unshaped_return, int won) {
    if (!rs) return;
    pthread_mutex_lock(&rs->lock);
    uint64_t n = rs->norm_eps;
    double a_slow = n < 8192 ? (1.0 / (double)(n + 1)) : (1.0 / 8192.0);
    double a_fast = n < 1024 ? (1.0 / (double)(n + 1)) : (1.0 / 1024.0);
    rs->mu_slow += a_slow * (unshaped_return - rs->mu_slow);
    rs->mu_fast += a_fast * (unshaped_return - rs->mu_fast);
    rs->norm_eps++;

    rs->norm_ring[rs->norm_head] = (float)unshaped_return;
    rs->norm_head = (rs->norm_head + 1) % RS_NORMAL_HIST;
    if (rs->norm_count < RS_NORMAL_HIST) rs->norm_count++;
    if (rs->norm_count <= 64 || (rs->norm_eps & 63ULL) == 0) {
        rs_recompute_quantiles_locked(rs);
    }

    // Decay cluster failure-burden mass on winning normal episodes so m_j tracks
    // absolute failure burden across all normal episodes (not just conditional on failing).
    if (won) {
        double am = n < 500 ? (1.0 / (double)(n + 1)) : 0.002;
        for (int k = 0; k < RS_MAX_CLUSTERS; k++) {
            if (rs->clusters[k].used) {
                rs->clusters[k].mass *= (1.0 - am);
            }
        }
    }
    pthread_mutex_unlock(&rs->lock);
}

// Pick up to 3 distinct trajectory snapshots strictly within [8, RS_MAX_REWIND_DIST (256)]:
//   Band 2 (closest):  [32, 64), nearest to 48
//   Band 1 (middle):   [64, 128), nearest to 88
//   Band 0 (earliest): [128, 256], nearest to 192
// Rejects distances > 256 so bounded practice never recreates multi-thousand-step continuations.
static int rs_select_rewind_snaps(const RsTrajItem* traj, int traj_len, uint64_t event_t,
        void** out_snaps, uint64_t* out_dists) {
    if (!traj || traj_len <= 0) return 0;
    int chosen[RS_MAX_STAGES] = {-1, -1, -1};
    int n_chosen = 0;

    // Band 2: [32, 64), nearest to 48
    int best = -1; double best_err = INFINITY;
    for (int i = 0; i < traj_len; i++) {
        if (!traj[i].snap || event_t <= traj[i].t) continue;
        uint64_t d = event_t - traj[i].t;
        if (d >= 32 && d < 64) {
            double err = fabs((double)d - 48.0);
            if (err < best_err) { best_err = err; best = i; }
        }
    }
    if (best >= 0) chosen[n_chosen++] = best;

    // Band 1: [64, 128), nearest to 88
    best = -1; best_err = INFINITY;
    for (int i = 0; i < traj_len; i++) {
        if (!traj[i].snap || event_t <= traj[i].t) continue;
        uint64_t d = event_t - traj[i].t;
        if (d >= 64 && d < 128) {
            double err = fabs((double)d - 88.0);
            if (err < best_err) { best_err = err; best = i; }
        }
    }
    if (best >= 0) chosen[n_chosen++] = best;

    // Band 0: [128, RS_MAX_REWIND_DIST], nearest to 192
    best = -1; best_err = INFINITY;
    for (int i = 0; i < traj_len; i++) {
        if (!traj[i].snap || event_t <= traj[i].t) continue;
        uint64_t d = event_t - traj[i].t;
        if (d >= 128 && d <= RS_MAX_REWIND_DIST) {
            double err = fabs((double)d - 192.0);
            if (err < best_err) { best_err = err; best = i; }
        }
    }
    if (best >= 0) chosen[n_chosen++] = best;

    // Fallback for short episodes: closest snapshot to 64 within [8, RS_MAX_REWIND_DIST]
    if (n_chosen == 0) {
        best = -1; best_err = INFINITY;
        for (int i = 0; i < traj_len; i++) {
            if (!traj[i].snap || event_t <= traj[i].t) continue;
            uint64_t d = event_t - traj[i].t;
            if (d >= 8 && d <= RS_MAX_REWIND_DIST) {
                double err = fabs(log((double)d / 64.0));
                if (err < best_err) { best_err = err; best = i; }
            }
        }
        if (best >= 0) chosen[n_chosen++] = best;
    }

    // Sort descending by dist (earliest at index 0, closest at index n_chosen - 1)
    for (int a = 0; a < n_chosen; a++) {
        for (int b = a + 1; b < n_chosen; b++) {
            uint64_t da = event_t - traj[chosen[a]].t;
            uint64_t db = event_t - traj[chosen[b]].t;
            if (db > da) {
                int tmp = chosen[a]; chosen[a] = chosen[b]; chosen[b] = tmp;
            }
        }
    }
    for (int i = 0; i < n_chosen; i++) {
        out_snaps[i] = traj[chosen[i]].snap;
        out_dists[i] = event_t - traj[chosen[i]].t;
    }
    return n_chosen;
}

static void rs_recount_active_locked(RsSchool* rs) {
    int ac = 0;
    for (int j = 0; j < RS_MAX_CLUSTERS; j++) {
        RsCluster* cl = &rs->clusters[j];
        if (!cl->used) continue;
        int cnt = 0;
        for (int k = 0; k < RS_CHAINS_PER_CLUSTER; k++) {
            if (cl->chains[k].state == RS_CHAIN_ACTIVE) cnt++;
        }
        cl->active_chains = cnt;
        if (cnt > 0) ac++;
    }
    rs->active_clusters = ac;
}

// Record a normal-game failure. Computes signature OUTSIDE lock, updates m_j across ALL
// clusters (including duplicates), and reservoir-samples up to 8 chains per cluster.
static void rs_record_failure(RsSchool* rs, const RsObsRing* ring,
        const RsTrajItem* traj, int traj_len, uint64_t event_t,
        double unshaped_return, int term_policy_action, unsigned int* rng) {
    if (!rs) return;
    void* sel_snaps[RS_MAX_STAGES];
    uint64_t sel_dists[RS_MAX_STAGES];
    int n_snaps = rs_select_rewind_snaps(traj, traj_len, event_t, sel_snaps, sel_dists);
    if (n_snaps <= 0) return;

    // Initial cursor closest in log-space to 64 decisions before failure
    int init_cur = n_snaps - 1;
    double best_log_err = INFINITY;
    for (int i = 0; i < n_snaps; i++) {
        double err = fabs(log((double)sel_dists[i] / 64.0));
        if (err < best_log_err) {
            best_log_err = err;
            init_cur = i;
        }
    }

    // Snapshot quantiles quickly so rs_compute_sig runs entirely outside rs->lock
    double q10_snap, q90_snap;
    int nc_snap;
    pthread_mutex_lock(&rs->lock);
    q10_snap = rs->q10;
    q90_snap = rs->q90;
    nc_snap = rs->norm_count;
    pthread_mutex_unlock(&rs->lock);

    double span = q90_snap - q10_snap;
    double norm_prog = (span > 1e-6 && nc_snap >= 32)
        ? (unshaped_return - q10_snap) / (span + 1e-6) : 0.5;
    // Graded failure cost c_i with 0.10 floor so high-score late failures (e.g. boss > Q90)
    // retain positive mass relative to early deaths, and 1.0 for binary/cold-start tasks.
    double ci = (span > 1e-6 && nc_snap >= 32)
        ? rs_clamp((q90_snap - unshaped_return) / (span + 1e-6), 0.10, 1.0)
        : 1.0;

    uint64_t sig = rs_compute_sig(ring, &rs->proj, norm_prog, term_policy_action);

    void* retained[RS_MAX_STAGES];
    for (int i = 0; i < n_snaps; i++) retained[i] = rs->retain_fn(sel_snaps[i]);

    void* to_release[RS_CHAINS_PER_CLUSTER * RS_MAX_STAGES + RS_MAX_STAGES];
    int rel_n = 0;

    pthread_mutex_lock(&rs->lock);
    int best_j = -1, best_ham = RS_SIMHASH_BITS + 1;
    int empty_j = -1;
    int evict_inactive_j = -1; double evict_inactive_score = INFINITY;
    int evict_any_j = -1; double evict_any_score = INFINITY;
    for (int j = 0; j < RS_MAX_CLUSTERS; j++) {
        RsCluster* cl = &rs->clusters[j];
        if (!cl->used) {
            if (empty_j < 0) empty_j = j;
            continue;
        }
        int ham = rs_popcount64(sig ^ cl->centroid_sig);
        if (ham < best_ham) {
            best_ham = ham;
            best_j = j;
        }
        double stale_age = (double)(rs->normal_decisions - cl->last_fail_step);
        double keep_score = cl->mass - 1e-9 * stale_age;
        if (cl->active_chains == 0 && keep_score < evict_inactive_score) {
            evict_inactive_score = keep_score;
            evict_inactive_j = j;
        }
        if (keep_score < evict_any_score) {
            evict_any_score = keep_score;
            evict_any_j = j;
        }
    }

    int target_j = -1;
    if (best_j >= 0 && best_ham <= RS_HAMMING_THRESH) {
        target_j = best_j;
    } else if (empty_j >= 0) {
        target_j = empty_j;
        memset(&rs->clusters[target_j], 0, sizeof(RsCluster));
        rs->clusters[target_j].used = 1;
        rs->clusters[target_j].gen = ++rs->next_cluster_gen;
        rs->clusters[target_j].centroid_sig = sig;
        rs->clusters_created++;
    } else {
        target_j = evict_inactive_j >= 0 ? evict_inactive_j : evict_any_j;
        RsCluster* ev = &rs->clusters[target_j];
        for (int k = 0; k < RS_CHAINS_PER_CLUSTER; k++) {
            for (int s = 0; s < ev->chains[k].len; s++) {
                if (ev->chains[k].snaps[s]) {
                    to_release[rel_n++] = ev->chains[k].snaps[s];
                    ev->chains[k].snaps[s] = NULL;
                }
            }
        }
        memset(ev, 0, sizeof(RsCluster));
        ev->used = 1;
        ev->gen = ++rs->next_cluster_gen;
        ev->centroid_sig = sig;
        rs->clusters_evicted++;
    }

    // Update absolute failure-burden EMA m_k across ALL clusters
    uint64_t ne = rs->norm_eps > 0 ? rs->norm_eps : (rs->failures_recorded + 1);
    double am = ne < 500 ? (1.0 / (double)ne) : 0.002;
    for (int k = 0; k < RS_MAX_CLUSTERS; k++) {
        if (!rs->clusters[k].used) continue;
        double obs_m = (k == target_j) ? ci : 0.0;
        rs->clusters[k].mass += am * (obs_m - rs->clusters[k].mass);
    }
    rs->failures_recorded++;

    RsCluster* cl = &rs->clusters[target_j];
    cl->last_fail_step = rs->normal_decisions;

    // Near-duplicate suppression (preserving dup_seen & protecting partially trained chains) + reservoir
    int slot = -1;
    uint32_t carry_dup = 0;
    int dup_slot = -1;
    for (int k = 0; k < RS_CHAINS_PER_CLUSTER; k++) {
        if (cl->chains[k].state == RS_CHAIN_ACTIVE
                && rs_popcount64(sig ^ cl->chains[k].sig) <= RS_DUP_HAMMING) {
            dup_slot = k;
            break;
        }
    }
    if (dup_slot >= 0) {
        RsChain* dc = &cl->chains[dup_slot];
        uint32_t seen = ++dc->dup_seen;
        // Protect partially trained chains from rapid duplicate churn; preserve population count.
        int partially_trained = (dc->att >= 4 || dc->cur_idx < dc->len - 1);
        if ((!partially_trained || seen >= 32u) && ((uint32_t)rand_r(rng) % (seen + 1u) == 0u)) {
            slot = dup_slot;
            carry_dup = seen;
        }
    } else {
        for (int k = 0; k < RS_CHAINS_PER_CLUSTER; k++) {
            if (cl->chains[k].state != RS_CHAIN_ACTIVE) {
                slot = k;
                break;
            }
        }
        cl->chains_seen++;
        if (slot < 0) {
            uint64_t draw = ((uint64_t)rand_r(rng) ^ ((uint64_t)rand_r(rng) << 15)) % cl->chains_seen;
            if (draw < RS_CHAINS_PER_CLUSTER) {
                slot = (int)draw;
            }
        }
    }

    int inserted = 0;
    if (slot >= 0) {
        RsChain* ch = &cl->chains[slot];
        for (int s = 0; s < ch->len; s++) {
            if (ch->snaps[s]) {
                to_release[rel_n++] = ch->snaps[s];
                ch->snaps[s] = NULL;
            }
        }
        ch->version = ++rs->next_chain_ver;
        ch->state = RS_CHAIN_ACTIVE;
        ch->sig = sig;
        ch->dup_seen = carry_dup;
        ch->len = n_snaps;
        ch->cur_idx = init_cur;
        ch->fail_progress = unshaped_return;
        ch->att = 0;
        ch->win = 0;
        for (int i = 0; i < n_snaps; i++) {
            ch->snaps[i] = retained[i];
            ch->dist[i] = sel_dists[i];
        }
        inserted = 1;
        rs_recount_active_locked(rs);
        if (!rs->target_init && rs->active_clusters > 0) {
            if (rs->share >= 0.0) {
                rs->target = rs->share;
            } else if (rs->s_max > 0.0) {
                rs->target = fmin(rs->s_max, 0.01);
            }
            rs->target_init = 1;
        }
    }
    pthread_mutex_unlock(&rs->lock);

    if (!inserted) {
        for (int i = 0; i < n_snaps; i++) to_release[rel_n++] = retained[i];
    }
    for (int i = 0; i < rel_n; i++) rs->release_fn(to_release[i]);
}

// Charge actual normal and practice decisions per buffer into the fractional deficit accumulator.
static void rs_step_budget(RsSchool* rs, int buf_idx, int n_normal, int n_practice) {
    if (!rs || buf_idx < 0 || buf_idx >= rs->buffers) return;
    pthread_mutex_lock(&rs->lock);
    rs->played[0] += (uint64_t)n_normal;
    rs->played[1] += (uint64_t)n_practice;
    rs->normal_decisions += (uint64_t)n_normal;
    rs->practice_decisions += (uint64_t)n_practice;

    RsBufSlots* sl = &rs->buf_slots[buf_idx];
    if (rs->active_clusters <= 0 || rs->target <= 0.0) {
        sl->deficit = 0.0;
    } else {
        double tot = (double)(n_normal + n_practice);
        sl->deficit += rs->target * tot - (double)n_practice;
        double cap = fmax(4096.0, 16.0 * (double)sl->size * fmax(rs->target, 0.05));
        if (sl->deficit > cap) { sl->deficit = cap; sl->deficit_sat++; }
        if (sl->deficit < -cap) { sl->deficit = -cap; sl->deficit_sat++; }
    }
    pthread_mutex_unlock(&rs->lock);
}

// Attempt to reserve a bounded failure-rewind practice trial for buffer buf_idx.
// Returns 1 and fills *out (with a caller-owned retained snapshot) if admitted, else 0.
static int rs_reserve(RsSchool* rs, int buf_idx, unsigned int* rng, RsReservation* out) {
    if (!rs || buf_idx < 0 || buf_idx >= rs->buffers || !out) return 0;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&rs->lock);
    RsBufSlots* sl = &rs->buf_slots[buf_idx];
    if (rs->active_clusters <= 0 || rs->target <= 0.0 || sl->deficit <= 0.0) {
        pthread_mutex_unlock(&rs->lock);
        return 0;
    }
    int max_conc = (int)ceil((double)sl->size * rs->target * 2.0);
    if (max_conc < 1) max_conc = 1;
    if (max_conc > sl->size) max_conc = sl->size;
    if (sl->active >= max_conc) {
        pthread_mutex_unlock(&rs->lock);
        return 0;
    }

    // 10% probe by m_j, 90% by m_j * A_j (fallback to probe if sum(m_j * A_j) == 0)
    double sum_prog = 0.0, sum_mass = 0.0;
    int active_ids[RS_MAX_CLUSTERS];
    int n_act = 0;
    for (int j = 0; j < RS_MAX_CLUSTERS; j++) {
        RsCluster* cl = &rs->clusters[j];
        if (!cl->used || cl->active_chains <= 0) continue;
        active_ids[n_act++] = j;
        sum_mass += cl->mass;
        sum_prog += cl->mass * cl->A_eff;
    }
    if (n_act == 0) {
        pthread_mutex_unlock(&rs->lock);
        return 0;
    }

    double u_mode = (double)rand_r(rng) / ((double)RAND_MAX + 1.0);
    int use_progress = (sum_prog > 1e-12 && u_mode >= 0.10);
    int chosen_j = active_ids[0];
    if (use_progress) {
        double r = ((double)rand_r(rng) / ((double)RAND_MAX + 1.0)) * sum_prog;
        double acc = 0.0;
        for (int i = 0; i < n_act; i++) {
            int j = active_ids[i];
            acc += rs->clusters[j].mass * rs->clusters[j].A_eff;
            chosen_j = j;
            if (acc >= r) break;
        }
        rs->starts_progress++;
    } else if (sum_mass > 1e-12) {
        double r = ((double)rand_r(rng) / ((double)RAND_MAX + 1.0)) * sum_mass;
        double acc = 0.0;
        for (int i = 0; i < n_act; i++) {
            int j = active_ids[i];
            acc += rs->clusters[j].mass;
            chosen_j = j;
            if (acc >= r) break;
        }
        rs->starts_probe++;
    } else {
        chosen_j = active_ids[rand_r(rng) % n_act];
        rs->starts_probe++;
    }

    RsCluster* cl = &rs->clusters[chosen_j];
    // When selecting by learning progress, select the useful distance band first,
    // then sample uniformly among active chains in that band.
    int chosen_band = -1;
    if (use_progress) {
        double bw[RS_NUM_BANDS] = {0.0, 0.0, 0.0};
        double btot = 0.0;
        for (int k = 0; k < RS_CHAINS_PER_CLUSTER; k++) {
            RsChain* c = &cl->chains[k];
            if (c->state == RS_CHAIN_ACTIVE && c->len > 0) {
                int db = rs_dist_band(c->dist[c->cur_idx]);
                bw[db] += cl->A_band_eff[db];
            }
        }
        btot = bw[0] + bw[1] + bw[2];
        if (btot > 1e-12) {
            double r = ((double)rand_r(rng) / ((double)RAND_MAX + 1.0)) * btot;
            double acc = 0.0;
            for (int db = 0; db < RS_NUM_BANDS; db++) {
                if (bw[db] <= 0.0) continue;
                acc += bw[db];
                chosen_band = db;
                if (acc >= r) break;
            }
        }
    }

    int cand[RS_CHAINS_PER_CLUSTER];
    int nc = 0;
    for (int k = 0; k < RS_CHAINS_PER_CLUSTER; k++) {
        RsChain* c = &cl->chains[k];
        if (c->state == RS_CHAIN_ACTIVE && c->len > 0) {
            if (chosen_band < 0 || rs_dist_band(c->dist[c->cur_idx]) == chosen_band) {
                cand[nc++] = k;
            }
        }
    }
    if (nc == 0) {
        for (int k = 0; k < RS_CHAINS_PER_CLUSTER; k++) {
            if (cl->chains[k].state == RS_CHAIN_ACTIVE && cl->chains[k].len > 0) {
                cand[nc++] = k;
            }
        }
    }
    if (nc == 0) {
        pthread_mutex_unlock(&rs->lock);
        return 0;
    }
    int k = cand[rand_r(rng) % nc];
    RsChain* ch = &cl->chains[k];
    int cur = ch->cur_idx;
    if (cur < 0 || cur >= ch->len || !ch->snaps[cur]) {
        pthread_mutex_unlock(&rs->lock);
        return 0;
    }

    out->snap = rs->retain_fn(ch->snaps[cur]);
    out->cluster_id = chosen_j;
    out->cluster_gen = cl->gen;
    out->chain_idx = k;
    out->cur_idx = cur;
    out->version = ch->version;
    out->dist = ch->dist[cur];
    out->horizon = ch->dist[cur] * 2ULL;
    if (out->horizon < 16ULL) out->horizon = 16ULL;
    if (out->horizon > RS_MAX_HORIZON) out->horizon = RS_MAX_HORIZON;
    out->fail_progress = ch->fail_progress;

    sl->active++;
    pthread_mutex_unlock(&rs->lock);
    return 1;
}

static void rs_release_slot(RsSchool* rs, int buf_idx) {
    if (!rs || buf_idx < 0 || buf_idx >= rs->buffers) return;
    pthread_mutex_lock(&rs->lock);
    assert(rs->buf_slots[buf_idx].active > 0);
    rs->buf_slots[buf_idx].active--;
    pthread_mutex_unlock(&rs->lock);
}

// Record bounded rewind outcome with strict cluster generation & chain version validation,
// noise-corrected comparable-distance learning progress (1.645 * SE margin), and
// automatic graduation / earlier-snapshot backstep / retirement rules.
static void rs_record_outcome(RsSchool* rs, int cluster_id, uint64_t cluster_gen,
        int chain_idx, int cur_idx, uint64_t version, uint64_t dist,
        uint64_t duration_steps, int win) {
    if (!rs || cluster_id < 0 || cluster_id >= RS_MAX_CLUSTERS
            || chain_idx < 0 || chain_idx >= RS_CHAINS_PER_CLUSTER) return;

    void* to_release[RS_MAX_STAGES];
    int rel_n = 0;
    int db = rs_dist_band(dist);

    pthread_mutex_lock(&rs->lock);
    rs->total_att++;
    rs->total_win += (win ? 1ULL : 0ULL);
    rs->band_att[db]++;
    rs->band_win[db] += (win ? 1ULL : 0ULL);
    rs->prac_dur_sum += (double)duration_steps;
    rs->prac_dur_n++;

    RsCluster* cl = &rs->clusters[cluster_id];
    if (!cl->used || cl->gen != cluster_gen) {
        rs->stale_outcomes++;
        pthread_mutex_unlock(&rs->lock);
        return;
    }

    // Update per-band two-window learning progress ONLY for valid matching cluster generation.
    // Apply 1.645 * SE binomial confidence margin so a stationary policy decays cleanly to 1%.
    cl->cur_att[db]++;
    cl->cur_win[db] += (win ? 1u : 0u);
    if (cl->cur_att[db] >= RS_WINDOW_N) {
        if (cl->prev_att[db] >= RS_WINDOW_N) {
            double p_minus = (double)cl->prev_win[db] / (double)cl->prev_att[db];
            double p_plus = (double)cl->cur_win[db] / (double)cl->cur_att[db];
            double p_pool = ((double)cl->prev_win[db] + (double)cl->cur_win[db] + 1.0)
                / ((double)cl->prev_att[db] + (double)cl->cur_att[db] + 2.0);
            double se = sqrt(2.0 * p_pool * (1.0 - p_pool) / (double)RS_WINDOW_N);
            double gain = p_plus - p_minus;
            double L = rs_clamp((gain - 1.645 * se) / 0.15, 0.0, 1.0);
            double U = 4.0 * p_plus * (1.0 - p_plus);
            cl->A_band[db] = L * U;
            cl->A_time[db] = rs->normal_decisions;
            cl->has_A[db] = 1;
        }
        cl->prev_att[db] = cl->cur_att[db];
        cl->prev_win[db] = cl->cur_win[db];
        cl->cur_att[db] = 0;
        cl->cur_win[db] = 0;
    }

    RsChain* ch = &cl->chains[chain_idx];
    if (ch->state == RS_CHAIN_ACTIVE && ch->version == version && ch->cur_idx == cur_idx) {
        ch->att++;
        ch->win += (win ? 1u : 0u);
        if (ch->att >= 8 && ch->win * 2u >= ch->att) {
            if (ch->cur_idx > 0) {
                ch->cur_idx--;
                ch->version = ++rs->next_chain_ver;
                ch->att = 0;
                ch->win = 0;
                rs->backsteps++;
            } else {
                ch->state = RS_CHAIN_GRADUATED;
                ch->version = ++rs->next_chain_ver;
                for (int s = 0; s < ch->len; s++) {
                    if (ch->snaps[s]) {
                        to_release[rel_n++] = ch->snaps[s];
                        ch->snaps[s] = NULL;
                    }
                }
                ch->len = 0;
                rs->graduated++;
                rs_recount_active_locked(rs);
            }
        } else if (ch->att >= 16 && ch->win == 0 && ch->cur_idx > 0) {
            ch->cur_idx--;
            ch->version = ++rs->next_chain_ver;
            ch->att = 0;
            ch->win = 0;
            rs->early_backsteps++;
        } else if ((ch->cur_idx == 0 && ch->att >= 32 && ch->win * 20u < ch->att)
                || ch->att >= 64) {
            ch->state = RS_CHAIN_RETIRED;
            ch->version = ++rs->next_chain_ver;
            for (int s = 0; s < ch->len; s++) {
                if (ch->snaps[s]) {
                    to_release[rel_n++] = ch->snaps[s];
                    ch->snaps[s] = NULL;
                }
            }
            ch->len = 0;
            rs->retired++;
            rs_recount_active_locked(rs);
        }
    } else {
        rs->stale_outcomes++;
    }
    pthread_mutex_unlock(&rs->lock);

    for (int i = 0; i < rel_n; i++) rs->release_fn(to_release[i]);
}

// Periodic controller refresh (once per ~1M decisions):
//   - Recompute Q10/Q90 and normal-game regression R
//   - Decay stale A_j estimates (10M normal-decision half-life)
//   - Active-band weighted average A_eff (zero if no active band has evidence — keep probing)
//   - Update s* = min(s_max, 0.01 + (s_max - 0.01) * P + 0.03 * R), s <- 0.8*s + 0.2*s*
static void rs_refresh(RsSchool* rs, double* out_target, double* out_step_share, uint64_t* out_refreshes) {
    if (!rs) return;
    pthread_mutex_lock(&rs->lock);
    uint64_t norm = rs->played[0], prac = rs->played[1];
    rs->played[0] = rs->played[1] = 0;
    if (norm + prac > 0) {
        rs->step_share = (double)prac / (double)(norm + prac);
    }

    rs_recompute_quantiles_locked(rs);
    rs_recount_active_locked(rs);

    double mass_sum = 0.0, mass_A_sum = 0.0;
    for (int j = 0; j < RS_MAX_CLUSTERS; j++) {
        RsCluster* cl = &rs->clusters[j];
        cl->A_eff = 0.0;
        for (int db = 0; db < RS_NUM_BANDS; db++) cl->A_band_eff[db] = 0.0;
        if (!cl->used || cl->active_chains <= 0) continue;

        int active_cnt[RS_NUM_BANDS] = {0, 0, 0};
        for (int k = 0; k < RS_CHAINS_PER_CLUSTER; k++) {
            RsChain* ch = &cl->chains[k];
            if (ch->state == RS_CHAIN_ACTIVE && ch->len > 0) {
                active_cnt[rs_dist_band(ch->dist[ch->cur_idx])]++;
            }
        }
        double w_sum = 0.0, w_A = 0.0;
        for (int db = 0; db < RS_NUM_BANDS; db++) {
            if (active_cnt[db] <= 0 || !cl->has_A[db]) continue;
            double age = (double)(rs->normal_decisions >= cl->A_time[db]
                ? (rs->normal_decisions - cl->A_time[db]) : 0ULL);
            double decayed = cl->A_band[db] * pow(0.5, age / 10e6);
            cl->A_band_eff[db] = decayed;
            w_sum += (double)active_cnt[db];
            w_A += (double)active_cnt[db] * decayed;
        }
        // Active-band weighted average (0 when no active band has evidence; no max() upward bias!)
        cl->A_eff = w_sum > 0.0 ? (w_A / w_sum) : 0.0;
        mass_sum += cl->mass;
        mass_A_sum += cl->mass * cl->A_eff;
    }

    double P = mass_sum > 1e-12 ? (mass_A_sum / (mass_sum + 1e-12)) : 0.0;
    double R = 0.0;
    if (rs->norm_count >= 128 && rs->mu_slow > rs->mu_fast) {
        double denom = 0.1 * fmax(rs->q90 - rs->q10, 1e-3) + 1e-6;
        R = rs_clamp((rs->mu_slow - rs->mu_fast) / denom, 0.0, 1.0);
    }
    rs->progress_P = P;
    rs->regress_R = R;

    if (rs->share >= 0.0) {
        rs->target = rs->active_clusters > 0 ? rs->share : 0.0;
        rs->target_init = rs->active_clusters > 0;
    } else if (rs->s_max <= 0.0 || rs->active_clusters <= 0) {
        rs->target = 0.0;
        rs->target_init = 0;
    } else {
        double s_floor = fmin(rs->s_max, 0.01);
        double s_star = fmin(rs->s_max, s_floor + (rs->s_max - s_floor) * P + 0.03 * R);
        if (!rs->target_init) {
            rs->target = s_star;
            rs->target_init = 1;
        } else {
            rs->target = 0.8 * rs->target + 0.2 * s_star;
        }
    }
    rs->refreshes++;

    if (out_target) *out_target = rs->target;
    if (out_step_share) *out_step_share = rs->step_share;
    if (out_refreshes) *out_refreshes = rs->refreshes;

    if (rs->refreshes % 64 == 0) {
        int active_tot = 0;
        uint64_t def_sat = 0;
        for (int i = 0; i < rs->buffers; i++) {
            active_tot += rs->buf_slots[i].active;
            def_sat += rs->buf_slots[i].deficit_sat;
        }
        double mean_dur = rs->prac_dur_n > 0 ? (rs->prac_dur_sum / (double)rs->prac_dur_n) : 0.0;
        fprintf(stderr,
            "[rewind/school] refresh=%llu norm=%llu prac=%llu | "
            "clusters=%d created=%llu evicted=%llu | P=%.4f R=%.4f target=%.4f step_share=%.4f active=%d dur=%.1f defsat=%llu | "
            "att=%llu win=%llu stale=%llu (b0=%llu/%llu b1=%llu/%llu b2=%llu/%llu) | "
            "grad=%llu ret=%llu back=%llu eback=%llu | norm_mu=%.2f/%.2f q10=%.1f q90=%.1f\n",
            (unsigned long long)rs->refreshes,
            (unsigned long long)rs->normal_decisions,
            (unsigned long long)rs->practice_decisions,
            rs->active_clusters,
            (unsigned long long)rs->clusters_created,
            (unsigned long long)rs->clusters_evicted,
            rs->progress_P, rs->regress_R, rs->target, rs->step_share, active_tot, mean_dur,
            (unsigned long long)def_sat,
            (unsigned long long)rs->total_att, (unsigned long long)rs->total_win,
            (unsigned long long)rs->stale_outcomes,
            (unsigned long long)rs->band_win[0], (unsigned long long)rs->band_att[0],
            (unsigned long long)rs->band_win[1], (unsigned long long)rs->band_att[1],
            (unsigned long long)rs->band_win[2], (unsigned long long)rs->band_att[2],
            (unsigned long long)rs->graduated, (unsigned long long)rs->retired,
            (unsigned long long)rs->backsteps, (unsigned long long)rs->early_backsteps,
            rs->mu_fast, rs->mu_slow, rs->q10, rs->q90);
    }
    pthread_mutex_unlock(&rs->lock);
}

#endif // PUFFER_REWIND_SCHOOL_H
