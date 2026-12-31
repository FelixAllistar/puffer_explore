// Puffer Civilization (ocean/civ) — Blood CPU staticlib shim for PufferLib 5.0 (Astra-audited).
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "raylib.h"
typedef unsigned char obs_t;
#include "pufferenv.h"
#include "blood_civ_ffi.h"
typedef civ_CivWorld CivWorld;

#define CIV_AGENTS 16
#define OBS_SIZE 576
#define NUM_ATNS 1
#define ACT_SIZES {64}
#define CIV_LOG_LEN 16

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float n;
    float barter_vol;
    float gift_vol;
    float pvp_kills;
    float starve_deaths;
    float protections;
    float births;
    float camps_built;
    float recruits;
    float wealth_gini;
    float name_entropy;
    float tick_samples;
};

struct Env {
    Log log;
    Agent agents[CIV_AGENTS];
    int num_agents;
    int tag;
    int boundary_reached;
    unsigned int rng;
    int world_idx;
    CivWorld* world_pool;
    int owns_pool;
};

static inline void ensure_civ_blood_thread(void) {
    static __thread int entered = 0;
    if (__builtin_expect(!entered, 0)) {
        int32_t rc = blood_thread_enter();
        assert(rc == 0 && "blood_thread_enter failed");
        entered = 1;
    }
}

static inline void check_civ_blood_trap(const char* where) {
    int32_t code = blood_last_trap_code();
    if (__builtin_expect(code != 0, 0)) {
        const char* msg = blood_last_trap_msg();
        fprintf(stderr, "FATAL: Blood trap in %s (code=%d): %s\n",
            where, code, msg ? msg : "(none)");
        abort();
    }
}

static inline void civ_accum_log(Log* dst, const float* agg) {
    dst->perf += agg[0];
    dst->score += agg[1];
    dst->episode_return += agg[2];
    dst->episode_length += agg[3];
    dst->n += agg[4];
    dst->barter_vol += agg[5];
    dst->gift_vol += agg[6];
    dst->pvp_kills += agg[7];
    dst->starve_deaths += agg[8];
    dst->protections += agg[9];
    dst->births += agg[10];
    dst->camps_built += agg[11];
    dst->recruits += agg[12];
    dst->wealth_gini += agg[13];
    dst->name_entropy += agg[14];
    dst->tick_samples += agg[15];
}

void puf_init(Env* env, Dict* kwargs) {
    if (kwargs) {
        DictItem* item = dict_find(kwargs, "num_agents");
        if (item) {
            assert((int)item->value == CIV_AGENTS && "civ requires env.num_agents == 16");
        }
    }
    env->num_agents = CIV_AGENTS;
    for (int s = 0; s < CIV_AGENTS; s++) {
        env->agents[s].policy = 0;
        env->agents[s].action_mask = NULL;
    }
    memset(&env->log, 0, sizeof(Log));
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "n", log->n);
    dict_set(out, "barter_vol", log->barter_vol);
    dict_set(out, "gift_vol", log->gift_vol);
    dict_set(out, "pvp_kills", log->pvp_kills);
    dict_set(out, "starve_deaths", log->starve_deaths);
    dict_set(out, "protections", log->protections);
    dict_set(out, "births", log->births);
    dict_set(out, "camps_built", log->camps_built);
    dict_set(out, "recruits", log->recruits);
    float gini = log->tick_samples > 0.0f ? log->wealth_gini / log->tick_samples : 0.0f;
    float ent = log->tick_samples > 0.0f ? log->name_entropy / log->tick_samples : 0.0f;
    dict_set(out, "wealth_gini", gini);
    dict_set(out, "name_entropy", ent);
}

void puf_close(Env* env) {
    if (env->owns_pool && env->world_pool) {
        free(env->world_pool);
        env->world_pool = NULL;
        env->owns_pool = 0;
    }
}

void puf_reset(Env* env) {
    ensure_civ_blood_thread();
    if (!env->world_pool) {
        env->world_pool = (CivWorld*)calloc(1, sizeof(CivWorld));
        assert(env->world_pool != NULL);
        env->world_idx = 0;
        env->owns_pool = 1;
    }
    CivWorld* w = &env->world_pool[env->world_idx];
    memset(w, 0, sizeof(CivWorld));
    w->seed = env->rng ? env->rng : (uint32_t)(env->world_idx + 1) * 2654435761u;
    uint8_t obs_tmp[CIV_AGENTS * OBS_SIZE];
    uint8_t mask_tmp[CIV_AGENTS * 64];
    bp_civ_reset_batch(w, 1, obs_tmp, sizeof(obs_tmp), mask_tmp, sizeof(mask_tmp));
    check_civ_blood_trap("bp_civ_reset_batch(single)");
    for (int s = 0; s < CIV_AGENTS; s++) {
        if (env->agents[s].observations) {
            memcpy(env->agents[s].observations, obs_tmp + s * OBS_SIZE, OBS_SIZE);
        }
        if (env->agents[s].action_mask) {
            memcpy(env->agents[s].action_mask, mask_tmp + s * 64, 64);
        }
    }
}

void puf_step(Env* env) {
    ensure_civ_blood_thread();
    CivWorld* w = &env->world_pool[env->world_idx];
    float acts[CIV_AGENTS];
    float rews[CIV_AGENTS];
    float terms[CIV_AGENTS];
    float log_agg[CIV_LOG_LEN] = {0};
    uint8_t obs_tmp[CIV_AGENTS * OBS_SIZE];
    uint8_t mask_tmp[CIV_AGENTS * 64];
    for (int s = 0; s < CIV_AGENTS; s++) {
        acts[s] = env->agents[s].actions ? env->agents[s].actions[0] : 0.0f;
    }
    bp_civ_step_batch(w, 1, acts, CIV_AGENTS, obs_tmp, sizeof(obs_tmp),
        rews, CIV_AGENTS, terms, CIV_AGENTS, mask_tmp, sizeof(mask_tmp),
        log_agg, CIV_LOG_LEN);
    check_civ_blood_trap("bp_civ_step_batch(single)");
    for (int s = 0; s < CIV_AGENTS; s++) {
        if (env->agents[s].observations) {
            memcpy(env->agents[s].observations, obs_tmp + s * OBS_SIZE, OBS_SIZE);
        }
        if (env->agents[s].action_mask) {
            memcpy(env->agents[s].action_mask, mask_tmp + s * 64, 64);
        }
        if (env->agents[s].rewards) {
            env->agents[s].rewards[0] = rews[s];
        }
        if (env->agents[s].terminals) {
            env->agents[s].terminals[0] = terms[s];
        }
    }
    civ_accum_log(&env->log, log_agg);
}

void puf_render(Env* env) {
    (void)env;
}

static unsigned int g_civ_vec_salt = 1;

#define MY_VEC_INIT
static inline Env* my_vec_init(int* num_envs_out, int* env_starts,
        int* env_counts, Dict* vk, Dict* ek) {
    int total_agents = (int)dict_get(vk, "total_agents");
    int num_buffers = (int)dict_get(vk, "num_buffers");
    int num_policies = (int)dict_get(vk, "num_policies");
    assert(num_buffers > 0 && total_agents > 0 && "civ requires positive total_agents and num_buffers");
    assert(total_agents % num_buffers == 0 && "civ requires total_agents % num_buffers == 0");
    assert(num_policies == 1 && "civ currently requires num_policies == 1");
    int apb = total_agents / num_buffers;
    assert(total_agents % CIV_AGENTS == 0 && "civ requires total_agents % 16 == 0");
    assert(apb % CIV_AGENTS == 0 && "civ requires agents_per_buf % 16 == 0");
    int num_envs = total_agents / CIV_AGENTS;
    int envs_per_buf = apb / CIV_AGENTS;
    Env* envs = (Env*)calloc((size_t)num_envs, sizeof(Env));
    CivWorld* pool = (CivWorld*)calloc((size_t)num_envs, sizeof(CivWorld));
    assert(envs != NULL && pool != NULL && "civ allocation failed");
    unsigned int salt = __atomic_fetch_add(&g_civ_vec_salt, 1u, __ATOMIC_RELAXED);
    for (int i = 0; i < num_envs; i++) {
        envs[i].rng = ((unsigned int)(i + 1) * 2654435761u) ^ (salt * 0x9e3779b9u);
        envs[i].world_idx = i;
        envs[i].world_pool = pool;
        envs[i].owns_pool = (i == 0) ? 1 : 0;
        puf_init(&envs[i], ek);
    }
    for (int b = 0; b < num_buffers; b++) {
        env_starts[b] = b * envs_per_buf;
        env_counts[b] = envs_per_buf;
    }
    *num_envs_out = num_envs;
    return envs;
}

#define MY_VEC_CLOSE
static inline void my_vec_close(Env* envs) {
    free(envs);
}

static inline void civ_blood_reset_batch(
        Env* envs, int num_worlds, obs_t* observations, unsigned char* action_mask) {
    ensure_civ_blood_thread();
    CivWorld* pool = envs[0].world_pool;
    assert(pool != NULL);
    for (int i = 0; i < num_worlds; i++) {
        memset(&pool[i], 0, sizeof(CivWorld));
        pool[i].seed = envs[i].rng ? envs[i].rng : (uint32_t)(i + 1) * 2654435761u;
    }
    bp_civ_reset_batch(
        pool, (size_t)num_worlds,
        (uint8_t*)observations, (size_t)num_worlds * CIV_AGENTS * OBS_SIZE,
        (uint8_t*)action_mask, (size_t)num_worlds * CIV_AGENTS * 64);
    check_civ_blood_trap("bp_civ_reset_batch");
}

static inline void civ_blood_step_batch_omp(
        Env* envs, obs_t* observations, float* actions, float* rewards,
        float* terminals, unsigned char* action_mask,
        int env_start, int env_count, int num_workers, int num_policies) {
    assert(num_policies == 1 && "civ batched step requires single policy per world initially");
    CivWorld* pool = envs[0].world_pool;
    assert(pool != NULL);
    #ifdef _OPENMP
    #pragma omp parallel num_threads(num_workers)
    #endif
    {
        ensure_civ_blood_thread();
        #ifdef _OPENMP
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        #else
        (void)num_workers;
        int tid = 0;
        int nth = 1;
        #endif
        int lo = env_start + (env_count * tid) / nth;
        int hi = env_start + (env_count * (tid + 1)) / nth;
        size_t chunk = (hi > lo) ? (size_t)(hi - lo) : 0;
        if (chunk > 0) {
            size_t a0 = (size_t)lo * CIV_AGENTS;
            size_t na = chunk * CIV_AGENTS;
            float log_agg[CIV_LOG_LEN] = {0};
            bp_civ_step_batch(
                &pool[lo], chunk,
                &actions[a0], na,
                (uint8_t*)&observations[a0 * OBS_SIZE], na * OBS_SIZE,
                &rewards[a0], na,
                &terminals[a0], na,
                (uint8_t*)&action_mask[a0 * 64], na * 64,
                log_agg, CIV_LOG_LEN);
            check_civ_blood_trap("bp_civ_step_batch");
            if (log_agg[4] > 0.0f) {
                civ_accum_log(&envs[lo].log, log_agg);
            }
        }
    }
}

#define PUF_CPU_RESET_BATCH(vec) \
    civ_blood_reset_batch((vec)->envs, (vec)->size, (vec)->observations, (vec)->action_mask)

#define PUF_CPU_STEP_BATCH(vec, env_start, env_count, agent_start, apb) do { \
    (void)(agent_start); (void)(apb); \
    civ_blood_step_batch_omp( \
        (vec)->envs, (vec)->observations, (vec)->actions, (vec)->rewards, \
        (vec)->terminals, (vec)->action_mask, \
        (env_start), (env_count), (vec)->num_workers, (vec)->num_policies); \
} while (0)
