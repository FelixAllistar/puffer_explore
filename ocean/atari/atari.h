#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned char obs_t;
#include "pufferenv.h"
#include "atari_bridge.h"

#define ATARI_H 84
#define ATARI_W 84
#define ATARI_STACK 4
#define OBS_SIZE (ATARI_STACK * ATARI_H * ATARI_W)
#define NUM_ATNS 1
#define ACT_SIZES {18}

typedef Env Atari;

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float lives;
    float n;
};

struct Env {
    Agent agents[1];
    unsigned char* action_mask;
    int num_agents;
    int tag;
    int boundary_reached;
    unsigned int rng;

    Log log;
    AtariCtx* ctx;
    AtariConfig cfg;
    char rom_path[512];
    float ep_raw_score;
    float ep_clipped_ret;
    int ep_steps;
};

static inline void atari_fill_mask(Env* env) {
    if (env->agents[0].action_mask) {
        atari_action_mask(env->ctx, env->agents[0].action_mask);
    }
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    env->agents[0].policy = 0;
    memset(&env->log, 0, sizeof(Log));

    const char* rom = dict_get_str(kwargs, "rom");
    if (strchr(rom, '/') || strstr(rom, ".bin")) {
        snprintf(env->rom_path, sizeof(env->rom_path), "%s", rom);
    } else {
        snprintf(env->rom_path, sizeof(env->rom_path), "roms/%s.bin", rom);
    }

    AtariConfig cfg = {
        .rom_path = env->rom_path,
        .frame_skip = (int)dict_get(kwargs, "frame_skip"),
        .maxpool = (int)dict_get(kwargs, "maxpool"),
        .stack_num = ATARI_STACK,
        .img_h = ATARI_H,
        .img_w = ATARI_W,
        .noop_max = (int)dict_get(kwargs, "noop_max"),
        .episodic_life = (int)dict_get(kwargs, "episodic_life"),
        .fire_reset = (int)dict_get(kwargs, "fire_reset"),
        .minimal_actions = (int)dict_get(kwargs, "minimal_actions"),
        .reward_clip = (int)dict_get(kwargs, "reward_clip"),
        .max_episode_steps = (int)dict_get(kwargs, "max_episode_steps"),
        .reset_pool_size = (int)dict_get(kwargs, "reset_pool_size"),
        .fast_tia_skip = (int)dict_get(kwargs, "fast_tia_skip"),
        .repeat_action_prob = (float)dict_get(kwargs, "repeat_action_prob"),
        .seed = (int)(env->rng & 0x7fffffff),
    };
    env->cfg = cfg;
    env->ctx = atari_create(&env->cfg);
    assert(env->ctx != NULL);
    env->ep_raw_score = 0.0f;
    env->ep_clipped_ret = 0.0f;
    env->ep_steps = 0;
}

void puf_reset(Env* env) {
    atari_reset(env->ctx, env->agents[0].observations);
    atari_fill_mask(env);
    env->ep_raw_score = 0.0f;
    env->ep_clipped_ret = 0.0f;
    env->ep_steps = 0;
    env->agents[0].rewards[0] = 0.0f;
    env->agents[0].terminals[0] = 0.0f;
}

void puf_step(Env* env) {
    int atn = (int)env->agents[0].actions[0];
    AtariStepOut out;
    atari_step(env->ctx, atn, env->agents[0].observations, &out);

    env->ep_raw_score += out.raw_reward;
    env->ep_clipped_ret += out.reward;
    env->ep_steps++;
    env->agents[0].rewards[0] = out.reward;

    int done = out.terminated || out.truncated;
    env->agents[0].terminals[0] = done ? 1.0f : 0.0f;
    if (done) {
        env->log.perf += env->ep_raw_score;
        env->log.score += env->ep_raw_score;
        env->log.episode_return += env->ep_clipped_ret;
        env->log.episode_length += (float)env->ep_steps;
        env->log.lives += (float)out.lives;
        env->log.n += 1.0f;
        atari_reset(env->ctx, env->agents[0].observations);
        env->ep_raw_score = 0.0f;
        env->ep_clipped_ret = 0.0f;
        env->ep_steps = 0;
    }
    atari_fill_mask(env);
}

void puf_render(Env* env) {
    (void)env;
}

void puf_close(Env* env) {
    if (env->ctx) {
        atari_destroy(env->ctx);
        env->ctx = NULL;
    }
}

void puf_log(Log* log, Dict* out) {
    if (log->n == 0.0f) {
        return;
    }
    float inv = 1.0f / log->n;
    dict_set(out, "perf", log->perf * inv);
    dict_set(out, "score", log->score * inv);
    dict_set(out, "episode_return", log->episode_return * inv);
    dict_set(out, "episode_length", log->episode_length * inv);
    dict_set(out, "lives", log->lives * inv);
    memset(log, 0, sizeof(Log));
}
