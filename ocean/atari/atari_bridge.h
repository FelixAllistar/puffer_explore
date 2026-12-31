#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AtariCtx AtariCtx;

typedef struct AtariConfig {
    const char* rom_path;
    int frame_skip;
    int maxpool;
    int stack_num;
    int img_h;
    int img_w;
    int noop_max;
    int episodic_life;
    int fire_reset;
    int minimal_actions;
    int reward_clip;
    int max_episode_steps;
    int reset_pool_size;
    int fast_tia_skip;
    float repeat_action_prob;
    int seed;
} AtariConfig;

typedef struct AtariStepOut {
    float reward;
    float raw_reward;
    int terminated;
    int truncated;
    int lives;
    int episode_frames;
} AtariStepOut;

typedef struct AtariProfile {
    uint64_t steps;
    uint64_t resets;
    uint64_t act_skip_ns;
    uint64_t act_vis_ns;
    uint64_t palette_ns;
    uint64_t maxpool_ns;
    uint64_t resize_ns;
    uint64_t stack_ns;
    uint64_t reset_ns;
} AtariProfile;

AtariCtx* atari_create(const AtariConfig* cfg);
void atari_destroy(AtariCtx* ctx);
void atari_reset(AtariCtx* ctx, uint8_t* obs_out);
void atari_step(AtariCtx* ctx, int action_id, uint8_t* obs_out, AtariStepOut* out);
void atari_action_mask(const AtariCtx* ctx, uint8_t* mask_out_18);
int atari_num_minimal_actions(const AtariCtx* ctx);
void atari_screen_dims(const AtariCtx* ctx, int* h, int* w);
void atari_screen_rgb(const AtariCtx* ctx, uint8_t* rgb_out);
void atari_screen_gray_raw(const AtariCtx* ctx, uint8_t* gray_out);
void atari_set_profile(AtariCtx* ctx, int enabled);
void atari_get_profile(const AtariCtx* ctx, AtariProfile* out);
void atari_reset_profile(AtariCtx* ctx);

// State snapshot hooks for School / Go-Explore
size_t atari_save_state(AtariCtx* ctx, uint8_t* buf, size_t cap);
int atari_restore_state(AtariCtx* ctx, const uint8_t* buf, size_t len);

#ifdef __cplusplus
}
#endif
