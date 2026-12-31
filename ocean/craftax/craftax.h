// Full native Craftax port. Unlike craftax_parity, this version is not required to achieve parity 
// with the original. Since JAX is stateless, the original uses treefry randomness and splitting 
// to ensure that the rng is consistent across all levels and agents. In this version, we can just 
// use standard C rand_r with a single seed per env, which is much simpler. Game mechanics are untouched.

#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#include "constants.h"
#include "raylib.h"
typedef float obs_t;
#include "pufferenv.h"
#include "rewind_school.h"
#include <stdio.h>
#include <stdlib.h>

#define ACT_SIZES {ATN_DIM}
#define NUM_ATNS 1
#define PUF_AUX_GATE 1
#define PUF_OPP_TARGET 1
#define PUF_EARLY_FLOOR "env/floor_3_sewers"
#define CRAFTAX_OBS_LEVEL_IDX (OBS_ROWS * OBS_COLS * OBS_TILE_CHANNELS + 48)
#ifdef PUFFERCPU_EVAL_MAIN
#define PUF_CRAFTAX_NET 1
#endif
#ifdef PUF_CRAFTAX_NET
#include "craftax_net.h"
#endif
#define MY_VEC_INIT
#define MY_VEC_CLOSE
typedef Env Craftax;

typedef struct {
    int wood;
    int stone;
    int coal;
    int iron;
    int diamond;
    int sapling;
    int pickaxe;
    int sword;
    int bow;
    int arrows;
    int armour[4];
    int torches;
    int ruby;
    int sapphire;
    int potions[NUM_POTIONS];
    int books;
} Inventory;

typedef struct {
    int position[3][2];
    float health[3];
    bool mask[3];
    int attack_cooldown[3];
    int type_id[3];
} Mobs;

typedef struct {
    uint8_t map[NUM_LEVELS][MAP_SIZE][MAP_SIZE];
    uint8_t item_map[NUM_LEVELS][MAP_SIZE][MAP_SIZE];
    uint8_t light_map[NUM_LEVELS][MAP_SIZE][MAP_SIZE];
    uint64_t mob_bits[NUM_LEVELS][MAP_SIZE];
    uint64_t spawn_land[NUM_LEVELS][MAP_SIZE];
    uint64_t spawn_grave[NUM_LEVELS][MAP_SIZE];
    uint64_t spawn_water[NUM_LEVELS][MAP_SIZE];
    int down_ladders[NUM_LEVELS][2];
    int up_ladders[NUM_LEVELS][2];
    int chests_opened[NUM_LEVELS];
    int monsters_killed[NUM_LEVELS];

    int player_position[2];
    int player_level;
    int player_direction;

    // Intrinsics 
    float player_health;
    int player_food;
    int player_drink;
    int player_energy;
    int player_mana;
    int is_sleeping;
    int is_resting;

    // Second order intrinsics
    float player_recover;
    float player_hunger;
    float player_thirst;
    float player_fatigue;
    float player_recover_mana;

    // Attributes
    int player_xp;
    int player_dexterity;
    int player_strength;
    int player_intelligence;

    Inventory inventory;

    Mobs melee_mobs[NUM_LEVELS];
    Mobs passive_mobs[NUM_LEVELS];
    Mobs ranged_mobs[NUM_LEVELS];
    Mobs mob_projectiles[NUM_LEVELS];

    int mob_projectile_dirs[NUM_LEVELS][MAX_MOB_PROJECTILES][2];
    Mobs player_projectiles[NUM_LEVELS];
    int player_projectile_directions[NUM_LEVELS][MAX_PLAYER_PROJECTILES][2];
    int growing_plants_pos[MAX_GROWING_PLANTS][2];
    int growing_plants_age[MAX_GROWING_PLANTS];
    int growing_plants_mask[MAX_GROWING_PLANTS];
    int potion_mapping[NUM_POTIONS];
    uint8_t potions_tested;
    int learned_spells[2];
    int sword_enchantment;
    int bow_enchantment;
    int armour_enchantments[4];
    int boss_progress;
    int boss_timestep_to_spawn_this_round;
    float light_level;
    int achievements[NUM_ACHIEVEMENTS];
    uint32_t state_rng[2];
    int timestep;
    int floor_steps;
} State;

// School snapshots split at the first non-spatial field. Copy the entire
// suffix, including internal and trailing padding, as an object representation.
typedef struct {
    uint32_t refs;
    uint8_t map[MAP_SIZE][MAP_SIZE], item_map[MAP_SIZE][MAP_SIZE], light_map[MAP_SIZE][MAP_SIZE];
    uint64_t mob_bits[MAP_SIZE], spawn_land[MAP_SIZE], spawn_grave[MAP_SIZE], spawn_water[MAP_SIZE];
} CxFloorPage;

#define CX_TAIL_OFFSET offsetof(State, down_ladders)
typedef char CxCheckPlanes[CX_TAIL_OFFSET == NUM_LEVELS *
    (3 * MAP_SIZE * MAP_SIZE + 4 * MAP_SIZE * sizeof(uint64_t)) && NUM_LEVELS <= 32 ? 1 : -1];
typedef struct {
    uint32_t refs;
    int stage;
    size_t hidden_bytes;
    uint8_t hidden_aug, is_synth;
    uint8_t ever_both_armour_enchants;
    void* hidden;
    CxFloorPage* page[NUM_LEVELS];
    unsigned char tail[sizeof(State) - CX_TAIL_OFFSET];
} CxSnap;

struct Log {
    float perf;
    float achievement_rate;
    float score;
    float episode_return;
    float episode_length;
    float enchant_armour_pieces;
    float enchant_both;
    float sleep_deaths;
    float dungeon_sleep_deaths;
    float sleep_safe_f1_num, sleep_safe_f1_den;
    float sleep_safe_f3_num, sleep_safe_f3_den;
    float sleep_safe_f4_num, sleep_safe_f4_den;
    float f3_int2_num, f3_str2_num, f3_dex2_num, f3_xp_sum, f3_arr_den;
    float f4_int2_num, f4_arr_den;
    float f6_dex4_num, f6_int2_num, f6_arr_den;
    float ench_mana_num, ench_gem_den;
    float ench_repeat_opp;
    float f6_ice_num, f6_steps_den;
    float f7_fire_num, f7_steps_den;
    float f8_fire_num, f8_ice_num, f8_steps_den;
    float f68_pot_num, f68_steps_den;
    float known_heal_waste_num, known_heal_den;
    float known_heal_inv_f6_sum, known_heal_inv_f8_sum, f8_arr_den;
    float opp_cnt[4], opp_sel[4];
    float potions_id;
    float forced_n;
    float forced_score;
    float forced_f3_int2_num, forced_f3_arr_den;
    float rew_n;
    float rew_total, rew_ach, rew_geo, rew_armour, rew_enchant, rew_stat;
    float rew_clear, rew_boss, rew_potion, rew_sleep, rew_death, rew_misc;
    float floors[NUM_LEVELS];
    float achievements[NUM_ACHIEVEMENTS];
    // practice games (started from a saved floor 6 arrival); never counted in the fields above
    float practice_n;
    float practice_return;
    float practice_kill_games;
    float practice_kills;
    float practice_reach7;
    float practice_died_on_start_floor;
    float practice_steps;
    float practice_win;
    float practice_boss_progress;
    float practice_reach_wave7;
    float practice_f8_kills;
    float normal_n;   // normal games only; n counts every game, so the trainer keeps envs that only finished practice games
    float n;
};

typedef struct {
    int cell_size;
    int screen_width;
    int screen_height;
    bool window_ready;
} Client;

// Each independently stepped buffer has its own practice budget.
typedef struct {
    int size, active, by_stage[NUM_LEVELS];
    int frontier, next_target;
} CxSlots;

#define CX_TRAJ_SNAPS 16
typedef struct { uint64_t t; uint8_t slot; uint8_t pinned; } CxTrajRef;

typedef struct {
    int sleep_total[3];       // F1 (0), F3 (1), F4 (2)
    int sleep_safe[3];        // B >= 3 (local-melee-mob blocked) on F1, F3, F4
    int f3_arrived;
    int f3_int2;
    int f3_str2;
    int f3_dex2;
    int f3_unspent_xp;
    int f4_arrived;
    int f4_int2;
    int f6_arrived;
    int f6_dex4;
    int f6_int2;
    int known_heal_inv_f6;
    int f8_arrived;
    int known_heal_inv_f8;
    int opp_cnt[4];
    int opp_sel[4];
    int ench_gem_arm;
    int ench_mana_ready;
    int ench_repeat_opp;
    int f6_steps;
    int f6_ice;
    int f7_steps;
    int f7_fire;
    int f8_steps;
    int f8_fire;
    int f8_ice;
    int f68_pot;
    int known_heal_total;
    int known_heal_waste;
    float rew_total, rew_ach, rew_geo, rew_armour, rew_enchant, rew_stat;
    float rew_clear, rew_boss, rew_potion, rew_sleep, rew_death, rew_misc;
} CxEpDiag;

struct Env {
    Client* client;
    Log log;
    Agent agents[1];
    int num_agents;
    int tag;
    int boundary_reached;
    State state;
    int timestep;
    unsigned int rng;
    uint64_t seed;
    float episode_return_accum;
    int episode_length_accum;
    int max_floor_accum;
    int achievements[NUM_ACHIEVEMENTS];
    State* levels;
    int num_levels;
    int use_action_mask;
    int mask_proj_slots;
    float predicted_value;
    // [env] practice_share = p: a new game starts from a saved floor 6 arrival with chance p (0 = off, the default:
    //   then no extra random numbers are drawn). The bank file is named by CRAFTAX_PRACTICE_BANK.
    // Cost: one compare per new game; nothing per step; the bookkeeping runs only when a practice game ends.
    float practice_share;
    int practice_target_floor; // 0 = off, 5 = F3-F4 specialist (end on F5 arrival), 8 = F6-F7 specialist (end on F8 arrival)
    int practice_exit_bonus;   // 0 = off, 1 = Astra arrival-quality bonus B_34 / B_67 on target floor arrival
    int practice;          // this game is a practice game
    int pr_start_floor, pr_kills_at_start, pr_f8_kills_at_start;
    uint8_t* aux_gate;     // optional pre-action per-step gate bitmask (wired by VecEnv)
    uint8_t* opp_target;   // optional pre-action packed opportunity target (row<<6)|(act+1)
    uint8_t last_opp_target; // cached pre-action opp_target for env-side selection telemetry
    // [env] mirror_worlds = p: a new game (normal or practice) is shown with fire and ice exchanged with chance p (0 = off, the
    //   default: then no extra random numbers are drawn). The game itself is unchanged; only what the policy sees and its two
    //   spell actions are exchanged. Cost: one flag test per step; the exchange runs only in mirror games.
    float mirror_worlds;
    int mirror_exclude_boss; // if 1, disable fire/ice mirroring on Floor 8 (Boss)
    int mirror;            // this game is a mirror world
    // [env] flip_aug = p: with chance 0.5*p flip horizontally and 0.5*p flip vertically each episode (0 = off).
    float flip_aug;
    int flip_h, flip_v;
    int real_clock;
    int buf_idx;
    CxSlots* slots;        // NULL outside school
    int pool_charge;       // target's source stage, even when restoring an earlier floor
    bool pool_frontier;
    int pool_game, pool_stage0, pool_max_stage, pool_bucket, pool_pred, pool_target_ach, pool_pending;
    int pool_bursted;
    uint8_t pool_trunc_pending;
    uint8_t ever_both_armour_enchants;
    int rw_cluster, rw_chain, rw_cur;
    uint64_t rw_cluster_gen, rw_ver, rw_dist;
    double rw_fail_progress;
    RsObsRing* rw_ring;
    double burst_prob;
    uint64_t pool_clock;  // decisions since last bucket save, independent of trajectory offers
    int pool_pred_cur;
    uint64_t pool_pred_ver, pool_steps, pool_limit, ep_decisions;
    int stage_steps, prev_stage;
    int pool_has_value, td_have_prev, td_cnt;
    float pool_value, td_prev_v, td_prev_r;
    double td_sum;
    CxSnap* traj_ring[CX_TRAJ_SNAPS];  // dense physical slots, chronological order in traj_ref
    CxSnap* cx_base;       // last capture or restore, owned by this env
    uint32_t cx_dirty;
    CxTrajRef traj_ref[CX_TRAJ_SNAPS];
    int traj_len, in_burst;
    struct Env* burst_tmp;
    size_t hidden_bytes;
    void* hidden;
    uint8_t* hidden_op;
    CxSnap* pending_arrival;
    int pending_bucket;
    // Configurable training shaping rewards (eval score always uses pure achievement_reward).
    float death_penalty;
    float sleep_death_penalty;
    float sleep_exposure_penalty;
    float armour_reward;
    float diamond_armour_reward;
    float health_reward;
    float kill_clear_reward;
    float late_clear_bonus;   // Additional F6 and F7 credit, capped at the ladder threshold.
    float graveyard_kill_bonus;
    int end_on_victory;
    int stat_profile;
    float stat_reward;
    float potion_id_reward;
    float potion_heal_reward;
    float potion_poison_penalty;
    float potion_heal_waste_penalty;
    float eat_plant_reward;
    float boss_progress_reward;
    float enchant_piece_reward;
    float enchant_both_bonus;
    float geo_ach_scale;
    float geo_ach_k;
    // Annealed Partial-Build Masking (singleton-forced first 2 stat upgrades on p_force(t) of normal games).
    float build_explore_share;
    uint64_t build_explore_anneal_start;
    uint64_t build_explore_anneal_end;
    unsigned int build_rng;
    uint8_t build_forced;
    uint8_t build_forced_idx;
    uint8_t build_forced_acts[2];
    uint16_t step_batch;
    int log_rewards;
    CxEpDiag ep_diag;
};

// Running EMA of real-episode achievement completion rates in Q20 fixed-point [0..1048576].
static uint32_t g_cx_ach_ema_q[NUM_ACHIEVEMENTS];
static uint64_t g_cx_total_steps = 0;

// Practice bank, loaded once before training starts, read-only afterwards.
// File: "CXPB" (4 bytes), int32 count, int32 sizeof(State), then count States.
static State* g_practice_bank = NULL;
static int g_practice_n = 0;

static float rng_f32(unsigned int* rng) {
    // Preserve the original draws except where float rounding hits the upper endpoint.
    float u = rand_r(rng) * (1.0f / ((float)RAND_MAX + 1.0f));
    return u < 1.0f ? u : 0x1.fffffep-1f;
}

static int rng_int(unsigned int* rng, int lo, int hi) {
    int span = hi - lo;
    if (span <= 1) {
        return lo;
    }
    int i = rng_f32(rng) * span;
    return i < span ? lo + i : hi - 1;
}

// One rand_r step from a seed mixed with a cell index. Gives Perlin/ore/tree
// fields independent draws instead of an LCG lattice in raster order.
static float rng_f32_at(unsigned int seed, unsigned int i) {
    unsigned int local = seed ^ (i * 747796405u);
    local += 2891336453u;
    return rng_f32(&local);
}

int choice_valid(unsigned int* rng, const bool* valid, int count) {
    int n = 0;
    int last = 0;
    for (int i = 0; i < count; i++) {
        if (valid[i]) {
            n++;
            last = i;
        }
    }
    if (n == 0) {
        return 0;
    }
    int k = rng_int(rng, 0, n);
    for (int i = 0; i < count; i++) {
        if (valid[i]) {
            if (k == 0) {
                return i;
            }
            k--;
        }
    }
    return last;
}

int choose_weighted(unsigned int* rng, const float* weights, int count) {
    float total = 0.0f;
    for (int i = 0; i < count; i++) {
        total += weights[i];
    }
    float draw = total * rng_f32(rng);
    float cumulative = 0.0f;
    for (int i = 0; i < count; i++) {
        cumulative += weights[i];
        if (cumulative > draw) {
            return i;
        }
    }
    return count - 1;
}

int clampi(int value, int low, int high) {
    if (value < low) {
        return low;
    }
    if (value > high) {
        return high;
    }
    return value;
}

float clampf(float value, float low, float high) {
    if (value < low) {
        return low;
    }
    if (value > high) {
        return high;
    }
    return value;
}

void refresh_spawn_cell(State* state, int level, int row, int col) {
    int block = state->map[level][row][col];
    uint64_t bit = 1ull << col;
    uint64_t* land = &state->spawn_land[level][row];
    uint64_t* grave = &state->spawn_grave[level][row];
    uint64_t* water = &state->spawn_water[level][row];
    *land = (*land & ~bit) | ((block == BLOCK_GRASS || block == BLOCK_PATH
        || block == BLOCK_FIRE_GRASS || block == BLOCK_ICE_GRASS) ? bit : 0);
    *grave = (*grave & ~bit) | ((block == BLOCK_GRAVE || block == BLOCK_GRAVE2
        || block == BLOCK_GRAVE3) ? bit : 0);
    *water = (*water & ~bit) | (block == BLOCK_WATER ? bit : 0);
}

void set_block(State* state, int level, int row, int col, int block) {
    state->map[level][row][col] = block;
    refresh_spawn_cell(state, level, row, col);
}

void generate_fractal(unsigned int* rng, int rows, int cols, int res_rows, int res_cols,
        int octaves, float persistence, int lacunarity, float* out) {
    int size = rows * cols;
    memset(out, 0, size * sizeof(float));
    int frequency = 1;
    float amplitude = 1.0f;
    for (int octave = 0; octave < octaves; octave++) {
        unsigned int angle_seed = rand_r(rng);
        int cell_rows = rows / (frequency * res_rows);
        int cell_cols = cols / (frequency * res_cols);
        int width = frequency * res_cols + 1;

        for (int row = 0; row < rows; row++) {
            int grad_row = row / cell_rows;
            float local_row = (row - grad_row * cell_rows) / (float)cell_rows;
            float interp_row = local_row * local_row * local_row
                * (local_row * (local_row * 6.0f - 15.0f) + 10.0f);
            for (int col = 0; col < cols; col++) {
                int grad_col = col / cell_cols;
                float local_col = (col - grad_col * cell_cols) / (float)cell_cols;
                float interp_col = local_col * local_col * local_col
                    * (local_col * (local_col * 6.0f - 15.0f) + 10.0f);
                float gx[2][2];
                float gy[2][2];
                for (int dr = 0; dr < 2; dr++) {
                    for (int dc = 0; dc < 2; dc++) {
                        unsigned int index = (unsigned int)((grad_row + dr) * width + (grad_col + dc));
                        float angle = NOISE_PI2 * rng_f32_at(angle_seed, index);
                        gx[dr][dc] = cosf(angle);
                        gy[dr][dc] = sinf(angle);
                    }
                }
                float n00 = local_row * gx[0][0] + local_col * gy[0][0];
                float n10 = (local_row - 1.0f) * gx[1][0] + local_col * gy[1][0];
                float n01 = local_row * gx[0][1] + (local_col - 1.0f) * gy[0][1];
                float n11 = (local_row - 1.0f) * gx[1][1] + (local_col - 1.0f) * gy[1][1];
                float n0 = n00 * (1.0f - interp_row) + interp_row * n10;
                float n1 = n01 * (1.0f - interp_row) + interp_row * n11;
                out[row * cols + col] += amplitude
                    * NOISE_SQRT2 * ((1.0f - interp_col) * n0 + interp_col * n1);
            }
        }

        frequency *= lacunarity;
        amplitude *= persistence;
    }
    float min_value = out[0];
    float max_value = out[0];
    for (int i = 1; i < size; i++) {
        if (out[i] < min_value) {
            min_value = out[i];
        }
        if (out[i] > max_value) {
            max_value = out[i];
        }
    }
    float scale = max_value - min_value;
    for (int i = 0; i < size; i++) {
        out[i] = (out[i] - min_value) / scale;
    }
}

int cell_index(int row, int col) {
    return row * MAP_SIZE + col;
}

void generate_world(State* state, unsigned int* rng) {
    memset(state, 0, sizeof(*state));

    static const int smooth_floor_order[6] = {0, 2, 5, 6, 7, 8};
    for (int i = 0; i < 6; i++) {
        int level = smooth_floor_order[i];
        const SmoothGenConfig* config = &SMOOTH_LEVEL_CONFIGS[i];
        const int player_row = MAP_SIZE / 2;
        const int player_col = MAP_SIZE / 2;
        float water[MAP_CELLS];
        float mountain[MAP_CELLS];
        float path_x[MAP_CELLS];
        float tree_noise[MAP_CELLS];
        bool lava_map[MAP_SIZE][MAP_SIZE];
        float light_acc[MAP_SIZE][MAP_SIZE];

        generate_fractal(rng, MAP_SIZE, MAP_SIZE, 3, 3, 1, 0.5f, 2, water);
        generate_fractal(rng, MAP_SIZE, MAP_SIZE, 3, 3, 1, 0.5f, 2, mountain);
        generate_fractal(rng, MAP_SIZE, MAP_SIZE, 6, 24, 1, 0.5f, 2, path_x);
        unsigned int tree_seed = rand_r(rng);
        generate_fractal(rng, MAP_SIZE, MAP_SIZE, 12, 12, 1, 0.5f, 2, tree_noise);

        for (int row = 0; row < MAP_SIZE; row++) {
            int dr = row > player_row ? row - player_row : player_row - row;
            for (int col = 0; col < MAP_SIZE; col++) {
                int dc = col > player_col ? col - player_col : player_col - col;
                float distance = sqrtf(dr * dr + dc * dc);
                float proximity_water = clampf(distance / config->water_strength,
                    0.0f, config->water_max);
                float proximity_mountain = clampf(distance / config->mountain_strength,
                    0.0f, config->mountain_max);
                int idx = cell_index(row, col);

                water[idx] = water[idx] + proximity_water - 1.0f;
                int block = water[idx] > config->water_threshold
                    ? config->sea_block
                    : config->default_block;
                if (water[idx] > config->sand_threshold && block != config->sea_block) {
                    block = config->coast_block;
                }

                mountain[idx] = mountain[idx] + 0.05f + proximity_mountain - 1.0f;
                if (mountain[idx] > 0.7f) {
                    block = config->mountain_block;
                }
                if (mountain[idx] > 0.7f && path_x[idx] > 0.8f) {
                    block = config->path_block;
                }
                if (mountain[idx] > 0.7f && path_x[cell_index(col, row)] > 0.8f) {
                    block = config->path_block;
                }
                if (mountain[idx] > 0.85f && water[idx] > 0.4f) {
                    block = config->inner_mountain_block;
                }
                if (tree_noise[idx] > config->tree_threshold_perlin
                        && rng_f32_at(tree_seed, (unsigned int)idx) > config->tree_threshold_uniform
                        && block == config->tree_requirement_block) {
                    block = config->tree;
                }

                state->map[level][row][col] = block;
                state->item_map[level][row][col] = ITEM_NONE;
                light_acc[row][col] = config->default_light;
            }
        }

        for (int ore_index = 0; ore_index < 5; ore_index++) {
            unsigned int ore_seed = rand_r(rng);
            for (int row = 0; row < MAP_SIZE; row++) {
                for (int col = 0; col < MAP_SIZE; col++) {
                    int idx = cell_index(row, col);
                    if (state->map[level][row][col] == config->ore_requirement_blocks[ore_index]
                            && rng_f32_at(ore_seed, (unsigned int)idx) < config->ore_chances[ore_index]) {
                        state->map[level][row][col] = config->ores[ore_index];
                    }
                }
            }
        }

        for (int row = 0; row < MAP_SIZE; row++) {
            for (int col = 0; col < MAP_SIZE; col++) {
                int idx = cell_index(row, col);
                lava_map[row][col] = mountain[idx] > 0.85f && tree_noise[idx] > 0.7f;
                if (lava_map[row][col]) {
                    state->map[level][row][col] = config->lava;
                }
            }
        }

        bool valid_diamond[MAP_CELLS];
        for (int row = 0; row < MAP_SIZE; row++) {
            for (int col = 0; col < MAP_SIZE; col++) {
                valid_diamond[cell_index(row, col)] = state->map[level][row][col] == BLOCK_STONE;
            }
        }
        int diamond_index = choice_valid(rng, valid_diamond, MAP_CELLS);
        state->map[level][diamond_index / MAP_SIZE][diamond_index % MAP_SIZE] = BLOCK_STONE;
        state->map[level][player_row][player_col] = config->player_spawn;

        bool valid_ladder[MAP_CELLS];
        for (int row = 0; row < MAP_SIZE; row++) {
            for (int col = 0; col < MAP_SIZE; col++) {
                valid_ladder[cell_index(row, col)] =
                    state->map[level][row][col] == config->valid_ladder;
            }
        }

        int ladder_down_index = choice_valid(rng, valid_ladder, MAP_CELLS);
        state->down_ladders[level][0] = ladder_down_index / MAP_SIZE;
        state->down_ladders[level][1] = ladder_down_index % MAP_SIZE;
        if (config->ladder_down) {
            state->item_map[level][state->down_ladders[level][0]][state->down_ladders[level][1]] =
                ITEM_LADDER_DOWN;
        }

        int ladder_up_index = choice_valid(rng, valid_ladder, MAP_CELLS);
        int r = ladder_up_index / MAP_SIZE;
        int c = ladder_up_index % MAP_SIZE;
        state->up_ladders[level][0] = r;
        state->up_ladders[level][1] = c;
        int light_row = r - 4;
        int light_col = c - 4;
        if (light_row < 0) {
            light_row += MAP_SIZE;
        }
        if (light_col < 0) {
            light_col += MAP_SIZE;
        }
        light_row = clampi(light_row, 0, MAP_SIZE - 9);
        light_col = clampi(light_col, 0, MAP_SIZE - 9);
        for (int lr = 0; lr < 9; lr++) {
            for (int lc = 0; lc < 9; lc++) {
                float torch = clampf(1.0f - sqrtf((lr - 4) * (lr - 4)
                    + (lc - 4) * (lc - 4)) / 5.0f, 0.0f, 1.0f);
                float light = torch * (1.0f - config->default_light) + config->default_light;
                light_acc[light_row + lr][light_col + lc] = light;
            }
        }
        if (config->lava == BLOCK_LAVA) {
            static const float kernel[3][3] = {
                {0.2f, 0.7f, 0.2f},
                {0.7f, 1.0f, 0.7f},
                {0.2f, 0.7f, 0.2f},
            };
            for (int row = 0; row < MAP_SIZE; row++) {
                for (int col = 0; col < MAP_SIZE; col++) {
                    float add = 0.0f;
                    for (int kr = 0; kr < 3; kr++) {
                        int src_row = row + kr - 1;
                        if (src_row < 0 || src_row >= MAP_SIZE) {
                            continue;
                        }
                        for (int kc = 0; kc < 3; kc++) {
                            int src_col = col + kc - 1;
                            if (src_col < 0 || src_col >= MAP_SIZE) {
                                continue;
                            }
                            if (lava_map[src_row][src_col]) {
                                add += kernel[kr][kc];
                            }
                        }
                    }
                    light_acc[row][col] = clampf(light_acc[row][col] + add, 0.0f, 1.0f);
                }
            }
        }
        for (int row = 0; row < MAP_SIZE; row++) {
            for (int col = 0; col < MAP_SIZE; col++) {
                float light = clampf(light_acc[row][col], 0.0f, 1.0f);
                state->light_map[level][row][col] = (unsigned char)(light * 255.0f);
            }
        }
        if (config->ladder_up) {
            state->item_map[level][r][c] = ITEM_LADDER_UP;
        }
    }

    static const int dungeon_floor_order[3] = {1, 3, 4};
    for (int i = 0; i < 3; i++) {
        int level = dungeon_floor_order[i];
        const DungeonConfig* config = &DUNGEON_LEVEL_CONFIGS[i];
        const int chunk_size = DUNGEON_CHUNK_SIZE;
        const int world_chunk_height = MAP_SIZE / chunk_size;
        const int num_rooms = DUNGEON_ROOM_COUNT;
        const int min_room_size = DUNGEON_MIN_ROOM_SIZE;
        const int max_room_size = DUNGEON_MAX_ROOM_SIZE;
        const int padded_size = MAP_SIZE + 2 * max_room_size;

        int padded_map[68][68];
        int padded_item[68][68];
        bool room_occupancy[9];
        int room_sizes[8][2];
        int room_positions[8][2];

        for (int row = 0; row < padded_size; row++) {
            for (int col = 0; col < padded_size; col++) {
                bool inner = row >= max_room_size
                    && row < max_room_size + MAP_SIZE
                    && col >= max_room_size
                    && col < max_room_size + MAP_SIZE;
                padded_map[row][col] = inner ? BLOCK_WALL : 0;
                padded_item[row][col] = ITEM_NONE;
            }
        }
        for (int occ = 0; occ < 9; occ++) {
            room_occupancy[occ] = true;
        }

        for (int room = 0; room < num_rooms; room++) {
            room_sizes[room][0] = rng_int(rng, min_room_size, max_room_size);
            room_sizes[room][1] = rng_int(rng, min_room_size, max_room_size);
        }

        for (int room_index = 0; room_index < num_rooms; room_index++) {
            int room_chunk = choice_valid(rng, room_occupancy, 9);
            room_occupancy[room_chunk] = false;
            int room_row = (room_chunk % world_chunk_height) * chunk_size + max_room_size;
            int room_col = (room_chunk / world_chunk_height) * chunk_size + max_room_size;
            room_row += rng_int(rng, 0, chunk_size - min_room_size);
            room_col += rng_int(rng, 0, chunk_size - min_room_size);
            room_positions[room_index][0] = room_row;
            room_positions[room_index][1] = room_col;

            for (int row = 0; row < max_room_size; row++) {
                for (int col = 0; col < max_room_size; col++) {
                    if (row < room_sizes[room_index][0] && col < room_sizes[room_index][1]) {
                        padded_map[room_row + row][room_col + col] = BLOCK_PATH;
                    }
                }
            }

            padded_item[room_row][room_col] = ITEM_TORCH;
            padded_item[room_row + room_sizes[room_index][0] - 1][room_col] = ITEM_TORCH;
            padded_item[room_row][room_col + room_sizes[room_index][1] - 1] = ITEM_TORCH;
            padded_item[room_row + room_sizes[room_index][0] - 1][room_col + room_sizes[room_index][1] - 1] = ITEM_TORCH;

            int chest_row = rng_int(rng, 1, room_sizes[room_index][0] - 1);
            int chest_col = rng_int(rng, 1, room_sizes[room_index][1] - 1);
            padded_map[room_row + chest_row][room_col + chest_col] = BLOCK_CHEST;

            int fountain_row = rng_int(rng, 1, room_sizes[room_index][0] - 1);
            int fountain_col = rng_int(rng, 1, room_sizes[room_index][1] - 1);
            if (rng_f32(rng) > 0.5f) {
                padded_map[room_row + fountain_row][room_col + fountain_col] = config->fountain_block;
            }
        }

        bool included_rooms[8] = {false, false, false, false, false, false, false, true};
        for (int path_index = 0; path_index < num_rooms; path_index++) {
            int source_row = room_positions[path_index][0];
            int source_col = room_positions[path_index][1];
            int sink_index = choice_valid(rng, included_rooms, num_rooms);
            int sink_row = room_positions[sink_index][0];
            int sink_col = room_positions[sink_index][1];

            int horizontal_distance = sink_col - source_col;
            int horizontal_sign = (horizontal_distance > 0) - (horizontal_distance < 0);
            if (horizontal_sign != 0) {
                int abs_distance = horizontal_distance > 0 ? horizontal_distance : -horizontal_distance;
                for (int col = 0; col < padded_size; col++) {
                    int path_index_col = (col - source_col) * horizontal_sign;
                    if (path_index_col >= 0 && path_index_col <= abs_distance
                            && padded_map[source_row][col] == BLOCK_WALL) {
                        padded_map[source_row][col] = BLOCK_PATH;
                    }
                }
            }
            int vertical_distance = sink_row - source_row;
            int vertical_sign = (vertical_distance > 0) - (vertical_distance < 0);
            if (vertical_sign != 0) {
                int abs_distance = vertical_distance > 0 ? vertical_distance : -vertical_distance;
                for (int row = 0; row < padded_size; row++) {
                    int path_index_row = (row - source_row) * vertical_sign;
                    if (path_index_row >= 0 && path_index_row <= abs_distance
                            && padded_map[row][sink_col] == BLOCK_WALL) {
                        padded_map[row][sink_col] = BLOCK_PATH;
                    }
                }
            }
            included_rooms[path_index] = true;
        }

        padded_map[room_positions[0][0] + 2][room_positions[0][1] + 2] = config->special_block;

        for (int row = 0; row < MAP_SIZE; row++) {
            for (int col = 0; col < MAP_SIZE; col++) {
                state->map[level][row][col] =
                    padded_map[row + max_room_size][col + max_room_size];
                state->item_map[level][row][col] =
                    padded_item[row + max_room_size][col + max_room_size];
            }
        }

        bool adjacent_path[MAP_SIZE][MAP_SIZE];
        for (int row = 0; row < MAP_SIZE; row++) {
            for (int col = 0; col < MAP_SIZE; col++) {
                bool adjacent = state->map[level][row][col] != BLOCK_WALL;
                adjacent = adjacent || (row > 0 && state->map[level][row - 1][col] != BLOCK_WALL);
                adjacent = adjacent || (row + 1 < MAP_SIZE && state->map[level][row + 1][col] != BLOCK_WALL);
                adjacent = adjacent || (col > 0 && state->map[level][row][col - 1] != BLOCK_WALL);
                adjacent = adjacent || (col + 1 < MAP_SIZE && state->map[level][row][col + 1] != BLOCK_WALL);
                adjacent_path[row][col] = adjacent;
            }
        }

        unsigned int rare_seed = rand_r(rng);
        for (int row = 0; row < MAP_SIZE; row++) {
            for (int col = 0; col < MAP_SIZE; col++) {
                int idx = cell_index(row, col);
                bool rare = rng_f32_at(rare_seed, (unsigned int)idx) < 0.1f;
                int wall_map = rare ? BLOCK_WALL_MOSS : BLOCK_WALL;
                bool rare_path = rare
                    && state->map[level][row][col] == BLOCK_PATH
                    && state->item_map[level][row][col] == ITEM_NONE;
                int path_map = rare_path ? config->rare_path_replacement_block : state->map[level][row][col];
                bool is_wall_map = state->map[level][row][col] == BLOCK_WALL && adjacent_path[row][col];
                if (!adjacent_path[row][col]) {
                    state->map[level][row][col] = BLOCK_DARKNESS;
                } else if (is_wall_map) {
                    state->map[level][row][col] = wall_map;
                } else {
                    state->map[level][row][col] = path_map;
                }
                state->light_map[level][row][col] = 255;
            }
        }

        bool valid_ladder[MAP_CELLS];
        for (int row = 0; row < MAP_SIZE; row++) {
            for (int col = 0; col < MAP_SIZE; col++) {
                valid_ladder[cell_index(row, col)] = state->map[level][row][col] == BLOCK_PATH;
            }
        }
        int ladder_down_index = choice_valid(rng, valid_ladder, MAP_CELLS);
        int r = ladder_down_index / MAP_SIZE;
        int c = ladder_down_index % MAP_SIZE;
        state->down_ladders[level][0] = r;
        state->down_ladders[level][1] = c;
        state->item_map[level][r][c] = ITEM_LADDER_DOWN;

        int ladder_up_index = choice_valid(rng, valid_ladder, MAP_CELLS);
        r = ladder_up_index / MAP_SIZE;
        c = ladder_up_index % MAP_SIZE;
        state->up_ladders[level][0] = r;
        state->up_ladders[level][1] = c;
        state->item_map[level][r][c] = ITEM_LADDER_UP;
    }

    for (int level = 0; level < NUM_LEVELS; level++) {
        for (int i = 0; i < MAX_MELEE_MOBS; i++) {
            state->melee_mobs[level].health[i] = 1.0f;
            state->passive_mobs[level].health[i] = 1.0f;
            state->mob_projectiles[level].health[i] = 1.0f;
            state->player_projectiles[level].health[i] = 1.0f;
        }
        for (int i = 0; i < MAX_RANGED_MOBS; i++) {
            state->ranged_mobs[level].health[i] = 1.0f;
        }
        for (int projectile = 0; projectile < MAX_MOB_PROJECTILES; projectile++) {
            state->mob_projectile_dirs[level][projectile][0] = 1;
            state->mob_projectile_dirs[level][projectile][1] = 1;
        }
        for (int projectile = 0; projectile < MAX_PLAYER_PROJECTILES; projectile++) {
            state->player_projectile_directions[level][projectile][0] = 1;
            state->player_projectile_directions[level][projectile][1] = 1;
        }
    }

    for (int i = 0; i < 6; i++) {
        state->potion_mapping[i] = i;
    }
    for (int i = 5; i > 0; i--) {
        int j = rng_int(rng, 0, i + 1);
        int tmp = state->potion_mapping[i];
        state->potion_mapping[i] = state->potion_mapping[j];
        state->potion_mapping[j] = tmp;
    }

    state->potions_tested = 0;
    state->floor_steps = 0;
    state->monsters_killed[0] = 10;
    state->player_position[0] = MAP_SIZE / 2;
    state->player_position[1] = MAP_SIZE / 2;
    state->player_level = 0;
    state->player_direction = ACTION_UP;
    state->player_health = 9.0f;
    state->player_food = 9;
    state->player_drink = 9;
    state->player_energy = 9;
    state->player_mana = 9;
    state->player_dexterity = 1;
    state->player_strength = 1;
    state->player_intelligence = 1;
    state->boss_timestep_to_spawn_this_round = BOSS_SPAWN_TURNS;
    float cosine = cosf(3.14159265358979323846f * 0.3f);
    state->light_level = 1.0f - powf(fabsf(cosine), 3.0f);
    memset(state->spawn_land, 0, sizeof(state->spawn_land));
    memset(state->spawn_grave, 0, sizeof(state->spawn_grave));
    memset(state->spawn_water, 0, sizeof(state->spawn_water));
    for (int level = 0; level < NUM_LEVELS; level++) {
        for (int row = 0; row < MAP_SIZE; row++) {
            for (int col = 0; col < MAP_SIZE; col++) {
                refresh_spawn_cell(state, level, row, col);
            }
        }
    }
}

void write_mob_obs(float* obs, const State* state, const Mobs* mobs, int slots,
        int channel) {
    int level = state->player_level;
    for (int i = 0; i < slots; i++) {
        if (!mobs->mask[i]) {
            continue;
        }
        int type_id = mobs->type_id[i];
        int world_row = mobs->position[i][0];
        int world_col = mobs->position[i][1];
        int local_row = world_row - state->player_position[0] + OBS_ROWS / 2;
        int local_col = world_col - state->player_position[1] + OBS_COLS / 2;
        if ((unsigned)local_row >= OBS_ROWS
                || (unsigned)local_col >= OBS_COLS) {
            continue;
        }
        if ((unsigned)world_row >= MAP_SIZE
                || (unsigned)world_col >= MAP_SIZE
                || state->light_map[level][world_row][world_col] <= VISIBLE_LIGHT_THRESHOLD) {
            continue;
        }
        int base = (local_row * OBS_COLS + local_col) * OBS_TILE_CHANNELS;
        obs[base + 3 + channel] = type_id + 1;
    }
}

int max_health(const State* state) {
    return 8 + state->player_strength;
}

int equipped_armour(const State* state) {
    return state->inventory.armour[0] + state->inventory.armour[1]
        + state->inventory.armour[2] + state->inventory.armour[3];
}

int max_need(const State* state) {
    return 7 + 2 * state->player_dexterity;
}

int max_mana(const State* state) {
    return 6 + 3 * state->player_intelligence;
}

bool fighting_boss(const State* state) {
    return state->player_level == NUM_LEVELS - 1;
}

bool boss_vulnerable(const State* state) {
    if (state->boss_timestep_to_spawn_this_round > 0) {
        return false;
    }
    int level = state->player_level;
    for (int i = 0; i < MAX_MELEE_MOBS; i++) {
        if (state->melee_mobs[level].mask[i]) {
            return false;
        }
    }
    for (int i = 0; i < MAX_RANGED_MOBS; i++) {
        if (state->ranged_mobs[level].mask[i]) {
            return false;
        }
    }
    return true;
}

void action_to_direction(int action, int direction[2]) {
    direction[0] = 0;
    direction[1] = 0;

    if (action == ACTION_LEFT) {
        direction[1] = -1;
    } else if (action == ACTION_RIGHT) {
        direction[1] = 1;
    } else if (action == ACTION_UP) {
        direction[0] = -1;
    } else if (action == ACTION_DOWN) {
        direction[0] = 1;
    }
}

bool is_solid_block(int block) {
    switch (block) {
        case BLOCK_STONE: case BLOCK_TREE: case BLOCK_COAL:
        case BLOCK_IRON: case BLOCK_DIAMOND: case BLOCK_CRAFTING_TABLE:
        case BLOCK_FURNACE: case BLOCK_PLANT: case BLOCK_RIPE_PLANT:
        case BLOCK_WALL: case BLOCK_WALL_MOSS: case BLOCK_STALAGMITE:
        case BLOCK_RUBY: case BLOCK_SAPPHIRE: case BLOCK_CHEST:
        case BLOCK_FOUNTAIN: case BLOCK_FIRE_TREE:
        case BLOCK_ENCHANTMENT_TABLE_FIRE: case BLOCK_ENCHANTMENT_TABLE_ICE:
        case BLOCK_GRAVE: case BLOCK_GRAVE2: case BLOCK_GRAVE3:
        case BLOCK_NECROMANCER:
            return true;
        default:
            return false;
    }
}

bool mob_at(const State* state, int level, int row, int col) {
    if ((unsigned)row >= MAP_SIZE || (unsigned)col >= MAP_SIZE) {
        return false;
    }
    return (state->mob_bits[level][row] >> col) & 1ull;
}

void set_mob_bit(State* state, int level, int row, int col, bool on) {
    if ((unsigned)row >= MAP_SIZE || (unsigned)col >= MAP_SIZE) {
        return;
    }
    uint64_t bit = 1ull << col;
    if (on) {
        state->mob_bits[level][row] |= bit;
    } else {
        state->mob_bits[level][row] &= ~bit;
    }
}

void move_mob_occupancy(State* state, int level, int old_row, int old_col,
        int new_row, int new_col, bool keep) {
    set_mob_bit(state, level, old_row, old_col, false);
    if (keep) {
        set_mob_bit(state, level, new_row, new_col, true);
    }
}

bool mobs_at(const Mobs* mobs, int slots, int row, int col, int* slot) {
    for (int i = 0; i < slots; i++) {
        if (mobs->mask[i]
                && mobs->position[i][0] == row
                && mobs->position[i][1] == col) {
            *slot = i;
            return true;
        }
    }
    return false;
}

Mobs* mobs_for_class(State* state, int level, int mob_class) {
    if (mob_class == MOB_PASSIVE) {
        return &state->passive_mobs[level];
    }
    if (mob_class == MOB_RANGED) {
        return &state->ranged_mobs[level];
    }
    return &state->melee_mobs[level];
}

bool find_mob_at(const State* state, int level, int row, int col, int* mob_class,
        int* slot) {
    if (mobs_at(&state->melee_mobs[level], MAX_MELEE_MOBS, row, col, slot)) {
        *mob_class = MOB_MELEE;
        return true;
    }
    if (mobs_at(&state->passive_mobs[level], MAX_PASSIVE_MOBS, row, col, slot)) {
        *mob_class = MOB_PASSIVE;
        return true;
    }
    if (mobs_at(&state->ranged_mobs[level], MAX_RANGED_MOBS, row, col, slot)) {
        *mob_class = MOB_RANGED;
        return true;
    }
    return false;
}

static inline bool mob_terrain_blocked(int type_id, int mob_class, int block) {
    if (is_solid_block(block)) {
        return true;
    }
    static const bool blocked[NUM_MOB_TYPES][3][3] = {
        {{0,1,1},{0,1,1},{0,1,1}}, {{0,0,0},{0,1,1},{0,1,1}},
        {{0,1,1},{0,1,1},{0,1,1}}, {{0,1,1},{0,0,1},{0,1,1}},
        {{0,1,1},{0,1,1},{0,1,1}}, {{0,1,1},{0,1,1},{1,0,1}},
        {{0,1,1},{0,1,1},{0,0,0}}, {{0,1,1},{0,1,1},{0,0,0}},
    };
    int terrain = block == BLOCK_WATER ? 1 : (block == BLOCK_LAVA ? 2 : 0);
    return blocked[clampi(type_id, 0, 7)][clampi(mob_class, 0, 2)][terrain];
}

bool valid_typed_mob_position(const State* state, int level, int mob_class,
        int type_id, int row, int col, int old_row, int old_col) {
    if (row < 0 || row >= MAP_SIZE || col < 0 || col >= MAP_SIZE) {
        return false;
    }
    if (row == state->player_position[0] && col == state->player_position[1]) {
        return false;
    }
    int block = state->map[level][row][col];
    if (mob_terrain_blocked(type_id, mob_class, block)) {
        return false;
    }
    return !mob_at(state, level, row, col) || (row == old_row && col == old_col);
}

typedef struct { float physical, fire, ice; } Damage;

Damage mob_damage_vector(int type, int mob_class) {
    static const float damage[NUM_MOB_TYPES][4][3] = {
        {{0,0,0},{2,0,0},{0,0,0},{2,0,0}}, {{0,0,0},{4,0,0},{0,0,0},{4,0,0}},
        {{0,0,0},{3,0,0},{0,0,0},{0,3,0}}, {{0,0,0},{5,0,0},{0,0,0},{0,0,3}},
        {{0,0,0},{6,0,0},{0,0,0},{5,0,0}}, {{0,0,0},{6,1,1},{0,0,0},{4,3,3}},
        {{0,0,0},{3,5,0},{0,0,0},{3,5,0}}, {{0,0,0},{4,0,5},{0,0,0},{4,0,5}},
    };
    const float* d = damage[clampi(type, 0, 7)][clampi(mob_class, 0, 3)];
    return (Damage){d[0], d[1], d[2]};
}

float damage_to_mob(Damage damage, int type, int mob_class) {
    static const float defense[NUM_MOB_TYPES][4][3] = {
        {{0,0,0},{0,0,0},{0,0,0},{0,0,0}},
        {{0,0,0},{0,0,0},{0,0,0},{0,0,0}},
        {{0,0,0},{0,0,0},{0,0,0},{0,0,0}},
        {{0,0,0},{0,0,0},{0,0,0},{0,0,0}},
        {{0,0,0},{.5f,0,0},{.5f,0,0},{0,0,0}},
        {{0,0,0},{.2f,0,0},{0,0,0},{0,0,0}},
        {{0,0,0},{.9f,1,0},{.9f,1,0},{0,0,0}},
        {{0,0,0},{.9f,0,1},{.9f,0,1},{0,0,0}},
    };
    const float* d = defense[clampi(type, 0, 7)][clampi(mob_class, 0, 3)];
    return damage.physical * (1-d[0]) + damage.fire * (1-d[1]) + damage.ice * (1-d[2]);
}

float damage_to_player(const State* state, Damage damage) {
    float physical_defense = 0, fire_defense = 0, ice_defense = 0;
    for (int i = 0; i < 4; i++) {
        physical_defense += 0.1f * state->inventory.armour[i];
        fire_defense += 0.2f * (state->armour_enchantments[i] == 1);
        ice_defense += 0.2f * (state->armour_enchantments[i] == 2);
    }
    float coeff = fighting_boss(state) ? 1.5f : 1.0f;
    return coeff * (damage.physical * (1 - physical_defense)
        + damage.fire * (1 - fire_defense) + damage.ice * (1 - ice_defense));
}

bool damage_mob_at(State* state, int level, int row, int col, float damage,
        bool can_eat, bool can_get_achievement) {
    int mob_class;
    int slot;
    if (!find_mob_at(state, level, row, col, &mob_class, &slot)) {
        return false;
    }
    Mobs* mobs = mobs_for_class(state, level, mob_class);
    if (!mobs->mask[slot]) {
        return false;
    }

    mobs->health[slot] -= damage;
    if (mobs->health[slot] > 0.0f) {
        return true;
    }

    int type_id = mobs->type_id[slot];
    mobs->mask[slot] = false;
    set_mob_bit(state, level, row, col, false);
    state->monsters_killed[level] += mob_class == MOB_PASSIVE ? 0 : 1;
    if (can_get_achievement) {
        static const int achievements[3][8] = {
            {ACH_EAT_COW, ACH_EAT_BAT, ACH_EAT_SNAIL, 0, 0, 0, 0, 0},
            {ACH_DEFEAT_ZOMBIE, ACH_DEFEAT_GNOME_WARRIOR, ACH_DEFEAT_ORC_SOLIDER,
                ACH_DEFEAT_LIZARD, ACH_DEFEAT_KNIGHT, ACH_DEFEAT_TROLL,
                ACH_DEFEAT_PIGMAN, ACH_DEFEAT_FROST_TROLL},
            {ACH_DEFEAT_SKELETON, ACH_DEFEAT_GNOME_ARCHER, ACH_DEFEAT_ORC_MAGE,
                ACH_DEFEAT_KOBOLD, ACH_DEFEAT_ARCHER, ACH_DEFEAT_DEEP_THING,
                ACH_DEFEAT_FIRE_ELEMENTAL, ACH_DEFEAT_ICE_ELEMENTAL},
        };
        state->achievements[achievements[clampi(mob_class, 0, 2)][clampi(type_id, 0, 7)]] = 1;
    }

    if (mob_class == MOB_PASSIVE && can_eat) {
        state->player_food = clampi(state->player_food + 6, 0, max_need(state));
        state->player_hunger = 0.0f;
    }
    return true;
}

bool spawn_projectile(State* state, bool from_player, int projectile_type,
        int row, int col, int dir_row, int dir_col) {
    int level = state->player_level;
    Mobs* projectiles = from_player ? &state->player_projectiles[level] : &state->mob_projectiles[level];
    int (*directions)[MAX_PLAYER_PROJECTILES][2] =
        from_player ? state->player_projectile_directions : state->mob_projectile_dirs;
    for (int i = 0; i < MAX_PLAYER_PROJECTILES; i++) {
        if (projectiles->mask[i]) {
            continue;
        }
        projectiles->position[i][0] = row;
        projectiles->position[i][1] = col;
        Damage d = mob_damage_vector(projectile_type, MOB_PROJECTILE);
        projectiles->health[i] = d.physical + d.fire + d.ice;
        projectiles->attack_cooldown[i] = 0;
        projectiles->type_id[i] = projectile_type;
        projectiles->mask[i] = true;
        directions[level][i][0] = dir_row;
        directions[level][i][1] = dir_col;
        return true;
    }
    return false;
}

void update_projectile_set(State* state, bool from_player) {
    int level = state->player_level;
    for (int i = 0; i < MAX_PLAYER_PROJECTILES; i++) {
        if (from_player) {
            Mobs* projectiles = &state->player_projectiles[level];
            if (!projectiles->mask[i]) {
                continue;
            }
            int old_row = projectiles->position[i][0];
            int old_col = projectiles->position[i][1];
            int proposed_row = old_row + state->player_projectile_directions[level][i][0];
            int proposed_col = old_col + state->player_projectile_directions[level][i][1];
            int ptype = projectiles->type_id[i];
            Damage vector = mob_damage_vector(ptype, MOB_PROJECTILE);
            bool arrow = ptype == PROJECTILE_ARROW || ptype == PROJECTILE_ARROW2;
            if (arrow && state->bow_enchantment == 1) {
                vector.fire += vector.physical * 0.5f;
            }
            if (arrow && state->bow_enchantment == 2) {
                vector.ice += vector.physical * 0.5f;
            }
            float coeff = 1.0f;
            if (arrow) {
                coeff = 1.0f + 0.2f * (state->player_dexterity - 1);
            } else if (ptype == PROJECTILE_FIREBALL || ptype == PROJECTILE_ICEBALL) {
                coeff = 1.0f + 0.5f * (state->player_intelligence - 1);
            }
            vector.physical *= coeff;
            vector.fire *= coeff;
            vector.ice *= coeff;

            bool hit_old = false;
            int mob_class;
            int mob_slot;
            if (find_mob_at(state, level, old_row, old_col, &mob_class, &mob_slot)) {
                Mobs* target = mobs_for_class(state, level, mob_class);
                hit_old = damage_mob_at(
                    state, level, old_row, old_col,
                    damage_to_mob(vector, target->type_id[mob_slot], mob_class),
                    false, true
                );
            }

            Damage second = vector;
            if (hit_old) {
                second.physical = 0.0f;
                second.fire = 0.0f;
                second.ice = 0.0f;
            }
            bool hit_new = false;
            if (find_mob_at(state, level, proposed_row, proposed_col, &mob_class, &mob_slot)) {
                Mobs* target = mobs_for_class(state, level, mob_class);
                hit_new = damage_mob_at(
                    state, level, proposed_row, proposed_col,
                    damage_to_mob(second, target->type_id[mob_slot], mob_class),
                    false, true
                );
            }

            bool proposed_in_bounds = proposed_row >= 0 && proposed_row < MAP_SIZE
                && proposed_col >= 0 && proposed_col < MAP_SIZE;
            int proposed_block = proposed_in_bounds ? state->map[level][proposed_row][proposed_col] : 0;
            bool in_wall = is_solid_block(proposed_block) && proposed_block != BLOCK_WATER;
            bool keep = proposed_in_bounds && !in_wall && !hit_old && !hit_new;
            projectiles->position[i][0] = proposed_row;
            projectiles->position[i][1] = proposed_col;
            projectiles->mask[i] = keep;
        } else {
            Mobs* projectiles = &state->mob_projectiles[level];
            if (!projectiles->mask[i]) {
                continue;
            }
            int old_row = projectiles->position[i][0];
            int old_col = projectiles->position[i][1];
            int proposed_row = old_row + state->mob_projectile_dirs[level][i][0];
            int proposed_col = old_col + state->mob_projectile_dirs[level][i][1];
            bool proposed_in_player = proposed_row == state->player_position[0]
                && proposed_col == state->player_position[1];
            bool proposed_in_bounds = proposed_row >= 0 && proposed_row < MAP_SIZE
                && proposed_col >= 0 && proposed_col < MAP_SIZE;
            int proposed_block = proposed_in_bounds ? state->map[level][proposed_row][proposed_col] : 0;
            bool in_wall = is_solid_block(proposed_block) && proposed_block != BLOCK_WATER;
            bool in_mob = mob_at(state, level, proposed_row, proposed_col)
                || (state->player_position[0] == proposed_row
                    && state->player_position[1] == proposed_col);
            bool keep_moving = proposed_in_bounds && !in_wall && !in_mob;
            bool hit_player = (
                (old_row == state->player_position[0] && old_col == state->player_position[1])
                || proposed_in_player
            );
            keep_moving = keep_moving && !hit_player;
            bool hit_bench = proposed_block == BLOCK_FURNACE
                || proposed_block == BLOCK_CRAFTING_TABLE;
            int new_block = hit_bench ? BLOCK_PATH : proposed_block;

            projectiles->position[i][0] = proposed_row;
            projectiles->position[i][1] = proposed_col;
            projectiles->mask[i] = keep_moving;
            if (hit_player) {
                state->player_health -= damage_to_player(
                    state, mob_damage_vector(projectiles->type_id[i], MOB_PROJECTILE));
                state->is_sleeping = false;
                state->is_resting = false;
            }
            if ((unsigned)proposed_row < MAP_SIZE && (unsigned)proposed_col < MAP_SIZE) {
                set_block(state, level, proposed_row, proposed_col, new_block);
            }
        }
    }
}

int floor_mob_type(int level, int mob_class) {
    static const int types[NUM_LEVELS][3] = {
        {0, 0, 0}, {2, 2, 2}, {1, 1, 1}, {2, 3, 3}, {2, 4, 4},
        {1, 5, 5}, {1, 6, 6}, {1, 7, 7}, {0, 0, 0},
    };
    return types[clampi(level, 0, NUM_LEVELS - 1)][clampi(mob_class, 0, 2)];
}

// Count cardinal neighbours blocked to local melee mobs on `level` (terrain-only, exact to Craftax physics;
// in particular F3 Sewers melee mobs traverse water, so water is NOT counted as shelter on F3).
static inline int cx_sleep_melee_blocked(const State* state, int level) {
    static const int dirs[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    int pr = state->player_position[0];
    int pc = state->player_position[1];
    int mtype = floor_mob_type(level, MOB_MELEE);
    int b = 0;
    for (int d = 0; d < 4; d++) {
        int nr = pr + dirs[d][0];
        int nc = pc + dirs[d][1];
        if (nr < 0 || nr >= MAP_SIZE || nc < 0 || nc >= MAP_SIZE) {
            b++;
        } else if (mob_terrain_blocked(mtype, MOB_MELEE, state->map[level][nr][nc])) {
            b++;
        }
    }
    return b;
}

int collect_spawn_cells(const State* state, int level, int min_exclusive,
        int max_exclusive, bool boss, bool water_only, int* rows, int* cols) {
    const uint64_t* terrain = boss
        ? state->spawn_grave[level]
        : (water_only ? state->spawn_water[level] : state->spawn_land[level]);

    int pr = state->player_position[0];
    int pc = state->player_position[1];
    int limit = MOB_DESPAWN_DISTANCE - 1;
    int r0 = pr - limit;
    int r1 = pr + limit;
    int c0 = pc - limit;
    int c1 = pc + limit;
    if (r0 < 0) {
        r0 = 0;
    }
    if (r1 > MAP_SIZE - 1) {
        r1 = MAP_SIZE - 1;
    }
    if (c0 < 0) {
        c0 = 0;
    }
    if (c1 > MAP_SIZE - 1) {
        c1 = MAP_SIZE - 1;
    }
    uint64_t col_mask = (~0ull << c0) & ((1ull << (c1 + 1)) - 1);
    int count = 0;
    for (int row = r0; row <= r1; row++) {
        int dr = row - pr;
        int dr2 = dr * dr;
        uint64_t bits = terrain[row] & ~state->mob_bits[level][row] & col_mask;
        while (bits) {
            int col = __builtin_ctzll(bits);
            bits &= bits - 1;
            int dc = col - pc;
            int distance2 = dr2 + dc * dc;
            if (distance2 > min_exclusive && distance2 < max_exclusive) {
                rows[count] = row;
                cols[count] = col;
                count++;
            }
        }
    }
    return count;
}

void spawn_into_slot(State* state, int level, Mobs* mobs, int slot, int mob_class,
        int type_id, int row, int col) {
    static const float passive_health[NUM_MOB_TYPES] = {3, 4, 6, 8, 0, 0, 0, 0};
    static const float melee_health[NUM_MOB_TYPES] = {5, 7, 9, 11, 12, 20, 20, 24};
    static const float ranged_health[NUM_MOB_TYPES] = {3, 5, 6, 8, 12, 4, 14, 16};
    int idx = clampi(type_id, 0, NUM_MOB_TYPES - 1);
    float health = melee_health[idx];
    if (mob_class == MOB_PASSIVE) {
        health = passive_health[idx];
    } else if (mob_class == MOB_RANGED) {
        health = ranged_health[idx];
    }
    mobs->position[slot][0] = row;
    mobs->position[slot][1] = col;
    mobs->health[slot] = health;
    mobs->mask[slot] = true;
    set_mob_bit(state, level, row, col, true);
}

void count_and_empty(const Mobs* mobs, int slots, int* count, int* empty) {
    int n = 0;
    int first = 0;
    bool found = false;
    for (int i = 0; i < slots; i++) {
        n += mobs->mask[i] ? 1 : 0;
        if (!mobs->mask[i] && !found) {
            first = i;
            found = true;
        }
    }
    *count = n;
    *empty = first;
}

void choose_direction(unsigned int* rng, int count, int direction[2]) {
    int choice = rng_int(rng, 0, count);
    direction[0] = 0;
    direction[1] = 0;
    if (choice == 0) {
        direction[1] = -1;
    } else if (choice == 1) {
        direction[1] = 1;
    } else if (choice == 2) {
        direction[0] = -1;
    } else if (choice == 3) {
        direction[0] = 1;
    }
}

int choose_player_axis(unsigned int* rng, int distance_row, int distance_col) {
    int total = distance_row + distance_col;
    if (total == 0) {
        return 1;
    }
    int maximum = distance_row > distance_col ? distance_row : distance_col;
    float weights[2] = {
        distance_row == maximum ? 1.0f / total : 0.0f,
        distance_col == maximum ? 1.0f / total : 0.0f,
    };
    return choose_weighted(rng, weights, 2);
}

void move_melee_slot(State* state, int level, int slot, unsigned int* rng) {
    Mobs* mobs = &state->melee_mobs[level];
    bool alive = mobs->mask[slot];
    int old_row = mobs->position[slot][0];
    int old_col = mobs->position[slot][1];
    int type_id = mobs->type_id[slot];
    int cooldown = mobs->attack_cooldown[slot];

    int random_dir[2];
    choose_direction(rng, 4, random_dir);
    int distance_row = abs(state->player_position[0] - old_row);
    int distance_col = abs(state->player_position[1] - old_col);
    int axis = choose_player_axis(rng, distance_row, distance_col);
    int player_dir[2] = {0, 0};
    if (axis == 0) {
        int dr = state->player_position[0] - old_row;
        player_dir[0] = (dr > 0) - (dr < 0);
    } else {
        int dc = state->player_position[1] - old_col;
        player_dir[1] = (dc > 0) - (dc < 0);
    }
    int dist = distance_row + distance_col;
    float chase_roll = rng_f32(rng);
    bool chase = (dist < 10 || fighting_boss(state)) && chase_roll < 0.75f;
    int proposed_row = chase ? old_row + player_dir[0] : old_row + random_dir[0];
    int proposed_col = chase ? old_col + player_dir[1] : old_col + random_dir[1];
    bool attacking = dist == 1 && cooldown <= 0 && alive;
    if (attacking) {
        proposed_row = old_row;
        proposed_col = old_col;
        Damage damage = mob_damage_vector(type_id, MOB_MELEE);
        float sleep = 1.0f + 2.5f * state->is_sleeping;
        damage.physical *= sleep;
        damage.fire *= sleep;
        damage.ice *= sleep;
        state->player_health -= damage_to_player(state, damage);
        state->achievements[ACH_WAKE_UP] = state->achievements[ACH_WAKE_UP] || state->is_sleeping;
        state->is_sleeping = false;
        state->is_resting = false;
    }
    int new_cooldown = attacking ? 5 : cooldown - 1;
    bool valid = valid_typed_mob_position(state, level, MOB_MELEE, type_id,
        proposed_row, proposed_col, old_row, old_col);
    int new_row = valid ? proposed_row : old_row;
    int new_col = valid ? proposed_col : old_col;
    bool keep = alive && (dist < MOB_DESPAWN_DISTANCE || fighting_boss(state));
    if (alive) {
        move_mob_occupancy(state, level, old_row, old_col, new_row, new_col, keep);
    }
    mobs->position[slot][0] = new_row;
    mobs->position[slot][1] = new_col;
    mobs->attack_cooldown[slot] = new_cooldown;
    mobs->mask[slot] = keep;
}

void move_passive_slot(State* state, int level, int slot, unsigned int* rng) {
    Mobs* mobs = &state->passive_mobs[level];
    bool alive = mobs->mask[slot];
    int old_row = mobs->position[slot][0];
    int old_col = mobs->position[slot][1];
    int type_id = mobs->type_id[slot];
    int direction[2];
    choose_direction(rng, 8, direction);
    int proposed_row = old_row + direction[0];
    int proposed_col = old_col + direction[1];
    bool valid = valid_typed_mob_position(state, level, MOB_PASSIVE, type_id,
        proposed_row, proposed_col, old_row, old_col);
    int new_row = valid ? proposed_row : old_row;
    int new_col = valid ? proposed_col : old_col;
    int dist = abs(state->player_position[0] - old_row) + abs(state->player_position[1] - old_col);
    bool keep = alive && dist < MOB_DESPAWN_DISTANCE;
    if (alive) {
        move_mob_occupancy(state, level, old_row, old_col, new_row, new_col, keep);
    }
    mobs->position[slot][0] = new_row;
    mobs->position[slot][1] = new_col;
    mobs->mask[slot] = keep;
}

void move_ranged_slot(State* state, int level, int slot, unsigned int* rng) {
    Mobs* mobs = &state->ranged_mobs[level];
    bool alive = mobs->mask[slot];
    int old_row = mobs->position[slot][0];
    int old_col = mobs->position[slot][1];
    int type_id = mobs->type_id[slot];
    int cooldown = mobs->attack_cooldown[slot];

    int random_dir[2];
    choose_direction(rng, 4, random_dir);
    int distance_row = abs(state->player_position[0] - old_row);
    int distance_col = abs(state->player_position[1] - old_col);
    int axis = choose_player_axis(rng, distance_row, distance_col);
    int player_dir[2] = {0, 0};
    if (axis == 0) {
        int dr = state->player_position[0] - old_row;
        player_dir[0] = (dr > 0) - (dr < 0);
    } else {
        int dc = state->player_position[1] - old_col;
        player_dir[1] = (dc > 0) - (dc < 0);
    }
    int dist = distance_row + distance_col;
    int proposed_row = dist >= 6 ? old_row + player_dir[0] : old_row + random_dir[0];
    int proposed_col = dist >= 6 ? old_col + player_dir[1] : old_col + random_dir[1];
    if (dist <= 3) {
        proposed_row = old_row - player_dir[0];
        proposed_col = old_col - player_dir[1];
    }
    if (rng_f32(rng) <= 0.85f) {
        proposed_row = old_row + random_dir[0];
        proposed_col = old_col + random_dir[1];
    }
    bool valid = valid_typed_mob_position(state, level, MOB_RANGED, type_id,
        proposed_row, proposed_col, old_row, old_col);
    bool attacking = ((dist >= 4 && dist <= 5) || (dist <= 3 && !valid)) && cooldown <= 0 && alive;
    if (attacking) {
        static const int projectile[8] = {
            PROJECTILE_ARROW, PROJECTILE_ARROW, PROJECTILE_FIREBALL, PROJECTILE_DAGGER,
            PROJECTILE_ARROW2, PROJECTILE_SLIMEBALL, PROJECTILE_FIREBALL2, PROJECTILE_ICEBALL2
        };
        spawn_projectile(state, false, projectile[clampi(type_id, 0, 7)],
            old_row, old_col, player_dir[0], player_dir[1]);
        proposed_row = old_row;
        proposed_col = old_col;
    }
    int new_cooldown = attacking ? 4 : cooldown - 1;
    valid = valid_typed_mob_position(state, level, MOB_RANGED, type_id,
        proposed_row, proposed_col, old_row, old_col);
    int new_row = valid ? proposed_row : old_row;
    int new_col = valid ? proposed_col : old_col;
    bool keep = alive && (dist < MOB_DESPAWN_DISTANCE || fighting_boss(state));
    if (alive) {
        move_mob_occupancy(state, level, old_row, old_col, new_row, new_col, keep);
    }
    mobs->position[slot][0] = new_row;
    mobs->position[slot][1] = new_col;
    mobs->attack_cooldown[slot] = new_cooldown;
    mobs->mask[slot] = keep;
}

void compute_action_mask(Craftax* env) {
    unsigned char* m = env->agents[0].action_mask;
    if (m == NULL) {
        return;
    }
    if (!env->use_action_mask) {
        memset(m, 1, ATN_DIM);
        return;
    }
    const State* s = &env->state;
    const Inventory* inv = &s->inventory;
    memset(m, 0, ATN_DIM);
    m[ACTION_NOOP] = 1;
    if (s->is_sleeping || s->is_resting) {
        return;
    }
    m[ACTION_LEFT] = m[ACTION_RIGHT] = m[ACTION_UP] = m[ACTION_DOWN] = m[ACTION_DO] = 1;
    m[ACTION_SLEEP] = s->player_energy < max_need(s);
    m[ACTION_REST] = s->player_health < max_health(s);
    m[ACTION_PLACE_STONE] = m[ACTION_PLACE_FURNACE] = inv->stone > 0;
    m[ACTION_PLACE_TABLE] = inv->wood >= 2;
    m[ACTION_PLACE_PLANT] = inv->sapling > 0;
    m[ACTION_PLACE_TORCH] = inv->torches > 0;
    m[ACTION_MAKE_WOOD_PICKAXE] = inv->wood > 0 && inv->pickaxe < 1;
    m[ACTION_MAKE_STONE_PICKAXE] = inv->wood > 0 && inv->stone > 0 && inv->pickaxe < 2;
    m[ACTION_MAKE_IRON_PICKAXE] = inv->wood > 0 && inv->stone > 0 && inv->iron > 0
        && inv->coal > 0 && inv->pickaxe < 3;
    m[ACTION_MAKE_DIAMOND_PICKAXE] = inv->wood > 0 && inv->diamond >= 3 && inv->pickaxe < 4;
    m[ACTION_MAKE_WOOD_SWORD] = inv->wood > 0 && inv->sword < 1;
    m[ACTION_MAKE_STONE_SWORD] = inv->wood > 0 && inv->stone > 0 && inv->sword < 2;
    m[ACTION_MAKE_IRON_SWORD] = inv->wood > 0 && inv->stone > 0 && inv->iron > 0
        && inv->coal > 0 && inv->sword < 3;
    m[ACTION_MAKE_DIAMOND_SWORD] = inv->wood > 0 && inv->diamond >= 2 && inv->sword < 4;
    m[ACTION_MAKE_ARROW] = inv->wood > 0 && inv->stone > 0 && inv->arrows < 99;
    m[ACTION_MAKE_TORCH] = inv->wood > 0 && inv->coal > 0 && inv->torches < 99;
    int missing_iron = 0;
    int missing_diamond = 0;
    int armour = 0;
    for (int k = 0; k < 4; k++) {
        missing_iron += inv->armour[k] < 1;
        missing_diamond += inv->armour[k] < 2;
        armour += inv->armour[k];
    }
    m[ACTION_MAKE_IRON_ARMOUR] = missing_iron && inv->iron >= 3 && inv->coal >= 3;
    m[ACTION_MAKE_DIAMOND_ARMOUR] = missing_diamond && inv->diamond >= 3;
    int item = s->item_map[s->player_level][s->player_position[0]][s->player_position[1]];
    m[ACTION_DESCEND] = item == ITEM_LADDER_DOWN
        && s->monsters_killed[s->player_level] >= MONSTERS_KILLED_TO_CLEAR_LEVEL
        && s->player_level < NUM_LEVELS - 1;
    m[ACTION_ASCEND] = item == ITEM_LADDER_UP && s->player_level > 0;
    m[ACTION_SHOOT_ARROW] = inv->bow > 0 && inv->arrows > 0;
    m[ACTION_CAST_FIREBALL] = s->learned_spells[0] && s->player_mana >= 2;
    m[ACTION_CAST_ICEBALL] = s->learned_spells[1] && s->player_mana >= 2;
    if (env->mask_proj_slots) {
        const Mobs* projectiles = &s->player_projectiles[s->player_level];
        bool room = false;
        for (int i = 0; i < MAX_PLAYER_PROJECTILES; i++) {
            room |= !projectiles->mask[i];
        }
        m[ACTION_SHOOT_ARROW] &= room;
        m[ACTION_CAST_FIREBALL] &= room;
        m[ACTION_CAST_ICEBALL] &= room;
    }
    for (int k = 0; k < NUM_POTIONS; k++) {
        m[ACTION_DRINK_POTION_RED + k] = inv->potions[k] > 0;
    }
    m[ACTION_READ_BOOK] = inv->books > 0;
    int edir[2];
    action_to_direction(s->player_direction, edir);
    int erow = s->player_position[0] + edir[0];
    int ecol = s->player_position[1] + edir[1];
    int eblock = (erow >= 0 && erow < MAP_SIZE && ecol >= 0 && ecol < MAP_SIZE)
        ? s->map[s->player_level][erow][ecol] : 0;
    int elem = eblock == BLOCK_ENCHANTMENT_TABLE_FIRE ? 1 :
        (eblock == BLOCK_ENCHANTMENT_TABLE_ICE ? 2 : 0);
    bool can_enchant = elem != 0 && s->player_mana >= 9
        && (elem == 1 ? inv->ruby : inv->sapphire) > 0;
    bool armour_changes = false;
    for (int k = 0; k < 4; k++) {
        armour_changes |= (s->armour_enchantments[k] != elem);
    }
    m[ACTION_ENCHANT_SWORD] = can_enchant && inv->sword > 0 && s->sword_enchantment != elem;
    m[ACTION_ENCHANT_ARMOUR] = can_enchant && armour > 0 && armour_changes;
    m[ACTION_ENCHANT_BOW] = can_enchant && inv->bow > 0 && s->bow_enchantment != elem;
    m[ACTION_LEVEL_UP_DEXTERITY] = s->player_xp > 0 && s->player_dexterity < MAX_ATTRIBUTE;
    m[ACTION_LEVEL_UP_STRENGTH] = s->player_xp > 0 && s->player_strength < MAX_ATTRIBUTE;
    m[ACTION_LEVEL_UP_INTELLIGENCE] = s->player_xp > 0 && s->player_intelligence < MAX_ATTRIBUTE;
    // Annealed Partial-Build Masking: singleton-force the assigned early stat upgrade when XP > 0.
    // Stored mask yields pi(a*|s,M)=1, log_pi=0, grad=0 on this tick while critic & downstream learn cleanly.
    if (env->build_forced && env->build_forced_idx < 2 && s->player_xp > 0) {
        int ta = (int)env->build_forced_acts[env->build_forced_idx];
        if (ta >= 0 && ta < ATN_DIM && m[ta]) {
            memset(m, 0, ATN_DIM);
            m[ta] = 1;
            return;
        }
    }
}

// Mirror world: the same game, shown with every fire thing and its ice twin exchanged. Blocks: sapphire/ruby ore,
// fire/ice grass, fire tree/ice shrub, fire/ice enchantment table. Creatures: pigman/frost troll, fire/ice elemental.
// Projectiles: fireball/iceball (both sides), fireball2/iceball2. Player numbers: sapphire/ruby counts, the six
// enchantments (1 fire <-> 2 ice), the two spell flags. The mask of the two spell actions is exchanged too; puf_step
// exchanges the chosen spell back.
static inline float mirror_pair(float v, float a, float b) {
    return v == a ? b : (v == b ? a : v);
}

static inline int cx_mirror_active(const Craftax* env) {
    return env->mirror && (!env->mirror_exclude_boss || env->state.player_level != NUM_LEVELS - 1);
}

static void mirror_observation(Craftax* env) {
    float* obs = env->agents[0].observations;
    for (int cell = 0; cell < OBS_ROWS * OBS_COLS; cell++) {
        float* t = obs + cell * OBS_TILE_CHANNELS;
        t[0] = mirror_pair(mirror_pair(mirror_pair(t[0], BLOCK_SAPPHIRE, BLOCK_RUBY),
            BLOCK_FIRE_GRASS, BLOCK_ICE_GRASS),
            BLOCK_ENCHANTMENT_TABLE_FIRE, BLOCK_ENCHANTMENT_TABLE_ICE);
        t[3] = mirror_pair(t[3], 7, 8);                       // melee: pigman / frost troll (type + 1)
        t[5] = mirror_pair(t[5], 7, 8);                       // ranged: fire / ice elemental
        t[6] = mirror_pair(mirror_pair(t[6], PROJECTILE_FIREBALL2 + 1, PROJECTILE_ICEBALL2 + 1),
            PROJECTILE_FIREBALL + 1, PROJECTILE_ICEBALL + 1); // creatures' projectiles
        t[7] = mirror_pair(t[7], PROJECTILE_FIREBALL + 1, PROJECTILE_ICEBALL + 1);   // the player's spells in flight
    }
    float* s = obs + OBS_ROWS * OBS_COLS * OBS_TILE_CHANNELS;
    float tmp = s[5]; s[5] = s[6]; s[6] = tmp;               // sapphire <-> ruby
    tmp = s[46]; s[46] = s[47]; s[47] = tmp;                 // knows fireball <-> knows iceball
    static const int ench[6] = {13, 14, 39, 40, 41, 42};      // sword, bow, four armour pieces
    for (int k = 0; k < 6; k++) {
        s[ench[k]] = mirror_pair(s[ench[k]], 1.0f, 2.0f);
    }
    unsigned char* m = env->agents[0].action_mask;
    if (m != NULL) {
        unsigned char c = m[ACTION_CAST_FIREBALL];
        m[ACTION_CAST_FIREBALL] = m[ACTION_CAST_ICEBALL];
        m[ACTION_CAST_ICEBALL] = c;
    }
}

static void flip_observation(Craftax* env) {
    float* obs = env->agents[0].observations;
    const int stride_row = OBS_COLS * OBS_TILE_CHANNELS;
    if (env->flip_h) {
        for (int r = 0; r < OBS_ROWS; r++) {
            for (int c = 0; c < OBS_COLS / 2; c++) {
                float* a = obs + (r * OBS_COLS + c) * OBS_TILE_CHANNELS;
                float* b = obs + (r * OBS_COLS + (OBS_COLS - 1 - c)) * OBS_TILE_CHANNELS;
                for (int ch = 0; ch < OBS_TILE_CHANNELS; ch++) {
                    float t = a[ch]; a[ch] = b[ch]; b[ch] = t;
                }
            }
        }
        float* s = obs + OBS_ROWS * stride_row;
        float t = s[31]; s[31] = s[32]; s[32] = t;   // ACTION_LEFT <-> ACTION_RIGHT
        unsigned char* m = env->agents[0].action_mask;
        if (m != NULL) {
            unsigned char mc = m[ACTION_LEFT];
            m[ACTION_LEFT] = m[ACTION_RIGHT];
            m[ACTION_RIGHT] = mc;
        }
    }
    if (env->flip_v) {
        for (int r = 0; r < OBS_ROWS / 2; r++) {
            float* a = obs + r * stride_row;
            float* b = obs + (OBS_ROWS - 1 - r) * stride_row;
            for (int k = 0; k < stride_row; k++) {
                float t = a[k]; a[k] = b[k]; b[k] = t;
            }
        }
        float* s = obs + OBS_ROWS * stride_row;
        float t = s[33]; s[33] = s[34]; s[34] = t;   // ACTION_UP <-> ACTION_DOWN
        unsigned char* m = env->agents[0].action_mask;
        if (m != NULL) {
            unsigned char mc = m[ACTION_UP];
            m[ACTION_UP] = m[ACTION_DOWN];
            m[ACTION_DOWN] = mc;
        }
    }
}

static void cx_update_aux_gate(Craftax* env);
static void cx_update_opp_target(Craftax* env);

void compute_observations(Craftax* env) {
    State* state = &env->state;
    float* obs = env->agents[0].observations;
    const int map_obs = OBS_ROWS * OBS_COLS * OBS_TILE_CHANNELS;
    memset(obs, 0, map_obs * sizeof(float));

    int level = state->player_level;
    int row = state->player_position[0];
    int col = state->player_position[1];
    int row_radius = OBS_ROWS / 2;
    int col_radius = OBS_COLS / 2;
    int r0 = clampi(-row, -row_radius, row_radius);
    int r1 = clampi(MAP_SIZE - 1 - row, -row_radius, row_radius);
    int c0 = clampi(-col, -col_radius, col_radius);
    int c1 = clampi(MAP_SIZE - 1 - col, -col_radius, col_radius);

    // Add map information
    for (int r = r0; r <= r1; r++) {
        int obs_row = row + r;
        uint8_t* map_row = state->map[level][obs_row];
        uint8_t* item_row = state->item_map[level][obs_row];
        uint8_t* light_row = state->light_map[level][obs_row];
        float* tile = obs + ((r + row_radius) * OBS_COLS + (c0 + col_radius)) * OBS_TILE_CHANNELS;
        for (int c = c0; c <= c1; c++) {
            int obs_col = col + c;
            if (light_row[obs_col] > VISIBLE_LIGHT_THRESHOLD) {
                tile[0] = map_row[obs_col];
                tile[1] = item_row[obs_col] + 1;
                tile[2] = 1.0f;
            }
            tile += OBS_TILE_CHANNELS;
        }
    }
    // Add mob information
    write_mob_obs(obs, state, &state->melee_mobs[level], MAX_MELEE_MOBS, 0);
    write_mob_obs(obs, state, &state->passive_mobs[level], MAX_PASSIVE_MOBS, 1);
    write_mob_obs(obs, state, &state->ranged_mobs[level], MAX_RANGED_MOBS, 2);
    write_mob_obs(obs, state, &state->mob_projectiles[level], MAX_MOB_PROJECTILES, 3);
    write_mob_obs(obs, state, &state->player_projectiles[level], MAX_PLAYER_PROJECTILES, 4);

    int obs_idx = map_obs;

    // Inventory and player stats
    obs[obs_idx++] = sqrtf(state->inventory.wood) / 10.0f;
    obs[obs_idx++] = sqrtf(state->inventory.stone) / 10.0f;
    obs[obs_idx++] = sqrtf(state->inventory.coal) / 10.0f;
    obs[obs_idx++] = sqrtf(state->inventory.iron) / 10.0f;
    obs[obs_idx++] = sqrtf(state->inventory.diamond) / 10.0f;
    obs[obs_idx++] = sqrtf(state->inventory.sapphire) / 10.0f;
    obs[obs_idx++] = sqrtf(state->inventory.ruby) / 10.0f;
    obs[obs_idx++] = sqrtf(state->inventory.sapling) / 10.0f;
    obs[obs_idx++] = sqrtf(state->inventory.torches) / 10.0f;
    obs[obs_idx++] = sqrtf(state->inventory.arrows) / 10.0f;
    obs[obs_idx++] = state->inventory.books / 2.0f;
    obs[obs_idx++] = state->inventory.pickaxe / 4.0f;
    obs[obs_idx++] = state->inventory.sword / 4.0f;
    obs[obs_idx++] = state->sword_enchantment;
    obs[obs_idx++] = state->bow_enchantment;
    obs[obs_idx++] = state->inventory.bow;
    for (int i = 0; i < NUM_POTIONS; i++) {
        obs[obs_idx++] = sqrtf(state->inventory.potions[i]) / 10.0f;
    }

    obs[obs_idx++] = state->player_health / 10.0f;
    obs[obs_idx++] = state->player_food / 10.0f;
    obs[obs_idx++] = state->player_drink / 10.0f;
    obs[obs_idx++] = state->player_energy / 10.0f;
    obs[obs_idx++] = state->player_mana / 10.0f;
    obs[obs_idx++] = state->player_xp / 10.0f;
    obs[obs_idx++] = state->player_dexterity / 10.0f;
    obs[obs_idx++] = state->player_strength / 10.0f;
    obs[obs_idx++] = state->player_intelligence / 10.0f;

    int direction_index = state->player_direction - ACTION_LEFT;
    for (int i = 0; i < 4; i++) {
        obs[obs_idx++] = i == direction_index ? 1.0f : 0.0f;
    }
    for (int i = 0; i < 4; i++) {
        obs[obs_idx++] = state->inventory.armour[i] / 2.0f;
    }
    for (int i = 0; i < 4; i++) {
        obs[obs_idx++] = state->armour_enchantments[i];
    }

    obs[obs_idx++] = state->light_level;
    obs[obs_idx++] = state->is_sleeping ? 1.0f : 0.0f;
    obs[obs_idx++] = state->is_resting ? 1.0f : 0.0f;
    obs[obs_idx++] = state->learned_spells[0] ? 1.0f : 0.0f;
    obs[obs_idx++] = state->learned_spells[1] ? 1.0f : 0.0f;
    obs[obs_idx++] = state->player_level / 10.0f;
    assert(obs_idx - 1 == CRAFTAX_OBS_LEVEL_IDX);
    obs[obs_idx++] = state->monsters_killed[level] >= MONSTERS_KILLED_TO_CLEAR_LEVEL ? 1.0f : 0.0f;
    obs[obs_idx++] = boss_vulnerable(state) ? 1.0f : 0.0f;
    for (int p = 0; p < NUM_POTIONS; p++) {
        int known = (state->potions_tested & (1u << p)) != 0;
        int eff = state->potion_mapping[p];
        for (int e = 0; e < NUM_POTIONS; e++) {
            obs[obs_idx++] = (known && eff == e) ? 1.0f : 0.0f;
        }
    }

    compute_action_mask(env);
    if (cx_mirror_active(env)) {
        mirror_observation(env);
    }
    if (env->flip_h || env->flip_v) {
        flip_observation(env);
    }
    if (env->aux_gate) {
        cx_update_aux_gate(env);
    }
    if (env->opp_target || env->log_rewards) {
        cx_update_opp_target(env);
    }
}

static int key_to_action(void) {
    static const int map[][2] = {
        {KEY_Q, ACTION_NOOP},
        {KEY_W, ACTION_UP},
        {KEY_UP, ACTION_UP},
        {KEY_D, ACTION_RIGHT},
        {KEY_RIGHT, ACTION_RIGHT},
        {KEY_S, ACTION_DOWN},
        {KEY_DOWN, ACTION_DOWN},
        {KEY_A, ACTION_LEFT},
        {KEY_LEFT, ACTION_LEFT},
        {KEY_SPACE, ACTION_DO},
        {KEY_ONE, ACTION_MAKE_WOOD_PICKAXE},
        {KEY_TWO, ACTION_MAKE_STONE_PICKAXE},
        {KEY_THREE, ACTION_MAKE_IRON_PICKAXE},
        {KEY_FOUR, ACTION_MAKE_DIAMOND_PICKAXE},
        {KEY_FIVE, ACTION_MAKE_WOOD_SWORD},
        {KEY_SIX, ACTION_MAKE_STONE_SWORD},
        {KEY_SEVEN, ACTION_MAKE_IRON_SWORD},
        {KEY_EIGHT, ACTION_MAKE_DIAMOND_SWORD},
        {KEY_T, ACTION_PLACE_TABLE},
        {KEY_TAB, ACTION_SLEEP},
        {KEY_R, ACTION_PLACE_STONE},
        {KEY_F, ACTION_PLACE_FURNACE},
        {KEY_P, ACTION_PLACE_PLANT},
        {KEY_E, ACTION_REST},
        {KEY_COMMA, ACTION_ASCEND},
        {KEY_PERIOD, ACTION_DESCEND},
        {KEY_Y, ACTION_MAKE_IRON_ARMOUR},
        {KEY_U, ACTION_MAKE_DIAMOND_ARMOUR},
        {KEY_I, ACTION_SHOOT_ARROW},
        {KEY_O, ACTION_MAKE_ARROW},
        {KEY_G, ACTION_CAST_FIREBALL},
        {KEY_H, ACTION_CAST_ICEBALL},
        {KEY_J, ACTION_PLACE_TORCH},
        {KEY_Z, ACTION_DRINK_POTION_RED},
        {KEY_X, ACTION_DRINK_POTION_GREEN},
        {KEY_C, ACTION_DRINK_POTION_BLUE},
        {KEY_V, ACTION_DRINK_POTION_PINK},
        {KEY_B, ACTION_DRINK_POTION_CYAN},
        {KEY_N, ACTION_DRINK_POTION_YELLOW},
        {KEY_M, ACTION_READ_BOOK},
        {KEY_K, ACTION_ENCHANT_SWORD},
        {KEY_L, ACTION_ENCHANT_ARMOUR},
        {KEY_LEFT_BRACKET, ACTION_MAKE_TORCH},
        {KEY_RIGHT_BRACKET, ACTION_LEVEL_UP_DEXTERITY},
        {KEY_MINUS, ACTION_LEVEL_UP_STRENGTH},
        {KEY_EQUAL, ACTION_LEVEL_UP_INTELLIGENCE},
        {KEY_SEMICOLON, ACTION_ENCHANT_BOW},
    };
    for (int i = 0; i < (int)(sizeof(map) / sizeof(map[0])); i++) {
        if (IsKeyPressed(map[i][0])) {
            return map[i][1];
        }
    }
    return -1;
}

// Shift + action-panel key. 1 = applied, 0 = policy, -1 = skip tick.
static int got_human_input(Craftax* env) {
    int shift = IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT);
    if (!IsWindowReady() || !shift
        || env->state.is_sleeping || env->state.is_resting) {
        return 0;
    }
    int action = key_to_action();
    if (action < 0) {
        return -1;
    }
    env->agents[0].actions[0] = (float)action;
    return 1;
}

static void practice_load_bank(void) {
    if (g_practice_bank) {
        return;
    }
    const char* path = getenv("CRAFTAX_PRACTICE_BANK");
    if (!path || !path[0]) {
        fprintf(stderr, "practice_share > 0 but CRAFTAX_PRACTICE_BANK is not set\n");
        exit(1);
    }
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open practice bank %s\n", path);
        exit(1);
    }
    char magic[4];
    int32_t count = 0, bytes = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "CXPB", 4) != 0
            || fread(&count, 4, 1, f) != 1 || fread(&bytes, 4, 1, f) != 1) {
        fprintf(stderr, "practice bank %s: bad header\n", path);
        exit(1);
    }
    if (bytes != (int32_t)sizeof(State) || count <= 0) {
        fprintf(stderr, "practice bank %s: %d states of %d bytes, this build's State is %d bytes\n",
            path, count, bytes, (int)sizeof(State));
        exit(1);
    }
    g_practice_bank = (State*)malloc((size_t)count * sizeof(State));
    if (!g_practice_bank || fread(g_practice_bank, sizeof(State), count, f) != (size_t)count) {
        fprintf(stderr, "practice bank %s: short file\n", path);
        exit(1);
    }
    fclose(f);
    g_practice_n = count;
    fprintf(stderr, "practice bank %s: %d saved arrivals\n", path, count);
}

// Craftax school v9
// pool_share > 0 caps concurrent practice per buffer. A negative share uses
// actionable normal-game failure mass / 3. Zero disables school.
// pool_max_steps = 0 leaves the native clock in charge. Bursts are optional.
// Modes (env.pool_mode):
//   1 = Arm A (Neon Pro): Flat (stage, log2(stage_steps), obs_hash) buckets + windowed |A| PLR
//   2 = Arm B (Codex):    Backward Predecessor Replay on public milestones + simple uniform archive
//   3 = Arm C (Combined): Backward Predecessor Replay + flat obs/time buckets with windowed |A| PLR
// Zero reads of hidden internal state (boss_progress, monsters_killed, etc.).
#include <pthread.h>
#define CX_BUCKETS 32         // 4 log2(stage_steps) bins x 8 3-bit obs SimHash bins per stage
#define CX_BUCKET_RING 4      // rotating reservoir per bucket
#define CX_ARR_RING 256       // real first-entry arrivals per stage (normal games only)
// Compatibility unit for v5 direct callers. Runtime offers follow pool_period.
#define CX_TRAJ_STRIDE 1
#define CX_PRED_BANK 96       // archived rare-achievement predecessor chains
#define CX_PRED_PER_ACH 12    // cap chains per achievement so no single ach crowds out rarer ones

typedef struct {
    int filled;
    uint32_t cursor;
    CxSnap* ring[CX_BUCKET_RING];
    uint64_t td_n, p_td_n;
    uint64_t td_sum_q, p_td_sum_q;   // fixed-point Q16 mean normalized |A|
    double score_ema;
    uint8_t seen;
    uint64_t last_sel;
    uint32_t sel, p_sel;
} CxBucket;

typedef struct {
    int used;
    int target_ach;
    int stage;                // source stage of the target, independent of rollback distance
    int len;                  // 1..CX_TRAJ_SNAPS
    int cur_idx;              // walks backward len-1 -> 0 as reproduction succeeds
    uint64_t version, last_progress, dist[CX_TRAJ_SNAPS];
    uint64_t rep_n, rep_w;
    CxSnap* snaps[CX_TRAJ_SNAPS];
} CxPredChain;

// Only normal games contribute to the bottleneck distribution.
typedef struct {
    double reach[NUM_LEVELS], mass[NUM_LEVELS];
} CxRates;

static void cx_observe(CxRates* r, int high, int won) {
    // One failure at the highest stage, even if the agent finished lower.
    double a = r->reach[0] ? 0.002 : 1.0;
    for (int L = 0; L < NUM_LEVELS; L++) {
        r->reach[L] += a * ((high >= L) - r->reach[L]);
        r->mass[L] += a * ((!won && high == L) - r->mass[L]);
    }
}

typedef struct {
    int mode;                 // 1=PLR, 2=Predecessor, 3=Combined, 4=Universal Failure Rewind
    double share, target;     // negative share selects auto-fade (modes 1-3: mass/3; mode 4: rewind auto-fade)
    double rewind_max_share;  // mode 4 auto-fade cap (default 0.10; 0 disables mode 4)
    RsSchool* rs;             // mode 4 universal failure rewind scheduler
    CxSlots* slots;
    int buffers;
    int max_steps, period, burst, burst_adaptive, continue_floors;
    double staleness, rank_power, line_floor, start_min, gamma;
    uint64_t refresh_every;
    // Admission, archive pointers, and refresh snapshots share one lock.
    // Capture, restore, bursts and releasing retired snapshots run outside it.
    pthread_mutex_t lock, refresh_lock;
    uint32_t owners;

    // Real first-entry arrival rings per stage (no synthetic stage-zero arrivals)
    CxSnap* arr[NUM_LEVELS][CX_ARR_RING];
    int arr_n[NUM_LEVELS], arr_next[NUM_LEVELS];
    uint64_t arr_commits;

    // Flat (stage, time_bin, obs_hash3) bucket archive
    CxBucket buckets[NUM_LEVELS][CX_BUCKETS];

    // Backward predecessor chains (modes 2 & 3)
    CxPredChain pred[CX_PRED_BANK];
    int pred_n, pred_count[NUM_LEVELS];
    uint32_t pred_cursor;
    CxRates live, rates;       // running observations and last refresh snapshot
    uint64_t pred_recorded, pred_backsteps, pred_fwdsteps;

    // Stage line & bucket clean outcomes (updated under t->lock, tear-free with refresh)
    uint32_t line_att[NUM_LEVELS], line_win[NUM_LEVELS];
    uint32_t p_line_att[NUM_LEVELS], p_line_win[NUM_LEVELS];
    double line_n[NUM_LEVELS], line_w_cnt[NUM_LEVELS];
    double line_w[NUM_LEVELS], line_fail[NUM_LEVELS];
    unsigned stuck_mask;       // atomic bitmask published by cx_rebuild_cdf: bit L iff line_n[L]>=16 && line_fail[L]>0.90
    uint32_t bkt_att[NUM_LEVELS], bkt_win[NUM_LEVELS];
    uint32_t p_bkt_att[NUM_LEVELS], p_bkt_win[NUM_LEVELS];
    double bkt_n[NUM_LEVELS], bkt_w_cnt[NUM_LEVELS], bkt_fail[NUM_LEVELS];
    float bucket_cdf[NUM_LEVELS][CX_BUCKETS];
    int bucket_active[NUM_LEVELS];
    double step_share;
    uint64_t played[2];        // normal/practice decisions since refresh

    // Diagnostics (read-only counters, zero effect on sampling)
    uint64_t steps, commits, last_refresh, refreshes;
    uint64_t starts_line, starts_bucket, starts_pred, bursts, bursts_undone;
    uint64_t burst_pred_att, burst_pred_win;
    uint64_t burst_bkt_att, burst_bkt_win;
    uint64_t hidden_missing, hidden_mismatch, hidden_matched;
    uint64_t pred_att_tot, pred_win_tot;
    uint64_t normal_eps_seen, diag_normal_defeats, diag_practice_defeats;
} CxSchool;

static CxSchool* g_cx = NULL;

static void cx_update_aux_gate(Craftax* env) {
    int level = env->state.player_level;
    uint8_t g = 0;
    unsigned sm = g_cx ? __atomic_load_n(&g_cx->stuck_mask, __ATOMIC_ACQUIRE) : 0u;
    if (level == 8) {
        g |= 1u;
        if (env->pool_game && (sm & (1u << 8))) {
            g |= 2u;
        }
    }
    if (env->pool_game && (unsigned)level < NUM_LEVELS && (sm & (1u << level))) {
        g |= 4u;
    }
    if (level <= 4) {
        g |= 8u;
        if (level >= 2) {
            g |= 16u;
        }
        if (level >= 3) {
            g |= 32u;
        }
    }
    if (level >= 6 && level <= 7) {
        g |= 64u;
    }
    // Bit 7 (gate=8): Surgical thaw for frozen survival/gear habits:
    //  (a) F6-F8 hurt (hp<=6) carrying potions; (b) F1/F3/F4 tired (E<=4) + stone + exposed (blk<=2);
    //  (c) at crafting table with >=3 diamonds and missing diamond armour.
    {
        const State* st = &env->state;
        const Inventory* iv = &st->inventory;
        bool surgical = false;
        if (!st->is_sleeping && !st->is_resting) {
            if (level >= 6 && st->player_health <= 6.0f) {
                for (int pk = 0; pk < NUM_POTIONS; pk++) {
                    if (iv->potions[pk] > 0) { surgical = true; break; }
                }
            }
            if (!surgical && (level == 1 || level == 3 || level == 4)
                    && st->player_energy <= 4 && iv->stone > 0
                    && cx_sleep_melee_blocked(st, level) <= 2) {
                surgical = true;
            }
            if (!surgical && iv->diamond >= 3) {
                bool miss_dia = false;
                for (int k = 0; k < 4; k++) miss_dia |= (iv->armour[k] < 2);
                if (miss_dia) {
                    static const int nb8[8][2] = {
                        {0,-1},{0,1},{-1,0},{1,0},{-1,-1},{-1,1},{1,-1},{1,1}
                    };
                    for (int k = 0; k < 8; k++) {
                        int nr = st->player_position[0] + nb8[k][0];
                        int nc = st->player_position[1] + nb8[k][1];
                        if ((unsigned)nr < MAP_SIZE && (unsigned)nc < MAP_SIZE
                                && st->map[level][nr][nc] == BLOCK_CRAFTING_TABLE) {
                            surgical = true;
                            break;
                        }
                    }
                }
            }
        }
        if (surgical) g |= 128u;
    }
    *env->aux_gate = g;
}

// Action-specific opportunity target byte (Astra): 0 = inactive, else (row << 6) | (act + 1).
// Rows: 0=Heal (p_min=0.05), 1=Water (p_min=0.10), 2=Stone (p_min=0.03), 3=DiaArm (p_min=0.05).
// Uses strictly agent-known state (NEVER reveals unidentified potions) and checks action_mask legality.
static void cx_update_opp_target(Craftax* env) {
    const State* st = &env->state;
    const Inventory* iv = &st->inventory;
    const unsigned char* m = env->agents[0].action_mask;
    uint8_t out = 0;
    if (st->is_sleeping || st->is_resting || !m) {
        env->last_opp_target = 0;
        if (env->opp_target) *env->opp_target = 0;
        return;
    }
    int level = st->player_level;
    // Row 0: Missing >=4 HP with an ALREADY-IDENTIFIED healing potion -> correct potion color (p_min=0.05)
    if ((float)max_health(st) - st->player_health >= 4.0f) {
        for (int pk = 0; pk < NUM_POTIONS; pk++) {
            if ((st->potions_tested & (1u << pk)) && st->potion_mapping[pk] == 0
                    && iv->potions[pk] > 0 && m[ACTION_DRINK_POTION_RED + pk]) {
                out = (uint8_t)((0u << 6) | (unsigned)(ACTION_DRINK_POTION_RED + pk + 1));
                env->last_opp_target = out;
                if (env->opp_target) *env->opp_target = out;
                return;
            }
        }
    }
    int dir[2];
    action_to_direction(st->player_direction, dir);
    int fr = st->player_position[0] + dir[0];
    int fc = st->player_position[1] + dir[1];
    bool front_in = ((unsigned)fr < MAP_SIZE && (unsigned)fc < MAP_SIZE);
    int fblk = front_in ? st->map[level][fr][fc] : 0;
    // Row 1: Low drink (<=3), facing accessible water/fountain -> ACTION_DO (p_min=0.10)
    if (st->player_drink <= 3 && front_in
            && (fblk == BLOCK_WATER || fblk == BLOCK_FOUNTAIN)
            && !mob_at(st, level, fr, fc) && m[ACTION_DO]) {
        out = (uint8_t)((1u << 6) | (unsigned)(ACTION_DO + 1));
        env->last_opp_target = out;
        if (env->opp_target) *env->opp_target = out;
        return;
    }
    // Row 2: F1/F3/F4, tired (<=4), 2 blocked neighbors, stone available, facing valid open neighbor -> ACTION_PLACE_STONE (p_min=0.03)
    if ((level == 1 || level == 3 || level == 4) && st->player_energy <= 4
            && iv->stone > 0 && front_in && m[ACTION_PLACE_STONE]
            && cx_sleep_melee_blocked(st, level) == 2) {
        bool occupied = is_solid_block(fblk) || st->item_map[level][fr][fc] != ITEM_NONE
            || mob_at(st, level, fr, fc);
        bool can_place = (fblk == BLOCK_WATER || !occupied);
        int mtype = floor_mob_type(level, MOB_MELEE);
        bool currently_open = !mob_terrain_blocked(mtype, MOB_MELEE, fblk);
        if (can_place && currently_open) {
            out = (uint8_t)((2u << 6) | (unsigned)(ACTION_PLACE_STONE + 1));
            env->last_opp_target = out;
            if (env->opp_target) *env->opp_target = out;
            return;
        }
    }
    // Row 3: At crafting table, >=3 diamonds, incomplete diamond armour -> ACTION_MAKE_DIAMOND_ARMOUR (p_min=0.05)
    if (iv->diamond >= 3 && m[ACTION_MAKE_DIAMOND_ARMOUR]) {
        bool miss_dia = false;
        for (int k = 0; k < 4; k++) miss_dia |= (iv->armour[k] < 2);
        if (miss_dia) {
            static const int nb8[8][2] = {
                {0,-1},{0,1},{-1,0},{1,0},{-1,-1},{-1,1},{1,-1},{1,1}
            };
            for (int k = 0; k < 8; k++) {
                int nr = st->player_position[0] + nb8[k][0];
                int nc = st->player_position[1] + nb8[k][1];
                if ((unsigned)nr < MAP_SIZE && (unsigned)nc < MAP_SIZE
                        && st->map[level][nr][nc] == BLOCK_CRAFTING_TABLE) {
                    out = (uint8_t)((3u << 6) | (unsigned)(ACTION_MAKE_DIAMOND_ARMOUR + 1));
                    env->last_opp_target = out;
                    if (env->opp_target) *env->opp_target = out;
                    return;
                }
            }
        }
    }
    env->last_opp_target = 0;
    if (env->opp_target) *env->opp_target = 0;
}

// Each non-null slot owns one reference. Pin under the publishing lock,
// then read immutable data and release retired references outside that lock.
static inline CxSnap* cx_retain(CxSnap* s) {
    if (s) __atomic_fetch_add(&s->refs, 1u, __ATOMIC_RELAXED);
    return s;
}

static void cx_release(CxSnap* s) {
    if (!s || __atomic_sub_fetch(&s->refs, 1u, __ATOMIC_ACQ_REL)) return;
    for (int L = 0; L < NUM_LEVELS; L++) {
        CxFloorPage* p = s->page[L];
        if (!__atomic_sub_fetch(&p->refs, 1u, __ATOMIC_ACQ_REL)) free(p);
    }
    free(s);
}

static void* cx_snap_retain_cb(void* p) {
    return (void*)cx_retain((CxSnap*)p);
}

static void cx_snap_release_cb(void* p) {
    cx_release((CxSnap*)p);
}

static inline double cx_unshaped_score(const State* s) {
    double tot = 0.0;
    for (int i = 0; i < NUM_ACHIEVEMENTS; i++) {
        if (s->achievements[i]) tot += (double)ACHIEVEMENT_REWARD_MAP[i];
    }
    return tot;
}

static inline uint8_t cx_state_has_both_armour_enchants(const State* s) {
    int hf = 0, hi = 0;
    for (int i = 0; i < 4; i++) {
        if (s->armour_enchantments[i] == 1) hf = 1;
        else if (s->armour_enchantments[i] == 2) hi = 1;
    }
    return (uint8_t)(hf && hi);
}

static void cx_set_base(Craftax* env, CxSnap* owned) {
    cx_release(env->cx_base);
    env->cx_base = owned;
    env->cx_dirty = 0;
}

#define CX_PLANES(F) F(map) F(item_map) F(light_map) F(mob_bits) F(spawn_land) F(spawn_grave) F(spawn_water)
static uint8_t cx_aug(Craftax* env) {
    return (cx_mirror_active(env) << 2) | (env->flip_h << 1) | env->flip_v;
}

static CxSnap* cx_capture(Craftax* env, const State* s) {
    int mode4 = (g_cx && g_cx->mode == 4);
    size_t bytes = (!mode4 && env && env->ep_decisions) ? env->hidden_bytes : 0;
    CxSnap* snap = (CxSnap*)malloc(sizeof(CxSnap) + bytes);
    if (!snap) {
        abort();
    }
    snap->refs = 1;
    snap->is_synth = 0;
    snap->stage = s->player_level;
    snap->ever_both_armour_enchants = (uint8_t)((env ? env->ever_both_armour_enchants : 0)
        || cx_state_has_both_armour_enchants(s));
    snap->hidden_bytes = bytes;
    snap->hidden = bytes ? snap + 1 : NULL;
    if (bytes) {
        snap->hidden_aug = cx_aug(env);
        *env->hidden_op = 2;  // Copy after the vector step, before publication.
    }
    memcpy(snap->tail, (const unsigned char*)s + CX_TAIL_OFFSET, sizeof(snap->tail));
    for (int L = 0; L < NUM_LEVELS; L++) {
        CxFloorPage* p;
        if (env && env->cx_base && !(env->cx_dirty & (1u << L))) {
            p = env->cx_base->page[L];
            __atomic_fetch_add(&p->refs, 1u, __ATOMIC_RELAXED);
        } else {
            p = (CxFloorPage*)malloc(sizeof(CxFloorPage));
            if (!p) abort();
            p->refs = 1;
#define CX_SAVE(field) memcpy(p->field, s->field[L], sizeof(p->field));
            CX_PLANES(CX_SAVE)
#undef CX_SAVE
        }
        snap->page[L] = p;
    }
    if (env) cx_set_base(env, cx_retain(snap));
    return snap;
}

static void cx_restore(State* s, const CxSnap* snap) {
    for (int L = 0; L < NUM_LEVELS; L++) {
        const CxFloorPage* p = snap->page[L];
#define CX_LOAD(field) memcpy(s->field[L], p->field, sizeof(p->field));
        CX_PLANES(CX_LOAD)
#undef CX_LOAD
    }
    memcpy((unsigned char*)s + CX_TAIL_OFFSET, snap->tail, sizeof(snap->tail));
}
#undef CX_PLANES

static void cx_traj_clear(Craftax* env) {
    for (int i = 0; i < env->traj_len; i++) {
        cx_release(env->traj_ring[i]);
        env->traj_ring[i] = NULL;
    }
    env->traj_len = 0;
}


static inline int cx_time_bin(int stage_steps) {
    if (stage_steps < 128) return 0;
    if (stage_steps < 512) return 1;
    if (stage_steps < 2048) return 2;
    return 3;
}

static float cx_sign[OBS_SIZE][3];
static pthread_once_t cx_sign_once = PTHREAD_ONCE_INIT;
static void cx_init_signs(void) {
    for (int i = 0; i < OBS_SIZE; i++) {
        uint32_t h = (uint32_t)(i + 1) * 2654435761u;
        cx_sign[i][0] = h >> 31 ? 1.f : -1.f;
        cx_sign[i][1] = (h >> 23) & 1u ? 1.f : -1.f;
        cx_sign[i][2] = (h >> 15) & 1u ? 1.f : -1.f;
    }
}

// Deterministic 3-bit random hyperplane SimHash over public obs[0..OBS_SIZE-1] (zero game semantics).
static inline int cx_obs_hash3(const float* obs) {
    if (!obs) return 0;
    pthread_once(&cx_sign_once, cx_init_signs);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    for (int i = 0; i < OBS_SIZE; i++) {
        float v = obs[i];
        if (v == 0.0f) continue;
        acc0 += cx_sign[i][0] * v;
        acc1 += cx_sign[i][1] * v;
        acc2 += cx_sign[i][2] * v;
    }
    return (acc0 >= 0.0f ? 1 : 0) | (acc1 >= 0.0f ? 2 : 0) | (acc2 >= 0.0f ? 4 : 0);
}

static inline int cx_bucket_id(const float* obs, int stage_steps) {
    return cx_time_bin(stage_steps) * 8 + cx_obs_hash3(obs);
}

// Keep the origin, pinned burst-bridge anchors, and latest two offers.
// Minimize the merged log-age gap over unpinned interior slots. Move only refs.
// If existing_snap != NULL, consumes one caller-owned reference instead of capturing.
static void cx_traj_push_ex(Craftax* env, CxSnap* existing_snap, uint8_t pinned) {
    CxTrajRef* r = env->traj_ref;
    int n = env->traj_len, slot = n;
    uint64_t t = env->ep_decisions;
    if (n && !t) {
        t = r[n-1].t + 1;
    }
    if (n && t <= r[n-1].t) {
        cx_release(existing_snap);
        return;
    }
    if (n == CX_TRAJ_SNAPS) {
        int j = -1;
        double best = INFINITY;
        for (int i = 1; i + 1 < n; i++) {
            if (r[i].pinned) {
                continue;
            }
            double cost = (double)(r[i+1].t - r[i-1].t) / (double)(t - r[i+1].t);
            if (cost < best) {
                best = cost;
                j = i;
            }
        }
        assert(j >= 0);  // Only the two splice anchors can be pinned.
        slot = r[j].slot;
        memmove(r+j, r+j+1, (size_t)(n-j-1) * sizeof(*r));
        n--;
    }
    CxSnap* snap = existing_snap ? existing_snap : cx_capture(env, &env->state);
    cx_release(env->traj_ring[slot]);
    env->traj_ring[slot] = snap;
    r[n].t = t;
    r[n].slot = (uint8_t)slot;
    r[n].pinned = pinned;
    env->traj_len = n + 1;
}

static void cx_traj_push(Craftax* env) {
    cx_traj_push_ex(env, NULL, 0);
}

static void cx_traj_reset(Craftax* env) {
    if (!env->slots || g_cx->mode == 1) return;
    cx_traj_clear(env);
    cx_traj_push(env);
}

// Called under lock at refresh and whenever a stage gains or loses restores.
// Until there are normal outcomes, an explicit budget splits uniformly.
static void cx_stage_weights(CxSchool* t) {
    bool useful[NUM_LEVELS];
    int eligible = 0;
    double mass = 0;
    for (int L = 0; L < NUM_LEVELS; L++) {
        useful[L] = t->arr_n[L] || t->bucket_active[L] || t->pred_count[L];
        if (useful[L]) {
            eligible++;
            mass += t->rates.mass[L];
        }
    }
    t->target = t->share < 0 ? fmin(1.0, mass) / 3.0 : t->share;
    for (int L = 0; L < NUM_LEVELS; L++) {
        t->line_w[L] = 0;
        if (!useful[L]) continue;
        double w = mass > 0 ? t->rates.mass[L] / mass : 1.0 / eligible;
        t->line_w[L] = t->line_floor / eligible + (1 - t->line_floor) * w;
    }
}

static int cx_capacity(const CxSchool* t, const CxSlots* slots) {
    return (int)floor(slots->size * t->target);
}

// Publish consumes one reference, even when the destination is invalid.
static void cx_bucket_publish(CxSchool* t, int stage, int bid, CxSnap* snap) {
    if (!snap || (unsigned)stage >= NUM_LEVELS || (unsigned)bid >= CX_BUCKETS) { cx_release(snap); return; }
    CxBucket* b = &t->buckets[stage][bid];
    pthread_mutex_lock(&t->lock);
    int n = b->filled;
    int slot = n < CX_BUCKET_RING ? n : (int)(b->cursor++ % CX_BUCKET_RING);
    CxSnap* old = b->ring[slot];
    b->ring[slot] = snap;
    if (n < CX_BUCKET_RING) b->filled++;
    if (!n) t->bucket_active[stage]++;
    if (!n && t->bucket_active[stage] == 1) {
        // The first intermediate snapshot is usable before the next PLR refresh.
        for (int i = bid; i < CX_BUCKETS; i++) t->bucket_cdf[stage][i] = 1;
        cx_stage_weights(t);
    }
    t->commits++;
    pthread_mutex_unlock(&t->lock);
    cx_release(old);
}

static void cx_arr_publish(CxSchool* t, int stage, CxSnap* snap) {
    if (!t || !snap || stage <= 0 || stage >= NUM_LEVELS) { cx_release(snap); return; }
    pthread_mutex_lock(&t->lock);
    int slot = t->arr_next[stage];
    CxSnap* old = t->arr[stage][slot];
    t->arr[stage][slot] = snap;
    t->arr_next[stage] = (slot + 1) % CX_ARR_RING;
    if (!old) t->arr_n[stage]++;
    if (t->arr_n[stage] == 1) cx_stage_weights(t);
    if (!snap->is_synth) t->arr_commits++;
    pthread_mutex_unlock(&t->lock);
    cx_release(old);
}

// Standalone callers have no dirty mask, so capture all planes.
static inline void cx_bucket_put(CxSchool* t, int stage, int bid, const State* s) {
    cx_bucket_publish(t, stage, bid, cx_capture(NULL, s));
}

static inline void cx_record_arrival(CxSchool* t, int stage, const State* s) {
    cx_arr_publish(t, stage, cx_capture(NULL, s));
}

static void cx_pred_record(CxSchool* t, Craftax* env, int ach_id, int stage) {
    if (!t || (t->mode != 2 && t->mode != 3) || env->traj_len <= 0) return;
    if (__atomic_load_n(&t->normal_eps_seen, __ATOMIC_RELAXED) < 32) return;
    float new_rate = __atomic_load_n(&g_cx_ach_ema_q[ach_id], __ATOMIC_RELAXED) * (1.0f / 1048576.0f);

    uint64_t event_t = env->ep_decisions;
    if (!event_t) event_t = env->traj_ref[env->traj_len-1].t + 1;
    if (event_t <= env->traj_ref[env->traj_len-1].t) return;
    pthread_mutex_lock(&t->lock);
    if (new_rate >= 0.85f && t->live.mass[stage] < 0.05) {
        pthread_mutex_unlock(&t->lock);
        return;
    }
    int copies[NUM_ACHIEVEMENTS] = {0};
    int same_count = 0, done_slot = -1, stalled_slot = -1;
    uint64_t done_reps = 0, stalled_reps = 0;
    int empty_slot = -1;
    int worst_slot = -1;
    float worst_rate = -1.0f;
    uint32_t start = t->pred_cursor++ % CX_PRED_BANK;
    for (int k = 0; k < CX_PRED_BANK; k++) {
        int j = (int)((start + (uint32_t)k) % CX_PRED_BANK);
        if (!t->pred[j].used) {
            if (empty_slot < 0) empty_slot = j;
            continue;
        }
        int protected_self = env->pool_bursted && env->pool_pred == j
            && t->pred[j].version == env->pool_pred_ver;
        if (t->pred[j].target_ach == ach_id) {
            same_count++;
            const CxPredChain* c = &t->pred[j];
            uint64_t rn = c->rep_n;
            if (!protected_self && c->cur_idx == 0 && rn >= 8
                    && c->rep_w * 2 >= rn && rn >= done_reps) {
                done_reps = rn;
                done_slot = j;
            }
            // Four failed forward-test windows at this cursor, with a grace
            // period after admission or a backward step. Cursor moves reset rn.
            if (!protected_self && rn >= 64 && c->rep_w * 2 < rn
                    && t->refreshes - c->last_progress >= 8 && rn > stalled_reps) {
                stalled_reps = rn;
                stalled_slot = j;
            }
        }
        float r = __atomic_load_n(&g_cx_ach_ema_q[t->pred[j].target_ach], __ATOMIC_RELAXED) * (1.0f / 1048576.0f);
        // Evict duplicates before singletons, then the most common milestone in each group.
        if (++copies[t->pred[j].target_ach] > 1) r += 2.0f;
        if (!protected_self && r > worst_rate) {
            worst_rate = r;
            worst_slot = j;
        }
    }
    int slot = -1;
    if (same_count >= CX_PRED_PER_ACH || (empty_slot < 0 && (done_slot >= 0 || stalled_slot >= 0))) {
        slot = done_slot >= 0 ? done_slot : stalled_slot;
    } else if (empty_slot >= 0) {
        slot = empty_slot;
    } else if (worst_slot >= 0 && worst_rate > new_rate + (same_count ? 2.0f : 0.0f)) {
        slot = worst_slot;
    }
    CxSnap* retired[CX_TRAJ_SNAPS];
    int count = 0;
    if (slot >= 0) {
        CxPredChain* c = &t->pred[slot];
        for (int i = 0; i < c->len; i++) {
            retired[count++] = c->snaps[i];
            c->snaps[i] = NULL;
        }
        if (c->used) t->pred_count[c->stage]--;
        else t->pred_n++;
        t->pred_count[stage]++;
        c->used = 1;
        c->target_ach = ach_id;
        c->stage = stage;
        int n = env->traj_len;
        c->version++;
        c->last_progress = t->refreshes;
        for (int i = 0; i < n; i++) {
            CxTrajRef ref = env->traj_ref[i];
            c->snaps[i] = cx_retain(env->traj_ring[ref.slot]);
            c->dist[i] = event_t - ref.t;
        }
        c->len = n;
        c->cur_idx = n - 1;          // start right before the rare public event
        c->rep_n = 0;
        c->rep_w = 0;
        t->pred_recorded++;
        cx_stage_weights(t);
    }
    pthread_mutex_unlock(&t->lock);
    for (int i = 0; i < count; i++) cx_release(retired[i]);
}

static void cx_rebuild_cdf(CxSchool* t) {
    t->rates = t->live;
    cx_stage_weights(t);
    unsigned stuck_bits = 0;
    for (int L = 0; L < NUM_LEVELS; L++) {
        double m = t->line_n[L], w = t->line_w_cnt[L];
        t->line_fail[L] = m >= 16.0 ? fmax(0.0, 1.0 - w / m) : 1.0;
        if (m >= 16.0 && t->line_fail[L] > 0.90) stuck_bits |= (1u << L);
        double bm = t->bkt_n[L], bw = t->bkt_w_cnt[L];
        t->bkt_fail[L] = bm >= 16.0 ? fmax(0.0, 1.0 - bw / bm) : 1.0;
    }
    __atomic_store_n(&t->stuck_mask, stuck_bits, __ATOMIC_RELEASE);

    // Per-stage bucket CDFs (mode 1 & 3: windowed |A| PLR rank + staleness; mode 2: uniform over filled buckets)
    for (int L = 0; L < NUM_LEVELS; L++) {
        int idx[CX_BUCKETS], n = 0;
        double sv[CX_BUCKETS], v[CX_BUCKETS], rk[CX_BUCKETS], st[CX_BUCKETS];
        int ns = 0;
        for (int b = 0; b < CX_BUCKETS; b++) {
            if (t->buckets[L][b].filled > 0) {
                idx[n++] = b;
                if (t->buckets[L][b].seen) sv[ns++] = t->buckets[L][b].score_ema;
            }
            t->bucket_cdf[L][b] = 0.0f;
        }
        t->bucket_active[L] = n;
        if (n == 0) continue;
        double probs[CX_BUCKETS];
        for (int b = 0; b < CX_BUCKETS; b++) probs[b] = 0.0;
        if (t->mode == 2) {
            for (int j = 0; j < n; j++) probs[idx[j]] = 1.0 / n;
        } else {
            double med = 0.0, ctot = 0.0, rtot = 0.0;
            if (ns > 0) {
                for (int a = 1; a < ns; a++)
                    for (int b = a; b > 0 && sv[b] < sv[b - 1]; b--) { double x = sv[b]; sv[b] = sv[b - 1]; sv[b - 1] = x; }
                med = (ns % 2) ? sv[ns / 2] : 0.5 * (sv[ns / 2 - 1] + sv[ns / 2]);
            }
            for (int j = 0; j < n; j++) {
                CxBucket* B = &t->buckets[L][idx[j]];
                v[j] = B->seen ? B->score_ema : med;
                uint64_t steps = __atomic_load_n(&t->steps, __ATOMIC_RELAXED);
                st[j] = (double)(steps - (B->last_sel < steps ? B->last_sel : steps));
                ctot += st[j];
            }
            for (int j = 0; j < n; j++) {
                int greater = 0;
                for (int i = 0; i < n; i++) greater += (v[i] > v[j]);
                rk[j] = pow((double)(greater + 1), -t->rank_power);
                rtot += rk[j];
            }
            for (int j = 0; j < n; j++) {
                double pc = ctot > 0.0 ? st[j] / ctot : 1.0 / n;
                probs[idx[j]] = (1.0 - t->staleness) * (rk[j] / rtot) + t->staleness * pc;
            }
        }
        double run = 0.0;
        int last = idx[0];
        for (int b = 0; b < CX_BUCKETS; b++) {
            run += probs[b];
            t->bucket_cdf[L][b] = (float)run;
            if (probs[b] > 0.0) last = b;
        }
        for (int b = last; b < CX_BUCKETS; b++) t->bucket_cdf[L][b] = 1.0f;
    }
}

// Rotate the reserved slot by achievement, independent of its number of copies.
// Skip chains already reproduced reliably from their earliest snapshot.
static int cx_frontier(CxSchool* t, CxSlots* slots, unsigned* rng) {
    int best = -1, distance = NUM_ACHIEVEMENTS;
    int start = rand_r(rng) % CX_PRED_BANK;
    for (int j = 0; j < CX_PRED_BANK; j++) {
        int i = (start + j) % CX_PRED_BANK;
        const CxPredChain* c = &t->pred[i];
        if (!c->used || (!c->cur_idx && c->rep_n >= 8 && 2 * c->rep_w >= c->rep_n)) continue;
        int a = c->target_ach;
        if (a != ACH_DEFEAT_NECROMANCER &&
                __atomic_load_n(&g_cx_ach_ema_q[a], __ATOMIC_RELAXED) >= 1048576u / 4) continue;
        int d = (a + NUM_ACHIEVEMENTS - slots->next_target) % NUM_ACHIEVEMENTS;
        if (d < distance) { best = i; distance = d; }
    }
    return best;
}

static void cx_setup(Dict* kw, int buffers, int per_buffer) {
    assert(!g_cx && buffers > 0 && per_buffer > 0);
    CxSchool* t = (CxSchool*)calloc(1, sizeof(CxSchool));
    if (!t) { fprintf(stderr, "craftax school: out of memory\n"); exit(1); }
    t->mode = 3;
    t->share = 0.40;
    t->rewind_max_share = 0.10;
    t->max_steps = 0;  // no additional practice deadline
    t->period = 64;
    t->burst = 0;
    t->continue_floors = 1;
    t->staleness = 0.0;
    t->rank_power = 1.0;
    t->start_min = 0.20;
    t->gamma = 0.999803066;
    t->refresh_every = 1u << 20;
    for (int i = 0; i < kw->size; i++) {
        const char* key = kw->items[i].key;
        double v = kw->items[i].value;
        if (!strcmp(key, "pool")) { if (v != 1.0) { fprintf(stderr, "craftax school v8: pool must be 1 when set\n"); exit(1); } }
        else if (!strcmp(key, "pool_mode")) t->mode = (int)v;
        else if (!strcmp(key, "pool_share")) t->share = v;
        else if (!strcmp(key, "rewind_max_share")) t->rewind_max_share = v;
        else if (!strcmp(key, "pool_max_steps")) t->max_steps = (int)v;
        else if (!strcmp(key, "pool_period")) t->period = (int)v;
        else if (!strcmp(key, "pool_burst")) t->burst = (int)v;
        else if (!strcmp(key, "pool_burst_adaptive")) {
            assert(v == 0 || v == 1);
            t->burst_adaptive = v;
        }
        else if (!strcmp(key, "pool_staleness")) t->staleness = v;
        else if (!strcmp(key, "pool_line_floor")) t->line_floor = v;
        else if (!strcmp(key, "pool_line_start_min")) t->start_min = v;
        else if (!strcmp(key, "pool_gamma")) t->gamma = v;
        else if (!strcmp(key, "pool_refresh_steps")) t->refresh_every = (uint64_t)v;
        else if (!strcmp(key, "pool_continue_floors")) t->continue_floors = (v != 0.0);
    }
    assert(t->mode >= 1 && t->mode <= 4 && t->burst >= 0);
    if (!isfinite(t->share) || t->share > 1 || t->max_steps < 0 ||
            !isfinite(t->rewind_max_share) || t->rewind_max_share < 0 || t->rewind_max_share > 1 ||
            t->line_floor < 0 || t->line_floor > 1) {
        fprintf(stderr, "craftax school: invalid share, rewind_max_share, max_steps or line_floor\n");
        exit(1);
    }
    pthread_mutex_init(&t->lock, NULL);
    pthread_mutex_init(&t->refresh_lock, NULL);
    t->buffers = buffers;
    t->owners = buffers * per_buffer;
    t->slots = (CxSlots*)calloc(buffers, sizeof(CxSlots));
    if (!t->slots) abort();
    for (int i = 0; i < buffers; i++) {
        t->slots[i].size = per_buffer;
        t->slots[i].next_target = ACH_DEFEAT_NECROMANCER;
    }
    if (t->mode == 4) {
        t->rs = rs_create(OBS_SIZE, buffers, per_buffer, t->share, t->rewind_max_share,
            t->refresh_every, cx_snap_retain_cb, cx_snap_release_cb);
    }
    g_cx = t;
    if (t->mode != 4) {
        cx_rebuild_cdf(t);
        fprintf(stderr, "craftax school v9: mode=%d share=%.2f max_steps=%d period=%d "
            "burst=%d adaptive=%d snapshots=%d staleness=%.2f gamma=%.6f\n",
            t->mode, t->share, t->max_steps, t->period, t->burst, t->burst_adaptive,
            CX_TRAJ_SNAPS, t->staleness, t->gamma);
    } else {
        fprintf(stderr, "craftax school v10: mode=4 (universal failure rewind) share=%.2f "
            "rewind_max_share=%.3f period=%d refresh=%llu\n",
            t->share, t->rewind_max_share, t->period, (unsigned long long)t->refresh_every);
    }
}

// A trial ending the game, changing floors or completing the target is undone.
static int cx_burst(Craftax* env, int n, int target_ach) {
    // Allocate only for actors that actually burst. Each world contains all floors.
    if (!env->burst_tmp) {
        env->burst_tmp = (Craftax*)malloc(sizeof(Craftax) + OBS_SIZE * sizeof(float));
        assert(env->burst_tmp);
    }
    Craftax* tmp = env->burst_tmp;
    float* obs = (float*)(tmp + 1);
    float act = 0, rew = 0, term = 0;
    unsigned char mask[ATN_DIM];
    memcpy(tmp, env, sizeof(*tmp));
    tmp->client = NULL; tmp->in_burst = 1;
    tmp->burst_tmp = NULL;
    tmp->hidden_bytes = 0;
    tmp->hidden_op = NULL;
    tmp->use_action_mask = 1;
    tmp->cx_base = NULL;
    tmp->slots = NULL;
    tmp->traj_len = 0;
    memset(tmp->traj_ring, 0, sizeof(tmp->traj_ring));
    tmp->pool_game = 0; tmp->practice_share = 0; tmp->practice = 0;
    tmp->mirror = 0; tmp->flip_aug = 0; tmp->flip_h = 0; tmp->flip_v = 0;
    tmp->agents[0].observations = obs; tmp->agents[0].actions = &act;
    tmp->agents[0].rewards = &rew; tmp->agents[0].terminals = &term;
    tmp->agents[0].action_mask = mask; memset(mask, 1, ATN_DIM);
    compute_observations(tmp);
    int stage0 = env->state.player_level, ok = 1;
    for (int i = 0; i < n && ok; i++) {
        int legal = 0;
        for (int a = 0; a < ATN_DIM; a++) legal += mask[a] != 0;
        int pick = legal > 0 ? rand_r(&tmp->rng) % legal : 0;
        int a = 0;
        for (; a < ATN_DIM; a++) if (mask[a] && pick-- == 0) break;
        act = (float)(a < ATN_DIM ? a : ACTION_NOOP);
        puf_step(tmp);
        ok = (term == 0.0f) && (tmp->state.player_level == stage0)
            && !tmp->state.achievements[ACH_DEFEAT_NECROMANCER]
            && (target_ach < 0 || !tmp->state.achievements[target_ach]);
    }
    env->rng = tmp->rng;
    if (ok) {
        memcpy(&env->state, &tmp->state, sizeof(State));
        env->ever_both_armour_enchants |= tmp->ever_both_armour_enchants;
        cx_set_base(env, NULL);
    } else {
        __atomic_fetch_add(&g_cx->bursts_undone, 1, __ATOMIC_RELAXED);
    }
    __atomic_fetch_add(&g_cx->bursts, 1, __ATOMIC_RELAXED);
    return ok;
}

// Release exactly once, including forced resets and teardown. A falling auto
// target blocks new admissions until existing practice games drain naturally.
static void cx_pool_release(Craftax* env) {
    if (!env->pool_game || !env->slots) return;
    if (g_cx && g_cx->mode == 4) {
        rs_release_slot(g_cx->rs, env->buf_idx);
        env->pool_game = 0;
        return;
    }
    CxSlots* slots = env->slots;
    pthread_mutex_lock(&g_cx->lock);
    assert(slots->active > 0 && slots->by_stage[env->pool_charge] > 0);
    slots->active--;
    slots->by_stage[env->pool_charge]--;
    if (env->pool_frontier) slots->frontier = 0;
    env->pool_frontier = false;
    env->pool_game = 0;
    pthread_mutex_unlock(&g_cx->lock);
}

// Select and pin a restore before committing a slot. An empty archive (even
// at stage zero) always leaves this reset available for a normal game.
static CxSnap* cx_reserve(CxSchool* t, Craftax* env) {
    CxSlots* slots = env->slots;
    int K = cx_capacity(t, slots);
    assert(!env->pool_game);
    if (slots->active >= K) return NULL;

    int idx = -1;
    if (K > 1 && !slots->frontier && t->pred_n)
        idx = cx_frontier(t, slots, &env->rng);
    bool frontier = idx >= 0;
    int L = -1;
    if (frontier) {
        L = t->pred[idx].stage;
    } else {
        double best = 0;
        for (int s = 0; s < NUM_LEVELS; s++) {
            double shortage = K * t->line_w[s] - slots->by_stage[s];
            if (shortage > best) { L = s; best = shortage; }
        }
        if (L < 0) return NULL;
        // Keep the within-stage predecessor/line mix, with a guaranteed
        // fallback when only one kind of restore exists.
        bool pred_only = !t->arr_n[L] && !t->bucket_active[L];
        if (t->pred_count[L] && (pred_only || (rand_r(&env->rng) & 1))) {
            int pick = rand_r(&env->rng) % t->pred_count[L];
            for (int i = 0; i < CX_PRED_BANK; i++) {
                if (t->pred[i].used && t->pred[i].stage == L && pick-- == 0) { idx = i; break; }
            }
        }
    }

    CxSnap* chosen;
    env->pool_bucket = -1;
    env->pool_pred = idx;
    env->pool_target_ach = -1;
    env->pool_pred_ver = 0;
    env->pool_pred_cur = -1;
    if (idx >= 0) {
        CxPredChain* c = &t->pred[idx];
        chosen = c->snaps[c->cur_idx];
        env->pool_target_ach = c->target_ach;
        env->pool_pred_ver = c->version;
        env->pool_pred_cur = c->cur_idx;
        double excess = (double)c->rep_n - 2.0 * c->rep_w;
        env->burst_prob = 0.5 * fmax(0, excess) / (c->rep_n + 8.0);
    } else if (t->bucket_active[L] && (!t->arr_n[L] || rng_f32(&env->rng) >= t->start_min)) {
        double u = rand_r(&env->rng) / (RAND_MAX + 1.0);
        int b = 0;
        while (b < CX_BUCKETS - 1 && t->bucket_cdf[L][b] <= u) b++;
        CxBucket* bucket = &t->buckets[L][b];
        if (!bucket->filled) return NULL;
        chosen = bucket->ring[rand_r(&env->rng) % bucket->filled];
        env->pool_bucket = b;
        env->burst_prob = 0.5 * t->bkt_fail[L] * t->bkt_fail[L];
    } else {
        if (!t->arr_n[L]) return NULL;
        chosen = t->arr[L][rand_r(&env->rng) % t->arr_n[L]];
    }
    if (!chosen) return NULL;
    cx_retain(chosen);
    slots->active++;
    slots->by_stage[L]++;
    env->pool_charge = L;
    env->pool_frontier = frontier;
    if (frontier) {
        slots->frontier = 1;
        slots->next_target = (env->pool_target_ach + 1) % NUM_ACHIEVEMENTS;
    }
    if (idx >= 0) t->starts_pred++;
    else if (env->pool_bucket >= 0) {
        t->buckets[L][env->pool_bucket].sel++;
        t->starts_bucket++;
    } else t->starts_line++;
    return chosen;
}

static int cx_pool_start(Craftax* env) {
    CxSchool* t = g_cx;
    if (t->mode == 4) {
        RsReservation res;
        if (!rs_reserve(t->rs, env->buf_idx, &env->rng, &res)) {
            return 0;
        }
        CxSnap* chosen = (CxSnap*)res.snap;
        cx_set_base(env, cx_retain(chosen));
        cx_restore(&env->state, chosen);
        env->ever_both_armour_enchants = (uint8_t)(chosen->ever_both_armour_enchants
            || cx_state_has_both_armour_enchants(&env->state));
        env->pool_game = 1;
        env->practice = 1;
        env->pool_stage0 = env->state.player_level;
        env->pool_max_stage = env->state.player_level;
        env->pool_pending = 1;
        env->pool_trunc_pending = 0;
        env->pool_bursted = 0;
        env->pool_steps = 0;
        env->pool_limit = res.horizon;
        env->ep_decisions = 0;
        env->pool_clock = 0;
        env->stage_steps = 0;
        env->prev_stage = env->state.player_level;
        env->rw_cluster = res.cluster_id;
        env->rw_cluster_gen = res.cluster_gen;
        env->rw_chain = res.chain_idx;
        env->rw_cur = res.cur_idx;
        env->rw_ver = res.version;
        env->rw_dist = res.dist;
        env->rw_fail_progress = res.fail_progress;
        env->pr_start_floor = env->state.player_level;
        env->pr_kills_at_start = env->state.monsters_killed[6] + env->state.monsters_killed[7];
        env->pr_f8_kills_at_start = env->state.monsters_killed[8];
        memcpy(env->achievements, env->state.achievements, sizeof(env->achievements));
        if (env->hidden_op) *env->hidden_op = 0;  // Mode 4 pins school_restore_hidden=0
        cx_traj_clear(env);
        cx_release(chosen);
        return 1;
    }
    pthread_mutex_lock(&t->lock);
    CxSnap* chosen = cx_reserve(t, env);
    pthread_mutex_unlock(&t->lock);
    if (!chosen) {
        return 0;
    }
    cx_set_base(env, cx_retain(chosen));
    cx_restore(&env->state, chosen);
    env->ever_both_armour_enchants = (uint8_t)(chosen->ever_both_armour_enchants
        || cx_state_has_both_armour_enchants(&env->state));
    env->pool_limit = t->max_steps;
    env->pool_bursted = 0;
    if (t->burst && (env->pool_pred >= 0 || env->pool_bucket >= 0)) {
        int burst = t->burst_adaptive ? rng_f32(&env->rng) < env->burst_prob
            : rand_r(&env->rng) & 1;
        if (burst) {
            env->pool_bursted = cx_burst(env, 1 + rand_r(&env->rng) % t->burst,
                env->pool_target_ach);
        }
    }

    env->pool_game = 1;
    env->practice = 1;
    env->pool_stage0 = env->state.player_level;
    env->pool_max_stage = env->state.player_level;
    env->pool_pending = 1;
    env->pool_steps = 0;
    env->ep_decisions = 0;
    env->pool_clock = 0;
    env->stage_steps = 0;
    env->prev_stage = env->state.player_level;
    env->pool_has_value = 0;
    env->td_have_prev = 0;
    env->td_sum = 0.0;
    env->td_cnt = 0;
    env->pr_start_floor = env->state.player_level;
    env->pr_kills_at_start = env->state.monsters_killed[6] + env->state.monsters_killed[7];
    env->pr_f8_kills_at_start = env->state.monsters_killed[8];
    memcpy(env->achievements, env->state.achievements, sizeof(env->achievements));

    int restored = 0;
    if (env->hidden_op && !env->pool_bursted) {
        if (!chosen->hidden) {
            __atomic_fetch_add(&t->hidden_missing, 1, __ATOMIC_RELAXED);
        } else if (chosen->hidden_aug != cx_aug(env)) {
            __atomic_fetch_add(&t->hidden_mismatch, 1, __ATOMIC_RELAXED);
        } else {
            assert(chosen->hidden_bytes == env->hidden_bytes);
            memcpy(env->hidden, chosen->hidden, env->hidden_bytes);
            restored = 1;
            __atomic_fetch_add(&t->hidden_matched, 1, __ATOMIC_RELAXED);
        }
    }
    if (env->hidden_op) {
        *env->hidden_op = restored;
    }

    cx_traj_clear(env);
    if (t->mode != 1 && env->pool_bursted) {
        cx_traj_push_ex(env, cx_retain(chosen), 1);
        // Capture before advancing the synthetic clock. No policy step ran on landing.
        CxSnap* landing = cx_capture(env, &env->state);
        env->ep_decisions = 1;
        cx_traj_push_ex(env, landing, 1);
    } else if (t->mode != 1 && env->pool_pred < 0) {
        // A mismatched augmentation starts with zero memory.
        CxSnap* origin = restored || !chosen->hidden ? cx_retain(chosen)
            : cx_capture(env, &env->state);
        cx_traj_push_ex(env, origin, 0);
    }
    cx_release(chosen);
    return 1;
}

static int cx_pool_after_step(Craftax* env, float reward, int done, int episode_won) {
    CxSchool* t = g_cx;
    const State* s = &env->state;
    int stage = s->player_level;
    if (stage > env->pool_max_stage) env->pool_max_stage = stage;
    env->pool_steps++;

    if (t->mode == 4) {
        if (episode_won) __atomic_fetch_add(&t->diag_practice_defeats, 1, __ATOMIC_RELAXED);
        int true_win = episode_won && env->end_on_victory;
        int true_death = (s->player_health <= 0.0f);
        if (true_win || true_death) {
            if (env->pool_pending) {
                rs_record_outcome(t->rs, env->rw_cluster, env->rw_cluster_gen,
                    env->rw_chain, env->rw_cur, env->rw_ver, env->rw_dist,
                    env->pool_steps, true_win ? 1 : 0);
                env->pool_pending = 0;
            }
            cx_pool_release(env);
            return 1;
        }
        if (env->pool_limit && env->pool_steps >= env->pool_limit) {
            int win = (episode_won || cx_unshaped_score(s) >= env->rw_fail_progress) ? 1 : 0;
            if (env->pool_pending) {
                rs_record_outcome(t->rs, env->rw_cluster, env->rw_cluster_gen,
                    env->rw_chain, env->rw_cur, env->rw_ver, env->rw_dist,
                    env->pool_steps, win);
                env->pool_pending = 0;
            }
            // Emit terminals = -1.0f on s_H (bootstrap-only live state, zero PPO grad even at T-1),
            // then emit terminals = 2.0f + reset on next step to break GAE/RNN carry cleanly.
            env->pool_trunc_pending = 1;
            return 0;
        }
        if (s->timestep >= DEFAULT_MAX_TIMESTEPS) {
            // Prematurely censored by simulator step limit before requested horizon H:
            // emit true PPO truncation without corrupting chain win/loss statistics.
            env->pool_pending = 0;
            env->pool_trunc_pending = 1;
            return 0;
        }
        return 0;
    }

    // Windowed |A| TD-error accumulation
    if (env->pool_has_value) {
        float v_now = env->pool_value;
        if (env->td_have_prev) {
            float delta = env->td_prev_r + (float)t->gamma * v_now - env->td_prev_v;
            env->td_sum += (double)(fabsf(delta) / (fabsf(env->td_prev_v) + 1.0f));
            env->td_cnt++;
        }
        env->td_prev_v = v_now;
        env->td_prev_r = reward;
        env->td_have_prev = 1;
        env->pool_has_value = 0;
    }

    int end = done || episode_won || (!t->continue_floors && stage != env->pool_stage0) ||
        (env->pool_limit && env->pool_steps >= env->pool_limit);
    if (episode_won) __atomic_fetch_add(&t->diag_practice_defeats, 1, __ATOMIC_RELAXED);

    int L = env->pool_stage0;
    int pred = env->pool_pred;
    int win = pred >= 0 ? env->pool_target_ach >= 0 && s->achievements[env->pool_target_ach]
        : env->pool_max_stage > L || episode_won;
    if (env->pool_pending && (win || end)) {
        pthread_mutex_lock(&t->lock);
        if (env->pool_bursted && pred >= 0) {
            t->burst_pred_att++;
            t->burst_pred_win += win;
        } else if (env->pool_bursted) {
            t->burst_bkt_att++;
            t->burst_bkt_win += win;
        } else if (pred >= 0) {
            CxPredChain* c = &t->pred[pred];
            if (c->used && c->version == env->pool_pred_ver && c->cur_idx == env->pool_pred_cur
                    && c->target_ach == env->pool_target_ach) {
                c->rep_n++;
                c->rep_w += win;
                t->pred_att_tot++;
                t->pred_win_tot += win;
            }
        } else if (env->pool_bucket >= 0) {
            t->bkt_att[L]++;
            t->bkt_win[L] += win;
        } else {
            t->line_att[L]++;
            t->line_win[L] += win;
        }
        pthread_mutex_unlock(&t->lock);
        env->pool_pending = 0;
    }

    if (end) {
        if (env->td_have_prev) {
            float delta = env->td_prev_r - env->td_prev_v;
            env->td_sum += (double)(fabsf(delta) / (fabsf(env->td_prev_v) + 1.0f));
            env->td_cnt++;
            env->td_have_prev = 0;
        }
        if (env->pool_bucket >= 0 && env->td_cnt > 0) {
            CxBucket* B = &t->buckets[env->pool_stage0][env->pool_bucket];
            uint64_t q = (uint64_t)llround((env->td_sum / (double)env->td_cnt) * 65536.0);
            pthread_mutex_lock(&t->lock);
            B->td_sum_q += q;
            B->td_n++;
            pthread_mutex_unlock(&t->lock);
        }
        cx_pool_release(env);
        return 1;
    }
    return done;
}

static void cx_refresh(CxSchool* t) {
    if (t->mode == 4) {
        double tgt = 0.0, ss = 0.0;
        uint64_t ref = 0;
        rs_refresh(t->rs, &tgt, &ss, &ref);
        pthread_mutex_lock(&t->lock);
        t->step_share = ss;
        t->target = tgt;
        t->refreshes = ref;
        pthread_mutex_unlock(&t->lock);
        return;
    }
    pthread_mutex_lock(&t->lock);
    uint64_t normal = t->played[0], practice = t->played[1];
    t->played[0] = t->played[1] = 0;
    if (normal + practice) t->step_share = (double)practice / (normal + practice);

    // Practice line and bucket failure stats (updated tear-free under t->lock).
    for (int L = 0; L < NUM_LEVELS; L++) {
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

    // Update bucket windowed |A| EMA
    int b_filled = 0;
    for (int L = 0; L < NUM_LEVELS; L++) {
        for (int b = 0; b < CX_BUCKETS; b++) {
            CxBucket* B = &t->buckets[L][b];
            if (B->filled > 0) b_filled++;
            uint32_t s = B->sel;
            if (s != B->p_sel) { B->last_sel = __atomic_load_n(&t->steps, __ATOMIC_RELAXED); B->p_sel = s; }
            uint64_t n = B->td_n, sq = B->td_sum_q;
            if (n > B->p_td_n) {
                double mean_td = ((double)(sq - B->p_td_sum_q) / 65536.0) / (double)(n - B->p_td_n);
                B->score_ema = B->seen ? (0.85 * B->score_ema + 0.15 * mean_td) : mean_td;
                B->seen = 1;
                B->p_td_n = n;
                B->p_td_sum_q = sq;
            }
        }
    }

    // Walk backward/forward predecessor chain cursors based on reproduction rate
    for (int i = 0; i < CX_PRED_BANK; i++) {
        CxPredChain* c = &t->pred[i];
        if (!c->used) continue;
        uint64_t rn = c->rep_n, rw = c->rep_w;
        if (rn >= 8 && rw * 2 >= rn && c->cur_idx > 0) {
            c->cur_idx--;
            c->last_progress = t->refreshes;
            t->pred_backsteps++;
        } else if (rn >= 16 && (double)rw / (double)rn < 0.15 && c->cur_idx < c->len - 1) {
            c->cur_idx++;
            t->pred_fwdsteps++;
        } else continue;
        c->version++;
        c->rep_n = c->rep_w = 0;
    }

    cx_rebuild_cdf(t);
    t->refreshes++;
    if (t->refreshes % 64 == 0) {
        uint64_t max_dist = 0;
        int min_cur = CX_TRAJ_SNAPS, max_len = 0, at_zero = 0;
        for (int i = 0; i < CX_PRED_BANK; i++) {
            if (!t->pred[i].used) continue;
            if (t->pred[i].dist[0] > max_dist) max_dist = t->pred[i].dist[0];
            if (t->pred[i].cur_idx < min_cur) min_cur = t->pred[i].cur_idx;
            if (t->pred[i].len > max_len) max_len = t->pred[i].len;
            if (t->pred[i].cur_idx == 0) at_zero++;
        }
        if (t->pred_n == 0) min_cur = 0;
        fprintf(stderr, "[craftax/school] mode=%d refresh %llu steps %llu | buckets %d/%d | pred %d (rec %llu back %llu fwd %llu min_cur=%d/%d at0=%d win %llu/%llu) | defeats norm=%llu prac=%llu | lines:",
            t->mode, (unsigned long long)t->refreshes, (unsigned long long)__atomic_load_n(&t->steps, __ATOMIC_RELAXED),
            b_filled, NUM_LEVELS * CX_BUCKETS, t->pred_n,
            (unsigned long long)t->pred_recorded, (unsigned long long)t->pred_backsteps, (unsigned long long)t->pred_fwdsteps,
            min_cur, max_len, at_zero,
            (unsigned long long)t->pred_win_tot, (unsigned long long)t->pred_att_tot,
            (unsigned long long)__atomic_load_n(&t->diag_normal_defeats, __ATOMIC_RELAXED),
            (unsigned long long)__atomic_load_n(&t->diag_practice_defeats, __ATOMIC_RELAXED));
        for (int L = 0; L < NUM_LEVELS; L++) fprintf(stderr, " %d:%.2f,%.2f", L, t->line_w[L], t->line_fail[L]);
        fprintf(stderr, " | step_share=%.4f target=%.4f | slots:", t->step_share, t->target);
        for (int i = 0; i < t->buffers; i++)
            fprintf(stderr, " %d/%d", t->slots[i].active, cx_capacity(t, &t->slots[i]));
        fprintf(stderr, " | mass:");
        for (int L = 0; L < NUM_LEVELS; L++) fprintf(stderr, " %d:%.4f", L, t->rates.mass[L]);
        fprintf(stderr, " max_dist=%llu | arr:", (unsigned long long)max_dist);
        for (int L = 1; L < NUM_LEVELS; L++) fprintf(stderr, " %d:%d", L, t->arr_n[L]);
        fprintf(stderr, " | starts line=%llu bucket=%llu pred=%llu | bursts %llu undone %llu\n",
            (unsigned long long)t->starts_line,
            (unsigned long long)t->starts_bucket,
            (unsigned long long)t->starts_pred,
            (unsigned long long)__atomic_load_n(&t->bursts, __ATOMIC_RELAXED),
            (unsigned long long)__atomic_load_n(&t->bursts_undone, __ATOMIC_RELAXED));
    }
    pthread_mutex_unlock(&t->lock);
}

static void cx_step_values(Craftax* envs, int count, const float* values, const float* rewards) {
    if (!g_cx || count <= 0) return;
    if (g_cx->mode == 4) {
        int n_norm = 0, n_prac = 0;
        for (int i = 0; i < count; i++) {
            if (envs[i].pool_trunc_pending) continue;  // skip 0-weight truncation bootstrap step
            if (envs[i].pool_game) n_prac++;
            else n_norm++;
        }
        rs_step_budget(g_cx->rs, envs[0].buf_idx, n_norm, n_prac);
        return;
    }
    int practice = 0;
    for (int i = 0; i < count; i++) {
        Craftax* e = &envs[i];
        practice += e->pool_game;  // before step/reset, including unfinished episodes
        e->pool_value = values[e->agents[0].rewards - rewards];
        e->pool_has_value = 1;
    }
    // Refresh must see both halves of this vector step together.
    pthread_mutex_lock(&g_cx->lock);
    g_cx->played[0] += count - practice;
    g_cx->played[1] += practice;
    pthread_mutex_unlock(&g_cx->lock);
}
static void cx_post_step(Craftax* envs, int count) {
    (void)envs;
    CxSchool* t = g_cx; if (!t) return;
    uint64_t now = __atomic_add_fetch(&t->steps, (uint64_t)count, __ATOMIC_RELAXED);
    uint64_t last = __atomic_load_n(&t->last_refresh, __ATOMIC_RELAXED);
    if (now < last || now - last < t->refresh_every) return;
    if (pthread_mutex_trylock(&t->refresh_lock) != 0) return;
    last = __atomic_load_n(&t->last_refresh, __ATOMIC_RELAXED);
    if (now >= last && now - last >= t->refresh_every) {
        __atomic_store_n(&t->last_refresh, now, __ATOMIC_RELAXED);
        cx_refresh(t);
    }
    pthread_mutex_unlock(&t->refresh_lock);
}

// A row either restores on reset (1) or saves after a policy decision (2).
// The trainer synchronizes the sparse GPU writes before publishing these snapshots.
static void cx_commit_hidden(Craftax* env) {
    CxSnap* snap = env->cx_base;
    memcpy(snap->hidden, env->hidden, env->hidden_bytes);
    if (env->pending_arrival) {
        CxSnap* arrival = env->pending_arrival;
        memcpy(arrival->hidden, env->hidden, env->hidden_bytes);
        cx_arr_publish(g_cx, arrival->stage, arrival);
        env->pending_arrival = NULL;
    }
    if (env->pending_bucket) {
        cx_bucket_publish(g_cx, snap->stage, env->pending_bucket - 1, cx_retain(snap));
        env->pending_bucket = 0;
    }
    *env->hidden_op = 0;
}

#define PUF_CPU_HIDDEN_ACTIVE (g_cx != NULL)
#define PUF_CPU_COMMIT_HIDDEN cx_commit_hidden
#define PUF_CPU_STEP_VALUES(envs, count, values, rewards) cx_step_values(envs, count, values, rewards)
#define PUF_CPU_POST_STEP(envs, count) cx_post_step(envs, count)

static inline float cx_build_force_prob(const Craftax* env) {
    if (env->build_explore_share <= 0.0f) return 0.0f;
    uint64_t t = __atomic_load_n(&g_cx_total_steps, __ATOMIC_RELAXED);
    if (t <= env->build_explore_anneal_start
            || env->build_explore_anneal_end <= env->build_explore_anneal_start) {
        return env->build_explore_share;
    }
    if (t >= env->build_explore_anneal_end) return 0.0f;
    double frac = (double)(t - env->build_explore_anneal_start)
        / (double)(env->build_explore_anneal_end - env->build_explore_anneal_start);
    return (float)(0.5 * (double)env->build_explore_share * (1.0 + cos(3.14159265358979323846 * frac)));
}

static void start_new_game(Craftax* env) {
    cx_pool_release(env);  // forced reset of an unfinished game
    if (env->cx_base) cx_set_base(env, NULL);
    env->practice = 0;
    env->pool_bursted = 0;
    env->pool_trunc_pending = 0;
    env->ever_both_armour_enchants = 0;
    env->build_forced = 0;
    env->build_forced_idx = 0;
    env->last_opp_target = 0;
    memset(&env->ep_diag, 0, sizeof(env->ep_diag));
    rs_obs_ring_reset(env->rw_ring);
    if (env->hidden_op) {
        *env->hidden_op = 0;
    }
    env->real_clock = 0;
    env->mirror = env->mirror_worlds > 0.0f && rng_f32(&env->rng) < env->mirror_worlds;
    env->flip_h = 0;
    env->flip_v = 0;
    if (env->flip_aug > 0.0f) {
        env->flip_h = rng_f32(&env->rng) < 0.5f * env->flip_aug;
        env->flip_v = rng_f32(&env->rng) < 0.5f * env->flip_aug;
    }
    if (env->slots && cx_pool_start(env)) return;
    if (env->practice_share > 0.0f && rng_f32(&env->rng) < env->practice_share) {
        env->state = g_practice_bank[rand_r(&env->rng) % g_practice_n];
        env->practice = 1;
        env->ever_both_armour_enchants = cx_state_has_both_armour_enchants(&env->state);
        env->pr_start_floor = env->state.player_level;
        env->pr_kills_at_start = env->state.monsters_killed[6] + env->state.monsters_killed[7];
        env->pr_f8_kills_at_start = env->state.monsters_killed[8];
        memcpy(env->achievements, env->state.achievements, sizeof(env->achievements));
        return;
    }
    if (env->num_levels > 0) {
        env->state = env->levels[rand_r(&env->rng) % env->num_levels];
    } else {
        generate_world(&env->state, &env->rng);
    }
    float p_force = cx_build_force_prob(env);
    if (p_force > 0.0f && rng_f32(&env->build_rng) < p_force) {
        static const uint8_t BUILD_PAIRS[6][2] = {
            {ACTION_LEVEL_UP_STRENGTH,     ACTION_LEVEL_UP_INTELLIGENCE},
            {ACTION_LEVEL_UP_INTELLIGENCE, ACTION_LEVEL_UP_STRENGTH},
            {ACTION_LEVEL_UP_DEXTERITY,    ACTION_LEVEL_UP_INTELLIGENCE},
            {ACTION_LEVEL_UP_INTELLIGENCE, ACTION_LEVEL_UP_DEXTERITY},
            {ACTION_LEVEL_UP_STRENGTH,     ACTION_LEVEL_UP_DEXTERITY},
            {ACTION_LEVEL_UP_DEXTERITY,    ACTION_LEVEL_UP_STRENGTH},
        };
        int pidx = (int)(rand_r(&env->build_rng) % 6);
        env->build_forced = 1;
        env->build_forced_idx = 0;
        env->build_forced_acts[0] = BUILD_PAIRS[pidx][0];
        env->build_forced_acts[1] = BUILD_PAIRS[pidx][1];
    }
    env->stage_steps = 0;
    env->prev_stage = env->state.player_level;
    if (env->slots) {
        env->ep_decisions = 0;
        env->pool_clock = 0;
        cx_traj_reset(env);
    }
}

void puf_reset(Craftax* env) {
    env->agents[0].rewards[0] = 0.0f;
    env->agents[0].terminals[0] = 0.0f;
    env->episode_return_accum = 0.0f;
    env->episode_length_accum = 0;
    env->max_floor_accum = 0;
    memset(env->achievements, 0, sizeof(env->achievements));

    env->rng = (unsigned int)env->seed;
    start_new_game(env);
    if (env->hidden_op && *env->hidden_op == 1) {
        env->agents[0].terminals[0] = 1.0f;
    }
    compute_observations(env);
    if (env->state.player_level > env->max_floor_accum) {
        env->max_floor_accum = env->state.player_level;
    }
}

static void cx_finish_practice_log(Craftax* env, int episode_won) {
    const State* state = &env->state;
    int kills = state->monsters_killed[6] + state->monsters_killed[7] - env->pr_kills_at_start;
    int f8_kills = state->monsters_killed[8] - env->pr_f8_kills_at_start;
    if (f8_kills < 0) f8_kills = 0;
    int bp = episode_won ? 8 : state->boss_progress;
    env->log.practice_n += 1.0f;
    env->log.n += 1.0f;
    env->log.practice_return += env->episode_return_accum;
    env->log.practice_kill_games += kills > 0 ? 1.0f : 0.0f;
    env->log.practice_kills += (float)kills;
    env->log.practice_reach7 += (env->pr_start_floor < 7 && state->achievements[ACH_ENTER_ICE_REALM]) ? 1.0f : 0.0f;
    env->log.practice_died_on_start_floor += (state->player_health <= 0.0f
        && state->player_level == env->pr_start_floor) ? 1.0f : 0.0f;
    env->log.practice_steps += (float)env->episode_length_accum;
    env->log.practice_win += episode_won ? 1.0f : 0.0f;
    env->log.practice_boss_progress += (float)bp;
    env->log.practice_reach_wave7 += (bp >= 7) ? 1.0f : 0.0f;
    env->log.practice_f8_kills += (float)f8_kills;
    env->episode_return_accum = 0.0f;
    env->episode_length_accum = 0;
    env->max_floor_accum = 0;
    memset(env->achievements, 0, sizeof(env->achievements));
}

void puf_step(Craftax* env) {
    if (got_human_input(env) < 0) {
        return;
    }
    if (env->pool_trunc_pending) {
        // Post-truncation bootstrap step: the policy just evaluated V_live(s_H);
        // now release the practice slot, log actual task victory (NOT rewind survival!),
        // start a new episode, and emit terminals = 2.0f to reset RNN and break GAE carry.
        env->pool_trunc_pending = 0;
        if (env->hidden_op) *env->hidden_op = 0;
        int task_won = env->state.achievements[ACH_DEFEAT_NECROMANCER] != 0;
        cx_pool_release(env);
        cx_finish_practice_log(env, task_won);
        start_new_game(env);
        compute_observations(env);
        env->agents[0].rewards[0] = 0.0f;
        env->agents[0].terminals[0] = 2.0f;
        return;
    }
    env->agents[0].rewards[0] = 0.0f;
    env->agents[0].terminals[0] = 0.0f;
    if (env->hidden_op) {
        *env->hidden_op = 0;
    }
    const int policy_action = (int)env->agents[0].actions[0];
    int action = policy_action;
    if (cx_mirror_active(env)) {
        if (action == ACTION_CAST_FIREBALL) {
            action = ACTION_CAST_ICEBALL;
        } else if (action == ACTION_CAST_ICEBALL) {
            action = ACTION_CAST_FIREBALL;
        }
    }
    if (env->flip_h) {
        if (action == ACTION_LEFT) action = ACTION_RIGHT;
        else if (action == ACTION_RIGHT) action = ACTION_LEFT;
    }
    if (env->flip_v) {
        if (action == ACTION_UP) action = ACTION_DOWN;
        else if (action == ACTION_DOWN) action = ACTION_UP;
    }

    // Record pre-action public observation & policy-coordinate action for Mode 4 failure SimHash.
    if (env->rw_ring && g_cx && g_cx->mode == 4 && !env->practice && !env->pool_game && !env->in_burst) {
        rs_obs_ring_push(env->rw_ring, &g_cx->rs->proj, env->agents[0].observations, OBS_SIZE, policy_action);
    }

    State* state = &env->state;
    int prev_floor = state->player_level;
    int initial_achievements[NUM_ACHIEVEMENTS];
    memcpy(initial_achievements, state->achievements, sizeof(initial_achievements));

    int initial_armour = equipped_armour(state);
    int initial_dia_armour = 0;
    for (int i = 0; i < 4; i++) {
        initial_dia_armour += (state->inventory.armour[i] >= 2);
    }
    int initial_armour_enchants = 0;
    for (int i = 0; i < 4; i++) {
        initial_armour_enchants += (state->armour_enchantments[i] != 0);
    }
    float initial_health = state->player_health;
    int initial_stats = state->player_dexterity + state->player_strength + state->player_intelligence;
    int initial_boss_progress = state->boss_progress;
    const int start_fire = state->monsters_killed[6];
    const int start_ice = state->monsters_killed[7];
    const int start_grave = state->monsters_killed[8];
    int initial_kills_capped = 0;
    for (int f = 1; f < NUM_LEVELS - 1; f++) {
        int k = state->monsters_killed[f];
        initial_kills_capped += k > MONSTERS_KILLED_TO_CLEAR_LEVEL ? MONSTERS_KILLED_TO_CLEAR_LEVEL : k;
    }
    // Sleep/rest collapsed into one puf_step so credit assignment sees wake/hit/death.
    if (!env->in_burst && ++env->step_batch >= 256) {
        __atomic_fetch_add(&g_cx_total_steps, 256ULL, __ATOMIC_RELAXED);
        env->step_batch = 0;
    }
    bool is_normal_game = !env->practice && !env->pool_game && !env->in_burst;
    int game_action = action;
    bool was_sleep_decision = (action == ACTION_SLEEP) || state->is_sleeping;
    bool genuine_sleep = (!state->is_sleeping && !state->is_resting
        && action == ACTION_SLEEP && state->player_energy < max_need(state));
    int sleep_start_floor = state->player_level;
    int sleep_start_energy = state->player_energy;
    int sleep_start_blocked = (genuine_sleep && (sleep_start_floor == 1 || sleep_start_floor == 3 || sleep_start_floor == 4))
        ? cx_sleep_melee_blocked(state, sleep_start_floor) : 4;
    if (is_normal_game) {
        if (env->last_opp_target != 0) {
            int opp_r = (int)(env->last_opp_target >> 6);
            int opp_a = (int)(env->last_opp_target & 63u) - 1;
            env->ep_diag.opp_cnt[opp_r] += 1;
            if (game_action == opp_a) env->ep_diag.opp_sel[opp_r] += 1;
        }
        if (genuine_sleep && (sleep_start_floor == 1 || sleep_start_floor == 3 || sleep_start_floor == 4)) {
            int sidx = (sleep_start_floor == 1) ? 0 : (sleep_start_floor == 3 ? 1 : 2);
            env->ep_diag.sleep_total[sidx] += 1;
            if (sleep_start_blocked >= 3) env->ep_diag.sleep_safe[sidx] += 1;
        }
        if (prev_floor == 6) {
            env->ep_diag.f6_steps += 1;
            if (game_action == ACTION_CAST_ICEBALL) env->ep_diag.f6_ice += 1;
        } else if (prev_floor == 7) {
            env->ep_diag.f7_steps += 1;
            if (game_action == ACTION_CAST_FIREBALL) env->ep_diag.f7_fire += 1;
        } else if (prev_floor == 8) {
            env->ep_diag.f8_steps += 1;
            if (game_action == ACTION_CAST_FIREBALL) env->ep_diag.f8_fire += 1;
            if (game_action == ACTION_CAST_ICEBALL) env->ep_diag.f8_ice += 1;
        }
        if (prev_floor >= 6 && game_action >= ACTION_DRINK_POTION_RED
                && game_action <= ACTION_DRINK_POTION_YELLOW) {
            env->ep_diag.f68_pot += 1;
        }
        if (!state->is_sleeping && !state->is_resting && initial_armour > 0) {
            int edir[2];
            action_to_direction(state->player_direction, edir);
            int erow = state->player_position[0] + edir[0];
            int ecol = state->player_position[1] + edir[1];
            int eblock = ((unsigned)erow < MAP_SIZE && (unsigned)ecol < MAP_SIZE)
                ? state->map[prev_floor][erow][ecol] : 0;
            int elem = (eblock == BLOCK_ENCHANTMENT_TABLE_FIRE) ? 1
                : ((eblock == BLOCK_ENCHANTMENT_TABLE_ICE) ? 2 : 0);
            if (elem != 0 && (elem == 1 ? state->inventory.ruby : state->inventory.sapphire) > 0) {
                bool armour_changes = false;
                for (int k = 0; k < 4; k++) {
                    armour_changes |= (state->armour_enchantments[k] != elem);
                }
                if (armour_changes) {
                    env->ep_diag.ench_gem_arm += 1;
                    if (state->player_mana >= 9) {
                        env->ep_diag.ench_mana_ready += 1;
                        if (initial_armour_enchants >= 1) env->ep_diag.ench_repeat_opp += 1;
                    }
                }
            }
        }
    }
    float stat_profile_shaping = 0.0f;
    float potion_shaping = 0.0f;
    bool done = false;
    do {
        if (state->is_sleeping || state->is_resting) {
            action = ACTION_NOOP;
        }

    int level = state->player_level;
    int row = state->player_position[0];
    int col = state->player_position[1];
    bool on_down_ladder = state->item_map[level][row][col] == ITEM_LADDER_DOWN;
    bool on_up_ladder = state->item_map[level][row][col] == ITEM_LADDER_UP;
    bool can_move_down = action == ACTION_DESCEND && on_down_ladder
        && state->monsters_killed[level] >= MONSTERS_KILLED_TO_CLEAR_LEVEL
        && level < NUM_LEVELS - 1;
    bool can_move_up = action == ACTION_ASCEND && on_up_ladder && level > 0;

    if (can_move_down || can_move_up) {
        int new_level = level + (can_move_down ? 1 : -1);
        if (can_move_down) {
            state->player_position[0] = state->up_ladders[new_level][0];
            state->player_position[1] = state->up_ladders[new_level][1];
        } else {
            state->player_position[0] = state->down_ladders[new_level][0];
            state->player_position[1] = state->down_ladders[new_level][1];
        }
        state->player_level = new_level;
        state->floor_steps = 0;
        static const int floor_ach[NUM_LEVELS] = {
            -1, ACH_ENTER_DUNGEON, ACH_ENTER_GNOMISH_MINES, ACH_ENTER_SEWERS,
            ACH_ENTER_VAULT, ACH_ENTER_TROLL_MINES, ACH_ENTER_FIRE_REALM,
            ACH_ENTER_ICE_REALM, ACH_ENTER_GRAVEYARD,
        };
        int achievement = floor_ach[new_level];
        if (achievement >= 0 && !state->achievements[achievement]) {
            state->achievements[achievement] = 1;
            state->player_xp += 1;
        }
    }

    // Crafting actions require a crafting table and/or furnace nearby.
    static const int nearby_tiles[8][2] = {
        {0, -1}, {0, 1}, {-1, 0}, {1, 0},
        {-1, -1}, {-1, 1}, {1, -1}, {1, 1},
    };
    level = state->player_level;
    bool at_table = false;
    bool at_furnace = false;
    for (int i = 0; i < 8; i++) {
        int row = state->player_position[0] + nearby_tiles[i][0];
        int col = state->player_position[1] + nearby_tiles[i][1];
        if (row < 0 || row >= MAP_SIZE || col < 0 || col >= MAP_SIZE) {
            continue;
        }
        at_table = at_table || state->map[level][row][col] == BLOCK_CRAFTING_TABLE;
        at_furnace = at_furnace || state->map[level][row][col] == BLOCK_FURNACE;
    }

    Inventory* inv = &state->inventory;

    if (action == ACTION_MAKE_WOOD_PICKAXE && at_table && inv->wood >= 1
            && inv->pickaxe < 1) {
        inv->wood -= 1;
        inv->pickaxe = 1;
    } else if (action == ACTION_MAKE_STONE_PICKAXE && at_table && inv->wood >= 1
            && inv->stone >= 1 && inv->pickaxe < 2) {
        inv->wood -= 1;
        inv->stone -= 1;
        inv->pickaxe = 2;
    } else if (action == ACTION_MAKE_IRON_PICKAXE && at_table && at_furnace
            && inv->wood >= 1 && inv->stone >= 1 && inv->iron >= 1
            && inv->coal >= 1 && inv->pickaxe < 3) {
        inv->wood -= 1;
        inv->stone -= 1;
        inv->iron -= 1;
        inv->coal -= 1;
        inv->pickaxe = 3;
    } else if (action == ACTION_MAKE_DIAMOND_PICKAXE && at_table && inv->wood >= 1
            && inv->diamond >= 3 && inv->pickaxe < 4) {
        inv->wood -= 1;
        inv->diamond -= 3;
        inv->pickaxe = 4;
    } else if (action == ACTION_MAKE_WOOD_SWORD && at_table && inv->wood >= 1
            && inv->sword < 1) {
        inv->wood -= 1;
        inv->sword = 1;
    } else if (action == ACTION_MAKE_STONE_SWORD && at_table && inv->wood >= 1
            && inv->stone >= 1 && inv->sword < 2) {
        inv->wood -= 1;
        inv->stone -= 1;
        inv->sword = 2;
    } else if (action == ACTION_MAKE_IRON_SWORD && at_table && at_furnace
            && inv->wood >= 1 && inv->stone >= 1 && inv->iron >= 1
            && inv->coal >= 1 && inv->sword < 3) {
        inv->wood -= 1;
        inv->stone -= 1;
        inv->iron -= 1;
        inv->coal -= 1;
        inv->sword = 3;
    } else if (action == ACTION_MAKE_DIAMOND_SWORD && at_table && inv->wood >= 1
            && inv->diamond >= 2 && inv->sword < 4) {
        inv->wood -= 1;
        inv->diamond -= 2;
        inv->sword = 4;
    } else if (action == ACTION_MAKE_ARROW && at_table && inv->wood >= 1
            && inv->stone >= 1 && inv->arrows < 99) {
        inv->wood -= 1;
        inv->stone -= 1;
        inv->arrows += 2;
    } else if (action == ACTION_MAKE_TORCH && at_table && inv->wood >= 1
            && inv->coal >= 1 && inv->torches < 99) {
        inv->wood -= 1;
        inv->coal -= 1;
        inv->torches += 4;
    } else if (action == ACTION_MAKE_IRON_ARMOUR && at_table && at_furnace
            && inv->iron >= 3 && inv->coal >= 3) {
        for (int i = 0; i < 4; i++) {
            if (inv->armour[i] < 1) {
                inv->iron -= 3;
                inv->coal -= 3;
                inv->armour[i] = 1;
                state->achievements[ACH_MAKE_IRON_ARMOUR] = 1;
                break;
            }
        }
    } else if (action == ACTION_MAKE_DIAMOND_ARMOUR && at_table
            && inv->diamond >= 3) {
        for (int i = 0; i < 4; i++) {
            if (inv->armour[i] < 2) {
                inv->diamond -= 3;
                inv->armour[i] = 2;
                state->achievements[ACH_MAKE_DIAMOND_ARMOUR] = 1;
                break;
            }
        }
    }

    int direction[2];
    action_to_direction(state->player_direction, direction);
    row = state->player_position[0] + direction[0];
    col = state->player_position[1] + direction[1];
    bool in_bounds = (unsigned)row < MAP_SIZE && (unsigned)col < MAP_SIZE;
    level = state->player_level;
    inv = &state->inventory;

    if (action == ACTION_DO) {
        bool did_attack = false;
        int attack_class;
        int attack_slot;
        if (find_mob_at(state, level, row, col, &attack_class, &attack_slot)) {
            // Compute damage based on sword level and player stats.
            Mobs* attack_mobs = mobs_for_class(state, level, attack_class);
            static const float base_damage[5] = {1, 2, 3, 5, 8};
            float base = base_damage[clampi(inv->sword, 0, 4)];
            float physical = base * (1.0f + 0.25f * (state->player_strength - 1));
            float magic = base * 0.5f * (1.0f + 0.05f * (state->player_intelligence - 1));
            Damage vector = {
                physical,
                state->sword_enchantment == 1 ? magic : 0,
                state->sword_enchantment == 2 ? magic : 0,
            };
            did_attack = damage_mob_at(
                state, level, row, col,
                damage_to_mob(vector, attack_mobs->type_id[attack_slot], attack_class), true, true);
        }
        if (!did_attack && in_bounds) {
            int block = state->map[level][row][col];

            if (block == BLOCK_TREE || block == BLOCK_FIRE_TREE || block == BLOCK_ICE_SHRUB) {
                int ground = BLOCK_GRASS;
                if (block == BLOCK_FIRE_TREE) {
                    ground = BLOCK_FIRE_GRASS;
                } else if (block == BLOCK_ICE_SHRUB) {
                    ground = BLOCK_ICE_GRASS;
                }
                set_block(state, level, row, col, ground);
                inv->wood += 1;
            } else if (block == BLOCK_STONE && inv->pickaxe >= 1) {
                set_block(state, level, row, col, BLOCK_PATH);
                inv->stone += 1;
            } else if (block == BLOCK_COAL && inv->pickaxe >= 1) {
                set_block(state, level, row, col, BLOCK_PATH);
                inv->coal += 1;
            } else if (block == BLOCK_IRON && inv->pickaxe >= 2) {
                set_block(state, level, row, col, BLOCK_PATH);
                inv->iron += 1;
            } else if (block == BLOCK_DIAMOND && inv->pickaxe >= 3) {
                set_block(state, level, row, col, BLOCK_PATH);
                inv->diamond += 1;
            } else if (block == BLOCK_SAPPHIRE && inv->pickaxe >= 4) {
                set_block(state, level, row, col, BLOCK_PATH);
                inv->sapphire += 1;
            } else if (block == BLOCK_RUBY && inv->pickaxe >= 4) {
                set_block(state, level, row, col, BLOCK_PATH);
                inv->ruby += 1;
            } else if (block == BLOCK_STALAGMITE && inv->pickaxe >= 1) {
                set_block(state, level, row, col, BLOCK_PATH);
                inv->stone += 1;
            } else if (block == BLOCK_CRAFTING_TABLE || block == BLOCK_FURNACE) {
                set_block(state, level, row, col, BLOCK_PATH);
            } else if (block == BLOCK_WATER || block == BLOCK_FOUNTAIN) {
                state->player_drink = clampi(state->player_drink + 1, 0, max_need(state));
                state->player_thirst = 0.0f;
                state->achievements[ACH_COLLECT_DRINK] = 1;
            } else if (block == BLOCK_RIPE_PLANT) {
                set_block(state, level, row, col, BLOCK_PLANT);
                for (int i = 0; i < MAX_GROWING_PLANTS; i++) {
                    if (state->growing_plants_pos[i][0] == row && state->growing_plants_pos[i][1] == col) {
                        state->growing_plants_age[i] = 0;
                        break;
                    }
                }
                state->player_food = clampi(state->player_food + 4, 0, max_need(state));
                state->player_hunger = 0.0f;
                state->achievements[ACH_EAT_PLANT] = 1;
            } else if (block == BLOCK_CHEST) {
                set_block(state, level, row, col, BLOCK_PATH);
                bool torch = rng_f32(&env->rng) < 0.6f;
                int torches = rng_int(&env->rng, 4, 8);
                bool ore = rng_f32(&env->rng) < 0.6f;
                float ore_weights[5] = {0.3f, 0.3f, 0.15f, 0.125f, 0.125f};
                int ore_id = choose_weighted(&env->rng, ore_weights, 5);
                int ore_amt[5] = {
                    rng_int(&env->rng, 1, 4),
                    rng_int(&env->rng, 1, 3),
                    rng_int(&env->rng, 1, 2),
                    rng_int(&env->rng, 1, 2),
                    rng_int(&env->rng, 1, 2),
                };
                bool potion = rng_f32(&env->rng) < 0.5f;
                int potion_id = rng_int(&env->rng, 0, 6);
                int potion_amount = rng_int(&env->rng, 1, 3);
                bool arrows = rng_f32(&env->rng) < 0.25f;
                int arrow_amount = rng_int(&env->rng, 1, 5);
                bool tool = rng_f32(&env->rng) < 0.2f;
                int tool_id = rng_int(&env->rng, 0, 2);
                float tool_weights[4] = {0.4f, 0.3f, 0.2f, 0.1f};
                int pickaxe = choose_weighted(&env->rng, tool_weights, 4) + 1;
                int sword = choose_weighted(&env->rng, tool_weights, 4) + 1;
                int* ore_inv[5] = {
                    &inv->coal, &inv->iron, &inv->diamond, &inv->sapphire, &inv->ruby,
                };
                inv->torches += torch * torches;
                if (ore) {
                    *ore_inv[ore_id] += ore_amt[ore_id];
                }
                inv->potions[potion_id] += potion * potion_amount;
                inv->arrows += arrows * arrow_amount;
                if (tool && tool_id == 0 && pickaxe > inv->pickaxe) {
                    inv->pickaxe = pickaxe;
                }
                if (tool && tool_id == 1 && sword > inv->sword) {
                    inv->sword = sword;
                }
                if (!state->chests_opened[level]) {
                    if (level == 1) {
                        inv->bow = 1;
                    }
                    if (level == 3 || level == 4) {
                        inv->books += 1;
                    }
                }
                state->achievements[ACH_OPEN_CHEST] = 1;
            } else if (block == BLOCK_NECROMANCER && boss_vulnerable(state) && fighting_boss(state)) {
                state->boss_progress += 1;
                state->boss_timestep_to_spawn_this_round = BOSS_SPAWN_TURNS;
                state->achievements[ACH_DAMAGE_NECROMANCER] = 1;
            }
            if (block == BLOCK_GRASS && rng_f32(&env->rng) < 0.1f) {
                inv->sapling += 1;
            }
            state->chests_opened[level] |= block == BLOCK_CHEST;
        }
    }

    if (in_bounds) {
        int block = state->map[level][row][col];
        bool occupied = is_solid_block(block) || state->item_map[level][row][col] != ITEM_NONE
            || mob_at(state, level, row, col);

        if (action == ACTION_PLACE_TABLE && !occupied && inv->wood >= 2) {
            set_block(state, level, row, col, BLOCK_CRAFTING_TABLE);
            inv->wood -= 2;
            state->achievements[ACH_PLACE_TABLE] = 1;
        } else if (action == ACTION_PLACE_FURNACE && !occupied && inv->stone >= 1) {
            set_block(state, level, row, col, BLOCK_FURNACE);
            inv->stone -= 1;
            state->achievements[ACH_PLACE_FURNACE] = 1;
        } else if (action == ACTION_PLACE_STONE
                && (block == BLOCK_WATER || !occupied) && inv->stone >= 1) {
            set_block(state, level, row, col, BLOCK_STONE);
            inv->stone -= 1;
            state->achievements[ACH_PLACE_STONE] = 1;
        } else if (action == ACTION_PLACE_TORCH
                && (block == BLOCK_GRASS || block == BLOCK_SAND || block == BLOCK_PATH
                    || block == BLOCK_FIRE_GRASS || block == BLOCK_ICE_GRASS)
                && state->item_map[level][row][col] == ITEM_NONE
                && inv->torches >= 1) {
            state->item_map[level][row][col] = ITEM_TORCH;
            for (int dr = -4; dr <= 4; dr++) {
                int light_row = row + dr;
                if ((unsigned)light_row >= MAP_SIZE) {
                    continue;
                }
                for (int dc = -4; dc <= 4; dc++) {
                    int light_col = col + dc;
                    if ((unsigned)light_col >= MAP_SIZE) {
                        continue;
                    }
                    float torch = 1.0f - sqrtf(dr * dr + dc * dc) / 5.0f;
                    if (torch < 0.0f) {
                        torch = 0.0f;
                    }
                    float light = clampf(
                        state->light_map[level][light_row][light_col] / 255.0f + torch,
                        0.0f, 1.0f);
                    state->light_map[level][light_row][light_col] =
                        (unsigned char)(light * 255.0f);
                }
            }
            inv->torches -= 1;
            state->achievements[ACH_PLACE_TORCH] = 1;
        } else if (action == ACTION_PLACE_PLANT && block == BLOCK_GRASS
                && state->item_map[level][row][col] == ITEM_NONE
                && inv->sapling >= 1) {
            set_block(state, level, row, col, BLOCK_PLANT);
            inv->sapling -= 1;
            for (int i = 0; i < MAX_GROWING_PLANTS; i++) {
                if (!state->growing_plants_mask[i]) {
                    state->growing_plants_pos[i][0] = row;
                    state->growing_plants_pos[i][1] = col;
                    state->growing_plants_age[i] = 0;
                    state->growing_plants_mask[i] = 1;
                    break;
                }
            }
            state->achievements[ACH_PLACE_PLANT] = 1;
        }
    }

    int fire_row = direction[0];
    int fire_col = direction[1];
    if (fire_row == 0 && fire_col == 0) {
        fire_row = 1;
    }
    int prow = state->player_position[0];
    int pcol = state->player_position[1];
    if (action == ACTION_SHOOT_ARROW && inv->bow > 0 && inv->arrows > 0) {
        bool fired = spawn_projectile(state, true, PROJECTILE_ARROW2,
            prow, pcol, fire_row, fire_col);
        if (fired) {
            inv->arrows -= 1;
            state->achievements[ACH_FIRE_BOW] = 1;
        }
    } else if (action == ACTION_CAST_FIREBALL && state->learned_spells[0]
            && state->player_mana >= 2) {
        bool cast = spawn_projectile(state, true, PROJECTILE_FIREBALL,
            prow, pcol, fire_row, fire_col);
        if (cast) {
            state->player_mana -= 2;
            state->achievements[ACH_CAST_FIREBALL] = 1;
        }
    } else if (action == ACTION_CAST_ICEBALL && state->learned_spells[1]
            && state->player_mana >= 2) {
        bool cast = spawn_projectile(state, true, PROJECTILE_ICEBALL,
            prow, pcol, fire_row, fire_col);
        if (cast) {
            state->player_mana -= 2;
            state->achievements[ACH_CAST_ICEBALL] = 1;
        }
    }

    int potion = action - ACTION_DRINK_POTION_RED;
    if (potion >= 0 && potion < NUM_POTIONS && inv->potions[potion] > 0) {
        float pre_hp = state->player_health;
        int effect = state->potion_mapping[potion];
        int newly_tested = !(state->potions_tested & (1u << potion));
        inv->potions[potion] -= 1;
        if (effect == 0) {
            float after_hp = clampf(pre_hp + 8.0f, 0.0f, (float)max_health(state));
            float healed = after_hp - pre_hp;
            float missing_hp = (float)max_health(state) - pre_hp;
            if (!newly_tested && is_normal_game) {
                env->ep_diag.known_heal_total += 1;
                if (missing_hp < 3.0f) env->ep_diag.known_heal_waste += 1;
            }
            if (healed >= 3.0f && env->potion_heal_reward > 0.0f) {
                potion_shaping += env->potion_heal_reward * (healed / 8.0f);
            } else if (!newly_tested && missing_hp < 3.0f && env->potion_heal_waste_penalty > 0.0f) {
                potion_shaping -= env->potion_heal_waste_penalty;
            }
            if (healed >= 3.0f && state->player_level == NUM_LEVELS - 1 && env->boss_progress_reward > 0.0f) {
                potion_shaping += 4.0f * (healed / 8.0f);
            }
            state->player_health += 8.0f;
        } else if (effect == 1) {
            if (!newly_tested && env->potion_poison_penalty > 0.0f) {
                potion_shaping -= env->potion_poison_penalty;
            }
            state->player_health -= 3.0f;
        } else if (effect == 2) {
            state->player_mana += 8;
        } else if (effect == 3) {
            state->player_mana -= 3;
        } else if (effect == 4) {
            state->player_energy += 8;
        } else {
            state->player_energy -= 3;
        }
        state->potions_tested |= (uint8_t)(1u << potion);
        if (newly_tested && env->potion_id_reward > 0.0f && pre_hp > 3.0f) {
            potion_shaping += env->potion_id_reward;
        }
        state->achievements[ACH_DRINK_POTION] = 1;
    }

    bool reading = action == ACTION_READ_BOOK && inv->books > 0;
    if (reading) {
        float weights[2] = {
            state->learned_spells[0] ? 0.0f : 1.0f,
            state->learned_spells[1] ? 0.0f : 1.0f,
        };
        int spell = choose_weighted(&env->rng, weights, 2);
        inv->books -= 1;
        state->learned_spells[spell] = 1;
        state->achievements[spell == 0 ? ACH_LEARN_FIREBALL : ACH_LEARN_ICEBALL] = 1;
    }

    int eblock = 0;
    if (in_bounds) {
        eblock = state->map[level][row][col];
    }
    int enchant = eblock == BLOCK_ENCHANTMENT_TABLE_FIRE ? 1 :
        (eblock == BLOCK_ENCHANTMENT_TABLE_ICE ? 2 : 0);
    int gems = enchant == 1 ? inv->ruby : inv->sapphire;
    bool could = state->player_mana >= 9 && enchant != 0 && gems >= 1;
    bool enchanting_sword = could && action == ACTION_ENCHANT_SWORD && inv->sword > 0;
    bool enchanting_bow = could && action == ACTION_ENCHANT_BOW && inv->bow > 0;
    bool enchanting_armour = could && action == ACTION_ENCHANT_ARMOUR
        && equipped_armour(state) > 0;
    int unenchanted = 0;
    for (int i = 0; i < 4; i++) {
        unenchanted += state->armour_enchantments[i] == 0;
    }
    float candidates[4];
    for (int i = 0; i < 4; i++) {
        bool opposite = state->armour_enchantments[i] != 0
            && state->armour_enchantments[i] != enchant;
        candidates[i] = (state->armour_enchantments[i] == 0
            || (unenchanted == 0 && opposite)) ? 1.0f : 0.0f;
    }
    int armour_target = 0;
    if (enchanting_armour) {
        armour_target = choose_weighted(&env->rng, candidates, 4);
    }
    if (enchanting_sword) {
        state->sword_enchantment = enchant;
        state->achievements[ACH_ENCHANT_SWORD] = 1;
    }
    if (enchanting_bow) {
        state->bow_enchantment = enchant;
    }
    if (enchanting_armour) {
        state->armour_enchantments[armour_target] = enchant;
        state->achievements[ACH_ENCHANT_ARMOUR] = 1;
    }
    bool enchanting = enchanting_sword || enchanting_bow || enchanting_armour;
    if (enchanting) {
        if (enchant == 1) {
            inv->ruby -= 1;
        } else {
            inv->sapphire -= 1;
        }
        state->player_mana -= 9;
    }
    state->achievements[ACH_DEFEAT_NECROMANCER] |= state->boss_progress >= NUM_LEVELS - 1;
    if (fighting_boss(state)) {
        state->boss_timestep_to_spawn_this_round -= 1;
    }

    if (state->player_xp >= 1) {
        static const float stat_bonus[3][6] = {
            {0.0f, 0.0f, 1.10f, 1.00f, 0.95f, 0.20f},  // DEX
            {0.0f, 0.0f, 1.40f, 0.65f, 0.15f, 0.10f},  // STR
            {0.0f, 0.0f, 1.50f, 0.85f, 0.75f, 0.15f},  // INT
        };
        bool leveled = false;
        if (action == ACTION_LEVEL_UP_DEXTERITY && state->player_dexterity < MAX_ATTRIBUTE) {
            state->player_dexterity += 1;
            if (env->stat_profile == 1) stat_profile_shaping += stat_bonus[0][state->player_dexterity];
            leveled = true;
        } else if (action == ACTION_LEVEL_UP_STRENGTH && state->player_strength < MAX_ATTRIBUTE) {
            state->player_strength += 1;
            if (env->stat_profile == 1) {
                stat_profile_shaping += stat_bonus[1][state->player_strength];
                if (state->player_strength == 2 && state->player_intelligence == 1) {
                    stat_profile_shaping += 0.25f;
                }
            }
            leveled = true;
        } else if (action == ACTION_LEVEL_UP_INTELLIGENCE && state->player_intelligence < MAX_ATTRIBUTE) {
            state->player_intelligence += 1;
            if (env->stat_profile == 1) stat_profile_shaping += stat_bonus[2][state->player_intelligence];
            leveled = true;
        }
        if (leveled) {
            state->player_xp -= 1;
            if (env->build_forced && env->build_forced_idx < 2
                    && action == (int)env->build_forced_acts[env->build_forced_idx]) {
                env->build_forced_idx++;
            }
        }
    }

    action_to_direction(action, direction);
    int proposed_row = state->player_position[0] + direction[0];
    int proposed_col = state->player_position[1] + direction[1];
    bool valid = (unsigned)proposed_row < MAP_SIZE
        && (unsigned)proposed_col < MAP_SIZE;
    if (valid) {
        int pblock = state->map[level][proposed_row][proposed_col];
        valid = !is_solid_block(pblock) && pblock != BLOCK_WATER && pblock != BLOCK_LAVA
            && !mob_at(state, level, proposed_row, proposed_col);
    }
    if (valid) {
        state->player_position[0] = proposed_row;
        state->player_position[1] = proposed_col;
    }
    if (direction[0] != 0 || direction[1] != 0) {
        state->player_direction = action;
    }

    move_melee_slot(state, level, 0, &env->rng);
    move_melee_slot(state, level, 1, &env->rng);
    move_melee_slot(state, level, 2, &env->rng);
    move_passive_slot(state, level, 0, &env->rng);
    move_passive_slot(state, level, 1, &env->rng);
    move_passive_slot(state, level, 2, &env->rng);
    move_ranged_slot(state, level, 0, &env->rng);
    move_ranged_slot(state, level, 1, &env->rng);
    update_projectile_set(state, false);
    update_projectile_set(state, true);

    bool boss = fighting_boss(state);
    int coeff = 1 + (state->monsters_killed[level] < MONSTERS_KILLED_TO_CLEAR_LEVEL ? 2 : 0);
    if (boss) {
        coeff *= (state->boss_timestep_to_spawn_this_round >= 1) ? 1000 : 0;
    }

    static const float chances[NUM_LEVELS][4] = {
        {0.1f, 0.02f, 0.05f, 0.1f},
        {0.1f, 0.06f, 0.05f, 0.0f},
        {0.1f, 0.06f, 0.05f, 0.0f},
        {0.1f, 0.06f, 0.05f, 0.0f},
        {0.1f, 0.06f, 0.05f, 0.0f},
        {0.1f, 0.06f, 0.05f, 0.0f},
        {0.1f, 0.06f, 0.05f, 0.0f},
        {0.0f, 0.06f, 0.05f, 0.0f},
        {0.1f, 0.06f, 0.05f, 0.0f},
    };

    int despawn_radius = MOB_DESPAWN_DISTANCE * MOB_DESPAWN_DISTANCE;
    float night = 1.0f - state->light_level;
    float melee_chance = chances[level][1] + chances[level][3] * night * night;
    int hostile = boss ? state->boss_progress : level;

    int passive_count;
    int passive_slot;
    count_and_empty(&state->passive_mobs[level], MAX_PASSIVE_MOBS,
        &passive_count, &passive_slot);
    int passive_type = floor_mob_type(level, MOB_PASSIVE);
    state->passive_mobs[level].type_id[passive_slot] = passive_type;

    int melee_count;
    int melee_slot;
    count_and_empty(&state->melee_mobs[level], MAX_MELEE_MOBS,
        &melee_count, &melee_slot);
    int melee_type = floor_mob_type(hostile, MOB_MELEE);
    state->melee_mobs[level].type_id[melee_slot] = melee_type;

    int ranged_count;
    int ranged_slot;
    count_and_empty(&state->ranged_mobs[level], MAX_RANGED_MOBS, &ranged_count, &ranged_slot);
    int ranged_type = floor_mob_type(hostile, MOB_RANGED);
    state->ranged_mobs[level].type_id[ranged_slot] = ranged_type;

    bool try_passive = !boss && passive_count < MAX_PASSIVE_MOBS
        && rng_f32(&env->rng) < chances[level][0];
    bool try_melee = melee_count < MAX_MELEE_MOBS
        && rng_f32(&env->rng) < melee_chance * coeff;
    bool try_ranged = ranged_count < MAX_RANGED_MOBS
        && rng_f32(&env->rng) < chances[level][2] * coeff;
    if (try_passive || try_melee || try_ranged) {
        int min_hostile = boss ? -1 : 81;
        int max_hostile = boss ? 37 : despawn_radius;
        int spawn_rows[729];
        int spawn_cols[729];
        if (try_passive) {
            int n = collect_spawn_cells(
                state, level, 9, despawn_radius,
                false, false, spawn_rows, spawn_cols);
            if (n > 0) {
                int chosen = rng_int(&env->rng, 0, n);
                spawn_into_slot(state, level, &state->passive_mobs[level],
                    passive_slot, MOB_PASSIVE, passive_type,
                    spawn_rows[chosen], spawn_cols[chosen]);
            }
        }
        if (try_melee) {
            int n = collect_spawn_cells(
                state, level, min_hostile, max_hostile,
                boss, false, spawn_rows, spawn_cols);
            if (n > 0) {
                int chosen = rng_int(&env->rng, 0, n);
                spawn_into_slot(state, level, &state->melee_mobs[level],
                    melee_slot, MOB_MELEE, melee_type,
                    spawn_rows[chosen], spawn_cols[chosen]);
            }
        }
        if (try_ranged) {
            int n = collect_spawn_cells(
                state, level, min_hostile, max_hostile,
                boss, ranged_type == 5, spawn_rows, spawn_cols);
            if (n > 0) {
                int chosen = rng_int(&env->rng, 0, n);
                spawn_into_slot(state, level, &state->ranged_mobs[level],
                    ranged_slot, MOB_RANGED, ranged_type,
                    spawn_rows[chosen], spawn_cols[chosen]);
            }
        }
    }

    for (int plant = 0; plant < MAX_GROWING_PLANTS; plant++) {
        if (!state->growing_plants_mask[plant]) {
            continue;
        }

        state->growing_plants_age[plant] += 1;
        if (state->growing_plants_age[plant] >= 600) {
            if (env->cx_base) env->cx_dirty |= 1u;  // growth continues off-floor
            set_block(state, 0, state->growing_plants_pos[plant][0],
                state->growing_plants_pos[plant][1], BLOCK_RIPE_PLANT);
        }
    }

    bool start_sleep = action == ACTION_SLEEP && state->player_energy < max_need(state);
    state->is_sleeping = state->is_sleeping || start_sleep;

    bool wake_from_sleep = state->is_sleeping && state->player_energy >= max_need(state);
    state->is_sleeping = state->is_sleeping && !wake_from_sleep;
    state->achievements[ACH_WAKE_UP] = state->achievements[ACH_WAKE_UP] || wake_from_sleep;

    bool start_rest = action == ACTION_REST && state->player_health < max_health(state);
    state->is_resting = state->is_resting || start_rest;

    bool wake_from_rest = state->is_resting && (
        state->player_health >= max_health(state)
        || state->player_food <= 0
        || state->player_drink <= 0
    );
    state->is_resting = state->is_resting && !wake_from_rest;

    bool not_boss = !fighting_boss(state);
    float decay = 1.0f - 0.125f * (state->player_dexterity - 1);

    state->player_hunger += (state->is_sleeping ? 0.5f : 1.0f) * decay;
    if (state->player_hunger > 25.0f) {
        state->player_hunger = 0.0f;
        state->player_food = clampi(state->player_food - (not_boss ? 1 : 0), 0, max_need(state));
    }

    state->player_thirst += (state->is_sleeping ? 0.5f : 1.0f) * decay;
    if (state->player_thirst > 20.0f) {
        state->player_thirst = 0.0f;
        state->player_drink = clampi(state->player_drink - (not_boss ? 1 : 0), 0, max_need(state));
    }

    if (state->is_sleeping) {
        state->player_fatigue = state->player_fatigue - 1.0f;
        if (state->player_fatigue > 0.0f) {
            state->player_fatigue = 0.0f;
        }
    } else {
        state->player_fatigue += decay;
    }
    if (state->player_fatigue > 30.0f) {
        state->player_fatigue = 0.0f;
        state->player_energy = clampi(state->player_energy - (not_boss ? 1 : 0), 0, max_need(state));
    } else if (state->player_fatigue < -10.0f) {
        state->player_fatigue = 0.0f;
        state->player_energy = clampi(state->player_energy + 1, 0, max_need(state));
    }

    bool all_necessities = state->player_food > 0
        && state->player_drink > 0
        && (state->player_energy > 0 || state->is_sleeping);
    state->player_recover += all_necessities
        ? (state->is_sleeping ? 2.0f : 1.0f)
        : (state->is_sleeping ? -0.5f : -1.0f) * (not_boss ? 1.0f : 0.0f);

    if (state->player_recover > 25.0f) {
        state->player_recover = 0.0f;
        state->player_health = clampf(state->player_health + 1.0f, 0.0f, max_health(state));
    } else if (state->player_recover < -15.0f) {
        state->player_recover = 0.0f;
        state->player_health -= 1.0f;
    }

    float mana_gain = state->is_sleeping ? 2.0f : 1.0f;
    float mana_coeff = 1.0f + 0.25f * (state->player_intelligence - 1);
    state->player_recover_mana = (state->player_recover_mana + mana_gain) * mana_coeff;
    if (state->player_recover_mana > 30.0f) {
        state->player_recover_mana = 0.0f;
        state->player_mana = clampi(state->player_mana + 1, 0, max_mana(state));
    }

    int* stacks[] = {
        &state->inventory.wood, &state->inventory.stone, &state->inventory.coal,
        &state->inventory.iron, &state->inventory.diamond, &state->inventory.sapling,
        &state->inventory.pickaxe, &state->inventory.sword, &state->inventory.bow,
        &state->inventory.arrows, &state->inventory.torches, &state->inventory.ruby,
        &state->inventory.sapphire, &state->inventory.books,
    };
    for (int i = 0; i < 14; i++) {
        *stacks[i] = clampi(*stacks[i], 0, 99);
    }
    for (int i = 0; i < 4; i++) {
        state->inventory.armour[i] = clampi(state->inventory.armour[i], 0, 99);
    }
    for (int i = 0; i < NUM_POTIONS; i++) {
        state->inventory.potions[i] = clampi(state->inventory.potions[i], 0, 99);
    }

    state->player_health = clampf(state->player_health, 0.0f, max_health(state));
    state->player_food = clampi(state->player_food, 0, max_need(state));
    state->player_drink = clampi(state->player_drink, 0, max_need(state));
    state->player_energy = clampi(state->player_energy, 0, max_need(state));
    state->player_mana = clampi(state->player_mana, 0, max_mana(state));

    state->achievements[ACH_COLLECT_WOOD] |= state->inventory.wood > 0;
    state->achievements[ACH_COLLECT_STONE] |= state->inventory.stone > 0;
    state->achievements[ACH_COLLECT_COAL] |= state->inventory.coal > 0;
    state->achievements[ACH_COLLECT_IRON] |= state->inventory.iron > 0;
    state->achievements[ACH_COLLECT_DIAMOND] |= state->inventory.diamond > 0;
    state->achievements[ACH_COLLECT_SAPPHIRE] |= state->inventory.sapphire > 0;
    state->achievements[ACH_COLLECT_RUBY] |= state->inventory.ruby > 0;
    state->achievements[ACH_COLLECT_SAPLING] |= state->inventory.sapling > 0;
    state->achievements[ACH_FIND_BOW] |= state->inventory.bow > 0;
    state->achievements[ACH_MAKE_ARROW] |= state->inventory.arrows > 0;
    state->achievements[ACH_MAKE_TORCH] |= state->inventory.torches > 0;
    state->achievements[ACH_MAKE_WOOD_PICKAXE] |= state->inventory.pickaxe >= 1;
    state->achievements[ACH_MAKE_STONE_PICKAXE] |= state->inventory.pickaxe >= 2;
    state->achievements[ACH_MAKE_IRON_PICKAXE] |= state->inventory.pickaxe >= 3;
    state->achievements[ACH_MAKE_DIAMOND_PICKAXE] |= state->inventory.pickaxe >= 4;
    state->achievements[ACH_MAKE_WOOD_SWORD] |= state->inventory.sword >= 1;
    state->achievements[ACH_MAKE_STONE_SWORD] |= state->inventory.sword >= 2;
    state->achievements[ACH_MAKE_IRON_SWORD] |= state->inventory.sword >= 3;
    state->achievements[ACH_MAKE_DIAMOND_SWORD] |= state->inventory.sword >= 4;
    if (env->state.player_level > env->max_floor_accum) {
        env->max_floor_accum = env->state.player_level;
    }

    state->timestep += 1;
    float day_progress = fmodf(state->timestep / (float)DAY_LENGTH, 1.0f) + 0.3f;
    state->light_level = 1.0f - powf(fabsf(cosf(3.14159265358979323846f * day_progress)), 3.0f);

    done = state->player_health <= 0.0f || state->timestep >= DEFAULT_MAX_TIMESTEPS;
    } while (!done && (state->is_sleeping || state->is_resting));

    float achievement_reward = 0.0f;
    float geo_ach_bonus = 0.0f;
    for (int i = 0; i < NUM_ACHIEVEMENTS; i++) {
        int delta = state->achievements[i] - initial_achievements[i];
        if (delta > 0) {
            achievement_reward += delta * ACHIEVEMENT_REWARD_MAP[i];
            if (env->geo_ach_scale > 0.0f) {
                float r = __atomic_load_n(&g_cx_ach_ema_q[i], __ATOMIC_RELAXED) * (1.0f / 1048576.0f);
                geo_ach_bonus += env->geo_ach_scale / (1.0f + env->geo_ach_k * r);
            }
        }
    }
    int final_kills_capped = 0;
    for (int f = 1; f < NUM_LEVELS - 1; f++) {
        int k = state->monsters_killed[f];
        final_kills_capped += k > MONSTERS_KILLED_TO_CLEAR_LEVEL ? MONSTERS_KILLED_TO_CLEAR_LEVEL : k;
    }
    int delta_kills = final_kills_capped - initial_kills_capped;
    const int cap = MONSTERS_KILLED_TO_CLEAR_LEVEL;
    const int extra_clears = clampi(state->monsters_killed[6],0,cap) - clampi(start_fire,0,cap)
                           + clampi(state->monsters_killed[7],0,cap) - clampi(start_ice,0,cap);
    int delta_stats = (state->player_dexterity + state->player_strength + state->player_intelligence) - initial_stats;
    float delta_health = state->player_health - initial_health;
    int delta_eat_plant = state->achievements[ACH_EAT_PLANT] - initial_achievements[ACH_EAT_PLANT];
    int boss_prog_before = initial_boss_progress < (NUM_LEVELS - 1) ? initial_boss_progress : (NUM_LEVELS - 1);
    int boss_prog_after = state->boss_progress < (NUM_LEVELS - 1) ? state->boss_progress : (NUM_LEVELS - 1);
    int delta_boss_progress = boss_prog_after - boss_prog_before;
    if (delta_boss_progress < 0) delta_boss_progress = 0;
    int cur_floor = state->player_level;
    int episode_won = state->achievements[ACH_DEFEAT_NECROMANCER] != 0;

    float boss_shaping = 0.0f;
    if (env->boss_progress_reward > 0.0f) {
        if (delta_boss_progress > 0) {
            for (int bp = boss_prog_before + 1; bp <= boss_prog_after; bp++) {
                boss_shaping += env->boss_progress_reward * (bp >= 5 ? 2.0f : 1.0f);
            }
        }
        if (episode_won && !initial_achievements[ACH_DEFEAT_NECROMANCER]) {
            boss_shaping += 25.0f;
        }
    }

    int final_armour_enchants = 0;
    int has_fire_armour = 0, has_ice_armour = 0;
    for (int i = 0; i < 4; i++) {
        int ae = state->armour_enchantments[i];
        if (ae != 0) final_armour_enchants++;
        if (ae == 1) has_fire_armour = 1;
        else if (ae == 2) has_ice_armour = 1;
    }
    int delta_armour_enchants = final_armour_enchants - initial_armour_enchants;
    if (delta_armour_enchants < 0) delta_armour_enchants = 0;
    int has_both_armour = has_fire_armour && has_ice_armour;
    float enchant_shaping = env->enchant_piece_reward * (float)delta_armour_enchants;
    if (has_both_armour && !env->ever_both_armour_enchants) {
        enchant_shaping += env->enchant_both_bonus;
        env->ever_both_armour_enchants = 1;
    }

    if (is_normal_game) {
        if (!initial_achievements[ACH_ENTER_SEWERS] && state->achievements[ACH_ENTER_SEWERS]) {
            env->ep_diag.f3_arrived = 1;
            env->ep_diag.f3_int2 = (state->player_intelligence >= 2) ? 1 : 0;
            env->ep_diag.f3_str2 = (state->player_strength >= 2) ? 1 : 0;
            env->ep_diag.f3_dex2 = (state->player_dexterity >= 2) ? 1 : 0;
            env->ep_diag.f3_unspent_xp = state->player_xp;
        }
        if (!initial_achievements[ACH_ENTER_VAULT] && state->achievements[ACH_ENTER_VAULT]) {
            env->ep_diag.f4_arrived = 1;
            env->ep_diag.f4_int2 = (state->player_intelligence >= 2) ? 1 : 0;
        }
        if (!initial_achievements[ACH_ENTER_FIRE_REALM] && state->achievements[ACH_ENTER_FIRE_REALM]) {
            env->ep_diag.f6_arrived = 1;
            env->ep_diag.f6_dex4 = (state->player_dexterity >= 4) ? 1 : 0;
            env->ep_diag.f6_int2 = (state->player_intelligence >= 2) ? 1 : 0;
            int kh = 0;
            for (int pk = 0; pk < NUM_POTIONS; pk++) {
                if ((state->potions_tested & (1u << pk)) && state->potion_mapping[pk] == 0) kh += state->inventory.potions[pk];
            }
            env->ep_diag.known_heal_inv_f6 = kh;
        }
        if (!initial_achievements[ACH_ENTER_GRAVEYARD] && state->achievements[ACH_ENTER_GRAVEYARD]) {
            env->ep_diag.f8_arrived = 1;
            int kh = 0;
            for (int pk = 0; pk < NUM_POTIONS; pk++) {
                if ((state->potions_tested & (1u << pk)) && state->potion_mapping[pk] == 0) kh += state->inventory.potions[pk];
            }
            env->ep_diag.known_heal_inv_f8 = kh;
        }
    }

    float sleep_exposure_shaping = 0.0f;
    if (env->sleep_exposure_penalty > 0.0f && genuine_sleep && state->player_health > 0.0f
            && (sleep_start_floor == 1 || sleep_start_floor == 3 || sleep_start_floor == 4)) {
        int dE = state->player_energy - sleep_start_energy;
        if (dE > 0) {
            float mult = sleep_start_blocked <= 1 ? 1.0f : (sleep_start_blocked == 2 ? 0.5f : 0.0f);
            sleep_exposure_shaping = -env->sleep_exposure_penalty * (float)dE * mult;
        }
    }

    int final_dia_armour = 0;
    for (int i = 0; i < 4; i++) {
        final_dia_armour += (state->inventory.armour[i] >= 2);
    }
    int delta_dia_armour = final_dia_armour > initial_dia_armour ? final_dia_armour - initial_dia_armour : 0;
    float r_ach = achievement_reward;
    float r_armour = env->armour_reward * (float)(equipped_armour(state) - initial_armour)
        + env->diamond_armour_reward * (float)delta_dia_armour;
    float r_enchant = enchant_shaping;
    float r_clear = env->kill_clear_reward * (float)delta_kills
        + env->late_clear_bonus * extra_clears
        + env->graveyard_kill_bonus * (state->monsters_killed[8] - start_grave);
    float r_stat = (env->stat_profile > 0 ? stat_profile_shaping : env->stat_reward * (float)delta_stats);
    float r_boss = boss_shaping;
    float r_geo = geo_ach_bonus;
    float r_potion = potion_shaping;
    float r_sleep = sleep_exposure_shaping;
    float r_misc = env->health_reward * delta_health + env->eat_plant_reward * (float)delta_eat_plant;
    float r_death = 0.0f;

    float reward;
    if (state->player_health <= 0.0f) {
        r_ach = r_armour = r_enchant = r_clear = r_stat = r_boss = r_geo = 0.0f;
        r_potion = (potion_shaping < 0.0f ? potion_shaping : 0.0f);
        r_misc = env->health_reward * delta_health;
        r_death = -env->death_penalty;
        r_sleep = was_sleep_decision ? -env->sleep_death_penalty : 0.0f;
        reward = r_death + r_sleep + r_misc + r_potion;
    } else {
        reward = r_ach + r_armour + r_enchant + r_clear + r_stat
            + r_boss + r_geo + r_potion + r_sleep + r_misc;
    }
    if (env->log_rewards && is_normal_game && !env->build_forced) {
        env->ep_diag.rew_total += reward;
        env->ep_diag.rew_ach += r_ach;
        env->ep_diag.rew_geo += r_geo;
        env->ep_diag.rew_armour += r_armour;
        env->ep_diag.rew_enchant += r_enchant;
        env->ep_diag.rew_stat += r_stat;
        env->ep_diag.rew_clear += r_clear;
        env->ep_diag.rew_boss += r_boss;
        env->ep_diag.rew_potion += r_potion;
        env->ep_diag.rew_sleep += r_sleep;
        env->ep_diag.rew_death += r_death;
        env->ep_diag.rew_misc += r_misc;
    }

    // Track wrapper-level stage_steps (reset whenever public stage changes)
    if (cur_floor != env->prev_stage) {
        env->stage_steps = 0;
        env->prev_stage = cur_floor;
    } else {
        env->stage_steps += 1;
    }

    // One decision per wrapper step, regardless of sleep/rest duration. Archive
    // every event strictly from normal free-choice gameplay (never practice, pool, burst, or forced-build).
    int school_step = env->slots && (!env->practice || env->pool_game)
        && !initial_achievements[ACH_DEFEAT_NECROMANCER];
    bool normal_source = school_step && !env->practice && !env->pool_game && !env->in_burst && !env->build_forced;
    if (school_step) {
        // All spatial writes except plant growth are on the active floor.
        // Include both sides of a transition before any snapshot is offered.
        env->cx_dirty |= (1u << prev_floor) | (1u << cur_floor);
        env->ep_decisions++;
    }
    int capture = normal_source && (g_cx->mode == 2 || g_cx->mode == 3 || g_cx->mode == 4);
    if (normal_source && (g_cx->mode == 2 || g_cx->mode == 3) && achievement_reward > 0.0f) {
        for (int i = 0; i < NUM_ACHIEVEMENTS; i++) {
            if (state->achievements[i] > initial_achievements[i]) {
                cx_pred_record(g_cx, env, i, cur_floor > prev_floor ? prev_floor : cur_floor);
            }
        }
    }

    // Normal-game genuine first-entry arrivals (never practice, never burst, never synthetic)
    if (normal_source && !done) {
        if (g_cx->mode != 4) {
            static const int floor_ach_step[NUM_LEVELS] = {
                -1, ACH_ENTER_DUNGEON, ACH_ENTER_GNOMISH_MINES, ACH_ENTER_SEWERS,
                ACH_ENTER_VAULT, ACH_ENTER_TROLL_MINES, ACH_ENTER_FIRE_REALM,
                ACH_ENTER_ICE_REALM, ACH_ENTER_GRAVEYARD,
            };
            if (cur_floor > prev_floor && cur_floor > 0 && cur_floor < NUM_LEVELS
                    && !initial_achievements[floor_ach_step[cur_floor]]) {
                CxSnap* arrival = cx_capture(env, state);
                if (arrival->hidden) {
                    env->pending_arrival = arrival;
                } else {
                    cx_arr_publish(g_cx, cur_floor, arrival);
                }
            }
        }
        if (episode_won && !initial_achievements[ACH_DEFEAT_NECROMANCER]) {
            __atomic_fetch_add(&g_cx->diag_normal_defeats, 1, __ATOMIC_RELAXED);
        }
    }

    if (env->pool_game) {
        done = cx_pool_after_step(env, reward, done, episode_won);
    }
    // Practice-only floor-range specialist termination + arrival quality bonus (never affects normal or school games).
    if (env->practice && !env->pool_game && env->practice_target_floor > 0
            && !done && state->player_health > 0.0f && cur_floor >= env->practice_target_floor) {
        episode_won = true;
        done = true;
        if (env->practice_exit_bonus) {
            float h = clampf(state->player_health / (float)max_health(state), 0.0f, 1.0f);
            int arm = equipped_armour(state);
            if (env->practice_target_floor == 5) {
                float d = clampf((float)state->player_drink / (float)max_need(state), 0.0f, 1.0f);
                float e = clampf((float)state->player_energy / (float)max_need(state), 0.0f, 1.0f);
                int pot = 0;
                for (int k = 0; k < NUM_POTIONS; k++) pot += state->inventory.potions[k];
                float P = fminf((float)pot / 10.0f, 1.0f);
                int S = (state->learned_spells[0] ? 1 : 0) + (state->learned_spells[1] ? 1 : 0);
                float b34 = 8.0f + 4.0f * h + 2.0f * d + 2.0f * e + 3.0f * P
                    + 4.0f * (float)S + (S == 2 ? 4.0f : 0.0f)
                    + (state->inventory.sword >= 4 ? 2.0f : 0.0f)
                    + 2.0f * fminf((float)arm / 4.0f, 1.0f)
                    + (state->sword_enchantment > 0 ? 2.0f : 0.0f);
                reward += b34;
            } else if (env->practice_target_floor == 8) {
                float m = clampf((float)state->player_mana / (float)max_mana(state), 0.0f, 1.0f);
                int ench_arm = 0;
                for (int i = 0; i < 4; i++) if (state->armour_enchantments[i] > 0) ench_arm++;
                int known_heal = 0;
                for (int k = 0; k < NUM_POTIONS; k++) {
                    if ((state->potions_tested & (1u << k)) && state->potion_mapping[k] == 0) {
                        known_heal += state->inventory.potions[k];
                    }
                }
                float b67 = 12.0f + 8.0f * h + 2.0f * m
                    + 4.0f * fminf((float)arm / 6.0f, 1.0f)
                    + 3.0f * fminf((float)ench_arm / 2.0f, 1.0f)
                    + (state->inventory.sword >= 4 ? 2.0f : 0.0f)
                    + 3.0f * fminf((float)known_heal / 2.0f, 1.0f);
                reward += b67;
            }
        }
    }
    // After normal-win accounting. Keep the winning step's reward and achievements.
    if (env->end_on_victory && episode_won) done = true;

    memcpy(env->achievements, env->state.achievements, sizeof(env->achievements));

    env->agents[0].rewards[0] = reward;
    // -1.0f marks s_H as bootstrap-only dummy observation (keeps RNN live, zero PPO grad even at T-1).
    env->agents[0].terminals[0] = done ? 1.0f : (env->pool_trunc_pending ? -1.0f : 0.0f);
    env->episode_return_accum += achievement_reward;
    env->episode_length_accum += 1;
    state->floor_steps += 1;

    if (done) {
      if (g_cx && env->in_burst) return; // discarded trial, no reset or normal-game accounting
      if (env->slots && !env->practice && !env->build_forced) {
        if (g_cx->mode == 4) {
            double unshaped = cx_unshaped_score(state);
            rs_observe_normal(g_cx->rs, unshaped, episode_won);
            // Exclude pure time-limit truncations (player_health > 0): record genuine death failures only.
            if (!episode_won && state->player_health <= 0.0f && env->traj_len > 0) {
                RsTrajItem items[CX_TRAJ_SNAPS];
                for (int ti = 0; ti < env->traj_len; ti++) {
                    items[ti].t = env->traj_ref[ti].t;
                    items[ti].snap = (void*)env->traj_ring[env->traj_ref[ti].slot];
                }
                rs_record_failure(g_cx->rs, env->rw_ring, items, env->traj_len,
                    env->ep_decisions, unshaped, policy_action, &env->rng);
            }
        } else {
            pthread_mutex_lock(&g_cx->lock);
            cx_observe(&g_cx->live, env->max_floor_accum, episode_won);
            pthread_mutex_unlock(&g_cx->lock);
        }
      }
      if (env->practice) {   // inside the existing end-of-game branch: no new test on ordinary steps
        cx_finish_practice_log(env, episode_won);
        start_new_game(env);
        compute_observations(env);
        return;
      }
      if (env->build_forced) {  // keep forced-build episodes separate from free-choice metrics & School archives
        env->log.forced_n += 1.0f;
        env->log.forced_score += env->episode_return_accum;
        env->log.forced_f3_int2_num += (float)env->ep_diag.f3_int2;
        env->log.forced_f3_arr_den += (float)env->ep_diag.f3_arrived;
        env->log.n += 1.0f;
        env->episode_return_accum = 0.0f;
        env->episode_length_accum = 0;
        env->max_floor_accum = 0;
        memset(env->achievements, 0, sizeof(env->achievements));
        start_new_game(env);
        compute_observations(env);
        return;
      }
        if (env->slots) __atomic_fetch_add(&g_cx->normal_eps_seen, 1, __ATOMIC_RELAXED);
        int unlocked = 0;
        float achievement_return = 0.0f;
        for (int i = 0; i < NUM_ACHIEVEMENTS; i++) {
            float hit = env->achievements[i] ? 1.0f : 0.0f;
            float r = __atomic_load_n(&g_cx_ach_ema_q[i], __ATOMIC_RELAXED) * (1.0f / 1048576.0f);
            uint32_t next_q = (uint32_t)((0.998f * r + 0.002f * hit) * 1048576.0f + 0.5f);
            __atomic_store_n(&g_cx_ach_ema_q[i], next_q, __ATOMIC_RELAXED);
            if (env->achievements[i]) {
                unlocked++;
                achievement_return += ACHIEVEMENT_REWARD_MAP[i];
                env->log.achievements[i] += 1.0f;
            }
        }
        env->log.achievement_rate += unlocked / (float)NUM_ACHIEVEMENTS;
        env->log.perf += achievement_return / max_achievement_return();
        env->log.score += env->episode_return_accum;
        env->log.episode_return += env->episode_return_accum;
        env->log.episode_length += env->episode_length_accum;
        env->log.enchant_armour_pieces += (float)final_armour_enchants;
        env->log.enchant_both += has_both_armour ? 1.0f : 0.0f;
        if (state->player_health <= 0.0f && was_sleep_decision) {
            env->log.sleep_deaths += 1.0f;
            if (sleep_start_floor == 1 || sleep_start_floor == 3 || sleep_start_floor == 4) {
                env->log.dungeon_sleep_deaths += 1.0f;
            }
        }
        env->log.sleep_safe_f1_num += (float)env->ep_diag.sleep_safe[0];
        env->log.sleep_safe_f1_den += (float)env->ep_diag.sleep_total[0];
        env->log.sleep_safe_f3_num += (float)env->ep_diag.sleep_safe[1];
        env->log.sleep_safe_f3_den += (float)env->ep_diag.sleep_total[1];
        env->log.sleep_safe_f4_num += (float)env->ep_diag.sleep_safe[2];
        env->log.sleep_safe_f4_den += (float)env->ep_diag.sleep_total[2];
        env->log.f3_int2_num += (float)env->ep_diag.f3_int2;
        env->log.f3_str2_num += (float)env->ep_diag.f3_str2;
        env->log.f3_dex2_num += (float)env->ep_diag.f3_dex2;
        env->log.f3_xp_sum += (float)env->ep_diag.f3_unspent_xp;
        env->log.f3_arr_den += (float)env->ep_diag.f3_arrived;
        env->log.f4_int2_num += (float)env->ep_diag.f4_int2;
        env->log.f4_arr_den += (float)env->ep_diag.f4_arrived;
        env->log.f6_dex4_num += (float)env->ep_diag.f6_dex4;
        env->log.f6_int2_num += (float)env->ep_diag.f6_int2;
        env->log.f6_arr_den += (float)env->ep_diag.f6_arrived;
        if (env->log_rewards) {
            env->log.rew_n += 1.0f;
            env->log.rew_total += env->ep_diag.rew_total;
            env->log.rew_ach += env->ep_diag.rew_ach;
            env->log.rew_geo += env->ep_diag.rew_geo;
            env->log.rew_armour += env->ep_diag.rew_armour;
            env->log.rew_enchant += env->ep_diag.rew_enchant;
            env->log.rew_stat += env->ep_diag.rew_stat;
            env->log.rew_clear += env->ep_diag.rew_clear;
            env->log.rew_boss += env->ep_diag.rew_boss;
            env->log.rew_potion += env->ep_diag.rew_potion;
            env->log.rew_sleep += env->ep_diag.rew_sleep;
            env->log.rew_death += env->ep_diag.rew_death;
            env->log.rew_misc += env->ep_diag.rew_misc;
        }
        env->log.ench_mana_num += (float)env->ep_diag.ench_mana_ready;
        env->log.ench_gem_den += (float)env->ep_diag.ench_gem_arm;
        env->log.ench_repeat_opp += (float)env->ep_diag.ench_repeat_opp;
        env->log.f6_ice_num += (float)env->ep_diag.f6_ice;
        env->log.f6_steps_den += (float)env->ep_diag.f6_steps;
        env->log.f7_fire_num += (float)env->ep_diag.f7_fire;
        env->log.f7_steps_den += (float)env->ep_diag.f7_steps;
        env->log.f8_fire_num += (float)env->ep_diag.f8_fire;
        env->log.f8_ice_num += (float)env->ep_diag.f8_ice;
        env->log.f8_steps_den += (float)env->ep_diag.f8_steps;
        env->log.f68_pot_num += (float)env->ep_diag.f68_pot;
        env->log.f68_steps_den += (float)(env->ep_diag.f6_steps + env->ep_diag.f7_steps + env->ep_diag.f8_steps);
        env->log.known_heal_waste_num += (float)env->ep_diag.known_heal_waste;
        env->log.known_heal_den += (float)env->ep_diag.known_heal_total;
        env->log.known_heal_inv_f6_sum += (float)env->ep_diag.known_heal_inv_f6;
        env->log.known_heal_inv_f8_sum += (float)env->ep_diag.known_heal_inv_f8;
        env->log.f8_arr_den += (float)env->ep_diag.f8_arrived;
        for (int r = 0; r < 4; r++) {
            env->log.opp_cnt[r] += (float)env->ep_diag.opp_cnt[r];
            env->log.opp_sel[r] += (float)env->ep_diag.opp_sel[r];
        }
        int pots_id = 0;
        for (int pk = 0; pk < NUM_POTIONS; pk++) {
            if (state->potions_tested & (1u << pk)) pots_id++;
        }
        env->log.potions_id += (float)pots_id;
        for (int floor = 0; floor <= env->max_floor_accum; floor++) {
            env->log.floors[floor] += 1.0f;
        }
        env->log.n += 1.0f;
        env->log.normal_n += 1.0f;

        env->episode_return_accum = 0.0f;
        env->episode_length_accum = 0;
        env->max_floor_accum = 0;
        memset(env->achievements, 0, sizeof(env->achievements));
        start_new_game(env);
    }

    compute_observations(env);

    if (normal_source && !done && !episode_won) {
        if (capture) {
            int crossing = cur_floor != prev_floor;
            if (crossing && !g_cx->continue_floors && g_cx->mode != 4) cx_traj_reset(env);
            else if (crossing || g_cx->period <= 1 || env->ep_decisions % (uint64_t)g_cx->period == 0)
                cx_traj_push(env);
        }
        if (g_cx->mode != 4) {
            uint64_t period = g_cx->period > 0 ? (uint64_t)g_cx->period : 1;
            if (achievement_reward > 0.0f || ++env->pool_clock >= 4 * period) {
                env->pool_clock = 0;
                int bid = cx_bucket_id(env->agents[0].observations, env->stage_steps);
                // An offer this decision already captured the post-step tail.
                int offered = capture && env->traj_len && env->traj_ref[env->traj_len-1].t == env->ep_decisions;
                CxSnap* snap = offered ? cx_retain(env->cx_base) : cx_capture(env, state);
                if (snap->hidden) {
                    env->pending_bucket = bid + 1;
                    cx_release(snap);  // cx_base owns it until cx_commit_hidden.
                } else {
                    cx_bucket_publish(g_cx, cur_floor, bid, snap);
                }
            }
        }
    }
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    env->agents[0].policy = 0;
    env->agents[0].action_mask = NULL;  // trainer wires mask after puf_init
    env->use_action_mask = 0;
    env->mask_proj_slots = 0;
    env->practice_share = 0.0f;
    env->practice_target_floor = 0;
    env->practice_exit_bonus = 0;
    env->practice = 0;
    env->pr_f8_kills_at_start = 0;
    env->aux_gate = NULL;
    env->mirror_worlds = 0.0f;
    env->mirror_exclude_boss = 0;
    env->mirror = 0;
    env->flip_aug = 0.0f;
    env->flip_h = 0;
    env->flip_v = 0;
    env->real_clock = 0;
    env->pool_game = 0;
    env->pool_bursted = 0;
    env->pool_trunc_pending = 0;
    env->ever_both_armour_enchants = 0;
    env->buf_idx = 0;
    env->rw_ring = NULL;
    memset(env->traj_ring, 0, sizeof(env->traj_ring));
    env->traj_len = 0;
    env->cx_base = NULL;
    env->cx_dirty = 0;
    env->slots = NULL;
    env->in_burst = 0;
    env->burst_tmp = NULL;
    env->hidden_bytes = 0;
    env->hidden_op = NULL;
    env->pending_arrival = NULL;
    env->pending_bucket = 0;
    env->death_penalty = 1.0f;
    env->sleep_death_penalty = 0.0f;
    env->sleep_exposure_penalty = 0.0f;
    env->armour_reward = 1.0f;
    env->diamond_armour_reward = 0.0f;
    env->health_reward = 0.0f;
    env->kill_clear_reward = 0.0f;
    env->late_clear_bonus = 0.0f;
    env->graveyard_kill_bonus = 0.0f;
    env->end_on_victory = 0;
    env->stat_profile = 0;
    env->stat_reward = 0.0f;
    env->potion_id_reward = 0.0f;
    env->potion_heal_reward = 0.0f;
    env->potion_poison_penalty = 0.0f;
    env->potion_heal_waste_penalty = 0.0f;
    env->eat_plant_reward = 0.0f;
    env->boss_progress_reward = 0.0f;
    env->enchant_piece_reward = 0.0f;
    env->enchant_both_bonus = 0.0f;
    env->geo_ach_scale = 0.0f;
    env->geo_ach_k = 20.0f;
    env->build_explore_share = 0.0f;
    env->build_explore_anneal_start = 2000000000ULL;
    env->build_explore_anneal_end = 10000000000ULL;
    env->build_forced = 0;
    env->build_forced_idx = 0;
    env->build_forced_acts[0] = 0;
    env->build_forced_acts[1] = 0;
    env->step_batch = 0;
    env->log_rewards = 1;
    uint64_t seed_offset = 0;
    for (int i = 0; i < kwargs->size; i++) {
        if (strcmp(kwargs->items[i].key, "seed_offset") == 0) {
            seed_offset = (uint64_t)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "action_mask") == 0) {
            env->use_action_mask = kwargs->items[i].value != 0.0;
        } else if (strcmp(kwargs->items[i].key, "mask_proj_slots") == 0) {
            env->mask_proj_slots = kwargs->items[i].value != 0.0;
        } else if (strcmp(kwargs->items[i].key, "practice_share") == 0) {
            env->practice_share = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "practice_target_floor") == 0) {
            env->practice_target_floor = (int)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "practice_exit_bonus") == 0) {
            env->practice_exit_bonus = kwargs->items[i].value != 0.0;
        } else if (strcmp(kwargs->items[i].key, "mirror_worlds") == 0) {
            env->mirror_worlds = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "mirror_exclude_boss") == 0) {
            env->mirror_exclude_boss = kwargs->items[i].value != 0.0;
        } else if (strcmp(kwargs->items[i].key, "flip_aug") == 0) {
            env->flip_aug = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "death_penalty") == 0) {
            env->death_penalty = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "sleep_death_penalty") == 0) {
            env->sleep_death_penalty = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "sleep_exposure_penalty") == 0) {
            env->sleep_exposure_penalty = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "armour_reward") == 0) {
            env->armour_reward = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "diamond_armour_reward") == 0) {
            env->diamond_armour_reward = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "health_reward") == 0) {
            env->health_reward = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "kill_clear_reward") == 0) {
            env->kill_clear_reward = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "late_clear_bonus") == 0) {
            env->late_clear_bonus = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "graveyard_kill_bonus") == 0) {
            env->graveyard_kill_bonus = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "end_on_victory") == 0) {
            env->end_on_victory = kwargs->items[i].value != 0.0;
        } else if (strcmp(kwargs->items[i].key, "stat_profile") == 0) {
            env->stat_profile = (int)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "stat_reward") == 0) {
            env->stat_reward = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "potion_id_reward") == 0) {
            env->potion_id_reward = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "potion_heal_reward") == 0) {
            env->potion_heal_reward = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "potion_poison_penalty") == 0) {
            env->potion_poison_penalty = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "potion_heal_waste_penalty") == 0) {
            env->potion_heal_waste_penalty = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "eat_plant_reward") == 0) {
            env->eat_plant_reward = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "boss_progress_reward") == 0) {
            env->boss_progress_reward = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "enchant_piece_reward") == 0) {
            env->enchant_piece_reward = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "enchant_both_bonus") == 0) {
            env->enchant_both_bonus = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "geo_ach_scale") == 0) {
            env->geo_ach_scale = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "geo_ach_k") == 0) {
            env->geo_ach_k = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "build_explore_share") == 0) {
            env->build_explore_share = (float)kwargs->items[i].value;
        } else if (strcmp(kwargs->items[i].key, "build_explore_anneal_start") == 0) {
            env->build_explore_anneal_start = (uint64_t)(kwargs->items[i].value > 0.0 ? kwargs->items[i].value : 0.0);
        } else if (strcmp(kwargs->items[i].key, "build_explore_anneal_end") == 0) {
            env->build_explore_anneal_end = (uint64_t)(kwargs->items[i].value > 0.0 ? kwargs->items[i].value : 0.0);
        } else if (strcmp(kwargs->items[i].key, "log_rewards") == 0) {
            env->log_rewards = kwargs->items[i].value != 0.0;
        }
    }
    env->seed = seed_offset + env->rng;
    env->build_rng = (unsigned int)(env->seed ^ 0x9e3779b9u) | 1u;
    memset(&env->state, 0, sizeof(State));
    env->episode_return_accum = 0.0f;
    env->episode_length_accum = 0;
    env->max_floor_accum = 0;
    memset(env->achievements, 0, sizeof(env->achievements));
    memset(&env->ep_diag, 0, sizeof(env->ep_diag));
    memset(&env->log, 0, sizeof(Log));
    env->client = NULL;
}

State* make_craftax_levels(int n) {
    State* levels = (State*)calloc(n, sizeof(State));
    for (int i = 0; i < n; i++) {
        unsigned int rng = (unsigned int)i;
        generate_world(&levels[i], &rng);
    }
    return levels;
}

#include "cx_gen.h"

static void cx_seed_arrivals(CxSchool* t, int count, unsigned rng) {
    Craftax* tmp = (Craftax*)calloc(1, sizeof(Craftax) + OBS_SIZE * sizeof(float));
    if (!tmp) abort();
    float act, rew, term;
    unsigned char mask[ATN_DIM] = {0};
    tmp->in_burst = 1;
    tmp->agents[0].observations = (float*)(tmp + 1);
    tmp->agents[0].actions = &act;
    tmp->agents[0].rewards = &rew;
    tmp->agents[0].terminals = &term;
    tmp->agents[0].action_mask = mask;
    for (int i = 0; i < count && i < CX_ARR_RING; i++) {
        generate_world(&tmp->state, &rng);
        unsigned seed = rand_r(&rng);
        for (int k = 1; k < NUM_LEVELS; k++) {
            if (cx_gen_start(tmp, &tmp->state, k, seed)) break;
            CxSnap* snap = cx_capture(NULL, &tmp->state);
            snap->is_synth = 1;
            cx_arr_publish(t, k, snap);
        }
    }
    // Synthetic entries form a dense prefix. Replace them before growing the ring.
    memset(t->arr_next, 0, sizeof(t->arr_next));
    free(tmp);
}

Env* my_vec_init(int* num_envs_out, int* env_starts, int* env_counts,
        Dict* vec_kwargs, Dict* env_kwargs) {
    int total_agents = dict_get(vec_kwargs, "total_agents");
    int num_buffers = dict_get(vec_kwargs, "num_buffers");
    int agents_per_buf = total_agents / num_buffers;
    int num_envs = total_agents;
    DictItem* rank = dict_find(vec_kwargs, "rank");
    unsigned first = rank ? (unsigned)rank->value * total_agents : 0;
    int num_levels = 0;
    DictItem* item = dict_find(env_kwargs, "reset_pool_size");
    if (item) {
        num_levels = item->value;
    }
    State* levels = NULL;
    if (num_levels > 0) {
        levels = make_craftax_levels(num_levels);
    }
    DictItem* practice_item = dict_find(env_kwargs, "practice_share");
    if (practice_item && practice_item->value > 0.0) {
        practice_load_bank();
    }
    DictItem* pool_item = dict_find(env_kwargs, "pool");
    DictItem* pool_mode_item = dict_find(env_kwargs, "pool_mode");
    DictItem* pool_share_item = dict_find(env_kwargs, "pool_share");
    DictItem* rewind_max_item = dict_find(env_kwargs, "rewind_max_share");
    if (rewind_max_item && (!isfinite(rewind_max_item->value)
            || rewind_max_item->value < 0.0 || rewind_max_item->value > 1.0)) {
        fprintf(stderr, "craftax school: invalid env.rewind_max_share=%.6g (must be in [0, 1])\n",
            rewind_max_item->value);
        exit(1);
    }
    bool school = pool_item && pool_item->value == 1.0 && (!pool_share_item || pool_share_item->value != 0.0);
    if (school && pool_mode_item && (int)pool_mode_item->value == 4
            && rewind_max_item && rewind_max_item->value == 0.0) {
        // Consistently bypass practice and archive allocation when rewind_max_share == 0.
        school = false;
    }
    if (school) {
        assert(total_agents % num_buffers == 0);
        cx_setup(env_kwargs, num_buffers, agents_per_buf);
        DictItem* synth = dict_find(env_kwargs, "pool_synth_init");
        if (synth && synth->value > 0 && g_cx->mode != 4) cx_seed_arrivals(g_cx, (int)synth->value, first);
    }
    __atomic_store_n(&g_cx_total_steps, 0ULL, __ATOMIC_RELAXED);

    Env* envs = (Env*)calloc(num_envs, sizeof(Env));
    int buf = 0;
    int buf_agents = 0;
    env_starts[0] = 0;
    env_counts[0] = 0;
    for (int i = 0; i < num_envs; i++) {
        Env* env = &envs[i];
        env->rng = first + i;
        env->levels = levels;
        env->num_levels = num_levels;
        puf_init(env, env_kwargs);
        env->buf_idx = buf;
        if (school) {
            env->slots = &g_cx->slots[buf];
            if (g_cx->mode == 4) {
                env->rw_ring = rs_obs_ring_create(OBS_SIZE);
            }
        }
        buf_agents += env->num_agents;
        env_counts[buf]++;
        if (buf_agents >= agents_per_buf && buf < num_buffers - 1) {
            buf++;
            env_starts[buf] = i + 1;
            env_counts[buf] = 0;
            buf_agents = 0;
        }
    }
    *num_envs_out = num_envs;
    return envs;
}

void my_vec_close(Env* envs) {
    free(envs[0].levels);
}

void puf_log(Log* raw, Dict* out) {
    // The trainer divided every field by n (all games). Normal-game fields are put back to per normal game here;
    // with practice off, normal_n is 1 after that division and nothing changes.
    Log scaled = *raw;
    Log* log = &scaled;
    float k = raw->normal_n;
    if (k > 0.0f) {
        log->perf /= k;
        log->achievement_rate /= k;
        log->score /= k;
        log->episode_return /= k;
        log->episode_length /= k;
        log->enchant_armour_pieces /= k;
        log->enchant_both /= k;
        log->sleep_deaths /= k;
        log->dungeon_sleep_deaths /= k;
        log->ench_repeat_opp /= k;
        log->potions_id /= k;
        for (int f = 0; f < NUM_LEVELS; f++) {
            log->floors[f] /= k;
        }
        for (int a = 0; a < NUM_ACHIEVEMENTS; a++) {
            log->achievements[a] /= k;
        }
    }
    if (k > 0.0f) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "achievement_rate", log->achievement_rate);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "enchant_armour_pieces", log->enchant_armour_pieces);
    dict_set(out, "enchant_both", log->enchant_both);
    dict_set(out, "iron_pickaxe", log->achievements[ACH_MAKE_IRON_PICKAXE]);
    dict_set(out, "diamond_armour_ach", log->achievements[ACH_MAKE_DIAMOND_ARMOUR]);
    dict_set(out, "enchant_armour_ach", log->achievements[ACH_ENCHANT_ARMOUR]);
    dict_set(out, "necro_win", log->achievements[ACH_DEFEAT_NECROMANCER]);
    dict_set(out, "sleep_death_rate", log->sleep_deaths);
    dict_set(out, "dungeon_sleep_death_rate", log->dungeon_sleep_deaths);
    if (log->sleep_safe_f1_den > 0.0f) dict_set(out, "sleep_safe_f1", log->sleep_safe_f1_num / log->sleep_safe_f1_den);
    if (log->sleep_safe_f3_den > 0.0f) dict_set(out, "sleep_safe_f3", log->sleep_safe_f3_num / log->sleep_safe_f3_den);
    if (log->sleep_safe_f4_den > 0.0f) dict_set(out, "sleep_safe_f4", log->sleep_safe_f4_num / log->sleep_safe_f4_den);
    if (log->f3_arr_den > 0.0f) {
        dict_set(out, "f3_int2_rate", log->f3_int2_num / log->f3_arr_den);
        dict_set(out, "f3_str2_rate", log->f3_str2_num / log->f3_arr_den);
        dict_set(out, "f3_dex2_rate", log->f3_dex2_num / log->f3_arr_den);
        dict_set(out, "f3_unspent_xp", log->f3_xp_sum / log->f3_arr_den);
    }
    if (log->f4_arr_den > 0.0f) dict_set(out, "f4_int2_rate", log->f4_int2_num / log->f4_arr_den);
    if (log->f6_arr_den > 0.0f) {
        dict_set(out, "f6_dex4_rate", log->f6_dex4_num / log->f6_arr_den);
        dict_set(out, "f6_int2_rate", log->f6_int2_num / log->f6_arr_den);
    }
    if (log->ench_gem_den > 0.0f) dict_set(out, "enchant_mana_ready", log->ench_mana_num / log->ench_gem_den);
    dict_set(out, "enchant_repeat_opportunity", log->ench_repeat_opp);
    if (log->f6_steps_den > 0.0f) dict_set(out, "f6_ice_rate", log->f6_ice_num / log->f6_steps_den);
    if (log->f7_steps_den > 0.0f) dict_set(out, "f7_fire_rate", log->f7_fire_num / log->f7_steps_den);
    if (log->f8_steps_den > 0.0f) {
        dict_set(out, "f8_fire_rate", log->f8_fire_num / log->f8_steps_den);
        dict_set(out, "f8_ice_rate", log->f8_ice_num / log->f8_steps_den);
    }
    if (log->f68_steps_den > 0.0f) {
        dict_set(out, "f68_pot_rate", log->f68_pot_num / log->f68_steps_den);
    }
    if (log->known_heal_den > 0.0f) {
        dict_set(out, "heal_waste_rate", log->known_heal_waste_num / log->known_heal_den);
    }
    dict_set(out, "known_heal_wasted_per_ep", log->known_heal_waste_num / k);
    dict_set(out, "known_heal_useful_per_ep", (log->known_heal_den - log->known_heal_waste_num) / k);
    if (log->f6_arr_den > 0.0f) {
        dict_set(out, "known_heal_inv_f6", log->known_heal_inv_f6_sum / log->f6_arr_den);
    }
    if (log->f8_arr_den > 0.0f) {
        dict_set(out, "known_heal_inv_f8", log->known_heal_inv_f8_sum / log->f8_arr_den);
    }
    static const char* opp_cnt_keys[4] = {"opp_cnt_heal", "opp_cnt_water", "opp_cnt_stone", "opp_cnt_dia"};
    static const char* opp_sel_keys[4] = {"opp_sel_heal", "opp_sel_water", "opp_sel_stone", "opp_sel_dia"};
    for (int r = 0; r < 4; r++) {
        dict_set(out, opp_cnt_keys[r], log->opp_cnt[r] / k);
        if (log->opp_cnt[r] > 0.0f) {
            dict_set(out, opp_sel_keys[r], log->opp_sel[r] / log->opp_cnt[r]);
        }
    }
    dict_set(out, "potions_id", log->potions_id);
    dict_set(out, "floor_0_overworld", log->floors[0]);
    dict_set(out, "floor_1_dungeon", log->floors[1]);
    dict_set(out, "floor_2_gnomish_mines", log->floors[2]);
    dict_set(out, "floor_3_sewers", log->floors[3]);
    dict_set(out, "floor_4_vault", log->floors[4]);
    dict_set(out, "floor_5_troll_mines", log->floors[5]);
    dict_set(out, "floor_6_fire_realm", log->floors[6]);
    dict_set(out, "floor_7_ice_realm", log->floors[7]);
    dict_set(out, "floor_8_graveyard", log->floors[8]);
    if (raw->rew_n > 0.0f) {
        float rn = raw->rew_n;
        dict_set(out, "rew_total", log->rew_total / rn);
        dict_set(out, "rew_ach", log->rew_ach / rn);
        dict_set(out, "rew_geo", log->rew_geo / rn);
        dict_set(out, "rew_armour", log->rew_armour / rn);
        dict_set(out, "rew_enchant", log->rew_enchant / rn);
        dict_set(out, "rew_stat", log->rew_stat / rn);
        dict_set(out, "rew_clear", log->rew_clear / rn);
        dict_set(out, "rew_boss", log->rew_boss / rn);
        dict_set(out, "rew_potion", log->rew_potion / rn);
        dict_set(out, "rew_sleep", log->rew_sleep / rn);
        dict_set(out, "rew_death", log->rew_death / rn);
        dict_set(out, "rew_misc", log->rew_misc / rn);
    }
    }
    dict_set(out, "n", log->n);
    if (log->forced_n > 0.0f) {
        float fn = log->forced_n;
        float full_n = k + fn;
        dict_set(out, "build_forced_share", full_n > 0.0f ? fn / full_n : 1.0f);
        dict_set(out, "forced_score", log->forced_score / fn);
        if (log->forced_f3_arr_den > 0.0f) {
            dict_set(out, "forced_f3_int2_rate", log->forced_f3_int2_num / log->forced_f3_arr_den);
        }
    } else if (k > 0.0f) {
        dict_set(out, "build_forced_share", 0.0f);
    }
    if (log->practice_n > 0.0f) {   // all fields were divided by the same number, so these ratios are per practice game
        float pn = log->practice_n;
        if (k <= 0.0f && log->forced_n <= 0.0f && !g_cx) {
            // Pure-practice specialist mode only (pool=0): populate score/perf with clear rate.
            dict_set(out, "perf", log->practice_win / pn);
            dict_set(out, "score", 100.0f * (log->practice_win / pn));
        }
        dict_set(out, "practice_share_of_games", pn);
        dict_set(out, "practice_return", log->practice_return / pn);
        dict_set(out, "practice_kill_share", log->practice_kill_games / pn);
        dict_set(out, "practice_kills", log->practice_kills / pn);
        dict_set(out, "practice_reach7", log->practice_reach7 / pn);
        dict_set(out, "practice_died_on_start_floor", log->practice_died_on_start_floor / pn);
        dict_set(out, "practice_steps", log->practice_steps / pn);
        dict_set(out, "practice_win_rate", log->practice_win / pn);
        dict_set(out, "practice_boss_progress", log->practice_boss_progress / pn);
        dict_set(out, "practice_reach_wave7", log->practice_reach_wave7 / pn);
        dict_set(out, "practice_f8_kills", log->practice_f8_kills / pn);
    }
    if (g_cx && g_cx->mode == 4) {
        RsSchool* rs = g_cx->rs;
        pthread_mutex_lock(&rs->lock);
        int active = 0;
        uint64_t def_sat = 0;
        for (int i = 0; i < rs->buffers; i++) {
            active += rs->buf_slots[i].active;
            def_sat += rs->buf_slots[i].deficit_sat;
        }
        dict_set(out, "school_step_share", rs->step_share);
        dict_set(out, "school_target_share", rs->target);
        dict_set(out, "school_active", active);
        dict_set(out, "school_rewind_mean_dur",
            rs->prac_dur_n > 0 ? rs->prac_dur_sum / (double)rs->prac_dur_n : 0.0);
        dict_set(out, "school_rewind_deficit_sat", def_sat);
        dict_set(out, "school_rewind_stale", rs->stale_outcomes);
        dict_set(out, "school_clusters_active", rs->active_clusters);
        dict_set(out, "school_clusters_created", rs->clusters_created);
        dict_set(out, "school_clusters_evicted", rs->clusters_evicted);
        dict_set(out, "school_progress_P", rs->progress_P);
        dict_set(out, "school_regress_R", rs->regress_R);
        dict_set(out, "school_rewind_attempts", rs->total_att);
        dict_set(out, "school_rewind_wins", rs->total_win);
        dict_set(out, "school_rewind_win_rate",
            rs->total_att > 0 ? (double)rs->total_win / (double)rs->total_att : 0.0);
        for (int db = 0; db < RS_NUM_BANDS; db++) {
            char key[48];
            snprintf(key, sizeof(key), "school_rewind_b%d_rate", db);
            dict_set(out, key, rs->band_att[db] > 0
                ? (double)rs->band_win[db] / (double)rs->band_att[db] : 0.0);
            snprintf(key, sizeof(key), "school_rewind_b%d_att", db);
            dict_set(out, key, rs->band_att[db]);
        }
        dict_set(out, "school_rewind_graduated", rs->graduated);
        dict_set(out, "school_rewind_retired", rs->retired);
        dict_set(out, "school_rewind_backsteps", rs->backsteps);
        dict_set(out, "school_rewind_early_backsteps", rs->early_backsteps);
        dict_set(out, "school_rewind_starts_probe", rs->starts_probe);
        dict_set(out, "school_rewind_starts_progress", rs->starts_progress);
        dict_set(out, "school_norm_mu_fast", rs->mu_fast);
        dict_set(out, "school_norm_mu_slow", rs->mu_slow);
        dict_set(out, "school_norm_q10", rs->q10);
        dict_set(out, "school_norm_q90", rs->q90);
        pthread_mutex_unlock(&rs->lock);
    } else if (g_cx) {   // live occupancy and the most recent decision window
        pthread_mutex_lock(&g_cx->lock);
        int filled = 0, active = 0, capacity = 0;
        int by_stage[NUM_LEVELS] = {0};
        for (int i = 0; i < g_cx->buffers; i++) {
            CxSlots* slots = &g_cx->slots[i];
            active += slots->active;
            capacity += cx_capacity(g_cx, slots);
            for (int L = 0; L < NUM_LEVELS; L++) by_stage[L] += slots->by_stage[L];
        }
        for (int L = 0; L < NUM_LEVELS; L++) filled += g_cx->bucket_active[L];
        CxSchool* t = g_cx;
        uint64_t attempts = 0, wins = 0;
        for (int L = 0; L < NUM_LEVELS; L++) {
            attempts += t->bkt_att[L];
            wins += t->bkt_win[L];
        }
        dict_set(out, "school_bucket_attempts", attempts);
        dict_set(out, "school_bucket_wins", wins);
        dict_set(out, "school_pred_attempts", t->pred_att_tot);
        dict_set(out, "school_pred_wins", t->pred_win_tot);
        dict_set(out, "school_bursts", __atomic_load_n(&t->bursts, __ATOMIC_RELAXED));
        dict_set(out, "school_undone", __atomic_load_n(&t->bursts_undone, __ATOMIC_RELAXED));
        dict_set(out, "school_burst_pred_attempts", t->burst_pred_att);
        dict_set(out, "school_burst_pred_wins", t->burst_pred_win);
        dict_set(out, "school_burst_bucket_attempts", t->burst_bkt_att);
        dict_set(out, "school_burst_bucket_wins", t->burst_bkt_win);
        dict_set(out, "hidden_missing", __atomic_load_n(&t->hidden_missing, __ATOMIC_RELAXED));
        dict_set(out, "hidden_mismatch", __atomic_load_n(&t->hidden_mismatch, __ATOMIC_RELAXED));
        dict_set(out, "hidden_matched", __atomic_load_n(&t->hidden_matched, __ATOMIC_RELAXED));
        dict_set(out, "school_line8_n", (float)g_cx->line_n[8]);
        dict_set(out, "school_step_share", g_cx->step_share);
        dict_set(out, "school_target_share", g_cx->target);
        dict_set(out, "school_active", active);
        dict_set(out, "school_capacity", capacity);
        dict_set(out, "school_cells_active", (float)(NUM_LEVELS * CX_BUCKETS));
        dict_set(out, "school_cells_with_states", (float)filled);
        dict_set(out, "school_splits", (float)g_cx->pred_backsteps);
        dict_set(out, "school_merges", (float)g_cx->pred_n);
        for (int L = 0; L < NUM_LEVELS; L++) {
            char key[32];
            snprintf(key, sizeof(key), "school_line%d_active", L);
            dict_set(out, key, by_stage[L]);
            snprintf(key, sizeof(key), "school_line%d_mass", L);
            dict_set(out, key, g_cx->rates.mass[L]);
            snprintf(key, sizeof(key), "school_line%d_reach", L);
            dict_set(out, key, g_cx->rates.reach[L]);
            snprintf(key, sizeof(key), "school_line%d_weight", L);
            dict_set(out, key, (float)g_cx->line_w[L]);
            snprintf(key, sizeof(key), "school_line%d_fail", L);
            dict_set(out, key, (float)g_cx->line_fail[L]);
        }
        pthread_mutex_unlock(&g_cx->lock);
    }
}

static Texture2D textures;
static int textures_loaded;

static void draw_tile(int tex_id, int x, int y, int px) {
    Rectangle src = {
        (float)((tex_id % TEX_SHEET_COLS) * TEX_TILE_PX),
        (float)((tex_id / TEX_SHEET_COLS) * TEX_TILE_PX),
        (float)TEX_TILE_PX,
        (float)TEX_TILE_PX,
    };
    Rectangle dst = {(float)x, (float)y, (float)px, (float)px};
    DrawTexturePro(textures, src, dst, (Vector2){0, 0}, 0.0f, WHITE);
}

static int projectile_tex(int ptype, int dr, int dc) {
    if (ptype == PROJECTILE_DAGGER) {
        return TEX_PROJ_DAGGER;
    }
    if (ptype == PROJECTILE_FIREBALL || ptype == PROJECTILE_FIREBALL2) {
        return TEX_PROJ_FIREBALL;
    }
    if (ptype == PROJECTILE_ICEBALL || ptype == PROJECTILE_ICEBALL2) {
        return TEX_PROJ_ICEBALL;
    }
    if (ptype == PROJECTILE_SLIMEBALL) {
        return TEX_PROJ_SLIMEBALL;
    }
    if (dr < 0) {
        return TEX_ARROW_UP;
    }
    if (dr > 0) {
        return TEX_ARROW_DOWN;
    }
    if (dc < 0) {
        return TEX_ARROW_LEFT;
    }
    return TEX_ARROW_RIGHT;
}

static int mob_tex_base[] = {TEX_PASSIVE, TEX_MELEE, TEX_RANGED};

static void draw_agent_obs(Craftax* env, int panel_x, int panel_y,
        int panel_w, int panel_h) {
    State* state = &env->state;
    int pad = 10;
    int px = (panel_w - pad * 2) / OBS_COLS;
    int grid_x = panel_x + (panel_w - OBS_COLS * px) / 2;
    int grid_y = panel_y + 36 + pad;
    int level = clampi(state->player_level, 0, NUM_LEVELS - 1);
    int pr = state->player_position[0];
    int pc = state->player_position[1];
    int rr = OBS_ROWS / 2;
    int rc = OBS_COLS / 2;

    DrawRectangle(panel_x, panel_y, panel_w, panel_h, (Color){8, 10, 14, 255});
    DrawRectangleLines(panel_x, panel_y, panel_w, panel_h, (Color){0, 210, 220, 255});
    DrawText("agent obs", panel_x + pad, panel_y + 8, 18, WHITE);
    DrawText("9x11  light>12", panel_x + pad, panel_y + 28, 12,
        (Color){140, 160, 166, 255});

    for (int vr = 0; vr < OBS_ROWS; vr++) {
        for (int vc = 0; vc < OBS_COLS; vc++) {
            int wr = pr + (vr - rr);
            int wc = pc + (vc - rc);
            int dst_x = grid_x + vc * px;
            int dst_y = grid_y + vr * px;
            int lit = (unsigned)wr < MAP_SIZE && (unsigned)wc < MAP_SIZE
                && state->light_map[level][wr][wc] > VISIBLE_LIGHT_THRESHOLD;
            if (!lit) {
                DrawRectangle(dst_x, dst_y, px, px, BLACK);
                continue;
            }
            int block = state->map[level][wr][wc];
            if (block < 0 || block >= NUM_BLOCK_TYPES) {
                block = BLOCK_INVALID;
            }
            draw_tile(block, dst_x, dst_y, px);
            int item = state->item_map[level][wr][wc];
            if (item > ITEM_NONE) {
                draw_tile(TEX_ITEM_BASE + item, dst_x, dst_y, px);
            }
            int mob_class;
            int slot;
            if (find_mob_at(state, level, wr, wc, &mob_class, &slot)) {
                int type_id = mobs_for_class(state, level, mob_class)->type_id[slot];
                draw_tile(mob_tex_base[mob_class] + type_id, dst_x, dst_y, px);
            }
        }
    }

    for (int from_player = 0; from_player < 2; from_player++) {
        Mobs* projectiles = from_player
            ? &state->player_projectiles[level] : &state->mob_projectiles[level];
        int (*directions)[MAX_PLAYER_PROJECTILES][2] = from_player
            ? state->player_projectile_directions : state->mob_projectile_dirs;
        for (int i = 0; i < MAX_PLAYER_PROJECTILES; i++) {
            if (!projectiles->mask[i]) {
                continue;
            }
            int row = projectiles->position[i][0];
            int col = projectiles->position[i][1];
            int vr = row - pr + rr;
            int vc = col - pc + rc;
            int lit = (unsigned)row < MAP_SIZE && (unsigned)col < MAP_SIZE
                && state->light_map[level][row][col] > VISIBLE_LIGHT_THRESHOLD;
            if (vr < 0 || vr >= OBS_ROWS || vc < 0 || vc >= OBS_COLS || !lit) {
                continue;
            }
            int dr = directions[level][i][0];
            int dc = directions[level][i][1];
            draw_tile(projectile_tex(projectiles->type_id[i], dr, dc),
                grid_x + vc * px, grid_y + vr * px, px);
        }
    }

    int player_tex = TEX_PLAYER_DOWN;
    if (state->is_sleeping) {
        player_tex = TEX_PLAYER_SLEEP;
    } else if (state->player_direction == ACTION_LEFT) {
        player_tex = TEX_PLAYER_LEFT;
    } else if (state->player_direction == ACTION_RIGHT) {
        player_tex = TEX_PLAYER_RIGHT;
    } else if (state->player_direction == ACTION_UP) {
        player_tex = TEX_PLAYER_UP;
    }
    draw_tile(player_tex, grid_x + rc * px, grid_y + rr * px, px);

    float v = env->predicted_value;
    float t = clampf(v, -1.0f, 1.0f);
    unsigned char fade = (unsigned char)(255.0f * (1.0f - fabsf(t)));
    Color vc = WHITE;
    if (t < 0.0f) {
        vc = (Color){255, fade, fade, 255};
    } else if (t > 0.0f) {
        vc = (Color){fade, 255, fade, 255};
    }
    const char* vlabel = TextFormat("V(o, h) = %.2f", v);
    DrawText(vlabel, panel_x + (panel_w - MeasureText(vlabel, 18)) / 2,
        grid_y + OBS_ROWS * px + 10, 18, vc);
}

static void draw_icon_count(int tex_id, int value, int x, int y) {
    draw_tile(tex_id, x, y, 20);
    DrawText(TextFormat("%d", value), x + 23, y + 4, 14, RAYWHITE);
}

static void draw_inv_slot(int tex_id, int overlay, int x, int y) {
    DrawRectangle(x, y, 24, 24, (Color){32, 32, 32, 255});
    DrawRectangleLines(x, y, 24, 24, (Color){80, 80, 80, 255});
    if (tex_id >= 0) {
        draw_tile(tex_id, x, y, 24);
    }
    if (overlay >= 0) {
        draw_tile(overlay, x, y, 24);
    }
}

static const char* action_names[ATN_DIM] = {
    "NOOP", "LEFT", "RIGHT", "UP", "DOWN", "DO", "SLEEP",
    "PLACE_STONE", "PLACE_TABLE", "PLACE_FURNACE", "PLACE_PLANT",
    "MAKE_WOOD_PICKAXE", "MAKE_STONE_PICKAXE", "MAKE_IRON_PICKAXE",
    "MAKE_WOOD_SWORD", "MAKE_STONE_SWORD", "MAKE_IRON_SWORD",
    "REST", "DESCEND", "ASCEND",
    "MAKE_DIAMOND_PICKAXE", "MAKE_DIAMOND_SWORD",
    "MAKE_IRON_ARMOUR", "MAKE_DIAMOND_ARMOUR",
    "SHOOT_ARROW", "MAKE_ARROW", "CAST_FIREBALL", "CAST_ICEBALL", "PLACE_TORCH",
    "DRINK_POTION_RED", "DRINK_POTION_GREEN", "DRINK_POTION_BLUE",
    "DRINK_POTION_PINK", "DRINK_POTION_CYAN", "DRINK_POTION_YELLOW",
    "READ_BOOK", "ENCHANT_SWORD", "ENCHANT_ARMOUR", "MAKE_TORCH",
    "LEVEL_UP_DEXTERITY", "LEVEL_UP_STRENGTH", "LEVEL_UP_INTELLIGENCE",
    "ENCHANT_BOW",
};

static const char* action_keys[ATN_DIM] = {
    "Q", "A", "D", "W", "S", "Space", "Tab",
    "R", "T", "F", "P",
    "1", "2", "3",
    "5", "6", "7",
    "E", ".", ",",
    "4", "8",
    "Y", "U",
    "I", "O", "G", "H", "J",
    "Z", "X", "C", "V", "B", "N",
    "M", "K", "L", "[",
    "]", "-", "=",
    ";",
};

static const char* ach_names[NUM_ACHIEVEMENTS] = {
    "Collect Wood", "Place Table", "Eat Cow", "Collect Sapling", "Collect Drink",
    "Make Wood Pickaxe", "Make Wood Sword", "Place Plant", "Defeat Zombie",
    "Collect Stone", "Place Stone", "Eat Plant", "Defeat Skeleton",
    "Make Stone Pickaxe", "Make Stone Sword", "Wake Up", "Place Furnace",
    "Collect Coal", "Collect Iron", "Collect Diamond", "Make Iron Pickaxe",
    "Make Iron Sword", "Make Arrow", "Make Torch", "Place Torch",
    "Make Diamond Sword", "Make Iron Armour", "Make Diamond Armour",
    "Enter Gnomish Mines", "Enter Dungeon", "Enter Sewers", "Enter Vault",
    "Enter Troll Mines", "Enter Fire Realm", "Enter Ice Realm", "Enter Graveyard",
    "Defeat Gnome Warrior", "Defeat Gnome Archer", "Defeat Orc Soldier",
    "Defeat Orc Mage", "Defeat Lizard", "Defeat Kobold", "Defeat Troll",
    "Defeat Deep Thing", "Defeat Pigman", "Defeat Fire Elemental",
    "Defeat Frost Troll", "Defeat Ice Elemental", "Damage Necromancer",
    "Defeat Necromancer", "Eat Bat", "Eat Snail", "Find Bow", "Fire Bow",
    "Collect Sapphire", "Learn Fireball", "Cast Fireball", "Learn Iceball",
    "Cast Iceball", "Collect Ruby", "Make Diamond Pickaxe", "Open Chest",
    "Drink Potion", "Enchant Sword", "Enchant Armour", "Defeat Knight",
    "Defeat Archer",
};

void puf_render(Craftax* env) {
    const int view_w = RENDER_COLS * TEX_DRAW_PX;
    const int view_h = RENDER_ROWS * TEX_DRAW_PX;
    const int hud_h = 142;
    const int origin_x = ACH_PANEL_W;
    const int window_w = origin_x + view_w;

    if (env->client == NULL) {
        env->client = (Client*)calloc(1, sizeof(Client));
        env->client->cell_size = TEX_DRAW_PX;
        env->client->screen_width = window_w;
        env->client->screen_height = view_h + hud_h;
    }

    Client* client = env->client;
    if (!client->window_ready) {
        InitWindow(client->screen_width, client->screen_height, "Craftax");
        SetTargetFPS(30);
        client->window_ready = true;
    }
    if (!textures_loaded) {
        const char* candidates[] = {
            "resources/craftax/textures.png",
            "../resources/craftax/textures.png",
            "../../resources/craftax/textures.png",
        };
        for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
            if (FileExists(candidates[i])) {
                textures = LoadTexture(candidates[i]);
                break;
            }
        }
        if (textures.id == 0) {
            fprintf(stderr, "craftax textures.png not found in resources/craftax\n");
            exit(1);
        }
        SetTextureFilter(textures, TEXTURE_FILTER_POINT);
        textures_loaded = 1;
    }
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }
    got_human_input(env);

    int level = clampi(env->state.player_level, 0, NUM_LEVELS - 1);
    int player_row = clampi(env->state.player_position[0], 0, MAP_SIZE - 1);
    int player_col = clampi(env->state.player_position[1], 0, MAP_SIZE - 1);
    int half_r = RENDER_ROWS / 2;
    int half_c = RENDER_COLS / 2;
    int top_row = player_row - half_r;
    int left_col = player_col - half_c;

    BeginDrawing();
    ClearBackground(BLACK);

    for (int vr = 0; vr < RENDER_ROWS; vr++) {
        for (int vc = 0; vc < RENDER_COLS; vc++) {
            int wr = top_row + vr;
            int wc = left_col + vc;
            int dst_x = origin_x + vc * TEX_DRAW_PX;
            int dst_y = vr * TEX_DRAW_PX;

            int in_map = wr >= 0 && wr < MAP_SIZE && wc >= 0 && wc < MAP_SIZE;
            int block = BLOCK_OUT_OF_BOUNDS;
            if (in_map) {
                block = env->state.map[level][wr][wc];
            }
            if (block < 0 || block >= NUM_BLOCK_TYPES) {
                block = BLOCK_INVALID;
            }
            draw_tile(block, dst_x, dst_y, TEX_DRAW_PX);
            if (!in_map) {
                continue;
            }
            int item = env->state.item_map[level][wr][wc];
            if (item > ITEM_NONE) {
                draw_tile(TEX_ITEM_BASE + item, dst_x, dst_y, TEX_DRAW_PX);
            }
            int mob_class;
            int slot;
            if (find_mob_at(&env->state, level, wr, wc, &mob_class, &slot)) {
                int type_id = mobs_for_class(&env->state, level, mob_class)
                    ->type_id[slot];
                draw_tile(mob_tex_base[mob_class] + type_id, dst_x, dst_y, TEX_DRAW_PX);
            }
        }
    }

    for (int from_player = 0; from_player < 2; from_player++) {
        Mobs* projectiles = from_player
            ? &env->state.player_projectiles[level]
            : &env->state.mob_projectiles[level];
        int (*directions)[MAX_PLAYER_PROJECTILES][2] = from_player
            ? env->state.player_projectile_directions
            : env->state.mob_projectile_dirs;
        for (int i = 0; i < MAX_PLAYER_PROJECTILES; i++) {
            if (!projectiles->mask[i]) {
                continue;
            }
            int vr = projectiles->position[i][0] - top_row;
            int vc = projectiles->position[i][1] - left_col;
            if (vr < 0 || vr >= RENDER_ROWS || vc < 0 || vc >= RENDER_COLS) {
                continue;
            }
            int dr = directions[level][i][0];
            int dc = directions[level][i][1];
            draw_tile(projectile_tex(projectiles->type_id[i], dr, dc),
                origin_x + vc * TEX_DRAW_PX, vr * TEX_DRAW_PX, TEX_DRAW_PX);
        }
    }

    int player_tex = TEX_PLAYER_DOWN;
    if (env->state.is_sleeping) {
        player_tex = TEX_PLAYER_SLEEP;
    } else if (env->state.player_direction == ACTION_LEFT) {
        player_tex = TEX_PLAYER_LEFT;
    } else if (env->state.player_direction == ACTION_RIGHT) {
        player_tex = TEX_PLAYER_RIGHT;
    } else if (env->state.player_direction == ACTION_UP) {
        player_tex = TEX_PLAYER_UP;
    }
    draw_tile(player_tex, origin_x + half_c * TEX_DRAW_PX,
        half_r * TEX_DRAW_PX, TEX_DRAW_PX);

    if (env->state.light_level < 1.0f) {
        unsigned char alpha = (unsigned char)((1.0f - env->state.light_level) * 140.0f);
        DrawRectangle(origin_x, 0, view_w, view_h, (Color){0, 0, 40, alpha});
    }

    int floor_bar_h = 16;
    int cell_w = view_w / NUM_LEVELS;
    DrawRectangle(origin_x, 0, view_w, floor_bar_h, (Color){18, 18, 18, 230});
    for (int f = 0; f < NUM_LEVELS; f++) {
        int x = origin_x + f * cell_w;
        int w = (f == NUM_LEVELS - 1) ? (origin_x + view_w - x) : cell_w;
        bool reached = f <= env->max_floor_accum;
        bool here = f == env->state.player_level;
        Color fill = reached ? (Color){255, 210, 40, 255} : (Color){45, 45, 45, 255};
        if (here) {
            fill = (Color){255, 235, 80, 255};
        }
        DrawRectangle(x + 1, 1, w - 2, floor_bar_h - 2, fill);
        if (here) {
            DrawRectangleLines(x + 1, 1, w - 2, floor_bar_h - 2, WHITE);
        }
        DrawText(TextFormat("%d", f), x + 4, 2, 10, reached ? BLACK : (Color){140, 140, 140, 255});
    }

    int hud_y = view_h;
    Inventory* inv = &env->state.inventory;
    DrawRectangle(origin_x, hud_y, view_w, hud_h, (Color){20, 20, 20, 255});

    int health_max = max_health(&env->state);
    float health_frac = clampf(env->state.player_health / health_max, 0.0f, 1.0f);
    int bar_x = origin_x + 4;
    int bar_y = hud_y + 4;
    int bar_w = view_w - 8;
    int bar_h = 18;
    DrawRectangle(bar_x, bar_y, bar_w, bar_h, (Color){115, 25, 25, 255});
    DrawRectangle(bar_x, bar_y, (int)(bar_w * health_frac), bar_h, (Color){35, 190, 75, 255});
    DrawRectangleLines(bar_x, bar_y, bar_w, bar_h, (Color){220, 220, 220, 255});
    DrawText(
        TextFormat("HP %.0f / %d", env->state.player_health, health_max),
        bar_x + 8,
        bar_y + 2,
        14,
        WHITE
    );

    DrawText(
        TextFormat(
            "Food:%d/%d  Drink:%d/%d  Energy:%d/%d  Mana:%d/%d  L:%d  t:%d",
            env->state.player_food,
            max_need(&env->state),
            env->state.player_drink,
            max_need(&env->state),
            env->state.player_energy,
            max_need(&env->state),
            env->state.player_mana,
            max_mana(&env->state),
            env->state.player_level,
            env->state.timestep
        ),
        origin_x + 4,
        hud_y + 26,
        14,
        WHITE
    );
    DrawText(
        TextFormat(
            "XP:%d  DEX:%d  STR:%d  INT:%d  light:%.2f  sleep:%d rest:%d",
            env->state.player_xp,
            env->state.player_dexterity,
            env->state.player_strength,
            env->state.player_intelligence,
            env->state.light_level,
            env->state.is_sleeping,
            env->state.is_resting
        ),
        origin_x + 4,
        hud_y + 44,
        14,
        (Color){200, 200, 200, 255}
    );
    int achievements = 0;
    float score = 0.0f;
    for (int i = 0; i < NUM_ACHIEVEMENTS; i++) {
        if (env->state.achievements[i]) {
            achievements++;
            score += ACHIEVEMENT_REWARD_MAP[i];
        }
    }
    float max_score = max_achievement_return();
    int inv_y = hud_y + 62;
    int inv_x = origin_x + 4;
    int inv_ids[] = {
        BLOCK_WOOD, BLOCK_STONE, BLOCK_COAL, BLOCK_IRON, BLOCK_DIAMOND,
        TEX_SAPLING, TEX_TORCH_INV, BLOCK_RUBY, BLOCK_SAPPHIRE, TEX_BOOK,
    };
    int inv_counts[] = {
        inv->wood, inv->stone, inv->coal, inv->iron, inv->diamond,
        inv->sapling, inv->torches, inv->ruby, inv->sapphire, inv->books,
    };
    for (int i = 0; i < 10; i++) {
        draw_icon_count(inv_ids[i], inv_counts[i], inv_x + 52 * i, inv_y);
    }
    int armour_x = inv_x + 52 * 10 + 8;
    for (int slot = 0; slot < 4; slot++) {
        int alvl = inv->armour[slot];
        int tex = -1;
        if (alvl > 0) {
            tex = (alvl >= 2 ? TEX_ARMOUR_DIAMOND : TEX_ARMOUR_IRON) + slot;
        }
        int overlay = -1;
        int ench = env->state.armour_enchantments[slot];
        if (ench == 1) {
            overlay = TEX_ARMOUR_ENCHANT_FIRE + slot;
        } else if (ench == 2) {
            overlay = TEX_ARMOUR_ENCHANT_ICE + slot;
        }
        draw_inv_slot(tex, overlay, armour_x + slot * 30, inv_y);
    }
    int weap_y = hud_y + 90;
    int gear[] = {
        inv->pickaxe > 0 ? TEX_PICKAXE_WOOD + inv->pickaxe - 1 : -1,
        inv->sword > 0 ? TEX_SWORD_WOOD + inv->sword - 1 : -1,
        inv->bow > 0 ? TEX_BOW : -1,
        inv->arrows > 0 ? TEX_ARROW_UP : -1,
    };
    int overlays[4] = {-1, -1, -1, -1};
    if (env->state.sword_enchantment == 1) {
        overlays[1] = TEX_SWORD_ENCHANT_FIRE;
    } else if (env->state.sword_enchantment == 2) {
        overlays[1] = TEX_SWORD_ENCHANT_ICE;
    }
    if (inv->arrows > 0) {
        if (env->state.bow_enchantment == 1) {
            overlays[3] = TEX_ARROW_ENCHANT_FIRE;
        } else if (env->state.bow_enchantment == 2) {
            overlays[3] = TEX_ARROW_ENCHANT_ICE;
        }
    }
    for (int i = 0; i < 4; i++) {
        draw_inv_slot(gear[i], overlays[i], armour_x + 30 * i, weap_y);
    }
    DrawText(TextFormat("%d", inv->arrows), armour_x + 117, weap_y + 6, 14, RAYWHITE);
    for (int p = 0; p < NUM_POTIONS; p++) {
        draw_icon_count(TEX_POTION + p, inv->potions[p], inv_x + 52 * p, weap_y);
    }
    draw_inv_slot(env->state.learned_spells[0] ? TEX_PROJ_FIREBALL : -1,
        -1, inv_x + 52 * 6, weap_y);
    draw_inv_slot(env->state.learned_spells[1] ? TEX_PROJ_ICEBALL : -1,
        -1, inv_x + 52 * 7, weap_y);
    int human = IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT);
    char ach_buf[32];
    char score_buf[32];
    char tail_buf[64];
    snprintf(ach_buf, sizeof(ach_buf), "Ach: %d/%d", achievements, NUM_ACHIEVEMENTS);
    snprintf(score_buf, sizeof(score_buf), "Score: %.0f / %.0f", score, max_score);
    snprintf(tail_buf, sizeof(tail_buf), "Len: %d   %s",
        env->episode_length_accum,
        human ? "HUMAN" : "Hold SHIFT to take control");
    int hud_line_x = origin_x + 4;
    int hud_line_y = hud_y + 118;
    DrawText(ach_buf, hud_line_x, hud_line_y, 14, (Color){225, 225, 225, 255});
    hud_line_x += MeasureText(ach_buf, 14) + 14;
    DrawText(score_buf, hud_line_x, hud_line_y, 14, (Color){255, 215, 60, 255});
    hud_line_x += MeasureText(score_buf, 14) + 14;
    DrawText(
        tail_buf,
        hud_line_x,
        hud_line_y,
        14,
        human ? (Color){255, 210, 40, 255} : (Color){200, 200, 140, 255}
    );

    int ach_h = view_h + hud_h;
    DrawRectangle(0, 0, ACH_PANEL_W, ach_h, BLACK);
    DrawText("Achievements", 6, 7, 14, WHITE);
    char panel_score_buf[32];
    snprintf(panel_score_buf, sizeof(panel_score_buf), "Score: %.0f/%.0f", score, max_score);
    int panel_score_w = MeasureText(panel_score_buf, 12);
    DrawText(panel_score_buf, ACH_PANEL_W - 6 - panel_score_w, 8, 12, (Color){255, 215, 60, 255});
    int ach_top = 26;
    int ach_row = (ach_h - ach_top) / NUM_ACHIEVEMENTS;
    if (ach_row < 10) {
        ach_row = 10;
    }
    for (int i = 0; i < NUM_ACHIEVEMENTS; i++) {
        int y = ach_top + i * ach_row;
        bool done = env->state.achievements[i] != 0;
        if (done) {
            DrawRectangle(0, y, ACH_PANEL_W, ach_row, (Color){46, 180, 80, 255});
        }
        DrawText(
            ach_names[i],
            6,
            y + (ach_row > 10 ? 1 : 0),
            10,
            done ? WHITE : (Color){200, 200, 200, 255}
        );
    }

    EndDrawing();
    puf_web_vsync();
}

// The vector joins its workers before closing the last environment.
static void cx_destroy(CxSchool* t) {
    if (t->rs) {
        rs_destroy(t->rs);
        t->rs = NULL;
    }
    for (int L = 0; L < NUM_LEVELS; L++) {
        for (int i = 0; i < CX_ARR_RING; i++) cx_release(t->arr[L][i]);
        for (int b = 0; b < CX_BUCKETS; b++) {
            CxBucket* B = &t->buckets[L][b];
            for (int i = 0; i < CX_BUCKET_RING; i++) cx_release(B->ring[i]);
        }
    }
    for (int c = 0; c < CX_PRED_BANK; c++)
        for (int i = 0; i < t->pred[c].len; i++) cx_release(t->pred[c].snaps[i]);
    pthread_mutex_destroy(&t->lock);
    pthread_mutex_destroy(&t->refresh_lock);
    free(t->slots);
    free(t);
}

void puf_close(Craftax* env) {
    cx_pool_release(env);
    cx_traj_clear(env);
    cx_set_base(env, NULL);
    cx_release(env->pending_arrival);
    free(env->burst_tmp);
    rs_obs_ring_destroy(env->rw_ring);
    env->rw_ring = NULL;
    if (env->slots) {
        env->slots = NULL;
        CxSchool* t = g_cx;
        if (!__atomic_sub_fetch(&t->owners, 1u, __ATOMIC_ACQ_REL)) {
            g_cx = NULL;
            cx_destroy(t);
        }
    }
    if (env->client == NULL) {
        return;
    }
    if (env->client->window_ready) {
        CloseWindow();
    }
    free(env->client);
}

#define PUF_CONFIGURE(ini, mode) do { \
    if (strcmp(mode, "eval") == 0) { \
        puf_ini_put(ini, "env.pool", "0"); \
        puf_ini_put(ini, "env.pool_share", "0"); \
        if (dict_find(puf_ini_section(ini, "env", 0), "rewind_max_share")) { \
            puf_ini_put(ini, "env.rewind_max_share", "0"); \
        } \
        if (dict_find(puf_ini_section(ini, "env", 0), "build_explore_share")) { \
            puf_ini_put(ini, "env.build_explore_share", "0"); \
        } \
        puf_ini_put(ini, "env.flip_aug", "0"); \
        puf_ini_put(ini, "env.mirror_worlds", "0"); \
        puf_ini_put(ini, "env.reset_pool_size", "0"); \
        DictItem* ps_eval = dict_find(puf_ini_section(ini,"env",0), "practice_share"); \
        if (ps_eval && ps_eval->value > 0.0 && ps_eval->value < 0.99) { \
            puf_ini_put(ini, "env.practice_share", "0"); \
        } \
        DictItem* valid = dict_find(puf_ini_section(ini,"env",0), "validation_offset"); \
        if (valid && valid->value > 0) { \
            char start[32]; \
            snprintf(start, sizeof(start), "%.0f", valid->value); \
            puf_ini_put(ini, "env.seed_offset", start); \
            puf_ini_put(ini, "train.horizon", "1"); \
        } \
    } \
} while (0)

