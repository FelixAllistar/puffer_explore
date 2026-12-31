// NetHack env, obs layout mirrored by ocean/nethack/nethack.cu
// One env per agent, each owning an nle_ctx_t and a private vardir on tmpfs.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <dirent.h>
#include <signal.h>
#include "fs.h"
typedef unsigned char obs_t;
#define PUF_HAS_EVAL_CAPTURE
#include "pufferenv.h"

// nletypes.h, not nle.h: nle.h's `settings` macro would rewrite env->settings
#include "nletypes.h"

#ifdef __cplusplus
extern "C" {
#endif
extern nle_ctx_t* nle_start(nle_obs*, FILE*, nle_settings*);
extern nle_ctx_t* nle_step(nle_ctx_t*, nle_obs*);
extern nle_ctx_t* nle_obs_refresh(nle_ctx_t*, nle_obs*);
extern signed char nle_at_command(void);
extern int nle_path_drain(nle_ctx_t*, short*, int);
extern long nle_shop_price(nle_ctx_t*);
extern int nle_terrain_underfoot(nle_ctx_t*);
extern int nle_inside_shop(nle_ctx_t*);
extern int nle_container_at(nle_ctx_t*);
extern int nle_food_underfoot(nle_ctx_t*);
extern int nle_discoveries(nle_ctx_t*);
extern int nle_peaceful_at(nle_ctx_t*, int, int);
extern int nle_lnc_bits(nle_ctx_t*);
extern void nle_weight(nle_ctx_t*, int*, int*);
extern int nle_spells(nle_ctx_t*, short*, signed char*, signed char*, int*, int);
extern int nle_cast_blocked(nle_ctx_t*);
extern int nle_intrinsics(nle_ctx_t*);
extern void nle_end(nle_ctx_t*);
extern void nle_identity(nle_ctx_t*, int*, int*, int*, int*);
extern void nle_killer_name(nle_ctx_t*, char*, int);
extern void nle_probe_state(nle_ctx_t*, int*);
#ifdef __cplusplus
}
#endif

#ifndef NH_AUDIT_HOOKS
#define NH_AUDIT_ON_SEED(env) ((void)0)
#define NH_AUDIT_ON_RESET(env) ((void)0)
#define NH_AUDIT_ON_BEFORE_STEP(env, verb, slot, dirkey) ((void)0)
#define NH_AUDIT_ON_LIVE_STEP(env, verb, bad_pick, time_before, reward) ((void)0)
#define NH_AUDIT_ON_DONE(env, how) ((void)0)
#else
static void nh_audit_on_seed(Env* env);
static void nh_audit_on_reset(Env* env);
static void nh_audit_on_before_step(Env* env, int verb, int slot, int dirkey);
static void nh_audit_on_live_step(Env* env, int verb, int bad_pick, long time_before, float reward);
static void nh_audit_on_done(Env* env, int how);
#define NH_AUDIT_ON_SEED(env) nh_audit_on_seed((env))
#define NH_AUDIT_ON_RESET(env) nh_audit_on_reset((env))
#define NH_AUDIT_ON_BEFORE_STEP(env, verb, slot, dirkey) nh_audit_on_before_step((env), (verb), (slot), (dirkey))
#define NH_AUDIT_ON_LIVE_STEP(env, verb, bad_pick, time_before, reward) nh_audit_on_live_step((env), (verb), (bad_pick), (time_before), (reward))
#define NH_AUDIT_ON_DONE(env, how) nh_audit_on_done((env), (how))
#endif

#include "netlib.h"

#define OBS_SIZE NETHACK_OBS_SIZE
#define PUF_PACKED_MASK 1
#define NUM_ATNS 20
#define ACT_SIZES {NETHACK_NUM_ACTIONS, \
    NETHACK_INV_SLOTS, NETHACK_INV_SLOTS, NETHACK_INV_SLOTS, NETHACK_INV_SLOTS, \
    NETHACK_INV_SLOTS, NETHACK_INV_SLOTS, NETHACK_INV_SLOTS, NETHACK_INV_SLOTS, \
    NETHACK_INV_SLOTS, NETHACK_INV_SLOTS, NETHACK_INV_SLOTS, NETHACK_INV_SLOTS, \
    NETHACK_NUM_DIRS, NETHACK_NUM_DIRS, NETHACK_NUM_DIRS, \
    NETHACK_NUM_DIRS, NETHACK_NUM_DIRS, NETHACK_NUM_DIRS, \
    NETHACK_SPELL_SLOTS}

#define MY_VEC_INIT
#define NH_TRAJ_SNAPS 12

typedef struct NhSnap NhSnap;
typedef struct NhSlots NhSlots;
typedef struct {
    uint64_t t;
    uint8_t slot;
    uint8_t pinned;
} NhTrajRef;

typedef Env Nethack;
typedef struct {
    uint64_t floors[16];
    int solved;
    int disc;             // monotonic discoveries high-water mark
    uint16_t gear_bits;   // one-shot worn armor categories (0..6) + ring(7) + amulet(8)
    uint16_t gear0_bits;  // starting worn gear bits (for episode delta logging)
    uint16_t intr_bits;   // one-shot permanent nle_intrinsics() bits (0..7)
    uint16_t intr0_bits;  // starting intrinsics bits (for episode delta logging)
    uint8_t surv_saves;   // capped verified emergency saves (<= 3 per episode)
    long last_save_t;     // turn of last emergency save (150-turn cooldown)
} NhPaid;
struct Env {
    // hot: touched every step, kept contiguous; reset-time and render-only
    // state trails at the end so a step walks few cache lines and pages
    Agent agents[1];
    unsigned char* action_mask;
    int num_agents;
    int pending_reset; // NLE's coroutine must reset on a stepping thread
    int tag;
    int boundary_reached;
    unsigned int rng; // required by vecenv.h
    unsigned long seed; // advanced each reset
    int role_idx, race_idx, gend_idx; // multi-role identity (read back)

    // engine handle
    nle_ctx_t* ctx;
    nle_obs obs;

    // NLE-written buffers. glyphs points into the agent's observation slot
    // when one is bound (the engine fills the grid in place, no copy) and at
    // glyphs_local otherwise; obs_bound is the slot it was bound to.
    short* glyphs;
    const unsigned char* obs_bound;
    long blstats[NLE_BLSTATS_SIZE];
    unsigned char message[NLE_MESSAGE_SIZE];
    int misc[NLE_MISC_SIZE];
    int internal[NLE_INTERNAL_SIZE];
    short inv_glyphs[NLE_INVENTORY_SIZE];
    short inv_true[NLE_INVENTORY_SIZE];
    unsigned char inv_letters[NLE_INVENTORY_SIZE];
    unsigned char inv_oclasses[NLE_INVENTORY_SIZE];
    signed char inv_state[NLE_INVENTORY_SIZE * NLE_INV_STATE_FIELDS];
    short spell_ids[8];
    signed char spell_levs[8], spell_fails[8];
    int spell_knows[8]; // retention turns, 0 = forgotten (slot-faithful)
    long stall_prev_turn; // stall watchdog: last seen game turn
    int stall_ctr; // consecutive same-turn steps
    int n_spells;

    // action masks: handless-form belief, zero-time refusal memory
    int cant_hold; long cant_hold_t;
    int prev_dir;
    int zt_n, zt_verb[32], zt_slot[32], zt_dir[32], zt_cnt[32]; long zt_x, zt_y, zt_d, zt_t;

    // reward-delta trackers
    int prev_action;
    int enh_ready;
    long prev_score;
    long prev_exp;
    long prev_gold;
    long start_gold;
    long prev_time;
    int prev_depth;
    unsigned prev_floor; // dnum << 8 | dlevel at last reward; guards path attribution
    int disc0; // discoveries count at reset (episode delta = types learned)
    unsigned long long engid_tested; // letters engrave-tested this episode
    unsigned short obj_mem[NH_GRID]; // v3: remembered floor object (item row+1; 0 none)
    unsigned terr_floor; // dnum<<8|dlevel the memory belongs to

    // reward coefs
    float gold_coef;
    float score_coef; // in-game score delta per step (0 = off)
    float exp_coef;
    float descent_coef;
    float floor_coef;
    float xp_coef;
    float scout_coef;
    float death_penalty;
    float mask_search20; // 1 removes SEARCH20 from the action space
    float mask_run; // 1 removes RUN from the action space
    float multi_role; // 1 = random role/race/gender/align per reset (challenge protocol)
    float role_valkyrie; // 1 = Valkyrie single-role (when multi_role == 0)
    float ac_coef;       // monotonic best-AC improvement reward
    float special_coef;  // one-shot special-level milestone reward (Mines/Sokoban/Medusa/Castle/Gehennom)
    float gear_coef;     // Craftax-style one-shot armor-slot & jewelry coverage milestones
    float disc_coef;     // Craftax-style monotonic item-discovery milestones
    float surv_coef;     // Craftax-style permanent intrinsics + capped emergency heal/pray saves

    // Craftax Mode 2 school state (zero overhead when pool == 0)
    int pool;
    int pool_max_steps;
    int pool_burst;
    float pool_reseed_prob;
    int buf_idx;
    NhSlots* slots;
    uint8_t in_practice;
    uint8_t last_was_practice;
    uint8_t pool_pending;
    uint8_t pool_frontier;
    uint8_t pool_bursted;
    int pool_charge;
    int pool_stage0;
    int pool_start_school_floors;
    int pool_start_school_special;
    uint32_t pool_start_stages_seen;
    int pool_bucket;
    int pool_pred;
    int pool_pred_cur;
    int pool_target_mile;
    uint64_t pool_pred_ver;
    double burst_prob;
    int pool_steps;
    int pool_limit;
    int pool_clock;
    int cur_stage;
    int last_ready_stage;
    int stage_steps;
    int special_seen;
    int school_floors;
    int school_special_seen;
    uint8_t school_quarantined;
    uint32_t school_stages_seen;
    unsigned long long school_floors_bits[16];
    uint64_t ep_decisions;
    uint64_t milestones_mask;
    NhSnap* traj_ring[NH_TRAJ_SNAPS];
    NhTrajRef traj_ref[NH_TRAJ_SNAPS];
    int traj_len;
    void* sch_buf;
    size_t sch_cap;

    Log log;
    NhPaid paid;
    Stats stats; // scalar counters first; the per-level visited map trails off

    // cold: render-only, no-slot backing and reset-time state
#ifdef NH_AUDIT_HOOKS
    void* audit;
    int audit_skip_reset;
#endif
    unsigned char chars[NH_GRID]; // render only: bound when a renderer asks
    short glyphs_local[NH_GRID]; // glyph backing when no observation slot is bound
    nle_settings settings;
    char vardir[1024];
};

#include "macros.h"
#include "nethack_school.h"


// init

// demo-only obs planes; NULL in training (fills skipped)
static unsigned char* nethack_color_sink;
static unsigned char* nethack_invstr_sink;
static unsigned char* nethack_tty_chars_sink;
static signed char* nethack_tty_colors_sink;
static unsigned char* nethack_tty_cursor_sink;
static const char* nethack_options_override; // demo-only; NULL = default options

static int nethack_want_chars; // renderers/demo bind the char grid; training leaves it unfilled
// Always bind engine glyphs to env->glyphs_local so compact obs stays isolated.
static void nethack_bind_glyphs(Nethack* env) {
    env->glyphs = env->glyphs_local;
    env->obs.glyphs = env->glyphs_local;
    env->obs_bound = env->agents[0].observations;
}
static void nethack_bind_obs(Nethack* env) {
    nle_obs* o = &env->obs;
    memset(o, 0, sizeof(*o));
    o->colors = nethack_color_sink;
    o->inv_strs = nethack_invstr_sink;
    o->tty_chars = nethack_tty_chars_sink;
    o->tty_colors = nethack_tty_colors_sink;
    o->tty_cursor = nethack_tty_cursor_sink;
    nethack_bind_glyphs(env);
    o->blstats = env->blstats;
    o->chars = nethack_want_chars ? env->chars : NULL;
    o->message = env->message;
    o->misc = env->misc;
    o->internal = env->internal;
    o->inv_glyphs = env->inv_glyphs;
    o->inv_true_glyphs = env->inv_true;
    o->inv_letters = env->inv_letters;
    o->inv_oclasses = env->inv_oclasses;
    o->inv_state = env->inv_state;
    o->partial = 1;
}

static void nethack_init_settings(Nethack* env) {
    memset(&env->settings, 0, sizeof(env->settings));
    const char* source = getenv("NETHACKDIR");
    if (source == NULL) source = "./vendor/pufferhack/build/dat";

    if (nethack_make_vardir(source, env->vardir, sizeof(env->vardir)) != 0) {
        fprintf(stderr, "nethack: failed to create vardir from source=%s\n", source);
        strncpy(env->settings.hackdir, source, sizeof(env->settings.hackdir) - 1);
    } else {
        strncpy(env->settings.hackdir, env->vardir, sizeof(env->settings.hackdir) - 1);
    }
    env->settings.spawn_monsters = 1;
    env->settings.underfoot_glyphs = 1; // underfoot shows objects
    env->settings.true_glyphs = true;
    snprintf(env->settings.options, sizeof(env->settings.options), "@%s",
             nethack_rc_path(nethack_options_override
                 ? nethack_options_override : NETHACK_DEFAULT_OPTIONS));
    env->settings.fix_moon_phase = true; // moon phase from seed
}

void init(Nethack* env) {
    env->seed = 0xCAFEBEEFUL + (unsigned long)env->rng; // rng = env index
    // opt into consumed-head gating (env_head_consume_map below); =0 still disables
    setenv("PUFFER_HEAD_GATING", "1", 0);
    // nle_start deferred to first puf_reset
    nethack_init_settings(env);
}

// masking


#define NETHACK_CANT_HOLD_TURNS 100
static void nethack_track_cant_hold(Nethack* env) { // handless polymorph: the engine refuses WIELD/THROW/WEAR/ENGRAVE for free
    if (env->cant_hold && env->blstats[NLE_BL_TIME] - env->cant_hold_t > NETHACK_CANT_HOLD_TURNS) env->cant_hold = 0;
    const char* m = (const char*) env->message;
    if (!m || !*m) return;
    if (strstr(m, "can't even hold anything") || strstr(m, "Don't be ridiculous") || strstr(m, "can't throw or shoot without hands")
        || strstr(m, "Don't even bother") || strstr(m, "can't wear any armor in your current form")) { env->cant_hold = 1; env->cant_hold_t = env->blstats[NLE_BL_TIME]; }
    else if (strstr(m, "You return to ") || strstr(m, "You turn into ") || strstr(m, "You break out of your cocoon")) env->cant_hold = 0;
}
static int nethack_zt_world_same(const Nethack* env) {
    return env->blstats[NLE_BL_X] == env->zt_x && env->blstats[NLE_BL_Y] == env->zt_y
        && env->blstats[NLE_BL_DEPTH] == env->zt_d && env->blstats[NLE_BL_TIME] == env->zt_t;
}
// zero-time mask (NH_ZT_MASK=1, stock evals): an action refused for free twice in the same world stays masked until the world changes
static int nethack_zt_mask_on(void) { static int v = -1; if (v < 0) { const char* e = getenv("NH_ZT_MASK"); v = e && atoi(e) != 0; } return v; }
static int nethack_zt_blocked(const Nethack* env, int verb, int slot) {
    if (!nethack_zt_mask_on() || !env->zt_n || !nethack_zt_world_same(env)) return 0;
    for (int k = 0; k < env->zt_n; k++) if (env->zt_verb[k] == verb && env->zt_slot[k] == slot && env->zt_cnt[k] >= 2) return 1;
    return 0;
}
static int nethack_slot_usable(const Nethack* env, const Verb* verb, int i) {
    if (env->cant_hold && (verb == &NETHACK_VERBS[NETHACK_ACT_WIELD] || verb == &NETHACK_VERBS[NETHACK_ACT_THROW]
                           || verb == &NETHACK_VERBS[NETHACK_ACT_WEAR])) return 0;
    if (nethack_zt_blocked(env, (int)(verb - NETHACK_VERBS), i)) return 0;
    if (!(verb->item_classes & (1u << env->inv_oclasses[i]))) return 0;
    // APPLY on a container (box/bag) is a silent zero-turn no-op: the macro
    // drives no put-in/take-out menus, so it is an absorbing spam loop, not a
    // choice. Bag of tricks (spawns monsters, costs a turn) stays legal.
    if (verb == &NETHACK_VERBS[NETHACK_ACT_APPLY]) {
        int a = env->inv_glyphs[i] - NH_GLYPH_OBJ_OFF;
        if (a >= 189 /* LARGE_BOX */ && a <= 194 /* BAG_OF_HOLDING */) return 0;
    }
    // READ hygiene: blind reads refuse for free, and re-reading a still-fresh
    // book is a multi-turn re-study furnace; low-retention refresh stays legal
    if (verb->item_classes == ((1u << 9) | (1u << 10))) {
        if (env->blstats[NLE_BL_CONDITION] & 0x20L) return 0;
        if (env->inv_oclasses[i] == 10
            && env->inv_true[i] != NETHACK_PAD_GLYPH) {
            // only the discoveries channel names the spell (glyphs are shuffled
            // appearances), exactly when the agent could know it
            int otyp = env->inv_true[i] - NH_GLYPH_OBJ_OFF;
            for (int j = 0; j < NETHACK_SPELL_SLOTS; j++)
                if (env->spell_ids[j] == otyp && env->spell_knows[j] > 2000)
                    return 0;
        }
    }
    // WIELD while welded (known-cursed wield) refuses for free and the weld
    // never expires; the revealing first attempt on unknown BUC stays legal
    if (verb == &NETHACK_VERBS[NETHACK_ACT_WIELD]) {
        for (int j = 0; j < NETHACK_INV_SLOTS && env->inv_letters[j]; j++)
            if ((env->inv_state[j * NLE_INV_STATE_FIELDS + 5] & 2)
                && env->inv_state[j * NLE_INV_STATE_FIELDS + 0] == 1)
                return 0;
    }
    // TAKEOFF/REMOVE of known-cursed gear refuses for free; first attempt on
    // unknown BUC consumes a move and reveals, so it stays legal
    if ((verb == &NETHACK_VERBS[NETHACK_ACT_TAKEOFF]
         || verb == &NETHACK_VERBS[NETHACK_ACT_REMOVE])
        && env->inv_state[i * NLE_INV_STATE_FIELDS + 0] == 1)
        return 0;
    int worn = env->inv_state[i * NLE_INV_STATE_FIELDS + 5] & 1;
    if (verb->wornreq == WORN_ONLY) return worn;
    if (verb->wornreq == UNWORN_ONLY) {
        if (worn) return 0;
        // WEAR: mirror the engine's layering rules and known-cursed same-slot
        // swaps (56% of measured prompt aborts)
        if (verb->item_classes == (1u << 3)) {
            int gn = env->inv_glyphs[i] - NH_GLYPH_OBJ_OFF;
            int cat = (gn >= 0 && gn < NH_NUM_OBJECTS) ? nh_obj_armcat[gn] : -1;
            if (cat >= 0) {
                for (int j = 0; j < NETHACK_INV_SLOTS && env->inv_letters[j]; j++) {
                    if (!(env->inv_state[j * NLE_INV_STATE_FIELDS + 5] & 1)) continue;
                    int gj = env->inv_glyphs[j] - NH_GLYPH_OBJ_OFF;
                    int cj = (gj >= 0 && gj < NH_NUM_OBJECTS) ? nh_obj_armcat[gj] : -1;
                    if ((cat == 0 || cat == 6) && (cj == 5 || (cat == 6 && cj == 0))) return 0;
                    if (cj == cat
                        && env->inv_state[j * NLE_INV_STATE_FIELDS + 0] == 1) return 0;
                }
            }
        }
        return 1;
    }
    return 1;
}

// visible HOSTILE target (monster/detected/warning glyph) on the ray within
// 8 tiles. A peaceful in the line blocks the shot: ranged attacks have no
// "really attack?" prompt, so aiming at (or through) a watchman starts a war
static int nethack_ray_target(Nethack* env, int dx, int dy) {
    long hx = env->blstats[NLE_BL_X], hy = env->blstats[NLE_BL_Y];
    for (int k = 1; k <= 8; k++) {
        long x = hx + dx * k, y = hy + dy * k;
        if (x < 0 || x >= NH_COLS || y < 0 || y >= NH_ROWS) return 0;
        int gl = env->glyphs[y * NH_COLS + x];
        if ((gl >= 0 && gl < NETHACK_NUMMONS)
            || (gl >= NETHACK_GLYPH_DET_OFF && gl < NETHACK_GLYPH_BODY_OFF)
            || (gl >= 5589 && gl < 5595))
            return !nle_peaceful_at(env->ctx, (int)x + 1, (int)y);
    }
    return 0;
}

static void nethack_compute_mask(Nethack* env) {
    nethack_track_cant_hold(env);
    unsigned char* mask = env->action_mask;
    memset(mask, 1, NETHACK_NUM_ACTIONS);
    if (env->mask_search20 != 0.0f) mask[NETHACK_ACT_SEARCH20] = 0;
    if (env->mask_run != 0.0f) mask[NETHACK_ACT_RUN] = 0;
    if (env->blstats[NLE_BL_HUNGER] == 0) mask[NETHACK_ACT_EAT] = 0; // choke gate

    // underfoot
    long hero_x = env->blstats[NLE_BL_X], hero_y = env->blstats[NLE_BL_Y];
    int underfoot = (hero_x >= 0 && hero_x < NH_COLS && hero_y >= 0 && hero_y < NH_ROWS)
           ? env->glyphs[hero_y * NH_COLS + hero_x] : -1;
    int on_object = (underfoot >= NETHACK_GLYPH_OBJ_LO && underfoot < NETHACK_GLYPH_OBJ_HI);
    int on_corpse = (underfoot >= NETHACK_GLYPH_BODY_OFF
                     && underfoot < NETHACK_GLYPH_BODY_OFF + NETHACK_NUMMONS);

    // terrain, not the map glyph: an object on the tile occludes the stairs
    // (underfoot_glyphs shows the top item), which used to mask DOWN off and
    // strand the agent on a littered staircase
    int terrain = nle_terrain_underfoot(env->ctx);
    if (terrain != NETHACK_GLYPH_DNSTAIR && terrain != NETHACK_GLYPH_DNLADDER)
        mask[NETHACK_ACT_DOWN] = 0;
    if (terrain != NETHACK_GLYPH_UPSTAIR && terrain != NETHACK_GLYPH_UPLADDER)
        mask[NETHACK_ACT_UP] = 0;
    if (env->blstats[NLE_BL_DEPTH] <= 1) mask[NETHACK_ACT_UP] = 0; // declined exit
    if (!on_object && !on_corpse) mask[NETHACK_ACT_PICKUP] = 0;
    if (terrain != NETHACK_GLYPH_ALTAR) mask[NETHACK_ACT_ALTAR_ID] = 0;
    // presence is public (the container renders); locked/empty is learnable
    if (!nle_container_at(env->ctx)) mask[NETHACK_ACT_TIP] = 0;

    // engrave-test needs an unidentified wand not yet tested this episode:
    // one test prints all its information, re-testing just drains charges
    int unid_wand = 0;
    for (int i = 0; i < NETHACK_INV_SLOTS && env->inv_letters[i]; i++) {
        if (env->inv_oclasses[i] != 11
            || env->inv_state[i * NLE_INV_STATE_FIELDS + 6] != 0) continue;
        int lb = nethack_letter_bit(env->inv_letters[i]);
        if (lb >= 0 && (env->engid_tested & (1ULL << lb))) continue;
        unid_wand = 1;
        break;
    }
    if (!unid_wand) mask[NETHACK_ACT_ENGRAVE_ID] = 0;

    // ELBERETH: unengravable terrain (fountain/water/lava/air/cloud) and
    // levitating/engulfed both refuse for free
    int tg = terrain - 2359;
    if (tg == 31 || tg == 32 || tg == 34 || tg == 39 || tg == 40 || tg == 41)
        mask[NETHACK_ACT_ELBERETH] = 0;
    if (env->cant_hold) mask[NETHACK_ACT_ELBERETH] = 0;
    if ((env->blstats[NLE_BL_CONDITION] & 0x400L) || (env->internal[6] & 4))
        mask[NETHACK_ACT_ELBERETH] = 0;

    // spell-slot head: castable iff still known (retention > 0) and Pw covers
    // 5 * level; fail% is deliberately NOT masked (it's in the obs)
    unsigned char* sp = mask + NETHACK_NUM_ACTIONS + 12 * NETHACK_INV_SLOTS
                        + NETHACK_DIR_HEADS * NETHACK_NUM_DIRS;
    memset(sp, 0, NETHACK_SPELL_SLOTS);
    int castable = 0;
    for (int s = 0; s < env->n_spells && s < NETHACK_SPELL_SLOTS; s++) {
        if (env->spell_ids[s] > 0 && env->spell_knows[s] > 0
            && env->blstats[NLE_BL_ENE] >= 5L * (long)env->spell_levs[s]) {
            sp[s] = 1;
            castable = 1;
        }
    }
    if (!castable) sp[0] = 1; // unconsumed head still needs a legal entry
    // CAST zero-turn refusal mirror (engine predicate: stun, chant, freehand,
    // too-weak, hunger): a free refusal never advances the clock, so the
    // blocking condition can never expire -- self-sealing wedge
    if (!castable || env->blstats[NLE_BL_HUNGER] >= 3 || nle_cast_blocked(env->ctx)) // public hunger band, not the exact counter
        mask[NETHACK_ACT_CAST] = 0;
    // shop goods we can't pay for: picking them up incurs a bill the agent
    // has no way to settle, so gate on affordability (price is quoted to the
    // player on arrival, so this is public information)
    long shop_price = nle_shop_price(env->ctx);
    if (shop_price > env->blstats[NLE_BL_GOLD]) mask[NETHACK_ACT_PICKUP] = 0;

    // item slot heads. Exact shortcuts: the class set carried in inventory
    // decides at the predicate's first test, so a verb whose classes are all
    // absent has no usable slot without walking them; the WIELD weld scan
    // reads no per-slot state, so it runs once instead of once per slot.
    unsigned int inv_classes = 0;
    int inv_n = 0;
    for (int i = 0; i < NETHACK_INV_SLOTS && env->inv_letters[i]; i++) {
        if (env->inv_oclasses[i] >= NETHACK_NUM_OCLASSES) break; // padded tail
        inv_classes |= 1u << env->inv_oclasses[i];
        inv_n = i + 1;
    }
    int welded = 0;
    for (int j = 0; j < NETHACK_INV_SLOTS && env->inv_letters[j]; j++)
        if ((env->inv_state[j * NLE_INV_STATE_FIELDS + 5] & 2)
            && env->inv_state[j * NLE_INV_STATE_FIELDS + 0] == 1) { welded = 1; break; }
    for (int a = 0; a < NETHACK_NUM_ACTIONS; a++) {
        const Verb* verb = &NETHACK_VERBS[a];
        if (verb->head < 0) continue; // direct verb, no item argument
        unsigned char* slots = mask + NETHACK_NUM_ACTIONS + verb->head * NETHACK_INV_SLOTS;
        memset(slots, 0, NETHACK_INV_SLOTS);
        int has_usable = 0;
        if ((verb->item_classes & inv_classes)
            && !(a == NETHACK_ACT_WIELD && welded)) {
            for (int i = 0; i < inv_n; i++) {
                if (nethack_slot_usable(env, verb, i)) {
                    slots[i] = 1;
                    has_usable = 1;
                }
            }
        }
        if (has_usable) continue;
        // no usable item: verb off unless EAT has actual floor food underfoot
        // (any-object gating kept EAT legal on inedible piles -- refusal loop)
        slots[0] = 1;
        int floor_food = (a == NETHACK_ACT_EAT) && (on_object || on_corpse)
                         && nle_food_underfoot(env->ctx);
        if (!floor_food) mask[a] = 0;
    }

    // per-verb dir rows: wall legality; THROW/ZAP use target rays (all-1 fallback)
    unsigned char* dirs = mask + NETHACK_NUM_ACTIONS + 12 * NETHACK_INV_SLOTS;
    memset(dirs, 1, NETHACK_NUM_DIRS);
    int legal_dirs = 0;
    for (int d = 0; d < NETHACK_NUM_DIRS; d++) {
        long col = hero_x + NETHACK_DIR_DX[d], row = hero_y + NETHACK_DIR_DY[d];
        if (row < 0 || row >= NH_ROWS || col < 0 || col >= NH_COLS) {
            dirs[d] = 0;
            continue;
        }
        int g = env->glyphs[row * NH_COLS + col];
        if (g >= NETHACK_WALL_GLYPH_LO && g <= NETHACK_WALL_GLYPH_HI) dirs[d] = 0;
        else legal_dirs++;
    }
    if (!legal_dirs) memset(dirs, 1, NETHACK_NUM_DIRS);
    for (int h = 1; h < NETHACK_DIR_HEADS; h++)
        memcpy(dirs + h * NETHACK_NUM_DIRS, dirs, NETHACK_NUM_DIRS);

    // zero-time memory: directional verbs lose the refused direction, headless verbs switch off
    if (nethack_zt_mask_on() && env->zt_n && nethack_zt_world_same(env)) {
        for (int k = 0; k < env->zt_n; k++) {
            int v = env->zt_verb[k];
            if (env->zt_cnt[k] < 2 || NETHACK_VERBS[v].head >= 0) continue;
            int dh = nethack_dir_head(v);
            int same_verb = 0;
            for (int j = 0; j < env->zt_n; j++) same_verb += (env->zt_verb[j] == v && env->zt_cnt[j] >= 2);
            if (dh >= 0 && env->zt_dir[k] >= 0 && same_verb < 3) {
                unsigned char* row = dirs + dh * NETHACK_NUM_DIRS;
                row[env->zt_dir[k]] = 0;
                int left = 0;
                for (int d = 0; d < NETHACK_NUM_DIRS; d++) left += row[d];
                if (!left) { mask[v] = 0; row[0] = 1; } // keep one legal head entry
            } else mask[v] = 0;
        }
        int any = 0;
        for (int v = 0; v < NETHACK_NUM_ACTIONS; v++) any += mask[v];
        if (!any) mask[NETHACK_ACT_SEARCH] = 1;
    }

    // MOVE-head refinements: peaceful-adjacent and diagonal-door moves are void
    unsigned char keep[NETHACK_NUM_DIRS];
    memcpy(keep, dirs, NETHACK_NUM_DIRS);
    int on_door = (tg >= 12 && tg <= 14);
    for (int d = 0; d < NETHACK_NUM_DIRS; d++) {
        if (!dirs[d]) continue;
        long col = hero_x + NETHACK_DIR_DX[d], row = hero_y + NETHACK_DIR_DY[d];
        if (row < 0 || row >= NH_ROWS || col < 0 || col >= NH_COLS) continue;
        int g = env->glyphs[row * NH_COLS + col];
        if (g >= 0 && g < 381
            && nle_peaceful_at(env->ctx, (int)col + 1, (int)row)) {
            dirs[d] = 0;
            continue;
        }
        if (d >= 4 && (on_door || (g >= 2371 && g <= 2373))) dirs[d] = 0;
    }
    int open_moves = 0;
    for (int d = 0; d < NETHACK_NUM_DIRS; d++) open_moves |= dirs[d];
    if (!open_moves) memcpy(dirs, keep, NETHACK_NUM_DIRS); // cornered: restore

    // RUN head: a run aimed at an adjacent hostile is void with p=1.0;
    // directional only -- escape dirs stay
    unsigned char* rdirs = dirs + 1 * NETHACK_NUM_DIRS;
    unsigned char rkeep[NETHACK_NUM_DIRS];
    memcpy(rkeep, rdirs, NETHACK_NUM_DIRS);
    for (int d = 0; d < NETHACK_NUM_DIRS; d++) {
        if (!rdirs[d]) continue;
        long col = hero_x + NETHACK_DIR_DX[d], row = hero_y + NETHACK_DIR_DY[d];
        if (row < 0 || row >= NH_ROWS || col < 0 || col >= NH_COLS) continue;
        int g = env->glyphs[row * NH_COLS + col];
        if (g >= 0 && g < 381 && !nle_peaceful_at(env->ctx, (int)col + 1, (int)row))
            rdirs[d] = 0;
    }
    int open_runs = 0;
    for (int d = 0; d < NETHACK_NUM_DIRS; d++) open_runs |= rdirs[d];
    if (!open_runs) memcpy(rdirs, rkeep, NETHACK_NUM_DIRS);

    static const int ray_verbs[2] = {NETHACK_ACT_THROW, NETHACK_ACT_ZAP};
    for (int v = 0; v < 2; v++) {
        unsigned char* vdirs = dirs + nethack_dir_head(ray_verbs[v]) * NETHACK_NUM_DIRS;
        int any = 0;
        for (int d = 0; d < NETHACK_NUM_DIRS; d++) {
            vdirs[d] = nethack_ray_target(env, NETHACK_DIR_DX[d], NETHACK_DIR_DY[d]);
            any |= vdirs[d];
        }
        if (!any) memset(vdirs, 1, NETHACK_NUM_DIRS);
    }
}

// observations (V7-Lean compact CPU packer)

static unsigned char nh_pack_terrc[NETHACK_PAD_GLYPH + 1];
static unsigned char nh_pack_secband[41 * 157];
static unsigned char nh_pack_rnd_bin[NH_GRID];
static unsigned short nh_pack_sector_area[NH_GRID][32];
static volatile int nh_pack_luts_ready = 0;

static void nh_pack_luts_init(void) {
    if (__atomic_load_n(&nh_pack_luts_ready, __ATOMIC_ACQUIRE) == 2) return;
    int expected = 0;
    if (!__atomic_compare_exchange_n(&nh_pack_luts_ready, &expected, 1,
            0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        while (__atomic_load_n(&nh_pack_luts_ready, __ATOMIC_ACQUIRE) != 2) {}
        return;
    }
    for (int g = 0; g <= NETHACK_PAD_GLYPH; g++)
        nh_pack_terrc[g] = nethack_terrc_class(g);
    for (int dy = -20; dy <= 20; dy++) {
        for (int dx = -78; dx <= 78; dx++) {
            int ady = dy < 0 ? -dy : dy, adx = dx < 0 ? -dx : dx;
            int cheb = adx > ady ? adx : ady;
            float a = atan2f((float)dy, (float)dx) + 3.14159265358979f;
            int sct = ((int)(a / 0.78539816339745f)) & 7;
            int band = cheb < 3 ? 0 : cheb < 7 ? 1 : cheb < 15 ? 2 : 3;
            nh_pack_secband[(dy + 20) * 157 + (dx + 78)] = (unsigned char)(sct * 4 + band);
        }
    }
    for (int cell = 0; cell < NH_GRID; cell++) {
        int col = cell % NH_COLS, y = cell / NH_COLS;
        nh_pack_rnd_bin[cell] = (unsigned char)(y * 4 / NH_ROWS * 8 + col * 8 / NH_COLS);
    }
    memset(nh_pack_sector_area, 0, sizeof(nh_pack_sector_area));
    for (int hy = 0; hy < NH_ROWS; hy++) {
        for (int hx = 0; hx < NH_COLS; hx++) {
            unsigned short* area = nh_pack_sector_area[hy * NH_COLS + hx];
            for (int y = 0; y < NH_ROWS; y++) {
                const unsigned char* srow = nh_pack_secband + (y - hy + 20) * 157 + (78 - hx);
                for (int x = 0; x < NH_COLS; x++) area[srow[x]]++;
            }
        }
    }
    __atomic_store_n(&nh_pack_luts_ready, 2, __ATOMIC_RELEASE);
}

static void nethack_pack_obs(Nethack* env) {
    nh_pack_luts_init();
    long turn = env->blstats[NLE_BL_TIME];
    if (turn == env->stall_prev_turn && !env->obs.done) {
        if (++env->stall_ctr == 96) {
            for (int k = 0; k < 8 && !env->obs.done; k++) {
                env->obs.action = 27;
                nethack_engine_step(env);
            }
            env->stall_ctr = 0;
        }
    } else {
        env->stall_ctr = 0;
        env->stall_prev_turn = turn;
    }

    unsigned char* obs = (unsigned char*)env->agents[0].observations;
    unsigned char* bl = obs + NETHACK_OFF_BLSTATS;
    for (int i = 0; i < NLE_BLSTATS_SIZE; i++) {
        uint32_t v = (uint32_t)(int32_t)env->blstats[i];
        bl[4*i + 0] = (unsigned char)(v & 0xffu);
        bl[4*i + 1] = (unsigned char)((v >> 8) & 0xffu);
        bl[4*i + 2] = (unsigned char)((v >> 16) & 0xffu);
        bl[4*i + 3] = (unsigned char)((v >> 24) & 0xffu);
    }
    int32_t extra[NETHACK_EXTRA_INTS] = {0};
    extra[0] = env->internal[6] & 3;
    extra[1] = env->prev_action;
    for (int i = 0; i < NLE_INVENTORY_SIZE; i++) {
        int oc = env->inv_oclasses[i];
        if (oc >= NETHACK_NUM_OCLASSES) break;
        extra[2 + oc]++;
    }

    env->n_spells = nle_spells(env->ctx, env->spell_ids, env->spell_levs,
                                env->spell_fails, env->spell_knows,
                                NETHACK_SPELL_SLOTS);
    extra[NETHACK_EXTRA_SPELL] = env->n_spells;
    for (int s = 0; s < NETHACK_SPELL_SLOTS; s++) {
        int* q = extra + NETHACK_EXTRA_SPELL + 1 + 4 * s;
        int known = s < env->n_spells && env->spell_ids[s] > 0;
        q[0] = known ? env->spell_ids[s] : 0;
        q[1] = known ? env->spell_levs[s] : 0;
        q[2] = known ? env->spell_fails[s] : 0;
        q[3] = known ? env->spell_knows[s] : 0;
    }

    extra[NETHACK_EXTRA_INTRINS] = nle_intrinsics(env->ctx);
    extra[NETHACK_EXTRA_ROLEOH + env->role_idx] = 1;
    extra[NETHACK_EXTRA_ROLEOH + 13 + env->race_idx] = 1;
    extra[NETHACK_EXTRA_ROLEOH + 18 + env->gend_idx] = 1;

    int wt, wcap;
    nle_weight(env->ctx, &wt, &wcap);
    if (wcap < 1) wcap = 1;
    extra[NETHACK_EXTRA_WEIGHT + 0] = (int)(100L * wt / wcap);
    extra[NETHACK_EXTRA_WEIGHT + 1] = wcap;

    long price = nle_shop_price(env->ctx);
    long gold = env->blstats[NLE_BL_GOLD];
    extra[NETHACK_EXTRA_SHOP] = nle_inside_shop(env->ctx);
    extra[NETHACK_EXTRA_SHOP + 1] = (price > 0)
        ? (int32_t)(gold >= price ? 100 : (gold * 100) / price) : 0;

    unsigned char* ex = obs + NETHACK_OFF_EXTRA;
    for (int i = 0; i < NETHACK_EXTRA_INTS; i++) {
        uint32_t v = (uint32_t)extra[i];
        ex[4*i + 0] = (unsigned char)(v & 0xffu);
        ex[4*i + 1] = (unsigned char)((v >> 8) & 0xffu);
        ex[4*i + 2] = (unsigned char)((v >> 16) & 0xffu);
        ex[4*i + 3] = (unsigned char)((v >> 24) & 0xffu);
    }

    static int dsw = -1;
    if (dsw < 0) {
        const char* e = getenv("NH_DISC_SWAP");
        dsw = e && e[0] && e[0] != '0';
    }
    unsigned char* iv = obs + NETHACK_OFF_INV;
    unsigned char* eq = obs + NETHACK_OFF_EQIDX;
    eq[0] = eq[1] = eq[2] = eq[3] = eq[4] = eq[5] = 255;
    int nworn = 0, nring = 0;
    for (int i = 0; i < NETHACK_INV_SLOTS; i++) {
        int occ = env->inv_oclasses[i] < NETHACK_NUM_OCLASSES;
        uint16_t g = occ
                   ? (dsw && env->inv_true[i] != NETHACK_PAD_GLYPH
                      ? (uint16_t)env->inv_true[i] : (uint16_t)env->inv_glyphs[i])
                   : (uint16_t)NETHACK_PAD_GLYPH;
        iv[2*i + 0] = (unsigned char)(g & 0xffu);
        iv[2*i + 1] = (unsigned char)((g >> 8) & 0xffu);
        if (occ && g != NETHACK_PAD_GLYPH) {
            int flg = (unsigned char)env->inv_state[i * NLE_INV_STATE_FIELDS + 5];
            if ((flg & 2) && eq[0] == 255) eq[0] = (unsigned char)i;
            if ((flg & 8) && eq[1] == 255) eq[1] = (unsigned char)i;
            if (flg & 1) {
                nworn++;
                int ot = (int)g - NH_GLYPH_OBJ_OFF;
                if (ot >= 178 && ot <= 188 && eq[2] == 255) eq[2] = (unsigned char)i;
                else if (ot >= 150 && ot <= 177 && nring < 2) eq[3 + nring++] = (unsigned char)i;
                else if (ot >= 207 && ot <= 209 && eq[5] == 255) eq[5] = (unsigned char)i;
            }
        }
    }
    eq[6] = (unsigned char)nworn;
    for (int p = NETHACK_OBS_RAW_END; p < NETHACK_OBS_SIZE; p++) obs[p] = 0;

    memcpy(obs + NETHACK_OFF_INVST, env->inv_state, sizeof(env->inv_state));
    unsigned char* it = obs + NETHACK_OFF_INVTRUE;
    for (int i = 0; i < NETHACK_INV_SLOTS; i++) {
        uint16_t g = !dsw && env->inv_oclasses[i] < NETHACK_NUM_OCLASSES
                   ? (uint16_t)env->inv_true[i] : (uint16_t)NETHACK_PAD_GLYPH;
        it[2*i + 0] = (unsigned char)(g & 0xffu);
        it[2*i + 1] = (unsigned char)((g >> 8) & 0xffu);
    }

    // Single-pass map scan: obj_mem, mon/item tokens (boulders filtered),
    // 18-class terrain radar + 12 landmarks + RND absolute bins/item-dist
    // (skipping unexplored stone S_stone=2359 via precomputed sector_area).
    unsigned fl = (unsigned)((env->blstats[NLE_BL_DNUM] << 8) | env->blstats[NLE_BL_DLEVEL]);
    if (fl != env->terr_floor) {
        memset(env->obj_mem, 0, sizeof(env->obj_mem));
        env->terr_floor = fl;
    }
    int hx = (int)env->blstats[NLE_BL_X], hy = (int)env->blstats[NLE_BL_Y];
    int hx_c = hx < 0 ? 0 : (hx >= NH_COLS ? NH_COLS - 1 : hx);
    int hy_c = hy < 0 ? 0 : (hy >= NH_ROWS ? NH_ROWS - 1 : hy);
    int hcell = hy_c * NH_COLS + hx_c;
    int hero_cell = (hx >= 0 && hx < NH_COLS && hy >= 0 && hy < NH_ROWS) ? hy * NH_COLS + hx : -1;

    int mon_cell[256], mon_g[256], nmon = 0;
    int it_cell[256], nit = 0;
    unsigned short sec[32][NETHACK_TERR_CLASSES];
    unsigned short sec_ign[32];
    int lmd[NETHACK_TERR_LM];
    signed char lmx[NETHACK_TERR_LM], lmy[NETHACK_TERR_LM];
    unsigned char rbin[NETHACK_RND_BINS_N];
    unsigned short idist[NETHACK_RND_IDIST_N];
    memset(sec, 0, sizeof(sec));
    memset(sec_ign, 0, sizeof(sec_ign));
    for (int t = 0; t < NETHACK_TERR_LM; t++) { lmd[t] = 1 << 30; lmx[t] = -128; lmy[t] = 0; }
    memset(rbin, 0, sizeof(rbin));
    memset(idist, 0, sizeof(idist));

    for (int cell = 0; cell < NH_GRID; cell++) {
        int g = env->glyphs[cell];
        if (g == NETHACK_GLYPH_CMAP_OFF && cell != hero_cell) {
            if (env->obj_mem[cell]) env->obj_mem[cell] = 0;
            continue; // unexplored S_stone reconstructed from nh_pack_sector_area
        }
        if (g >= NETHACK_GLYPH_CMAP_OFF && g < NETHACK_GLYPH_CMAP_OFF + 96) {
            if (env->obj_mem[cell]) env->obj_mem[cell] = 0;
        } else if (g >= NETHACK_GLYPH_OBJ_LO && g < NETHACK_GLYPH_OBJ_HI) {
            unsigned short nv = (unsigned short)(g - NETHACK_GLYPH_OBJ_LO + 1);
            if (env->obj_mem[cell] != nv) env->obj_mem[cell] = nv;
        } else if (g >= NETHACK_GLYPH_BODY_OFF && g < NETHACK_GLYPH_BODY_HI) {
            unsigned short nv = (unsigned short)(g - NETHACK_GLYPH_BODY_OFF + 454);
            if (env->obj_mem[cell] != nv) env->obj_mem[cell] = nv;
        } else if (g >= 0 && g < NETHACK_GLYPH_BODY_OFF && g != NETHACK_GLYPH_INVIS
                   && cell != hero_cell && nmon < 256) {
            mon_cell[nmon] = cell; mon_g[nmon] = g; nmon++;
        }
        // Filter boulders out of TOKI item candidates (boulders stay in obj_mem + crop + radar)
        unsigned short om = env->obj_mem[cell];
        if (om && om != NETHACK_BOULDER_ROW && nit < 256) it_cell[nit++] = cell;

        int gc = g < 0 ? 0 : (g > NETHACK_PAD_GLYPH ? NETHACK_PAD_GLYPH : g);
        int tc = cell == hero_cell ? 13 : (int)nh_pack_terrc[gc];
        int dx = cell % NH_COLS - hx_c, dy = cell / NH_COLS - hy_c;
        int sb = (int)nh_pack_secband[(dy + 20) * 157 + (dx + 78)];
        if (tc == 255) {
            sec_ign[sb]++;
            continue;
        }
        sec[sb][tc]++;
        int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
        int cheb = adx > ady ? adx : ady;
        if (tc < NETHACK_TERR_LM && cheb < lmd[tc]) {
            lmd[tc] = cheb; lmx[tc] = (signed char)dx; lmy[tc] = (signed char)dy;
        }
        if (tc != 12) {
            int bin = (int)nh_pack_rnd_bin[cell];
            rbin[bin]++;
            if (tc == 13) rbin[32 + bin]++;
            else if (tc < 10) rbin[64 + bin]++;
            else if (tc == 14 || tc == 17)
                idist[(cheb > 1) + (cheb > 3) + (cheb > 7) + (cheb > 15)]++;
        }
    }
    // Reconstruct unexplored stone (class 12) from precomputed sector areas
    const unsigned short* area = nh_pack_sector_area[hcell];
    for (int sb = 0; sb < 32; sb++) {
        int non_stone = sec_ign[sb];
        for (int c = 0; c < NETHACK_TERR_CLASSES; c++) non_stone += sec[sb][c];
        int stone = (int)area[sb] - non_stone;
        sec[sb][12] = (unsigned short)(stone > 0 ? stone : 0);
    }

    // Pack landmarks, sector counts (uint8 near/mid, uint16 outer), RND bins/idist
    unsigned char* lmp = obs + NETHACK_OFF_TERR_LM;
    for (int t = 0; t < NETHACK_TERR_LM; t++) {
        lmp[2*t + 0] = (unsigned char)lmx[t];
        lmp[2*t + 1] = (unsigned char)lmy[t];
    }
    unsigned char* s8 = obs + NETHACK_OFF_TERR_SEC8;
    unsigned char* s16 = obs + NETHACK_OFF_TERR_SEC16;
    for (int s = 0; s < 8; s++) {
        for (int bd = 0; bd < 3; bd++) {
            const unsigned short* row = sec[s * 4 + bd];
            for (int c = 0; c < NETHACK_TERR_CLASSES; c++) {
                unsigned short v = row[c];
                *s8++ = (unsigned char)(v > 255 ? 255 : v);
            }
        }
        const unsigned short* row3 = sec[s * 4 + 3];
        for (int c = 0; c < NETHACK_TERR_CLASSES; c++) {
            unsigned short v = row3[c];
            *s16++ = (unsigned char)(v & 0xffu);
            *s16++ = (unsigned char)((v >> 8) & 0xffu);
        }
    }
    memcpy(obs + NETHACK_OFF_RND_BINS, rbin, NETHACK_RND_BINS_N);
    unsigned char* idp = obs + NETHACK_OFF_RND_IDIST;
    for (int i = 0; i < NETHACK_RND_IDIST_N; i++) {
        idp[2*i + 0] = (unsigned char)(idist[i] & 0xffu);
        idp[2*i + 1] = (unsigned char)((idist[i] >> 8) & 0xffu);
    }

    // Pack 9x9 egocentric raw glyph crop + peaceful bitplane (player-fair:
    // only queries nle_peaceful_at for displayed non-pet monsters)
    unsigned char* crp = obs + NETHACK_OFF_CROP;
    unsigned char* cpc = obs + NETHACK_OFF_CROP_PEACE;
    memset(cpc, 0, NETHACK_CROP_PEACE_BYTES);
    for (int p = 0; p < NETHACK_CROP_GRID; p++) {
        int r = hy - (NETHACK_CROP / 2) + p / NETHACK_CROP;
        int c = hx - (NETHACK_CROP / 2) + p % NETHACK_CROP;
        int g = (r < 0 || r >= NH_ROWS || c < 0 || c >= NH_COLS)
              ? NETHACK_PAD_GLYPH : env->glyphs[r * NH_COLS + c];
        if (g < 0 || g > NETHACK_PAD_GLYPH) g = NETHACK_PAD_GLYPH;
        crp[2*p + 0] = (unsigned char)(g & 0xffu);
        crp[2*p + 1] = (unsigned char)((g >> 8) & 0xffu);
        if (((g >= 0 && g < NETHACK_NUMMONS)
             || (g >= NETHACK_GLYPH_DET_OFF && g < NETHACK_GLYPH_BODY_OFF))
            && nle_peaceful_at(env->ctx, c + 1, r)) {
            cpc[p >> 3] |= (unsigned char)(1u << (p & 7));
        }
    }

    // Monster tokens: K nearest by Chebyshev (fixed species decode via nethack_mon_species)
    unsigned char* mp = obs + NETHACK_OFF_TOKM;
    memset(mp, 0, NETHACK_V3_K * NETHACK_V3_MONF);
    for (int k = 0; k < NETHACK_V3_K && k < nmon; k++) {
        int best = -1, bd = 1 << 30;
        for (int i = 0; i < nmon; i++) {
            if (mon_cell[i] < 0) continue;
            int dx = mon_cell[i] % NH_COLS - hx_c, dy = mon_cell[i] / NH_COLS - hy_c;
            int d = abs(dx) > abs(dy) ? abs(dx) : abs(dy);
            if (d < bd) { bd = d; best = i; }
        }
        if (best < 0) break;
        int cell = mon_cell[best], g = mon_g[best]; mon_cell[best] = -1;
        int dx = cell % NH_COLS - hx_c, dy = cell / NH_COLS - hy_c;
        int det = g >= NETHACK_GLYPH_DET_OFF;
        int pet = g >= NETHACK_GLYPH_PET_OFF && g < NETHACK_GLYPH_INVIS;
        int sp = nethack_mon_species(g);
        if (sp < 0) continue;
        int peace = pet || nle_peaceful_at(env->ctx, cell % NH_COLS + 1, cell / NH_COLS);
        unsigned char* e = mp + k * NETHACK_V3_MONF;
        e[0] = (unsigned char)((sp + 1) & 0xff); e[1] = (unsigned char)(((sp + 1) >> 8) & 0xff);
        e[2] = (unsigned char)(signed char)dx; e[3] = (unsigned char)(signed char)dy;
        e[4] = (unsigned char)((peace ? 0 : 1) | (peace ? 2 : 0) | (det ? 4 : 0) | (pet ? 8 : 0));
        e[5] = NH_MON_DIFF[sp]; e[6] = NH_MON_SPEED[sp]; e[7] = 0;
    }

    // Item tokens from object memory (boulders excluded above)
    unsigned char* ip = obs + NETHACK_OFF_TOKI;
    memset(ip, 0, NETHACK_V3_K * NETHACK_V3_ITEMF);
    unsigned char it_d[256]; short it_order[256]; int it_cnt[257]; int dmax = 0;
    for (int i = 0; i < nit; i++) {
        int dx = it_cell[i] % NH_COLS - hx_c, dy = it_cell[i] / NH_COLS - hy_c;
        int d = abs(dx) > abs(dy) ? abs(dx) : abs(dy);
        if (d > dmax) dmax = d;
        it_d[i] = (unsigned char)(d > 255 ? 255 : d);
    }
    int nord = 0;
    if (dmax <= 255) {
        memset(it_cnt, 0, sizeof(int) * (dmax + 2));
        for (int i = 0; i < nit; i++) it_cnt[it_d[i] + 1]++;
        for (int d = 0; d <= dmax; d++) it_cnt[d + 1] += it_cnt[d];
        for (int i = 0; i < nit; i++) it_order[it_cnt[it_d[i]]++] = (short)i;
        nord = nit;
    }
    for (int k = 0; k < NETHACK_V3_K && k < nit; k++) {
        int best = -1;
        if (nord) best = it_order[k];
        else {
            int bd = 1 << 30;
            for (int i = 0; i < nit; i++) {
                if (it_cell[i] < 0) continue;
                int dx = it_cell[i] % NH_COLS - hx_c, dy = it_cell[i] / NH_COLS - hy_c;
                int d = abs(dx) > abs(dy) ? abs(dx) : abs(dy);
                if (d < bd) { bd = d; best = i; }
            }
        }
        if (best < 0) break;
        int cell = it_cell[best]; it_cell[best] = -1;
        int row = env->obj_mem[cell];
        int dx = cell % NH_COLS - hx_c, dy = cell / NH_COLS - hy_c;
        unsigned char* e = ip + k * NETHACK_V3_ITEMF;
        e[0] = (unsigned char)(row & 0xff); e[1] = (unsigned char)((row >> 8) & 0xff);
        e[2] = (unsigned char)(signed char)dx; e[3] = (unsigned char)(signed char)dy;
        e[4] = 0;
        e[5] = (unsigned char)(((dx == 0 && dy == 0) ? 1 : 0) | (row >= 454 ? 2 : 0));
        e[6] = 0; e[7] = 0;
    }

    // topline
    unsigned char* mv = obs + NETHACK_OFF_MSG;
    size_t mlen = strnlen((const char*)env->message, NETHACK_MSG_LEN);
    memcpy(mv, env->message, mlen);
    if (mlen < (size_t)NETHACK_MSG_LEN) memset(mv + mlen, 0, NETHACK_MSG_LEN - mlen);

    if (env->action_mask != NULL) nethack_compute_mask(env);
}

// logging

// Official BALROG NetHack progression lookup (BartekCupial/nle-progress achievements.json)
static float nethack_balrog_progress(int max_depth, int max_xp, int how) {
    static const float DLVL[51] = {
        0.0f, 0.0f, 0.01539227f, 0.01753954f, 0.02122138f, 0.02648245f,
        0.03542869f, 0.04846098f, 0.06958121f, 0.09770935f, 0.12558597f,
        0.16126778f, 0.20612855f, 0.25660399f, 0.29247245f, 0.30881240f,
        0.32490713f, 0.34007884f, 0.35264556f, 0.36548811f, 0.37895668f,
        0.39293748f, 0.40832256f, 0.42583607f, 0.44518141f, 0.46637632f,
        0.50676056f, 0.55435720f, 0.60156485f, 0.64650494f, 0.69131103f,
        0.71010943f, 0.71764565f, 0.72321249f, 0.72844059f, 0.73277619f,
        0.73685289f, 0.74214589f, 0.74713217f, 0.75373134f, 0.76103984f,
        0.76740810f, 0.77253385f, 0.77716263f, 0.78125679f, 0.78589861f,
        0.78902567f, 0.79297189f, 0.79674085f, 0.80184675f, 0.80679644f,
    };
    static const float XL[31] = {
        0.0f, 0.0f, 0.01847840f, 0.02081164f, 0.02416014f, 0.02910899f,
        0.03688759f, 0.05075837f, 0.07453595f, 0.11704996f, 0.17909954f,
        0.25480449f, 0.33264942f, 0.41442591f, 0.49403949f, 0.57788237f,
        0.62612220f, 0.65628176f, 0.68102186f, 0.70153285f, 0.71744941f,
        0.72869778f, 0.73710049f, 0.74434466f, 0.75134497f, 0.75855371f,
        0.76421519f, 0.77033768f, 0.77598103f, 0.77833453f, 0.78045619f,
    };
    if (how == NH_SCH_ASCENDED) return 1.0f;
    int d = max_depth < 1 ? 1 : (max_depth > 50 ? 50 : max_depth);
    int x = max_xp < 1 ? 1 : (max_xp > 30 ? 30 : max_xp);
    return DLVL[d] > XL[x] ? DLVL[d] : XL[x];
}

static inline float nh_unit(float x) {
    return fminf(1.0f, fmaxf(0.0f, x));
}

static inline uint16_t nethack_worn_gear_bits(const Nethack* env) {
    uint16_t bits = 0;
    for (int i = 0; i < NETHACK_INV_SLOTS && env->inv_letters[i]; i++) {
        if (!(env->inv_state[i * NLE_INV_STATE_FIELDS + 5] & 1)) continue;
        unsigned char oc = env->inv_oclasses[i];
        if (oc == 3) {
            int gn = env->inv_glyphs[i] - NH_GLYPH_OBJ_OFF;
            int cat = (gn >= 0 && gn < NH_NUM_OBJECTS) ? nh_obj_armcat[gn] : -1;
            if (cat >= 0 && cat < 7) bits |= (uint16_t)(1u << cat);
        } else if (oc == 4) {
            bits |= (uint16_t)(1u << 7); // worn ring
        } else if (oc == 5) {
            bits |= (uint16_t)(1u << 8); // worn amulet
        }
    }
    return bits;
}

// Bounded 0..100 readiness-gated NetHack mastery score (100 = ascension).
// Couples depth & XL via m = min(d, x) so neither naked stair-rushing nor
// shallow gold/spawn farming can game the objective.
static float nethack_mastery(const Nethack* e, int how) {
    if (how == NH_SCH_ASCENDED) return 100.0f;

    const Stats* s = &e->stats;
    float d = nh_unit((s->max_depth - 1) / 24.0f);
    float x = nh_unit((s->max_xp - 1) / 14.0f);
    float a = nh_unit((5 - s->min_ac) / 15.0f);
    float g = nh_unit((s->max_depth - 25) / 25.0f);
    float m = fminf(d, x);

    unsigned b = (unsigned)e->special_seen;
    // Branch points require real depth progress — ZERO arrival cheese on M1 or S1.
    float B = 1.0f * (float)!!(s->floors_bits[2] & ~1ULL)           // Mines M2+ (cleared M1)
            + 2.0f * (float)!!(b & 64u)                             // Minetown
            + 2.0f * (float)!!(s->floors_bits[4] & ~(1ULL << 3))    // Sokoban S2+ (cleared S1)
            + 2.0f * (float)(__builtin_popcountll(s->floors_bits[4]) >= 4) // all 4 Soko floors
            + 2.0f * (float)!!(b & 1u)                              // Medusa
            + 3.0f * (float)!!(b & 2u)                              // Castle
            + 3.0f * (float)!!(b & (16u | 32u));                    // Valley or Gehennom

    return 5.0f * d + 35.0f * m + 15.0f * d * x + 10.0f * m * a + m * B + 10.0f * g * x;
}

static void nethack_add_log(Nethack* env, int how) { // how: nle how_done, -1 = truncated
    for (int v = 0; v < NETHACK_NUM_ACTIONS; v++)
        env->log.verb_uses[v] += (float)env->stats.verb_uses[v];
    // perf is normalized depth progress (Gehennom ~50); score stays raw BL_SCORE.
    env->log.perf += (float)env->stats.max_depth / 50.0f;
    env->log.score += (float)env->prev_score;
    env->log.valid_moves += (float)env->stats.valid_moves;
    env->log.illegal_actions += (float)env->stats.illegal_actions;
    env->log.new_tiles += (float)env->stats.new_tiles;
    env->log.max_depth += (float)env->stats.max_depth;
    env->log.balrog_progress += nethack_balrog_progress(
        env->stats.max_depth, env->stats.max_xp, how);
    env->log.mastery += nethack_mastery(env, how);
    env->log.floors += (float)env->stats.floors;
    env->log.depth_5 += env->stats.max_depth >= 5 ? 1.0f : 0.0f;
    env->log.depth_10 += env->stats.max_depth >= 10 ? 1.0f : 0.0f;
    env->log.depth_15 += env->stats.max_depth >= 15 ? 1.0f : 0.0f;
    env->log.mines_depth += (float)__builtin_popcountll(env->stats.floors_bits[2]);
    env->log.sokoban_depth += (float)__builtin_popcountll(env->stats.floors_bits[4]);
    env->log.enhances += (float)env->stats.enhances;
    env->log.floor_eats += (float)env->stats.floor_eats;
    env->log.reads_scroll += (float)env->stats.reads_scroll;
    env->log.reads_book += (float)env->stats.reads_book;
    env->log.sells += (float)env->stats.sells;
    env->log.buys += (float)env->stats.buys;
    env->log.role_ix += (float)env->role_idx;
    env->log.discoveries += (float)(nle_discoveries(env->ctx) - env->disc0);
    env->log.intrinsics += (float)__builtin_popcount((unsigned)(env->paid.intr_bits & ~env->paid.intr0_bits));
    env->log.surv_saves += (float)env->paid.surv_saves;
    env->log.gear_slots += (float)__builtin_popcount((unsigned)(env->paid.gear_bits & ~env->paid.gear0_bits));
    env->log.min_ac += (float)env->stats.min_ac;
    env->log.burdened_frac += env->stats.length > 0
        ? (float)env->stats.burdened_steps / (float)env->stats.length : 0.0f;
    env->log.game_time += (float)env->prev_time;
    env->log.max_xp_level += (float)env->stats.max_xp;
    env->log.gold += (float)(env->stats.last_gold - env->start_gold);
    env->log.exp_points += (float)env->stats.last_exp;
    env->log.episode_return += env->stats.ret;
    env->log.episode_length += env->stats.length;
    if (how == -1) env->log.truncated += 1.0f;
    else if (how == 0) env->log.death_combat += 1.0f;
    else if (how == 3) env->log.death_starved += 1.0f;
    else env->log.death_other += 1.0f;
    if (how >= 0 && env->stats.last_hunger >= NETHACK_HUNGER_WEAK)
        env->log.death_weak += 1.0f;
    if (how == 0)
        env->log.death_mon_level += (float)env->internal[NETHACK_INTERNAL_KILLER_MLEV];
    if (how >= 0) env->log.death_ac += (float)env->stats.last_ac;
    if (g_nh) {
        env->log.school_share += (float)__atomic_load_n(&g_nh->step_share_q, __ATOMIC_RELAXED) * 1e-6f;
        env->log.school_target += (float)__atomic_load_n(&g_nh->target_q, __ATOMIC_RELAXED) * 1e-6f;
        env->log.school_mass += (float)__atomic_load_n(&g_nh->mass_q, __ATOMIC_RELAXED) * 1e-6f;
        env->log.school_pred_n += (float)__atomic_load_n(&g_nh->pred_n_atomic, __ATOMIC_RELAXED);
        env->log.school_pred_back += (float)__atomic_load_n(&g_nh->pred_backsteps, __ATOMIC_RELAXED);
    }
    env->log.n += 1.0f;

}

static void nethack_start_game(Nethack* env) {
    if (env->ctx != NULL) {
        nle_end(env->ctx);
        env->ctx = NULL;
    }

    nethack_bind_obs(env);
    env->obs.how_done = -2; // only really_done() sets it

    // engine-random character per reset; identity read back after start.
    // Demo NH_ROLE sets nethack_options_override; keep it across deaths.
    if (nethack_options_override) {
        snprintf(env->settings.options, sizeof(env->settings.options), "@%s",
                 nethack_rc_path(nethack_options_override));
    } else if (env->multi_role != 0.0f) {
        char rcp[512];
        snprintf(env->settings.options, sizeof(env->settings.options), "@%s",
                 nethack_rc_path_opts(rcp, sizeof(rcp),
                     "name:Agent,role:random,race:random,gender:random,"
                     "align:random," NETHACK_OPTIONS_TAIL "!status_updates"));
    } else if (env->role_valkyrie != 0.0f) {
        char rcp[512];
        snprintf(env->settings.options, sizeof(env->settings.options), "@%s",
                 nethack_rc_path_opts(rcp, sizeof(rcp),
                     "name:Agent,role:Val,race:dwa,gender:fem,"
                     "align:law," NETHACK_OPTIONS_TAIL "!status_updates"));
    }
    env->settings.initial_seeds.seeds[0] = env->seed;
    env->settings.initial_seeds.seeds[1] = env->seed ^ 0x9E3779B97F4A7C15UL;
    env->settings.initial_seeds.use_init_seeds = true;
    env->settings.time_seed = env->seed;
    env->settings.time_seed_is_set = true;
    env->ctx = nle_start(&env->obs, NULL, &env->settings);

    nethack_drain_prompts(env);
    nle_obs_refresh(env->ctx, &env->obs); // full fill: prev_* seeds read blstats
    if (nethack_msg_tap) nethack_msg_tap(env); // welcome arrives pre-step

    env->prev_score = 0;
    env->prev_exp = env->blstats[NLE_BL_EXP];
    env->start_gold = env->blstats[NLE_BL_GOLD];
    env->prev_gold = 0; // clamped net gold
    env->prev_depth = (int)env->blstats[NLE_BL_DEPTH];
    env->prev_time = env->blstats[NLE_BL_TIME];
    env->prev_action = -1;
    short scratch[2 * NETHACK_PATH_MAX]; // discard boot-walk residue
    nle_path_drain(env->ctx, scratch, NETHACK_PATH_MAX);
    env->prev_floor = (unsigned)(env->blstats[NLE_BL_DNUM] << 8 | env->blstats[NLE_BL_DLEVEL]);
    env->engid_tested = 0;
    env->enh_ready = 0;
    env->cant_hold = 0; env->cant_hold_t = 0;
    env->zt_n = 0; env->prev_dir = -1;
    memset(&env->paid, 0, sizeof(env->paid));
    memset(&env->stats, 0, sizeof(env->stats));
    memset(env->obj_mem, 0, sizeof(env->obj_mem));
    env->terr_floor = 0xFFFFFFFFu;
    env->stats.max_depth = env->prev_depth;
    env->stats.max_xp = (int)env->blstats[NLE_BL_XP];
    env->stats.min_ac = (int)env->blstats[NLE_BL_AC];
    env->stats.last_ac = (int)env->blstats[NLE_BL_AC];
    env->stats.last_hp = (int)env->blstats[NLE_BL_HP];
    env->stats.last_hpmax = (int)env->blstats[NLE_BL_HPMAX];
    env->stats.last_hunger = (int)env->blstats[NLE_BL_HUNGER];
    env->disc0 = nle_discoveries(env->ctx);
    env->paid.disc = env->disc0;
    env->paid.gear0_bits = nethack_worn_gear_bits(env);
    env->paid.gear_bits = env->paid.gear0_bits;
    env->paid.intr0_bits = (uint16_t)(nle_intrinsics(env->ctx) & 0xFF);
    env->paid.intr_bits = env->paid.intr0_bits;
    env->paid.surv_saves = 0;
    env->paid.last_save_t = -1000;
    env->special_seen = ph_special_level((ph_game*)env->ctx);
}

void puf_reset(Nethack* env) {
    env->pending_reset = 1;
}

// reward

static void nethack_update_stats(Nethack* env) {
    if (env->blstats[NLE_BL_CAP] > 0) env->stats.burdened_steps++;
    env->stats.last_hunger = (int)env->blstats[NLE_BL_HUNGER];
    env->prev_score = env->blstats[NLE_BL_SCORE];
    env->prev_time = env->blstats[NLE_BL_TIME];
    env->prev_depth = (int)env->blstats[NLE_BL_DEPTH];
}

// First-visit scout claim, keyed by (dnum, dlevel): a tile pays once per
// episode, so revisiting cannot farm it.
static float nethack_tile_claim(Nethack* env, long dn, long dl, long px, long py) {
    if (px < 0 || px >= NH_COLS || py < 0 || py >= NH_ROWS) return 0.0f;
    if (dn < 0 || dn > 15 || dl < 1 || dl > 64) return 0.0f;
    unsigned short key = (unsigned short)(dn << 8 | dl);
    int d = -1;
    for (int i = 0; i < env->stats.n_visited_floors; i++) {
        if (env->stats.visited_key[i] != key) continue;
        d = i;
        break;
    }
    if (d < 0) {
        if (env->stats.n_visited_floors >= NETHACK_MAX_DEPTH) return 0.0f;
        d = env->stats.n_visited_floors++;
        env->stats.visited_key[d] = key;
    }
    int idx = (int)py * NH_COLS + (int)px;
    if (env->stats.visited[d][idx]) return 0.0f;
    env->stats.visited[d][idx] = 1;
    return 1.0f;
}

static float nethack_reward(Nethack* env) {
    // death payout
    if (env->obs.done) return env->obs.how_done == NH_SCH_ASCENDED ? 0 : env->death_penalty;
    long score_before = env->prev_score; // update_stats overwrites prev_score below
    long time_before = env->prev_time;
    int hp_before = env->stats.last_hp;
    int hpmax_before = env->stats.last_hpmax;
    int hunger_before = env->stats.last_hunger;
    nethack_update_stats(env);

    int depth = (int)env->blstats[NLE_BL_DEPTH];

    // term order is the record run's summation order: exp gold descent xp
    // scout ac. Float adds are order-sensitive; reordering breaks bit repro.
    float r = 0.0f;

    // exp, gains only
    long exp = env->blstats[NLE_BL_EXP];
    exp = exp < env->prev_exp ? env->prev_exp : exp > 320 ? 320 : exp; // high-water through XL6
    if (exp > env->prev_exp)
        r += env->exp_coef * (float)(exp - env->prev_exp);
    env->prev_exp = exp;

    // gold, net of start
    long g = env->blstats[NLE_BL_GOLD] - env->start_gold;
    if (g < 0) g = 0;
    r += env->gold_coef * (float)(g - env->prev_gold);
    env->prev_gold = g;

    int ready = nh_school_ready(depth, env->blstats[NLE_BL_XP]);
    int sp = ph_special_level((ph_game*)env->ctx);
    long dn = env->blstats[NLE_BL_DNUM], dl = env->blstats[NLE_BL_DLEVEL];
    if (dn >= 0 && dn < 16 && dl >= 1 && dl <= 64) {
        unsigned long long fb = 1ULL << (dl - 1);
        if (!(env->stats.floors_bits[dn] & fb)) {
            env->stats.floors_bits[dn] |= fb;
            env->stats.floors++;
        }
        uint64_t paid = env->paid.floors[dn];
        if (!(paid & fb) && (ready || dn == NH_DNUM_SOKOBAN)) {
            env->paid.floors[dn] |= fb;
            if (dn == NH_DNUM_SOKOBAN) r += (4 - dl) * env->special_coef;
            else if (dn == NH_DNUM_MINES)
                r += (dl == 2 || dl == 5 ? 1 : (sp & 64) || dl >= 6 ? 2 : 0) * env->special_coef;
            else if (depth > 1) r += env->floor_coef + (dn == NH_DNUM_MAIN && fb > paid ? env->descent_coef : 0);
        }
    }

    r += 0.15f * env->ctx->soko_fills;
    if (env->paid.solved != 15 && (env->paid.solved |= env->ctx->soko_solved) == 15)
        r += 4 * env->special_coef;
    if (depth > env->stats.max_depth) {
        env->stats.max_depth = depth;
    }

    // xp level, max only
    int xp = (int)env->blstats[NLE_BL_XP];
    if (xp > env->stats.max_xp) {
        r += env->xp_coef * (float)(xp - env->stats.max_xp);
        env->stats.max_xp = xp;
    }

    // in-game score delta (the eval metric itself); coef 0 adds exactly 0.0f
    r += env->score_coef * (float)(env->blstats[NLE_BL_SCORE] - score_before);

    // scout: pay every tile walked this step; a rush resolves many moves in
    // one nle_step, so drain the engine's path rather than crediting only
    // where the hero stopped. A mid-step level change (trapdoor, hole)
    // leaves path coords from the old floor -- skip those.
    unsigned floor = (unsigned)(dn << 8 | dl);
    short path[2 * NETHACK_PATH_MAX];
    int n = nle_path_drain(env->ctx, path, NETHACK_PATH_MAX);
    if (floor != env->prev_floor) n = 0;

    float fresh = 0.0f;
    int touched = 0;
    for (int i = 0; i < n; i++) {
        float c = nethack_tile_claim(env, dn, dl, path[2 * i], path[2 * i + 1]);
        fresh += c;
        touched += (c > 0.0f);
    }
    // no usable path: non-move verbs or never left the tile
    if (!n) {
        float c = nethack_tile_claim(env, dn, dl,
                      env->blstats[NLE_BL_X], env->blstats[NLE_BL_Y]);
        fresh += c;
        touched += (c > 0.0f);
    }

    if (fresh > 0.0f) {
        if ((ready || dn == NH_DNUM_SOKOBAN) && floor == env->prev_floor) r += env->scout_coef * fresh;
        env->stats.new_tiles += touched;
    }

    env->prev_floor = floor;
    long ac = env->blstats[NLE_BL_AC];
    env->stats.last_ac = (int)ac;
    if ((int)ac < env->stats.min_ac) {
        if (env->ac_coef > 0.0f && (int)ac >= -20) {
            int delta = env->stats.min_ac - (int)ac;
            r += env->ac_coef * (float)delta;
        }
        env->stats.min_ac = (int)ac;
    }
    if (!env->obs.done) {
        int fresh_sp = ready ? sp & ~env->special_seen & ~(4 | 8 | 64) : 0;
        env->special_seen |= sp;
        if (fresh_sp && env->special_coef > 0.0f) {
            r += env->special_coef * (float)__builtin_popcount((unsigned)fresh_sp);
        }
        // Craftax-style monotonic gear-slot coverage milestones (armor slots + ring/amulet)
        uint16_t now_gear = nethack_worn_gear_bits(env);
        uint16_t new_gear = (uint16_t)(now_gear & ~env->paid.gear_bits);
        if (new_gear) {
            env->paid.gear_bits |= new_gear;
            if (ready && env->gear_coef > 0.0f)
                r += env->gear_coef * (float)__builtin_popcount((unsigned)new_gear);
        }
        // Craftax-style monotonic item discovery milestones (capped at +25/ep)
        if (env->disc_coef > 0.0f && ready) {
            int dnow = nle_discoveries(env->ctx);
            int dcap = env->disc0 + 25;
            if (dnow > dcap) dnow = dcap;
            if (dnow > env->paid.disc) {
                r += env->disc_coef * (float)(dnow - env->paid.disc);
                env->paid.disc = dnow;
            }
        }
        // Craftax-style permanent survival intrinsics + capped emergency heal/pray saves
        uint16_t now_intr = (uint16_t)(nle_intrinsics(env->ctx) & 0xFF);
        uint16_t new_intr = (uint16_t)(now_intr & ~env->paid.intr_bits);
        if (new_intr) {
            env->paid.intr_bits |= new_intr;
            if (ready && env->surv_coef > 0.0f)
                r += env->surv_coef * (float)__builtin_popcount((unsigned)new_intr);
        }
        if (env->surv_coef > 0.0f && ready && env->stats.max_depth >= 3
            && env->paid.surv_saves < 3 && env->prev_time > time_before
            && env->prev_time - env->paid.last_save_t >= 150) {
            int v = env->prev_action;
            if (v == NETHACK_ACT_PRAY || v == NETHACK_ACT_QUAFF || v == NETHACK_ACT_CAST) {
                int hp_now = (int)env->blstats[NLE_BL_HP];
                int hng_now = (int)env->blstats[NLE_BL_HUNGER];
                int min_gain = (hpmax_before * 3) / 10;
                if (min_gain < 6) min_gain = 6;
                int hp_save = hp_before > 0 && hpmax_before > 0
                    && hp_before * 10 <= hpmax_before * 3
                    && (hp_now - hp_before) >= min_gain;
                int hng_save = (v == NETHACK_ACT_PRAY)
                    && hunger_before >= NETHACK_HUNGER_WEAK
                    && hng_now < NETHACK_HUNGER_WEAK;
                if (hp_save || hng_save) {
                    r += env->surv_coef;
                    env->paid.surv_saves++;
                    env->paid.last_save_t = env->prev_time;
                }
            }
        }
    }
    if (!env->obs.done) { // death-step blstats are torn down
        env->stats.last_gold = env->blstats[NLE_BL_GOLD];
        env->stats.last_exp = env->blstats[NLE_BL_EXP];
        env->stats.last_xlvl = (int)env->blstats[NLE_BL_XP];
        env->stats.last_hp = (int)env->blstats[NLE_BL_HP];
        env->stats.last_hpmax = (int)env->blstats[NLE_BL_HPMAX];
        env->stats.last_depth = (int)env->blstats[NLE_BL_DEPTH];
    }

    return r;
}

// A fresh observation selects the thread-local engine context for nle_at_command.
static int nethack_burst_ready(Nethack* env) {
    return !env->obs.done && env->obs.in_normal_game && nle_at_command()
        && !env->misc[NETHACK_MISC_YN] && !env->misc[NETHACK_MISC_GETLIN]
        && !env->misc[NETHACK_MISC_XWAIT] && !nethack_msg_is_prompt(env)
        && !(env->internal[6] & 4) && env->blstats[NLE_BL_HP] > 0;
}

static int nethack_burst(Nethack* env) {
    unsigned rng = (unsigned)(env->seed ^ (env->seed >> 32) ^ env->pool_pred_ver);
    int steps = 1 + rand_r(&rng) % env->pool_burst;
    long* bl = env->blstats;
    long depth = bl[NLE_BL_DEPTH], branch = bl[NLE_BL_DNUM], level = bl[NLE_BL_DLEVEL];
    if (!nethack_burst_ready(env)) {
        return 0;
    }
    for (int i = 0; i < steps; i++) {
        int moves[NETHACK_NUM_DIRS], n = 0;
        int door = nle_terrain_underfoot(env->ctx) - NETHACK_GLYPH_CMAP_OFF;
        for (int d = 0; d < NETHACK_NUM_DIRS; d++) {
            int x = bl[NLE_BL_X] + NETHACK_DIR_DX[d], y = bl[NLE_BL_Y] + NETHACK_DIR_DY[d];
            if ((unsigned)x >= NH_COLS || (unsigned)y >= NH_ROWS) {
                continue;
            }
            // Only unoccupied floor, corridors and open doors. No diagonal door moves.
            int tile = env->glyphs[y * NH_COLS + x] - NETHACK_GLYPH_CMAP_OFF;
            int open = tile >= 12 && tile <= 14;
            if (d >= 4 && (open || (door >= 12 && door <= 14))) {
                continue;
            }
            if (open || (tile >= 19 && tile <= 22)) {
                moves[n++] = d;
            }
        }
        if (!n) {
            return 0;
        }
        int d = moves[rand_r(&rng) % n];
        int x = bl[NLE_BL_X] + NETHACK_DIR_DX[d], y = bl[NLE_BL_Y] + NETHACK_DIR_DY[d];
        nethack_send_key(env, NETHACK_DIR_KEYS[d]);
        if (env->obs.done || !nle_obs_refresh(env->ctx, &env->obs)
            || !nethack_burst_ready(env) || bl[NLE_BL_DEPTH] != depth
            || bl[NLE_BL_DNUM] != branch || bl[NLE_BL_DLEVEL] != level
            || bl[NLE_BL_X] != x || bl[NLE_BL_Y] != y) {
            return 0;
        }
        // Consume path, counters and high-water marks without paying any reward.
        nethack_reward(env);
        nethack_tile_claim(env, branch, level, x, y);
    }
    return 1;
}

static void nethack_do_reset(Nethack* env) {
    if (env->in_practice) {
        nh_pool_release(env);
    }
    nh_traj_clear(env);
    env->pool_bursted = 0;
    env->pool_pending = 0;
    env->seed = env->seed * 6364136223846793005UL + 1442695040888963407UL;
    NH_AUDIT_ON_SEED(env);
    nethack_start_game(env);

    NhSnap* chosen = env->slots ? nh_pool_claim(env) : NULL;
    if (chosen) {
        int want_burst = (g_nh->burst > 0 && (env->pool_pred >= 0 || env->pool_bucket >= 0))
            ? (g_nh->burst_adaptive ? (nh_rng_f32(&env->rng) < env->burst_prob) : (rand_r(&env->rng) & 1))
            : 0;
        for (;;) {
            ph_game* game = (ph_game*)env->ctx;
            if (ph_ckpt_load(game, chosen->buf, chosen->len)) {
                nh_pool_release(env);
                nethack_start_game(env);
                break;
            }
            if ((env->seed >> 40) * (1.0 / 16777216.0) < env->pool_reseed_prob) {
                unsigned long seed = env->seed ^ 0xA24BAED4963EE407ULL;
                ph_set_seed(game, seed, seed ^ 0x9E3779B97F4A7C15ULL, 0, seed);
            }
            nle_obs_refresh(env->ctx, &env->obs);
            long* bl = env->blstats;
            env->prev_score = chosen->prev_score;
            env->prev_exp = chosen->prev_exp;
            env->prev_gold = chosen->prev_gold;
            env->start_gold = chosen->start_gold;
            env->prev_depth = (int)bl[NLE_BL_DEPTH];
            env->prev_time = bl[NLE_BL_TIME];
            env->prev_floor = (unsigned)(bl[NLE_BL_DNUM] << 8 | bl[NLE_BL_DLEVEL]);
            env->stats.max_depth = chosen->max_depth;
            env->stats.max_xp = chosen->max_xp;
            env->stats.min_ac = chosen->min_ac;
            env->stats.floors = chosen->floors;
            env->stats.last_ac = (int)bl[NLE_BL_AC];
            env->stats.last_hp = (int)bl[NLE_BL_HP];
            env->stats.last_hpmax = (int)bl[NLE_BL_HPMAX];
            env->stats.last_hunger = (int)bl[NLE_BL_HUNGER];
            env->paid = chosen->paid;
            env->special_seen = chosen->special_seen;
            env->disc0 = chosen->disc0;
            env->stats.buys = chosen->buys;
            env->stats.enhances = chosen->enhances;
            env->milestones_mask = chosen->milestones_mask;
            memcpy(env->stats.floors_bits, chosen->floors_bits, sizeof(env->stats.floors_bits));
            memcpy(env->school_floors_bits, chosen->school_floors_bits, sizeof(env->school_floors_bits));
            env->school_floors = chosen->school_floors;
            env->school_special_seen = chosen->school_special_seen;
            env->school_stages_seen = chosen->school_stages_seen;
            env->last_ready_stage = chosen->last_ready_stage;
            env->school_quarantined = 0;
            // Full wrapper decision/mask/object memory state restoration (P1.4)
            env->engid_tested = chosen->engid_tested;
            env->prev_action = chosen->prev_action;
            env->prev_dir = chosen->prev_dir;
            env->enh_ready = chosen->enh_ready;
            env->cant_hold = chosen->cant_hold;
            env->cant_hold_t = chosen->cant_hold_t;
            env->zt_n = chosen->zt_n;
            if (chosen->zt_n > 0) {
                memcpy(env->zt_verb, chosen->zt_verb, (size_t)chosen->zt_n * sizeof(int));
                memcpy(env->zt_slot, chosen->zt_slot, (size_t)chosen->zt_n * sizeof(int));
                memcpy(env->zt_dir, chosen->zt_dir, (size_t)chosen->zt_n * sizeof(int));
                memcpy(env->zt_cnt, chosen->zt_cnt, (size_t)chosen->zt_n * sizeof(int));
                env->zt_x = chosen->zt_x;
                env->zt_y = chosen->zt_y;
                env->zt_d = chosen->zt_d;
                env->zt_t = chosen->zt_t;
            }
            memcpy(env->obj_mem, chosen->obj_mem, sizeof(env->obj_mem));
            env->terr_floor = chosen->terr_floor;
            // Restore bit-packed visited-tile ledger for ALL visited floors (P1.1)
            env->stats.n_visited_floors = chosen->n_visited_floors;
            if (chosen->n_visited_floors > 0) {
                memcpy(env->stats.visited_key, chosen->visited_keys,
                    (size_t)chosen->n_visited_floors * sizeof(unsigned short));
                for (int f = 0; f < chosen->n_visited_floors; f++) {
                    const uint8_t* src = chosen->visited_bits + (size_t)f * NH_GRID_BYTES;
                    unsigned char* dst = env->stats.visited[f];
                    for (int i = 0; i < NH_GRID; i++) {
                        dst[i] = (unsigned char)((src[i >> 3] >> (i & 7)) & 1u);
                    }
                }
            }
            short path[2 * NETHACK_PATH_MAX];
            nle_path_drain(env->ctx, path, NETHACK_PATH_MAX);
            if (!want_burst) {
                break;
            }
            if (nethack_burst(env)) {
                env->pool_bursted = 1;
                break;
            }
            // A dead game or pending prompt cannot accept ph_ckpt_load; reload clean.
            want_burst = 0;
            nethack_start_game(env);
        }
        nh_snap_release(chosen);
    }

    int role, race, gender, align;
    nle_identity(env->ctx, &role, &race, &gender, &align);
    env->role_idx = (unsigned)role < 13 ? role : 0;
    env->race_idx = (unsigned)race < 5 ? race : 0;
    env->gend_idx = gender == 1;
    if (!env->in_practice) {
        env->disc0 = nle_discoveries(env->ctx);
        memset(env->school_floors_bits, 0, sizeof(env->school_floors_bits));
        int dn0 = (int)(env->prev_floor >> 8);
        int dl0 = (int)(env->prev_floor & 0xFF);
        if (dn0 >= 0 && dn0 < 16 && dl0 >= 1 && dl0 <= 64) {
            env->school_floors_bits[dn0] = 1ULL << (dl0 - 1);
            env->school_floors = 1;
        } else {
            env->school_floors = 0;
        }
        env->school_special_seen = env->special_seen;
        env->school_quarantined = 0;
        int st0 = nh_sch_stage_of(dn0, dl0);
        env->last_ready_stage = st0;
        env->school_stages_seen = 1u << st0;
        env->milestones_mask = nh_milestones_mask(env, 0);
    }
    if (env->slots) {
        env->cur_stage = nh_sch_stage_of((int)(env->prev_floor >> 8), (int)(env->prev_floor & 0xFF));
        env->stage_steps = 0;
        env->ep_decisions = 0;
        env->pool_clock = 0;
        if (env->in_practice) {
            env->pool_stage0 = env->cur_stage;
            env->pool_start_school_floors = env->school_floors;
            env->pool_start_school_special = env->school_special_seen;
            env->pool_start_stages_seen = env->school_stages_seen;
            env->pool_pending = 1;
            env->pool_steps = 0;
            env->pool_limit = g_nh->max_steps;
        } else {
            nh_traj_reset(env);
        }
    }
    env->stall_ctr = 0;
    nethack_pack_obs(env);
    NH_AUDIT_ON_RESET(env);
}

// stepping

static void nethack_execute(Nethack* env, int verb, int slot, int dirkey, int* bad_pick) {
    Stats* st = &env->stats;
    switch (verb) {
    case NETHACK_ACT_MOVE:
        nethack_send_key(env, dirkey);
        break;
    case NETHACK_ACT_RUN:
        st->verb_uses[verb]++;
        nethack_send_key(env, dirkey - 32); // uppercase = run
        break;
    case NETHACK_ACT_DOWN:
        nethack_send_key(env, '>');
        break;
    case NETHACK_ACT_UP:
        nethack_send_key(env, '<');
        break;
    case NETHACK_ACT_KICK:
        nethack_send_key(env, 4); // ^D
        nethack_answer_direction(env, dirkey);
        break;
    case NETHACK_ACT_SEARCH:
        st->verb_uses[verb]++;
        nethack_send_key(env, 's');
        break;
    case NETHACK_ACT_ELBERETH:
        st->verb_uses[verb]++;
        nethack_do_elbereth(env);
        break;
    case NETHACK_ACT_SEARCH20:
        st->verb_uses[verb]++;
        nethack_send_key(env, '2');
        nethack_send_key(env, '0');
        nethack_send_key(env, 's');
        break;
    case NETHACK_ACT_PICKUP: {
        int purchase = nle_shop_price(env->ctx) > 0; // 0 = own/no-charge pile, nothing to pay
        st->verb_uses[verb]++;
        nethack_send_key(env, ',');
        nethack_answer_menu(env);
        // shop pickup bills you; settle it now (the mask guarantees we can)
        if (purchase && !env->obs.done) {
            nethack_send_key(env, 'p');
            st->buys++;
        }
        break;
    }
    case NETHACK_ACT_PRAY:
        st->verb_uses[verb]++;
        nethack_send_key(env, 0x80 | 'p');
        break;
    case NETHACK_ACT_WEAR:
        nethack_wear_takeoff_conflict(env, slot);
        nethack_item_use(env, 'W', "want to wear", NULL, slot, &st->verb_uses[verb], bad_pick);
        break;
    case NETHACK_ACT_EAT:
        nethack_item_use(env, 'e', "want to eat", "eat it", slot, &st->verb_uses[verb], bad_pick);
        break;
    case NETHACK_ACT_QUAFF:
        nethack_item_use(env, 'q', "want to drink", "rink from the", slot, &st->verb_uses[verb], bad_pick);
        break;
    case NETHACK_ACT_THROW:
        if (nethack_item_use(env, 't', "want to throw", NULL, slot, &st->verb_uses[verb], bad_pick))
            nethack_answer_direction(env, dirkey);
        break;
    case NETHACK_ACT_ZAP:
        if (nethack_item_use(env, 'z', "want to zap", NULL, slot, &st->verb_uses[verb], bad_pick))
            nethack_answer_direction(env, dirkey);
        break;
    case NETHACK_ACT_TAKEOFF:
        nethack_item_use(env, 'T', "take off", NULL, slot, &st->verb_uses[verb], bad_pick);
        break;
    case NETHACK_ACT_PUTON:
        nethack_item_use(env, 'P', "put on", NULL, slot, &st->verb_uses[verb], bad_pick);
        break;
    case NETHACK_ACT_REMOVE:
        nethack_item_use(env, 'R', "remove", NULL, slot, &st->verb_uses[verb], bad_pick);
        break;
    case NETHACK_ACT_WIELD:
        nethack_verb_wield(env, slot, bad_pick);
        break;
    case NETHACK_ACT_APPLY:
        if (nethack_item_use(env, 'a', "apply", NULL, slot, &st->verb_uses[verb], bad_pick)) {
            // diggers dig down
            int otyp = env->inv_glyphs[slot] - NH_GLYPH_OBJ_OFF;
            nethack_answer_direction(env,
                (otyp == 234 /* PICK_AXE */ || otyp == 50 /* MATTOCK */) ? '>' : dirkey);
        }
        break;
    case NETHACK_ACT_READ: {
        int oc = env->inv_oclasses[slot];
        if (nethack_item_use(env, 'r', "read", NULL, slot, &st->verb_uses[verb], bad_pick)) {
            if (oc == 9) st->reads_scroll++;
            else if (oc == 10) st->reads_book++;
            nethack_answer_menu(env);
        }
        break;
    }
    case NETHACK_ACT_ALTAR_ID: {
        // each drop onto an altar flashes the item's curse state (sets bknown),
        // so dump everything still unknown and take it straight back
        st->verb_uses[verb]++;
        for (int i = 0; i < NETHACK_INV_SLOTS && env->inv_letters[i] && !env->obs.done; i++) {
            if (env->inv_oclasses[i] >= NETHACK_NUM_OCLASSES) break;
            if (env->inv_oclasses[i] == 12) continue; // gold: no flash
            const signed char* st8 = &env->inv_state[i * NLE_INV_STATE_FIELDS];
            if (st8[0] != 0 || (st8[5] & 1)) continue;  // BUC known, or worn
            nethack_item_use(env, 'd', "drop", NULL, i, NULL, NULL);
        }
        if (!env->obs.done) {
            nethack_send_key(env, ',');
            nethack_answer_menu(env);
        }
        break;
    }
    case NETHACK_ACT_TIP:
        // M('T') = #tip; the "tip it? [ynq]" prompt auto-commits, spillage
        // lands underfoot for PICKUP. Locked -> "It's locked." (kick first).
        st->verb_uses[verb]++;
        nethack_send_key(env, 0x80 | 'T');
        break;
    case NETHACK_ACT_ENGRAVE_ID:
        st->verb_uses[verb]++;
        nethack_do_engrave_id(env);
        break;
    case NETHACK_ACT_CAST: {
        // Z, then 'a' = first known spell; directional spells then prompt and
        // take the (ZAP-masked) direction, self-spells resolve immediately
        st->verb_uses[verb]++;
        nethack_send_key(env, 'Z');
        // proceed only if the spell chooser menu actually opened (xwait):
        // a zero-turn refusal (unmirrored rejectcasting case) leaves the
        // main prompt, where 'a' would open an apply prompt instead
        if (!env->obs.done && env->misc[NETHACK_MISC_XWAIT]) {
            nethack_send_key(env, 'a' + (slot >= 0 && slot < NETHACK_SPELL_SLOTS ? slot : 0));
            nethack_answer_direction(env, dirkey);
        }
        break;
    }
    case NETHACK_ACT_DROP:
        nethack_item_use(env, 'd', "drop", NULL, slot, &st->verb_uses[verb], bad_pick);
        break;
    }
}

// compute_mask writes through this flat alias of agents[0].action_mask
static void nethack_sync_buffers(Nethack* env) {
    env->action_mask = env->agents[0].action_mask;
    if (!env->glyphs) nethack_bind_glyphs(env);
}

void puf_step(Nethack* env) {
    nethack_sync_buffers(env); // agent pointers are re-dealt between epochs
    if (env->pending_reset) {
        env->pending_reset = 0;
        nethack_do_reset(env);
    }

    int verb = (int)env->agents[0].actions[0];
    int head = NETHACK_VERBS[verb].head;
    int slot = (head >= 0) ? (int)env->agents[0].actions[1 + head] : 0;
    if (verb == NETHACK_ACT_CAST) slot = (int)env->agents[0].actions[19];
    int dh = nethack_dir_head(verb);
    int dirkey = NETHACK_DIR_KEYS[dh >= 0 ? (int)env->agents[0].actions[13 + dh] : 0];

    long time_before = env->blstats[NLE_BL_TIME];
    long hx0 = env->blstats[NLE_BL_X], hy0 = env->blstats[NLE_BL_Y], hd0 = env->blstats[NLE_BL_DEPTH];
    int bad_pick = 0;
    NH_AUDIT_ON_BEFORE_STEP(env, verb, slot, dirkey);
    env->ctx->soko_fills = env->ctx->soko_solved = 0;
    nethack_execute(env, verb, slot, dirkey, &bad_pick);

    env->prev_action = verb;
    env->prev_dir = dh >= 0 ? (int)env->agents[0].actions[13 + dh] : -1;
    nethack_track_cant_hold(env); // before prompt handling blanks the message
    nethack_handle_prompts(env);
    if (!env->obs.done) nle_obs_refresh(env->ctx, &env->obs);
    // zero-time memory: no clock, no move = refused, whatever the message said
    if (!env->obs.done && env->blstats[NLE_BL_TIME] == time_before && env->blstats[NLE_BL_X] == hx0
        && env->blstats[NLE_BL_Y] == hy0 && env->blstats[NLE_BL_DEPTH] == hd0) {
        if (!env->zt_n || !nethack_zt_world_same(env)) { env->zt_n = 0; env->zt_x = hx0; env->zt_y = hy0; env->zt_d = hd0; env->zt_t = time_before; }
        int dup = 0;
        for (int k = 0; k < env->zt_n; k++)
            if (env->zt_verb[k] == verb && env->zt_slot[k] == slot && env->zt_dir[k] == env->prev_dir) { dup = 1; env->zt_cnt[k]++; }
        if (!dup && env->zt_n < 32) { env->zt_verb[env->zt_n] = verb; env->zt_slot[env->zt_n] = slot; env->zt_dir[env->zt_n] = env->prev_dir; env->zt_cnt[env->zt_n] = 1; env->zt_n++; }
    } else env->zt_n = 0;
    nethack_auto_enhance(env);

    if (bad_pick) env->stats.illegal_actions++;
    if (env->blstats[NLE_BL_TIME] > time_before) env->stats.valid_moves++;
    env->stats.length++;

    int prev_stage = env->cur_stage;
    int prev_ready_stage = env->last_ready_stage;
    int prev_dn = (int)(env->prev_floor >> 8);
    int prev_dl = (int)(env->prev_floor & 0xFF);
    int prev_depth_before = env->prev_depth;
    float reward = nethack_reward(env);
    env->agents[0].rewards[0] = reward;
    env->stats.ret += reward;
    NH_AUDIT_ON_LIVE_STEP(env, verb, bad_pick, time_before, reward);

    int step_cap = (env->in_practice && env->pool_max_steps > 0)
                   ? env->pool_max_steps : NETHACK_MAX_EPISODE_STEPS;
    int done = env->obs.done || env->stats.length >= step_cap;
    int won = env->obs.done && env->obs.how_done == NH_SCH_ASCENDED;

    int school_step = (env->slots != NULL);
    int was_practice = env->in_practice;
    env->last_was_practice = (uint8_t)was_practice;
    int normal_source = school_step && !was_practice;
    int cur_stage = env->cur_stage;
    int ready_now = 0;
    uint64_t fresh_miles = 0;
    int is_first_arrival = 0;

    if (school_step) {
        int cur_dn = (int)(env->prev_floor >> 8);
        int cur_dl = (int)(env->prev_floor & 0xFF);
        int cur_depth = env->prev_depth;
        int cur_xp = env->obs.done ? env->stats.last_xlvl : (int)env->blstats[NLE_BL_XP];
        cur_stage = nh_sch_stage_of(cur_dn, cur_dl);
        env->ep_decisions++;
        if (cur_stage != prev_stage) {
            env->stage_steps = 0;
            env->cur_stage = cur_stage;
        } else {
            env->stage_steps++;
        }

        // Suspicious multi-level jump check (Astra R25 B): quarantine episode from archive writes.
        if (!env->obs.done && !env->school_quarantined) {
            int same_branch = (cur_dn == prev_dn);
            if (same_branch && (abs(cur_dl - prev_dl) > 1 || abs(cur_depth - prev_depth_before) > 3)) {
                env->school_quarantined = 1;
                nh_traj_clear(env);
                __atomic_fetch_add(&g_nh->jump_quarantines, 1, __ATOMIC_RELAXED);
            }
        }

        // Readiness gate (Astra R26): XL >= min(12, 1 + (depth - 1) / 2).
        ready_now = (!env->school_quarantined) && nh_school_ready(cur_depth, cur_xp);
        if (!ready_now && !env->school_quarantined && cur_stage != prev_stage) {
            __atomic_fetch_add(&g_nh->ready_rejects, 1, __ATOMIC_RELAXED);
        }

        if (ready_now) {
            if (cur_dn >= 0 && cur_dn < 16 && cur_dl >= 1 && cur_dl <= 64) {
                unsigned long long fb = 1ULL << (cur_dl - 1);
                if (!(env->school_floors_bits[cur_dn] & fb)) {
                    env->school_floors_bits[cur_dn] |= fb;
                    env->school_floors++;
                }
            }
            if (!env->obs.done) {
                env->school_special_seen |= ph_special_level((ph_game*)env->ctx);
            }
            if (normal_source && !done && !won && cur_stage > 0
                    && !(env->school_stages_seen & (1u << cur_stage))) {
                is_first_arrival = 1;
            }
            env->school_stages_seen |= 1u << cur_stage;
            env->last_ready_stage = cur_stage;
        }

        uint64_t now_m = nh_milestones_mask(env, won);
        fresh_miles = now_m & ~env->milestones_mask;
        env->milestones_mask |= now_m;

        if (normal_source) {
            if (fresh_miles && ready_now && !nh_anneal_finished(g_nh)) {
                // At most 1 rarest milestone pred recorded per transition (Astra R25 D).
                int best_m = nh_pick_rarest_milestone(fresh_miles);
                if (best_m >= 0) {
                    int pred_stage = (cur_stage != prev_stage) ? prev_ready_stage : env->last_ready_stage;
                    nh_pred_record(g_nh, env, best_m, pred_stage);
                }
            }
            if (won) {
                __atomic_fetch_add(&g_nh->diag_normal_wins, 1, __ATOMIC_RELAXED);
            }
        } else {
            done = nh_pool_after_step(env, done, won);
        }
    }

    env->agents[0].terminals[0] = done ? 1.0f : 0.0f; // truncation reported as terminal too

    if (done) {
        if (!was_practice) {
            if (school_step) {
                // Charge failure mass to last readiness-qualified categorical stage (Astra R25/R26).
                pthread_mutex_lock(&g_nh->lock);
                nh_observe(&g_nh->live, env->last_ready_stage, env->school_stages_seen, won);
                for (int m = 0; m < NH_NUM_MILESTONES; m++) {
                    float hit = (env->milestones_mask & (1ULL << m)) ? 1.0f : 0.0f;
                    float r = g_nh_mile_ema_q[m] * (1.0f / 1048576.0f);
                    uint32_t next_q = (uint32_t)((0.998f * r + 0.002f * hit) * 1048576.0f + 0.5f);
                    __atomic_store_n(&g_nh_mile_ema_q[m], next_q, __ATOMIC_RELAXED);
                }
                __atomic_fetch_add(&g_nh->normal_eps_seen, 1, __ATOMIC_RELAXED);
                pthread_mutex_unlock(&g_nh->lock);
            }
            nethack_add_log(env, env->obs.done ? env->obs.how_done : -1);
        }
        NH_AUDIT_ON_DONE(env, env->obs.done ? env->obs.how_done : -1);
        // eager same-thread reset: the terminal step returns the fresh obs
#ifdef NH_AUDIT_HOOKS
        if (!env->audit_skip_reset) nethack_do_reset(env);
#else
        nethack_do_reset(env);
#endif
    } else {
        nethack_pack_obs(env);
        if (normal_source && !won && ready_now && !nh_anneal_finished(g_nh)) {
            int crossing = (cur_stage != prev_stage);
            if (crossing && !g_nh->continue_floors) {
                nh_traj_clear(env);
            }
            int want_traj = is_first_arrival
                || (crossing && g_nh->continue_floors)
                || (g_nh->period <= 1)
                || (env->ep_decisions % (uint64_t)g_nh->period == 0);
            uint64_t period = g_nh->period > 0 ? (uint64_t)g_nh->period : 1;
            int want_bkt = (fresh_miles != 0)
                || (env->stage_steps == 32)
                || (++env->pool_clock >= (int)(4 * period));
            if (want_bkt) env->pool_clock = 0;

            NhSnap* snap = (is_first_arrival || want_traj || want_bkt) ? nh_capture(env) : NULL;
            if (snap) {
                if (is_first_arrival) {
                    nh_arr_publish(g_nh, cur_stage, nh_snap_retain(snap));
                }
                if (want_traj || (crossing && !g_nh->continue_floors)) {
                    nh_traj_push_ex(env, nh_snap_retain(snap), 0);
                }
                if (want_bkt) {
                    int bid = nh_sch_bucket_of(env->stage_steps,
                        (int)env->blstats[NLE_BL_HP], (int)env->blstats[NLE_BL_HPMAX],
                        (int)env->blstats[NLE_BL_AC], (int)env->blstats[NLE_BL_HUNGER],
                        (int)env->blstats[NLE_BL_XP]);
                    nh_bucket_publish(g_nh, cur_stage, bid, nh_snap_retain(snap));
                }
                nh_snap_release(snap);
            }
        }
    }
}

void puf_close(Nethack* env) {
    if (env->ctx != NULL) {
        nle_end(env->ctx);
        env->ctx = NULL;
    }
    if (env->in_practice) {
        nh_pool_release(env);
    }
    nh_traj_clear(env);
    if (env->slots) {
        env->slots = NULL;
        nh_school_release_owner();
    }
    if (env->sch_buf) {
        ph_ckpt_free(env->sch_buf);
        env->sch_buf = NULL;
        env->sch_cap = 0;
    }
    nethack_rm_vardir(env->vardir);
    env->vardir[0] = '\0';
}

void puf_render(Nethack* env) {
    if (!nethack_want_chars) { nethack_want_chars = 1; env->obs.chars = env->chars; } // grid fills from the next step
    printf("\x1b[H\x1b[2J");
    for (int r = 0; r < NH_ROWS; r++) {
        for (int c = 0; c < NH_COLS; c++) {
            unsigned char ch = env->chars[r * NH_COLS + c];
            putchar(ch ? ch : ' ');
        }
        putchar('\n');
    }
    printf("HP %ld/%ld  AC %ld  Dlvl %ld  Score %ld  T %ld\n",
           env->blstats[NLE_BL_HP], env->blstats[NLE_BL_HPMAX],
           env->blstats[NLE_BL_AC], env->blstats[NLE_BL_DEPTH],
           env->blstats[NLE_BL_SCORE], env->blstats[NLE_BL_TIME]);
    if (env->n_spells > 0)
        printf("Sp: id%d L%d fail%d%%  x%d\n", env->spell_ids[0],
               env->spell_levs[0], env->spell_fails[0], env->n_spells);
    printf("Msg: %.*s\n", NLE_MESSAGE_SIZE, env->message);
    fflush(stdout);
}

static unsigned char nethack_eval_colors[NH_GRID];

int puf_eval_capture(Env* env, uint8_t* dst, int max_bytes,
        int* w, int* h, int* pixfmt) {
    int total = NLE_TERM_CO * NLE_TERM_LI * 4;
    if (max_bytes < total || !env || !dst) {
        return 0;
    }
    if (!nethack_want_chars || env->obs.chars != env->chars
            || env->obs.colors != nethack_eval_colors) {
        nethack_want_chars = 1;
        env->obs.chars = env->chars;
        env->obs.colors = nethack_eval_colors;
        if (env->ctx && !env->obs.done) {
            nle_obs_refresh(env->ctx, &env->obs);
        }
    }
    memset(dst, 0, (size_t)total);
    for (int c = 0; c < NLE_TERM_CO; c++) {
        unsigned char ch = (c < NLE_MESSAGE_SIZE) ? env->message[c] : 0;
        if (!ch) {
            break;
        }
        int off = c * 4;
        dst[off] = ch;
        dst[off + 1] = 7;
    }
    for (int r = 0; r < NH_ROWS && r + 1 < NLE_TERM_LI; r++) {
        for (int c = 0; c < NH_COLS && c < NLE_TERM_CO; c++) {
            int src = r * NH_COLS + c;
            int off = ((r + 1) * NLE_TERM_CO + c) * 4;
            unsigned char ch = env->chars[src];
            unsigned char col = nethack_eval_colors[src] & 15;
            uint16_t gl = env->glyphs ? (uint16_t)env->glyphs[src] : 0;
            dst[off] = ch ? ch : ' ';
            dst[off + 1] = ch ? (col ? col : 7) : 0;
            dst[off + 2] = (uint8_t)(gl & 0xff);
            dst[off + 3] = (uint8_t)((gl >> 8) & 0xff);
        }
    }
    char stat[NLE_TERM_CO + 1];
    int slen = snprintf(stat, sizeof(stat),
        "HP:%ld(%ld) AC:%ld Dlvl:%ld Au:%ld Xp:%ld/%ld T:%ld Score:%ld",
        env->blstats[NLE_BL_HP], env->blstats[NLE_BL_HPMAX],
        env->blstats[NLE_BL_AC], env->blstats[NLE_BL_DEPTH],
        env->blstats[NLE_BL_GOLD], env->blstats[NLE_BL_XP],
        env->blstats[NLE_BL_EXP], env->blstats[NLE_BL_TIME],
        env->blstats[NLE_BL_SCORE]);
    for (int c = 0; c < slen && c < NLE_TERM_CO; c++) {
        int off = (22 * NLE_TERM_CO + c) * 4;
        dst[off] = (unsigned char)stat[c];
        dst[off + 1] = 7;
    }
    if (env->n_spells > 0) {
        char sp[NLE_TERM_CO + 1];
        int splen = snprintf(sp, sizeof(sp), "Sp: id%d L%d fail%d%% x%d",
            env->spell_ids[0], env->spell_levs[0],
            env->spell_fails[0], env->n_spells);
        for (int c = 0; c < splen && c < NLE_TERM_CO; c++) {
            int off = (23 * NLE_TERM_CO + c) * 4;
            dst[off] = (unsigned char)sp[c];
            dst[off + 1] = 14;
        }
    }
    *w = NLE_TERM_CO;
    *h = NLE_TERM_LI;
    *pixfmt = 3;
    return total;
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    env->agents[0].policy = 0;
    init(env);
    env->gold_coef = dict_get(kwargs, "gold_coef");
    env->score_coef = dict_get(kwargs, "score_coef");
    env->exp_coef = dict_get(kwargs, "exp_coef");
    env->descent_coef = dict_get(kwargs, "descent_coef");
    env->floor_coef = dict_get(kwargs, "floor_coef");
    env->scout_coef = dict_get(kwargs, "scout_coef");
    env->xp_coef = dict_get(kwargs, "xp_coef");
    env->death_penalty = dict_get(kwargs, "death_penalty");
    env->mask_search20 = dict_get(kwargs, "mask_search20");
    env->mask_run = dict_get(kwargs, "mask_run");
    env->multi_role = dict_get(kwargs, "multi_role");
    env->role_valkyrie = dict_get(kwargs, "role_valkyrie");
    env->ac_coef = dict_get(kwargs, "ac_coef");
    env->special_coef = dict_get(kwargs, "special_coef");
    env->gear_coef = (float)nh_kw_opt(kwargs, "gear_coef", 0.0);
    env->disc_coef = (float)nh_kw_opt(kwargs, "disc_coef", 0.0);
    env->surv_coef = (float)nh_kw_opt(kwargs, "surv_coef", 0.0);
    env->pool = (int)nh_kw_opt(kwargs, "pool", 0.0);
    if (env->pool) {
        double share = nh_kw_opt(kwargs, "pool_share", 0.218);
        if (share == 0.0) {
            env->pool = 0;
        } else {
            env->pool_max_steps = (int)nh_kw_opt(kwargs, "pool_max_steps", 0.0);
            env->pool_burst = (int)nh_kw_opt(kwargs, "pool_burst", 0.0);
            env->pool_reseed_prob = (float)nh_kw_opt(kwargs, "pool_reseed_prob", 0.5);
            if (!env->slots) {
                nh_school_attach_standalone(env, kwargs);
            }
        }
    }
}

static __attribute__((unused)) Env* my_vec_init(int* num_envs_out,
        int* env_starts, int* env_counts, Dict* vec_kwargs, Dict* env_kwargs) {
    int total_agents = (int)dict_get(vec_kwargs, "total_agents");
    int num_buffers = (int)dict_get(vec_kwargs, "num_buffers");
    int agents_per_buf = total_agents / num_buffers;
    DictItem* rank = dict_find(vec_kwargs, "rank");
    unsigned first = rank ? (unsigned)rank->value * (unsigned)total_agents : 0u;

    int pool_on = (int)nh_kw_opt(env_kwargs, "pool", 0.0);
    double pool_share = nh_kw_opt(env_kwargs, "pool_share", 0.218);
    bool school = (pool_on == 1) && (pool_share != 0.0);
    if (school) {
        assert(total_agents % num_buffers == 0);
        nh_school_setup(env_kwargs, num_buffers, agents_per_buf);
    }

    Env* envs = (Env*)calloc((size_t)total_agents, sizeof(Env));
    if (!envs) abort();
    int buf = 0, buf_agents = 0;
    env_starts[0] = 0;
    env_counts[0] = 0;
    for (int i = 0; i < total_agents; i++) {
        Env* env = &envs[i];
        env->rng = first + (unsigned)i;
        env->buf_idx = buf;
        if (school) {
            env->slots = &g_nh->slots[buf];
        }
        puf_init(env, env_kwargs);
        buf_agents += env->num_agents;
        env_counts[buf]++;
        if (buf_agents >= agents_per_buf && buf < num_buffers - 1) {
            buf++;
            env_starts[buf] = i + 1;
            env_counts[buf] = 0;
            buf_agents = 0;
        }
    }
    *num_envs_out = total_agents;
    return envs;
}

#define PUF_CPU_POST_STEP(envs, count) nh_post_step((envs), (count))
#define PUF_SET_TRAIN_PROGRESS(frac) nh_set_train_progress((frac))

// Export order: outcomes first (score/depth/reaches/deaths), then action
// stats, then per-step diagnostics. Dict insertion order is what the
// dashboard/CSV see.
void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "max_depth", log->max_depth);
    dict_set(out, "balrog_progress", log->balrog_progress);
    dict_set(out, "mastery", log->mastery);
    dict_set(out, "min_ac", log->min_ac);
    dict_set(out, "depth_5", log->depth_5);
    dict_set(out, "depth_10", log->depth_10);
    dict_set(out, "depth_15", log->depth_15);
    dict_set(out, "mines_depth", log->mines_depth);
    dict_set(out, "sokoban_depth", log->sokoban_depth);
    dict_set(out, "sells", log->sells);
    dict_set(out, "buys", log->buys);
    dict_set(out, "role_ix", log->role_ix);
    dict_set(out, "discoveries", log->discoveries);
    dict_set(out, "death_combat", log->death_combat);
    dict_set(out, "death_weak", log->death_weak);
    dict_set(out, "death_starved", log->death_starved);
    dict_set(out, "death_other", log->death_other);
    dict_set(out, "death_mon_level", log->death_mon_level);
    dict_set(out, "death_ac", log->death_ac);
    for (int v = 0; v < NETHACK_NUM_ACTIONS; v++) {
        if (NETHACK_VERB_STAT[v])
            dict_set(out, NETHACK_VERB_STAT[v], log->verb_uses[v]);
    }
    dict_set(out, "valid_moves", log->valid_moves);
    dict_set(out, "illegal_actions", log->illegal_actions);
    dict_set(out, "new_tiles", log->new_tiles);
    dict_set(out, "enhances", log->enhances);
    dict_set(out, "floor_eats", log->floor_eats);
    dict_set(out, "reads_scroll", log->reads_scroll);
    dict_set(out, "reads_book", log->reads_book);
    dict_set(out, "burdened_frac", log->burdened_frac);
    dict_set(out, "game_time", log->game_time);
    dict_set(out, "max_xp_level", log->max_xp_level);
    dict_set(out, "gold", log->gold);
    dict_set(out, "exp_points", log->exp_points);
    dict_set(out, "floors", log->floors);
    dict_set(out, "truncated", log->truncated);
    dict_set(out, "school_share", log->school_share);
    dict_set(out, "school_target", log->school_target);
    dict_set(out, "school_mass", log->school_mass);
    dict_set(out, "school_pred_n", log->school_pred_n);
    dict_set(out, "school_pred_back", log->school_pred_back);
    dict_set(out, "intrinsics", log->intrinsics);
    dict_set(out, "surv_saves", log->surv_saves);
    dict_set(out, "gear_slots", log->gear_slots);
}

// Per-(verb,head) consumption map for PPO consumed-head gating (weak symbol
// read by src/algo.cu). heads: [0]=verb, [1..12]=slot heads 0..11,
// [13..18]=per-verb dir heads, [19]=spell-slot head (CAST). A head is
// "consumed" iff the sampled verb actually uses it.
#define PUFFER_PROVIDES_HEAD_CONSUME_MAP 1
const signed char* env_head_consume_map(int* n_verbs, int* n_atns) {
    static signed char map[NETHACK_NUM_ACTIONS * NUM_ATNS];
    static int built = 0;
    if (!built) {
        memset(map, 0, sizeof(map));
        for (int v = 0; v < NETHACK_NUM_ACTIONS; v++) {
            signed char* row = map + v * NUM_ATNS;
            row[0] = 1; // verb head: always
            int sh = NETHACK_VERBS[v].head; // slot head 0..11 or -1
            if (sh >= 0) row[1 + sh] = 1;
            int dh = nethack_dir_head(v);
            if (dh >= 0) row[13 + dh] = 1;
            if (v == NETHACK_ACT_CAST) row[19] = 1; // spell-slot head
        }
        built = 1;
    }
    *n_verbs = NETHACK_NUM_ACTIONS;
    *n_atns = NUM_ATNS;
    return map;
}
