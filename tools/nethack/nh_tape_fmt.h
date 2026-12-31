#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

#define NHTAPE_MAGIC 0x5041544Eu /* "NTAP" */
#define NHTAPE_VER   1u
#define NHREC_MAGIC  0x4345524Eu /* "NREC" */
#define NHREC_VER    1u

#define NH_TAPE_HEADS 20
#define NH_REC_ROWS   21
#define NH_REC_COLS   79
#define NH_REC_GRID   (NH_REC_ROWS * NH_REC_COLS)
#define NH_REC_MAX_MSGS 4
#define NH_REC_MSG_LEN  96

static inline uint64_t nh_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t nh_fnv1a_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

static const char* NH_ROLE_SHORT[13] = {
    "Arc", "Bar", "Cav", "Hea", "Kni", "Mon", "Pri",
    "Ran", "Rog", "Sam", "Tou", "Val", "Wiz"
};

static const char* NH_ROLE_FULL[13] = {
    "Archeologist", "Barbarian", "Caveman", "Healer", "Knight", "Monk",
    "Priest", "Ranger", "Rogue", "Samurai", "Tourist", "Valkyrie", "Wizard"
};

static const char* NH_BRANCH_NAME[9] = {
    "Main", "Gehennom", "Mines", "Quest", "Sokoban",
    "Ludios", "Vlad", "Planes", "Other"
};

static const char* NH_VERB_NAME[26] = {
    "MOVE", "RUN", "DOWN", "UP", "KICK", "SEARCH", "ELBERETH", "WEAR",
    "EAT", "QUAFF", "PRAY", "THROW", "ZAP", "SEARCH20", "PICKUP", "TAKEOFF",
    "PUTON", "REMOVE", "WIELD", "APPLY", "READ", "DROP", "ALTAR_ID", "TIP",
    "ENGRAVE_ID", "CAST"
};

static const char* NH_HUNGER_NAME[7] = {
    "Satiated", "Normal", "Hungry", "Weak", "Fainting", "Fainted", "Starved"
};

static inline const char* nh_how_name(int how) {
    switch (how) {
        case -2: return "UNRESOLVED";
        case -1: return "Truncated";
        case 0:  return "Combat/Died";
        case 1:  return "Choked";
        case 2:  return "Poisoned";
        case 3:  return "Starved";
        case 4:  return "Drowned";
        case 5:  return "Burned";
        case 6:  return "Dissolved";
        case 7:  return "Crushed";
        case 8:  return "Stoned";
        case 9:  return "Turned";
        case 10: return "Genocided";
        case 11: return "Panic";
        case 12: return "Tricked";
        case 13: return "Quit";
        case 14: return "Escaped";
        case 15: return "ASCENDED";
        default: return "Other";
    }
}

typedef struct {
    float total;
    float d, x, a, g, m, B;
    float c_explore;   /* 5d */
    float c_ready;     /* 35m */
    float c_dx;        /* 15dx */
    float c_armor;     /* 10ma */
    float c_branch;    /* mB */
    float c_deep;      /* 10gx */
    float c_asc_bonus; /* 100 - ordinary when ascended */
} NhMasteryDecomp;

static inline float nh_clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static inline NhMasteryDecomp nh_compute_mastery_decomp(
        int max_depth, int max_xp, int min_ac,
        unsigned special_seen, int mines_m2, int soko_s2, int soko_floors, int how) {
    NhMasteryDecomp r;
    memset(&r, 0, sizeof(r));
    r.d = nh_clamp01((max_depth - 1) / 24.0f);
    r.x = nh_clamp01((max_xp - 1) / 14.0f);
    r.a = nh_clamp01((5 - min_ac) / 15.0f);
    r.g = nh_clamp01((max_depth - 25) / 25.0f);
    r.m = r.d < r.x ? r.d : r.x;
    r.B = 1.0f * (float)(mines_m2 != 0)
        + 2.0f * (float)!!(special_seen & 64u)
        + 2.0f * (float)(soko_s2 != 0)
        + 2.0f * (float)(soko_floors >= 4)
        + 2.0f * (float)!!(special_seen & 1u)
        + 3.0f * (float)!!(special_seen & 2u)
        + 3.0f * (float)!!(special_seen & (16u | 32u));
    r.c_explore = 5.0f * r.d;
    r.c_ready   = 35.0f * r.m;
    r.c_dx      = 15.0f * r.d * r.x;
    r.c_armor   = 10.0f * r.m * r.a;
    r.c_branch  = r.m * r.B;
    r.c_deep    = 10.0f * r.g * r.x;
    float ord = r.c_explore + r.c_ready + r.c_dx + r.c_armor + r.c_branch + r.c_deep;
    if (how == 15) {
        r.total = 100.0f;
        r.c_asc_bonus = 100.0f - ord;
    } else {
        r.total = ord;
        r.c_asc_bonus = 0.0f;
    }
    return r;
}

/* Deterministic action tape (.nhtape) written by nh_eval_autopsy and replayed by nh_record */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t episode_id;
    uint32_t num_steps;
    uint64_t game_seed;
    uint64_t policy_seed;
    uint64_t final_hash;
    int32_t  multi_role;
    int32_t  role_valkyrie;
    int32_t  mask_search20;
    int32_t  mask_run;
    int32_t  role_idx;
    int32_t  race_idx;
    int32_t  gend_idx;
    int32_t  how_done;
    int32_t  max_depth;
    int32_t  max_xp;
    int32_t  min_ac;
    int32_t  special_seen;
    int32_t  soko_floors;
    int32_t  mines_floors;
    int32_t  final_score;
    int32_t  final_turns;
    float    mastery;
    float    balrog;
    char     killer[96];
    char     label[64];
} NhTapeHeader;

/* Event flags per recorded decision frame */
enum {
    NH_EV_NONE          = 0,
    NH_EV_COMBAT        = 1u << 0,
    NH_EV_KILL          = 1u << 1,
    NH_EV_DAMAGE_BIG    = 1u << 2,
    NH_EV_LOW_HP        = 1u << 3,
    NH_EV_LEVEL_UP      = 1u << 4,
    NH_EV_NEW_FLOOR     = 1u << 5,
    NH_EV_NEW_BRANCH    = 1u << 6,
    NH_EV_SPECIAL       = 1u << 7,
    NH_EV_AC_IMPROVE    = 1u << 8,
    NH_EV_ITEM_ACTION   = 1u << 9,
    NH_EV_DEATH         = 1u << 10,
    NH_EV_ASCEND        = 1u << 11,
};

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t num_frames;
    uint32_t episode_id;
    uint64_t game_seed;
    int32_t  role_idx;
    int32_t  race_idx;
    int32_t  gend_idx;
    int32_t  how_done;
    int32_t  max_depth;
    int32_t  max_xp;
    int32_t  min_ac;
    int32_t  special_seen;
    int32_t  soko_floors;
    int32_t  mines_floors;
    int32_t  final_score;
    int32_t  final_turns;
    float    mastery;
    float    balrog;
    char     killer[96];
    char     label[64];
} NhRecHeader;

typedef struct {
    uint32_t decision;
    uint32_t event_flags;
    int32_t  turn;
    int32_t  verb;
    int32_t  slot;
    int32_t  dirkey;
    int32_t  dnum;
    int32_t  dlevel;
    int32_t  depth;
    int32_t  hp;
    int32_t  hpmax;
    int32_t  ene;
    int32_t  enemax;
    int32_t  ac;
    int32_t  xl;
    int32_t  exp;
    int32_t  gold;
    int32_t  score;
    int32_t  hunger;
    int32_t  burden;
    int32_t  hero_x;
    int32_t  hero_y;
    int32_t  special_seen;
    int32_t  soko_floors;
    int32_t  mines_floors;
    int32_t  max_depth;
    int32_t  max_xp;
    int32_t  min_ac;
    int32_t  prayer_timeout;
    int32_t  food_units;
    int32_t  heal_pots;
    int32_t  discoveries;
    int32_t  enhances;
    float    mastery;
    float    c_explore;
    float    c_ready;
    float    c_dx;
    float    c_armor;
    float    c_branch;
    float    c_deep;
    float    balrog;
    uint8_t  chars[NH_REC_GRID];
    uint8_t  colors[NH_REC_GRID];
    uint8_t  msg_count;
    char     msgs[NH_REC_MAX_MSGS][NH_REC_MSG_LEN];
} NhRecFrame;
