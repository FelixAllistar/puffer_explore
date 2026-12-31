// God-Game Multi-Scale Civilization Renderer v2 (ocean/civ)
// Renders the 64x64 torus Pure-Blood Civilization world at 1280x720 60fps:
// - Painterly procedural terrain texture (1024x1024 = 16 px/tile) with blended biomes,
//   soft 4-bit sloped riverbanks, seasonal cross-fading, and accumulated worn footpaths
// - Seamless torus wrapping + Y-sorted 16-bit pixel-art sprites (trees, bushes, flint, deer,
//   tents/houses/longhouses, campfires, faction-tinted pennants, villagers, chiefs, hunters, champions)
// - Smooth sub-tick interpolation (people_tok-guarded), walk-frame bob/flip, action icon bubbles,
//   short live-tracked tossed-item arcs, ambient particles (smoke, petals, leaves, snow, sparks)
// - Semantic zoom (48 px/tile town -> 11.25 px/tile strategic god map) with Voronoi territory
//   borders, clan emblem pills, settlement pins, pulsing hotspot migration velocity arrows,
//   curved Bezier trade/gift/raid flow arcs, brass cartographic realm frame, and dimmed torus wings
// - Fast --scout-only (24 seeds in parallel) + --plan + --preview-dir (3 QA stills) + ffmpeg MP4

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>

#include "src/pufferl.cu"

#define VID_W 1280
#define VID_H 720
#define MAP_W 64
#define MAP_H 64
#define MAP_N 4096
#define TEX_PX_PER_TILE 16
#define TERRAIN_TEX_SZ (MAP_W * TEX_PX_PER_TILE)
#define TERR_TEX_SCALE 8
#define TERR_TEX_SZ (MAP_W * TERR_TEX_SCALE)

#define NUM_AGENTS 16
#define NUM_HOTSPOTS 5

// CivWorld person byte offsets (verified against ocean/civ/blood_pkg/lib.blood)
#define P_X 0
#define P_Y 1
#define P_HP 2
#define P_FOOD 3
#define P_STAM 4
#define P_WEAP 5
#define P_ARMOR 6
#define P_FOLL 7
#define P_TIMB 8
#define P_FLINT 9
#define P_FRUIT 10
#define P_MEAT 11
#define P_CAMP_X 12
#define P_CAMP_Y 13
#define P_FACT 14
#define P_APP 15
#define P_CD 16
#define P_INJ 17
#define P_STAT 18
#define P_FACE 19
#define P_SEX 20       // 0 = FEMALE (mom), 1 = MALE (dad)
#define P_NAME 21      // ((name_root & 15) << 4) | (name_syl & 15)
#define P_RESP 22
#define P_GEST 23
#define P_LEAD 24
#define P_PAR 25
#define P_ANIM 26
#define P_KILLS 27
#define P_CHILD_SLOT 28
#define P_SLOT_MODE 29

#define SM_VACANT 0
#define SM_ALIVE 1
#define SM_RESERVED 2

#define ST_ALIVE 1
#define ST_GEST 2
#define ST_NURS 4
#define ST_JUV 8
#define ST_INJ 16
#define ST_SHELT 32
#define ST_PROT 64
#define ST_MATURED 128

#define B1_OCC 16
#define B1_TEMP 32
#define B1_FIRE 64
#define B1_BLK 128

#define R_EMPTY 0
#define R_FRUIT 1
#define R_TIMBER 2
#define R_FLINT 3
#define R_GAME 4
#define R_WATER 5
#define R_DROP_FOOD 6
#define R_DROP_MAT 7

#define EV_DAMAGE 1
#define EV_RECV_FOOD 2
#define EV_RECV_MAT 3
#define EV_HEAL 4
#define EV_TRADE 5
#define EV_RECRUIT 6
#define EV_PROTECT 7

// Extra renderer-only visual bubble kinds
#define VEV_BIRTH 8
#define VEV_DEATH 9
#define VEV_CONCEIVE 10

#define MAX_FRAMES 3600
#define MAX_SIM_TICKS 1900

// Faction palette tuned for strong readability on lush green/ochre ground
static const Color FACT_PALETTE[16] = {
    {226, 74, 62, 255},   // 0 Ember
    {52, 134, 232, 255},  // 1 Cobalt
    {38, 196, 130, 255},  // 2 Emerald
    {242, 180, 44, 255},  // 3 Amber
    {172, 86, 218, 255},  // 4 Plum
    {34, 186, 196, 255},  // 5 Teal
    {230, 126, 44, 255},  // 6 Ochre
    {112, 136, 166, 255}, // 7 Slate
    {228, 82, 148, 255},  // 8 Rose
    {86, 186, 246, 255},  // 9 Sky
    {148, 206, 58, 255},  // 10 Moss
    {198, 118, 76, 255},  // 11 Copper
    {122, 110, 224, 255}, // 12 Iris
    {242, 132, 118, 255}, // 13 Coral
    {74, 212, 168, 255},  // 14 Jade
    {196, 204, 216, 255}  // 15 Silver
};

static const char* CLAN_NAMES[16] = {
    "EMBER", "COBALT", "EMERALD", "AMBER", "PLUM", "TEAL", "OCHRE", "SLATE",
    "ROSE", "SKY", "MOSS", "COPPER", "IRIS", "CORAL", "JADE", "SILVER"
};

static const char* SEASON_NAMES[4] = {"SPRING", "SUMMER", "AUTUMN", "WINTER"};
static const Color SEASON_BADGE_COLS[4] = {
    {62, 158, 92, 255}, {214, 152, 34, 255}, {198, 98, 42, 255}, {84, 142, 198, 255}
};

static const char* FEM_NAMES[32] = {
    "Corva", "Maren", "Brina", "Lyra", "Sera", "Nora", "Tamsin", "Elin",
    "Mira", "Wren", "Cora", "Talia", "Asha", "Lina", "Sylvia", "Freya",
    "Brea", "Daria", "Elsa", "Fiora", "Gwen", "Hanna", "Iris", "Juno",
    "Kira", "Lotta", "Mina", "Nessa", "Orla", "Petra", "Rhea", "Sable"
};
static const char* MAL_NAMES[32] = {
    "Alden", "Gorin", "Thok", "Orin", "Kael", "Dain", "Varn", "Roric",
    "Rowan", "Bram", "Oswin", "Fen", "Jory", "Hale", "Torin", "Ivo",
    "Arlen", "Barek", "Cade", "Doran", "Ewan", "Falk", "Garr", "Haldor",
    "Jarek", "Korr", "Lorn", "Marek", "Nolan", "Oren", "Perr", "Tarek"
};

static const char* SETTLE_PREFIX[16] = {
    "River", "Willow", "Oak", "Flint", "Sun", "Briar", "Alder", "Meadow",
    "Pine", "Cedar", "Moss", "Stone", "Reed", "Amber", "Dawn", "Fern"
};
static const char* SETTLE_SUFFIX[8] = {
    "bend", "ford", "haven", "ridge", "hollow", "brook", "vale", "crest"
};

// -------------------- Small Math Helpers --------------------
static inline int wrap64i(int v) { return ((v % 64) + 64) & 63; }

static inline float wrap64f(float v) {
    float r = fmodf(v, 64.0f);
    return r < 0.0f ? r + 64.0f : r;
}

static inline float torus_deltaf(float a, float b) {
    float d = b - a;
    if (d > 32.0f) d -= 64.0f;
    else if (d < -32.0f) d += 64.0f;
    return d;
}

static inline int torus_deltai(int a, int b) {
    int d = b - a;
    if (d > 32) d -= 64;
    else if (d < -32) d += 64;
    return d;
}

static inline int tri_wave(int u) {
    int m = ((u % 64) + 64) % 64;
    int d = m - 32;
    int ad = d < 0 ? -d : d;
    return 16 - ad;
}

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

static inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline float ease_in_out_cubic(float t) {
    t = clampf(t, 0.0f, 1.0f);
    return t < 0.5f ? 4.0f * t * t * t : 1.0f - powf(-2.0f * t + 2.0f, 3.0f) * 0.5f;
}

static inline Color lerp_col(Color a, Color b, float t) {
    t = clampf(t, 0.0f, 1.0f);
    return (Color){
        (unsigned char)clampf(a.r + (b.r - a.r) * t, 0.0f, 255.0f),
        (unsigned char)clampf(a.g + (b.g - a.g) * t, 0.0f, 255.0f),
        (unsigned char)clampf(a.b + (b.b - a.b) * t, 0.0f, 255.0f),
        (unsigned char)clampf(a.a + (b.a - a.a) * t, 0.0f, 255.0f)
    };
}

static inline uint32_t hash32(uint32_t x, uint32_t y, uint32_t s) {
    uint32_t h = x * 374761393u + y * 668265263u + s * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

static inline float hash01(uint32_t x, uint32_t y, uint32_t s) {
    return (float)(hash32(x, y, s) & 0xFFFFu) / 65535.0f;
}

// Smooth periodic 2D value noise over the 64x64 torus
static float periodic_noise(float fx, float fy, int period, uint32_t seed) {
    int x0 = ((int)floorf(fx) % period + period) % period;
    int y0 = ((int)floorf(fy) % period + period) % period;
    int x1 = (x0 + 1) % period;
    int y1 = (y0 + 1) % period;
    float tx = fx - floorf(fx);
    float ty = fy - floorf(fy);
    tx = tx * tx * (3.0f - 2.0f * tx);
    ty = ty * ty * (3.0f - 2.0f * ty);
    float n00 = hash01((uint32_t)x0, (uint32_t)y0, seed);
    float n10 = hash01((uint32_t)x1, (uint32_t)y0, seed);
    float n01 = hash01((uint32_t)x0, (uint32_t)y1, seed);
    float n11 = hash01((uint32_t)x1, (uint32_t)y1, seed);
    return lerpf(lerpf(n00, n10, tx), lerpf(n01, n11, tx), ty);
}

static inline Vector2 world_to_screen(float wx, float wy, float cam_x, float cam_y, float zoom_px) {
    return (Vector2){
        VID_W * 0.5f + torus_deltaf(cam_x, wx) * zoom_px,
        VID_H * 0.5f + torus_deltaf(cam_y, wy) * zoom_px
    };
}

// -------------------- Name & Lineage Registry --------------------
#define MAX_NAME_REC 256
typedef struct {
    int slot;
    uint32_t tok;
    uint8_t sex;
    char name[20];
} NameRec;

typedef struct {
    NameRec recs[MAX_NAME_REC];
    int count;
    int next_idx;
    char active_name[16][20];
    uint32_t active_tok[16];
    uint8_t active_sex[16];
    uint8_t active_valid[16];
} NameTable;

// Slot-keyed unique naming: immune to lib.blood mint_token() | 1 pair collisions!
static const char* assign_slot_name(NameTable* nt, int s, uint32_t tok, uint8_t p_name, uint8_t sex, int force_new) {
    if (s < 0 || s >= 16) return "Stranger";
    if (!force_new && nt->active_valid[s] && nt->active_tok[s] == tok && nt->active_sex[s] == (sex ? 1 : 0)) {
        return nt->active_name[s];
    }
    int root = (p_name >> 4) & 15;
    int syl = p_name & 15;
    uint32_t pick = ((tok ^ (uint32_t)(s * 0x9e3779b9u)) * 2654435761u) >> 24;
    int idx = (root * 3 + syl + (int)pick + s * 5) & 31;
    const char* const* pool = (sex == 0) ? FEM_NAMES : MAL_NAMES;
    const char* chosen = pool[idx];
    for (int tries = 0; tries < 32; tries++) {
        const char* cand = pool[(idx + tries) & 31];
        int used = 0;
        for (int k = 0; k < 16; k++) {
            if (k != s && nt->active_valid[k] && strcmp(nt->active_name[k], cand) == 0) { used = 1; break; }
        }
        if (!used) { chosen = cand; break; }
    }
    nt->active_tok[s] = tok;
    nt->active_sex[s] = sex ? 1 : 0;
    nt->active_valid[s] = 1;
    snprintf(nt->active_name[s], sizeof(nt->active_name[s]), "%s", chosen);
    return nt->active_name[s];
}

static const char* get_slot_name(NameTable* nt, const CivWorld* w, int s) {
    if (s < 0 || s >= 16) return "Stranger";
    const uint8_t* p = &w->people_u8[s * 32];
    return assign_slot_name(nt, s, w->people_tok[s], p[P_NAME], p[P_SEX], 0);
}

static const char* lookup_slot_name_const(const NameTable* nt, int s) {
    if (s < 0 || s >= 16 || !nt->active_valid[s]) return NULL;
    return nt->active_name[s];
}

// -------------------- Settlement Clustering --------------------
#define MAX_SETTLEMENTS 12
typedef struct {
    float cx, cy;
    int count;
    int fact;
    int has_leader;
    int tier; // 0=Camp, 1=Hamlet, 2=Village
    char name[40];
} Settlement;

static int compute_settlements(const CivWorld* w, Settlement out[MAX_SETTLEMENTS]) {
    int camp_x[64], camp_y[64], camp_fact[64], camp_lead[64];
    int n_camps = 0;
    for (int y = 0; y < 64 && n_camps < 64; y++) {
        for (int x = 0; x < 64 && n_camps < 64; x++) {
            int ti = (y * 64 + x) * 4;
            uint8_t tb1 = w->tiles[ti + 1];
            int st = (tb1 >> 2) & 3;
            if (st == 0 && (tb1 & B1_FIRE) == 0) continue;
            int owner = w->tiles[ti + 3] & 31;
            int fact = 15;
            int is_lead = 0;
            if (owner < 16 && w->people_u8[owner * 32 + P_SLOT_MODE] == SM_ALIVE) {
                fact = w->people_u8[owner * 32 + P_FACT] & 15;
                is_lead = (w->people_u8[owner * 32 + P_FOLL] > 0) ? 1 : 0;
            } else {
                // nearest living citizen fallback
                int best_d = 999;
                for (int i = 0; i < 16; i++) {
                    const uint8_t* p = &w->people_u8[i * 32];
                    if (p[P_SLOT_MODE] != SM_ALIVE) continue;
                    int dx = torus_deltai(x, p[P_X]), dy = torus_deltai(y, p[P_Y]);
                    int d = dx * dx + dy * dy;
                    if (d < best_d) { best_d = d; fact = p[P_FACT] & 15; }
                }
            }
            camp_x[n_camps] = x; camp_y[n_camps] = y;
            camp_fact[n_camps] = fact; camp_lead[n_camps] = is_lead;
            n_camps++;
        }
    }
    int used[64] = {0};
    int ns = 0;
    for (int i = 0; i < n_camps && ns < MAX_SETTLEMENTS; i++) {
        if (used[i]) continue;
        int queue[64], qh = 0, qt = 0;
        queue[qt++] = i; used[i] = 1;
        float sx = 0, sy = 0;
        int refx = camp_x[i], refy = camp_y[i];
        int fcnt[16] = {0};
        int lead = 0;
        while (qh < qt) {
            int u = queue[qh++];
            sx += torus_deltai(refx, camp_x[u]);
            sy += torus_deltai(refy, camp_y[u]);
            fcnt[camp_fact[u] & 15]++;
            if (camp_lead[u]) lead = 1;
            for (int v = 0; v < n_camps; v++) {
                if (used[v]) continue;
                int dx = torus_deltai(camp_x[u], camp_x[v]);
                int dy = torus_deltai(camp_y[u], camp_y[v]);
                if (dx * dx + dy * dy <= 36) { used[v] = 1; queue[qt++] = v; }
            }
        }
        float cx = wrap64f((float)refx + sx / (float)qt);
        float cy = wrap64f((float)refy + sy / (float)qt);
        int best_f = 0;
        for (int f = 1; f < 16; f++) if (fcnt[f] > fcnt[best_f]) best_f = f;
        int near_cit = 0;
        for (int s = 0; s < 16; s++) {
            const uint8_t* p = &w->people_u8[s * 32];
            if (p[P_SLOT_MODE] != SM_ALIVE) continue;
            float dx = torus_deltaf(cx, (float)p[P_X]);
            float dy = torus_deltaf(cy, (float)p[P_Y]);
            if (dx * dx + dy * dy <= 25.0f) near_cit++;
        }
        int tier = (lead || qt >= 3 || near_cit >= 3) ? 2 : ((qt >= 2 || near_cit >= 2) ? 1 : 0);
        uint32_t h = hash32((uint32_t)((int)roundf(cx) & 63), (uint32_t)((int)roundf(cy) & 63), w->seed ^ 0xA5A5u);
        const char* kind = (tier == 2) ? "Village" : (tier == 1 ? "Hamlet" : "Camp");
        snprintf(out[ns].name, sizeof(out[ns].name), "%s%s %s",
                 SETTLE_PREFIX[h & 15], SETTLE_SUFFIX[(h >> 4) & 7], kind);
        out[ns].cx = cx; out[ns].cy = cy;
        out[ns].count = qt; out[ns].fact = best_f;
        out[ns].has_leader = lead; out[ns].tier = tier;
        ns++;
    }
    return ns;
}

// -------------------- Visual Event / Particle / Arc State --------------------
typedef struct {
    int kind;        // EV_* or VEV_*
    int src_slot, dst_slot; // -1 if anchor only
    float x, y;      // world anchor (if dst dead)
    int age, max_age;
} ActionBubble;

typedef struct {
    int kind;        // R_DROP_FOOD, R_DROP_MAT, or EV_TRADE
    int src_slot, dst_slot;
    float sx0, sy0, dx0, dy0;
    int age, max_age;
} TossArc;

typedef struct {
    int kind;        // EV_RECV_FOOD/MAT, EV_TRADE, EV_DAMAGE
    int src_slot, dst_slot;
    float sx0, sy0, dx0, dy0;
    int age, max_age;
} MacroFlowArc;

typedef struct {
    float x, y;      // world coords
    float vx, vy;    // world tiles/sec
    float size;
    float life, max_life;
    Color col;
    int kind;        // 0=smoke, 1=spark, 2=birth_sparkle, 3=seasonal_drift
} Particle;

typedef struct {
    int kind;
    int tick;
    char text[96];
} ChronicleLine;

#define MAX_BUBBLES 48
#define MAX_TOSS 24
#define MAX_FLOWS 12
#define MAX_PARTICLES 260
#define MAX_CHRON 4

typedef struct {
    ActionBubble bubbles[MAX_BUBBLES];
    int n_bubbles;
    TossArc toss[MAX_TOSS];
    int n_toss;
    MacroFlowArc flows[MAX_FLOWS];
    int n_flows;
    Particle parts[MAX_PARTICLES];
    int n_parts;
    ChronicleLine chron[MAX_CHRON];
    int n_chron;
    float hit_flash[16];     // 1..0 white hit flash
    int last_action_tick[16];
    float last_event_x[16], last_event_y[16];
    int seen_camp[MAP_N];
    uint32_t prev_tok[16];
    uint8_t prev_sex[16];
    uint8_t prev_alive[16];
    float prev_x[16], prev_y[16];
    float cur_x[16], cur_y[16];
    int face_right[16];
    float interp_x[16], interp_y[16];
    float foot_heat[MAP_N];
    float foot_dirty;
} VisualFX;

static void push_chronicle(VisualFX* fx, int kind, int tick, const char* txt) {
    if (fx->n_chron > 0 && fx->chron[0].tick == tick && strcmp(fx->chron[0].text, txt) == 0) return;
    int lim = fx->n_chron < MAX_CHRON ? fx->n_chron : MAX_CHRON - 1;
    for (int i = lim; i > 0; i--) fx->chron[i] = fx->chron[i - 1];
    fx->chron[0].kind = kind;
    fx->chron[0].tick = tick;
    snprintf(fx->chron[0].text, sizeof(fx->chron[0].text), "%s", txt);
    if (fx->n_chron < MAX_CHRON) fx->n_chron++;
}

static void add_bubble(VisualFX* fx, int kind, int src_slot, int dst_slot, float x, float y, int max_age) {
    if (dst_slot >= 0) {
        for (int i = 0; i < fx->n_bubbles; i++) {
            if (fx->bubbles[i].dst_slot == dst_slot && fx->bubbles[i].kind == kind && fx->bubbles[i].age < 36) {
                fx->bubbles[i].age = 0;
                fx->bubbles[i].max_age = max_age;
                return;
            }
        }
    }
    int idx = fx->n_bubbles < MAX_BUBBLES ? fx->n_bubbles++ : 0;
    if (fx->n_bubbles == MAX_BUBBLES && idx == 0) {
        int oldest = 0;
        for (int i = 1; i < MAX_BUBBLES; i++)
            if (fx->bubbles[i].age > fx->bubbles[oldest].age) oldest = i;
        idx = oldest;
    }
    fx->bubbles[idx] = (ActionBubble){kind, src_slot, dst_slot, x, y, 0, max_age};
}

static void add_toss(VisualFX* fx, int kind, int src_slot, int dst_slot, float sx, float sy, float dx, float dy) {
    int idx = fx->n_toss < MAX_TOSS ? fx->n_toss++ : 0;
    fx->toss[idx] = (TossArc){kind, src_slot, dst_slot, sx, sy, dx, dy, 0, 18};
}

static void add_flow(VisualFX* fx, int kind, int src_slot, int dst_slot, float sx, float sy, float dx, float dy) {
    for (int i = 0; i < fx->n_flows; i++) {
        if (fx->flows[i].kind == kind && fx->flows[i].src_slot == src_slot && fx->flows[i].dst_slot == dst_slot) {
            fx->flows[i].age = 0;
            fx->flows[i].sx0 = sx; fx->flows[i].sy0 = sy;
            fx->flows[i].dx0 = dx; fx->flows[i].dy0 = dy;
            return;
        }
    }
    if (fx->n_flows < 8) {
        fx->flows[fx->n_flows++] = (MacroFlowArc){kind, src_slot, dst_slot, sx, sy, dx, dy, 0, 175};
    } else {
        int oldest = 0;
        for (int i = 1; i < fx->n_flows; i++)
            if (fx->flows[i].age > fx->flows[oldest].age) oldest = i;
        fx->flows[oldest] = (MacroFlowArc){kind, src_slot, dst_slot, sx, sy, dx, dy, 0, 175};
    }
}

static void spawn_particle(VisualFX* fx, float x, float y, float vx, float vy, float size, float max_life, Color col, int kind) {
    if (fx->n_parts >= MAX_PARTICLES) return;
    fx->parts[fx->n_parts++] = (Particle){x, y, vx, vy, size, 0.0f, max_life, col, kind};
}

// Disambiguates lib.blood mint_token() | 1 collisions by preferring nearest living neighbor to dst_slot!
static int find_near_tok_slot(const CivWorld* w, uint32_t tok, int dst_slot) {
    if (tok == 0) return -1;
    int best = -1, best_d = 9999;
    int rx = dst_slot >= 0 ? w->people_u8[dst_slot * 32 + P_X] : 0;
    int ry = dst_slot >= 0 ? w->people_u8[dst_slot * 32 + P_Y] : 0;
    for (int i = 0; i < 16; i++) {
        if (i == dst_slot) continue;
        const uint8_t* p = &w->people_u8[i * 32];
        if (p[P_SLOT_MODE] != SM_ALIVE || w->people_tok[i] != tok) continue;
        if (dst_slot < 0) return i;
        int dx = torus_deltai(rx, p[P_X]), dy = torus_deltai(ry, p[P_Y]);
        int d = dx * dx + dy * dy;
        if (d < best_d) { best_d = d; best = i; }
    }
    return best;
}

static Color event_accent(int kind) {
    switch (kind) {
        case EV_DAMAGE:    return (Color){236, 76, 68, 255};
        case EV_RECV_FOOD: return (Color){78, 212, 118, 255};
        case EV_RECV_MAT:  return (Color){92, 184, 242, 255};
        case EV_TRADE:     return (Color){246, 194, 54, 255};
        case EV_RECRUIT:   return (Color){238, 196, 68, 255};
        case EV_PROTECT:   return (Color){74, 168, 238, 255};
        case EV_HEAL:      return (Color){96, 224, 126, 255};
        case VEV_BIRTH:
        case VEV_CONCEIVE: return (Color){246, 122, 172, 255};
        case VEV_DEATH:    return (Color){180, 186, 196, 255};
        default:           return (Color){216, 196, 138, 255};
    }
}

static void ingest_world_tick(const CivWorld* w, VisualFX* fx, NameTable* nt, int emit_chronicle) {
    // 1. Update position interpolation anchors & detect births/deaths
    for (int i = 0; i < 16; i++) {
        const uint8_t* p = &w->people_u8[i * 32];
        int alive = (p[P_SLOT_MODE] == SM_ALIVE);
        uint32_t tok = w->people_tok[i];

        if (alive) {
            float nx = (float)p[P_X] + 0.5f;
            float ny = (float)p[P_Y] + 0.5f;
            int same_person = fx->prev_alive[i] && fx->prev_tok[i] == tok && fx->prev_sex[i] == (p[P_SEX] ? 1 : 0);
            if (same_person) {
                float ddx = fabsf(torus_deltaf(fx->cur_x[i], nx));
                float ddy = fabsf(torus_deltaf(fx->cur_y[i], ny));
                if (ddx > 6.0f || ddy > 6.0f) same_person = 0;
            }
            if (same_person) {
                get_slot_name(nt, w, i);
                fx->prev_x[i] = fx->cur_x[i];
                fx->prev_y[i] = fx->cur_y[i];
                float dx = torus_deltaf(fx->prev_x[i], nx);
                if (dx > 0.05f) fx->face_right[i] = 1;
                else if (dx < -0.05f) fx->face_right[i] = 0;
            } else {
                assign_slot_name(nt, i, tok, p[P_NAME], p[P_SEX], 1);
                fx->prev_x[i] = nx; fx->prev_y[i] = ny;
                fx->face_right[i] = (p[P_FACE] & 1) ? 1 : 0;
                if (emit_chronicle && (p[P_STAT] & ST_JUV) && w->tick > 10) {
                    const char* bname = lookup_slot_name_const(nt, i);
                    int par_s = (p[P_PAR] < 16) ? (int)p[P_PAR] : -1;
                    const char* pname = (par_s >= 0) ? lookup_slot_name_const(nt, par_s) : NULL;
                    char msg[96];
                    if (pname) snprintf(msg, sizeof(msg), "%s welcomed baby %s", pname, bname ? bname : "child");
                    else snprintf(msg, sizeof(msg), "Baby %s was born!", bname ? bname : "child");
                    push_chronicle(fx, VEV_BIRTH, (int)w->tick, msg);
                    add_bubble(fx, VEV_BIRTH, -1, i, nx, ny, 78);
                    for (int k = 0; k < 10; k++) {
                        float a = (float)k * (6.28318f / 10.0f);
                        spawn_particle(fx, nx, ny - 0.3f, cosf(a) * 1.4f, sinf(a) * 1.4f - 0.5f,
                                       3.5f, 0.9f, (k & 1) ? (Color){255, 168, 212, 255} : (Color){255, 232, 128, 255}, 2);
                    }
                }
            }
            fx->cur_x[i] = nx;
            fx->cur_y[i] = ny;
            fx->interp_x[i] = fx->prev_x[i];
            fx->interp_y[i] = fx->prev_y[i];

            int ti = ((int)p[P_Y] * 64 + (int)p[P_X]);
            if (fx->foot_heat[ti] < 16.0f) {
                fx->foot_heat[ti] += 0.65f;
                fx->foot_dirty = 1.0f;
            }
            if (p[P_CAMP_X] < 64 && p[P_CAMP_Y] < 64) {
                int ci = (int)p[P_CAMP_Y] * 64 + (int)p[P_CAMP_X];
                if (fx->foot_heat[ci] < 10.0f) { fx->foot_heat[ci] += 0.08f; }
            }
        } else if (fx->prev_alive[i]) {
            if (emit_chronicle) {
                const char* dname = lookup_slot_name_const(nt, i);
                char msg[96];
                snprintf(msg, sizeof(msg), "%s passed into legend", dname ? dname : "A villager");
                push_chronicle(fx, VEV_DEATH, (int)w->tick, msg);
                add_bubble(fx, VEV_DEATH, -1, -1, fx->cur_x[i], fx->cur_y[i], 85);
            }
            nt->active_valid[i] = 0;
        }
        fx->prev_alive[i] = (uint8_t)alive;
        fx->prev_tok[i] = tok;
        fx->prev_sex[i] = alive ? (p[P_SEX] ? 1 : 0) : 0;
    }

    // 2. Detect newly founded camps
    Settlement sets[MAX_SETTLEMENTS];
    int n_sets = emit_chronicle ? compute_settlements(w, sets) : 0;
    for (int y = 0; y < 64; y++) {
        for (int x = 0; x < 64; x++) {
            int idx = y * 64 + x;
            uint8_t tb1 = w->tiles[idx * 4 + 1];
            int has_camp = (((tb1 >> 2) & 3) > 0) || ((tb1 & B1_FIRE) != 0);
            if (has_camp && !fx->seen_camp[idx]) {
                fx->seen_camp[idx] = 1;
                if (emit_chronicle && w->tick > 15) {
                    int owner = w->tiles[idx * 4 + 3] & 31;
                    const char* oname = (owner < 16 && w->people_u8[owner * 32 + P_SLOT_MODE] == SM_ALIVE)
                        ? lookup_slot_name_const(nt, owner) : NULL;
                    const char* sname = "a new camp";
                    float best_d = 999.0f;
                    for (int k = 0; k < n_sets; k++) {
                        float dx = torus_deltaf((float)x + 0.5f, sets[k].cx);
                        float dy = torus_deltaf((float)y + 0.5f, sets[k].cy);
                        float d = dx * dx + dy * dy;
                        if (d < best_d) { best_d = d; sname = sets[k].name; }
                    }
                    char msg[96];
                    snprintf(msg, sizeof(msg), "%s founded %s", oname ? oname : "Settlers", sname);
                    push_chronicle(fx, EV_RECRUIT, (int)w->tick, msg);
                }
            } else if (!has_camp) {
                fx->seen_camp[idx] = 0;
            }
        }
    }

    if (!emit_chronicle) return;

    // 3. Process cleared-every-tick social/economic/combat events
    for (int i = 0; i < 16; i++) {
        const uint8_t* p = &w->people_u8[i * 32];
        if (p[P_SLOT_MODE] != SM_ALIVE) continue;
        float dx = fx->cur_x[i], dy = fx->cur_y[i];
        const char* dname = get_slot_name(nt, w, i);

        for (int lane = 0; lane < 8; lane++) {
            const uint8_t* eb = &w->events[(i * 8 + lane) * 10];
            uint32_t src_tok = (uint32_t)eb[0] | ((uint32_t)eb[1] << 8) | ((uint32_t)eb[2] << 16) | ((uint32_t)eb[3] << 24);
            int kind = eb[4];
            if (src_tok == 0 || kind <= 0 || kind > 7) continue;
            int amt = eb[5];
            int extra = eb[9];
            int src = find_near_tok_slot(w, src_tok, i);
            float sx = src >= 0 ? fx->cur_x[src] : dx;
            float sy = src >= 0 ? fx->cur_y[src] : dy;
            const char* sname = src >= 0 ? get_slot_name(nt, w, src) : "A neighbor";

            char msg[96];
            if (kind == EV_DAMAGE) {
                fx->hit_flash[i] = 1.0f;
                add_bubble(fx, EV_DAMAGE, src, i, dx, dy, 58);
                add_flow(fx, EV_DAMAGE, src, i, sx, sy, dx, dy);
                for (int k = 0; k < 8; k++) {
                    float a = hash01((uint32_t)w->tick, (uint32_t)(i * 11 + k), 77) * 6.28318f;
                    float spd = 1.6f + hash01((uint32_t)w->tick, (uint32_t)k, 91) * 1.8f;
                    spawn_particle(fx, dx, dy - 0.35f, cosf(a) * spd, sinf(a) * spd - 0.4f,
                                   2.8f, 0.42f, (k & 1) ? (Color){255, 110, 62, 255} : (Color){255, 224, 108, 255}, 1);
                }
                if (src >= 0) snprintf(msg, sizeof(msg), "%s struck %s!", sname, dname);
                else snprintf(msg, sizeof(msg), "%s took combat damage!", dname);
                push_chronicle(fx, EV_DAMAGE, (int)w->tick, msg);
            } else if (kind == EV_RECV_FOOD || kind == EV_RECV_MAT) {
                add_bubble(fx, kind, src, i, dx, dy, 56);
                add_toss(fx, kind == EV_RECV_FOOD ? R_DROP_FOOD : R_DROP_MAT, src, i, sx, sy, dx, dy);
                add_flow(fx, kind, src, i, sx, sy, dx, dy);
                snprintf(msg, sizeof(msg), "%s gifted %s to %s", sname,
                         kind == EV_RECV_FOOD ? "food" : "supplies", dname);
                push_chronicle(fx, kind, (int)w->tick, msg);
            } else if (kind == EV_TRADE) {
                add_bubble(fx, EV_TRADE, src, i, dx, dy, 64);
                add_toss(fx, EV_TRADE, src, i, sx, sy, dx, dy);
                add_flow(fx, EV_TRADE, src, i, sx, sy, dx, dy);
                if (src < 0 || i < src) {
                    snprintf(msg, sizeof(msg), "%s bartered with %s", sname, dname);
                    push_chronicle(fx, EV_TRADE, (int)w->tick, msg);
                }
            } else if (kind == EV_PROTECT) {
                add_bubble(fx, EV_PROTECT, src, i, dx, dy, 56);
                snprintf(msg, sizeof(msg), "%s shielded %s", sname, dname);
                push_chronicle(fx, EV_PROTECT, (int)w->tick, msg);
            } else if (kind == EV_HEAL) {
                add_bubble(fx, EV_HEAL, src, i, dx, dy, 56);
                snprintf(msg, sizeof(msg), "%s tended to %s", sname, dname);
                push_chronicle(fx, EV_HEAL, (int)w->tick, msg);
            } else if (kind == EV_RECRUIT) {
                if (amt == 2 || extra == 2) {
                    add_bubble(fx, VEV_CONCEIVE, src, i, dx, dy, 74);
                    if (p[P_SEX] == 0) { // FEMALE is mom!
                        snprintf(msg, sizeof(msg), "%s & %s are expecting!", dname, sname);
                        push_chronicle(fx, VEV_CONCEIVE, (int)w->tick, msg);
                    }
                } else {
                    add_bubble(fx, EV_RECRUIT, src, i, dx, dy, 64);
                    if (src >= 0 && src != i && w->people_u8[src * 32 + P_LEAD] == i) {
                        snprintf(msg, sizeof(msg), "%s joined %s's clan", sname, dname);
                        push_chronicle(fx, EV_RECRUIT, (int)w->tick, msg);
                    }
                }
            }
        }
    }
}

static void step_fx_frame(const CivWorld* w, VisualFX* fx, float dt, float sub_t, int season, float season_blend_f) {
    float ease_t = smoothstep(0.0f, 1.0f, sub_t);
    for (int i = 0; i < 16; i++) {
        if (fx->prev_alive[i]) {
            fx->interp_x[i] = wrap64f(fx->prev_x[i] + torus_deltaf(fx->prev_x[i], fx->cur_x[i]) * ease_t);
            fx->interp_y[i] = wrap64f(fx->prev_y[i] + torus_deltaf(fx->prev_y[i], fx->cur_y[i]) * ease_t);
        }
        fx->hit_flash[i] = clampf(fx->hit_flash[i] - dt * 5.0f, 0.0f, 1.0f);
    }
    int wi = 0;
    for (int i = 0; i < fx->n_bubbles; i++) {
        fx->bubbles[i].age++;
        if (fx->bubbles[i].age < fx->bubbles[i].max_age) fx->bubbles[wi++] = fx->bubbles[i];
    }
    fx->n_bubbles = wi;

    wi = 0;
    for (int i = 0; i < fx->n_toss; i++) {
        fx->toss[i].age++;
        if (fx->toss[i].age < fx->toss[i].max_age) fx->toss[wi++] = fx->toss[i];
    }
    fx->n_toss = wi;

    wi = 0;
    for (int i = 0; i < fx->n_flows; i++) {
        fx->flows[i].age++;
        if (fx->flows[i].age < fx->flows[i].max_age) fx->flows[wi++] = fx->flows[i];
    }
    fx->n_flows = wi;

    wi = 0;
    for (int i = 0; i < fx->n_parts; i++) {
        Particle* pt = &fx->parts[i];
        pt->life += dt;
        pt->x = wrap64f(pt->x + pt->vx * dt);
        pt->y = wrap64f(pt->y + pt->vy * dt);
        if (pt->kind == 1) pt->vy += 3.2f * dt; // gravity for sparks
        if (pt->kind == 0) pt->vx += 0.25f * dt; // slight breeze on smoke
        if (pt->life < pt->max_life) fx->parts[wi++] = *pt;
    }
    fx->n_parts = wi;
    (void)season; (void)season_blend_f;
}

// -------------------- Procedural Painterly Terrain Texture --------------------
typedef struct {
    Texture2D tex;
    Image img;
    int last_season_bucket;
    int last_foot_rev;
    uint32_t built_seed;
} TerrainCache;

static void season_grade_col(int s, Color* c_upland, Color* c_wood, Color* c_fertile, Color* c_lush,
                             Color* c_water_deep, Color* c_water_shal, Color* c_sand, Color* c_dirt) {
    // 0 Spring, 1 Summer, 2 Autumn, 3 Winter
    if (s == 0) {
        *c_upland     = (Color){184, 174, 122, 255};
        *c_wood       = (Color){118, 166, 82, 255};
        *c_fertile    = (Color){84, 168, 76, 255};
        *c_lush       = (Color){66, 154, 68, 255};
        *c_water_deep = (Color){38, 124, 178, 255};
        *c_water_shal = (Color){74, 172, 200, 255};
        *c_sand       = (Color){212, 194, 142, 255};
        *c_dirt       = (Color){166, 134, 88, 255};
    } else if (s == 1) {
        *c_upland     = (Color){202, 182, 120, 255};
        *c_wood       = (Color){134, 172, 78, 255};
        *c_fertile    = (Color){98, 174, 72, 255};
        *c_lush       = (Color){78, 160, 62, 255};
        *c_water_deep = (Color){34, 128, 188, 255};
        *c_water_shal = (Color){76, 182, 206, 255};
        *c_sand       = (Color){222, 200, 144, 255};
        *c_dirt       = (Color){174, 138, 88, 255};
    } else if (s == 2) {
        *c_upland     = (Color){194, 158, 108, 255};
        *c_wood       = (Color){154, 146, 74, 255};
        *c_fertile    = (Color){118, 148, 66, 255};
        *c_lush       = (Color){102, 134, 58, 255};
        *c_water_deep = (Color){44, 114, 158, 255};
        *c_water_shal = (Color){82, 156, 176, 255};
        *c_sand       = (Color){204, 178, 128, 255};
        *c_dirt       = (Color){154, 118, 76, 255};
    } else {
        *c_upland     = (Color){218, 224, 232, 255};
        *c_wood       = (Color){184, 200, 202, 255};
        *c_fertile    = (Color){156, 186, 166, 255};
        *c_lush       = (Color){142, 174, 154, 255};
        *c_water_deep = (Color){46, 104, 152, 255};
        *c_water_shal = (Color){92, 148, 180, 255};
        *c_sand       = (Color){206, 206, 198, 255};
        *c_dirt       = (Color){158, 146, 128, 255};
    }
}

static void rebuild_terrain_texture(TerrainCache* tc, const CivWorld* w, const float foot_heat[MAP_N], float season_pos) {
    // Smooth season cross-blend: season_pos = tick / 256.0f
    int s_cur = ((int)floorf(season_pos)) & 3;
    int s_prev = (s_cur + 3) & 3;
    float frac = season_pos - floorf(season_pos);
    float blend = clampf(frac / 0.14f, 0.0f, 1.0f); // cross-fade over ~36 ticks
    blend = blend * blend * (3.0f - 2.0f * blend);

    Color a_up, a_wd, a_fe, a_lu, a_wdp, a_wsh, a_sa, a_di;
    Color b_up, b_wd, b_fe, b_lu, b_wdp, b_wsh, b_sa, b_di;
    season_grade_col(s_prev, &a_up, &a_wd, &a_fe, &a_lu, &a_wdp, &a_wsh, &a_sa, &a_di);
    season_grade_col(s_cur,  &b_up, &b_wd, &b_fe, &b_lu, &b_wdp, &b_wsh, &b_sa, &b_di);

    Color c_upland = lerp_col(a_up, b_up, blend);
    Color c_wood   = lerp_col(a_wd, b_wd, blend);
    Color c_fert   = lerp_col(a_fe, b_fe, blend);
    Color c_lush   = lerp_col(a_lu, b_lu, blend);
    Color c_wdeep  = lerp_col(a_wdp, b_wdp, blend);
    Color c_wshal  = lerp_col(a_wsh, b_wsh, blend);
    Color c_sand   = lerp_col(a_sa, b_sa, blend);
    Color c_dirt   = lerp_col(a_di, b_di, blend);

    uint8_t terr[MAP_N], fert[MAP_N];
    for (int i = 0; i < MAP_N; i++) {
        terr[i] = w->tiles[i * 4 + 0] & 3;
        fert[i] = w->tiles[i * 4 + 1] & 3;
    }

    Color* pixels = (Color*)tc->img.data;
    uint32_t seed = w->seed;

    // Paint 1024x1024 with bilinear biome weights, soft sloped riverbanks, painterly grass flecks & footpaths
    for (int py = 0; py < TERRAIN_TEX_SZ; py++) {
        float fy = (float)py / (float)TEX_PX_PER_TILE;
        int ty = ((int)floorf(fy)) & 63;
        float ly = fy - floorf(fy);
        int ty0 = (ly < 0.5f) ? ((ty + 63) & 63) : ty;
        int ty1 = (ty0 + 1) & 63;
        float wy = (ly < 0.5f) ? (ly + 0.5f) : (ly - 0.5f);
        float swy = wy * wy * (3.0f - 2.0f * wy);

        for (int px = 0; px < TERRAIN_TEX_SZ; px++) {
            float fx = (float)px / (float)TEX_PX_PER_TILE;
            int tx = ((int)floorf(fx)) & 63;
            float lx = fx - floorf(fx);
            int tx0 = (lx < 0.5f) ? ((tx + 63) & 63) : tx;
            int tx1 = (tx0 + 1) & 63;
            float wx = (lx < 0.5f) ? (lx + 0.5f) : (lx - 0.5f);
            float swx = wx * wx * (3.0f - 2.0f * wx);

            int i00 = ty0 * 64 + tx0, i10 = ty0 * 64 + tx1;
            int i01 = ty1 * 64 + tx0, i11 = ty1 * 64 + tx1;

            // Bilinear land/water signed factor & biome tint
            float water_m = lerpf(
                lerpf(terr[i00] == 3 ? 1.0f : 0.0f, terr[i10] == 3 ? 1.0f : 0.0f, swx),
                lerpf(terr[i01] == 3 ? 1.0f : 0.0f, terr[i11] == 3 ? 1.0f : 0.0f, swx),
                swy);

            // Base land color from bilinear blend of non-water neighbors
            Color col_l[4];
            int ids[4] = {i00, i10, i01, i11};
            for (int k = 0; k < 4; k++) {
                int tr = terr[ids[k]];
                if (tr == 0) col_l[k] = c_upland;
                else if (tr == 1) col_l[k] = c_wood;
                else col_l[k] = (fert[ids[k]] >= 3) ? c_lush : c_fert;
            }
            Color land = lerp_col(lerp_col(col_l[0], col_l[1], swx), lerp_col(col_l[2], col_l[3], swx), swy);

            // Periodic multi-scale painterly noise + subtle grass/olive mottling
            float n1 = periodic_noise(fx * 0.5f, fy * 0.5f, 32, seed + 11);
            float n2 = periodic_noise(fx * 2.0f, fy * 2.0f, 128, seed + 29);
            float n3 = periodic_noise(fx * 4.0f, fy * 4.0f, 256, seed + 71);
            float grain = (hash01((uint32_t)px, (uint32_t)py, seed + 53) - 0.5f);
            float shade = (n1 - 0.5f) * 26.0f + (n2 - 0.5f) * 16.0f + (n3 - 0.5f) * 10.0f + grain * 8.0f;

            // Richer warm olive/emerald grass tuft strokes on land (breaks flat upland tan!)
            float lr = clampf(land.r + shade, 0.0f, 255.0f);
            float lg = clampf(land.g + shade * 1.08f, 0.0f, 255.0f);
            float lb = clampf(land.b + shade * 0.65f, 0.0f, 255.0f);
            if (water_m < 0.2f && n1 > 0.60f && n2 > 0.52f) {
                float tuft = smoothstep(0.60f, 0.85f, n1) * 0.22f;
                lr = lerpf(lr, c_wood.r * 0.92f, tuft);
                lg = lerpf(lg, c_wood.g * 1.02f, tuft);
                lb = lerpf(lb, c_wood.b * 0.86f, tuft);
            }
            if (((px + py * 3) & 7) == 0 && grain > 0.22f) {
                lr = clampf(lr - 11.0f, 0.0f, 255.0f);
                lg = clampf(lg + 6.0f, 0.0f, 255.0f);
            }
            Color out = {(unsigned char)lr, (unsigned char)lg, (unsigned char)lb, 255};

            // Bilinear footpath dirt overlay
            float fh = lerpf(
                lerpf(foot_heat[i00], foot_heat[i10], swx),
                lerpf(foot_heat[i01], foot_heat[i11], swx),
                swy);
            if (water_m < 0.28f && fh > 0.8f) {
                float path_a = clampf((fh - 0.8f) / 9.0f, 0.0f, 0.72f);
                float edge_n = (n2 - 0.5f) * 0.18f;
                path_a = clampf(path_a + edge_n * path_a, 0.0f, 0.75f);
                Color dcol = {
                    (unsigned char)clampf(c_dirt.r + (n2 - 0.5f) * 18.0f + grain * 8.0f, 0.0f, 255.0f),
                    (unsigned char)clampf(c_dirt.g + (n2 - 0.5f) * 14.0f + grain * 6.0f, 0.0f, 255.0f),
                    (unsigned char)clampf(c_dirt.b + (n2 - 0.5f) * 10.0f + grain * 5.0f, 0.0f, 255.0f),
                    255
                };
                out = lerp_col(out, dcol, path_a);
            }

            // Soft sloped sandy/wet-earth riverbank + turquoise shallows + deep channel
            float bank_w = water_m + (n2 - 0.5f) * 0.14f;
            if (bank_w > 0.16f) {
                if (bank_w < 0.34f) {
                    // grassy -> warm sandy bank
                    float t = smoothstep(0.16f, 0.34f, bank_w);
                    Color sc = lerp_col(out, c_sand, t * 0.88f);
                    out = sc;
                } else if (bank_w < 0.48f) {
                    // sandy -> wet edge -> shallow turquoise shelf
                    float t = smoothstep(0.34f, 0.48f, bank_w);
                    Color wet = lerp_col(c_sand, c_wshal, t);
                    out = wet;
                } else {
                    float t = smoothstep(0.48f, 0.82f, bank_w);
                    Color wc = lerp_col(c_wshal, c_wdeep, t);
                    float wsh = (n1 - 0.5f) * 10.0f + (n2 - 0.5f) * 8.0f;
                    out = (Color){
                        (unsigned char)clampf(wc.r + wsh * 0.5f, 0.0f, 255.0f),
                        (unsigned char)clampf(wc.g + wsh * 0.7f, 0.0f, 255.0f),
                        (unsigned char)clampf(wc.b + wsh, 0.0f, 255.0f),
                        255
                    };
                }
            }
            pixels[py * TERRAIN_TEX_SZ + px] = out;
        }
    }
    UpdateTexture(tc->tex, tc->img.data);
}

// -------------------- Territory Influence & Voronoi Border Texture --------------------
typedef struct {
    Texture2D tex;
    Image img;
} TerritoryCache;

static void rebuild_territory_texture(TerritoryCache* tc, const CivWorld* w) {
    float inf[16];
    int dom[TERR_TEX_SZ * TERR_TEX_SZ];
    float str[TERR_TEX_SZ * TERR_TEX_SZ];

    // Gather emitters: camps (weight 2.2) + living citizens (weight 1.0)
    int ex[96], ey[96], ef[96];
    float ew[96], er[96];
    int ne = 0;

    for (int y = 0; y < 64 && ne < 80; y++) {
        for (int x = 0; x < 64 && ne < 80; x++) {
            uint8_t tb1 = w->tiles[(y * 64 + x) * 4 + 1];
            if (((tb1 >> 2) & 3) == 0 && (tb1 & B1_FIRE) == 0) continue;
            int owner = w->tiles[(y * 64 + x) * 4 + 3] & 31;
            int fact = -1;
            if (owner < 16 && w->people_u8[owner * 32 + P_SLOT_MODE] == SM_ALIVE) {
                fact = w->people_u8[owner * 32 + P_FACT] & 15;
            } else {
                int best_d = 999;
                for (int i = 0; i < 16; i++) {
                    const uint8_t* p = &w->people_u8[i * 32];
                    if (p[P_SLOT_MODE] != SM_ALIVE) continue;
                    int dx = torus_deltai(x, p[P_X]), dy = torus_deltai(y, p[P_Y]);
                    int d = dx * dx + dy * dy;
                    if (d < best_d) { best_d = d; fact = p[P_FACT] & 15; }
                }
            }
            if (fact >= 0) {
                ex[ne] = x; ey[ne] = y; ef[ne] = fact; ew[ne] = 2.4f; er[ne] = 9.5f; ne++;
            }
        }
    }
    for (int i = 0; i < 16 && ne < 96; i++) {
        const uint8_t* p = &w->people_u8[i * 32];
        if (p[P_SLOT_MODE] != SM_ALIVE) continue;
        ex[ne] = p[P_X]; ey[ne] = p[P_Y]; ef[ne] = p[P_FACT] & 15; ew[ne] = 1.15f; er[ne] = 7.2f; ne++;
    }

    for (int py = 0; py < TERR_TEX_SZ; py++) {
        float wy = (py + 0.5f) / (float)TERR_TEX_SCALE;
        for (int px = 0; px < TERR_TEX_SZ; px++) {
            float wx = (px + 0.5f) / (float)TERR_TEX_SCALE;
            for (int f = 0; f < 16; f++) inf[f] = 0.0f;
            for (int k = 0; k < ne; k++) {
                float dx = torus_deltaf((float)ex[k] + 0.5f, wx);
                float dy = torus_deltaf((float)ey[k] + 0.5f, wy);
                float d2 = dx * dx + dy * dy;
                float r2 = er[k] * er[k];
                if (d2 < r2) {
                    float t = 1.0f - sqrtf(d2) / er[k];
                    inf[ef[k]] += ew[k] * t * t;
                }
            }
            int bf = -1; float bv = 0.08f, sv = 0.0f;
            for (int f = 0; f < 16; f++) {
                if (inf[f] > bv) { sv = bv; bv = inf[f]; bf = f; }
                else if (inf[f] > sv) sv = inf[f];
            }
            int idx = py * TERR_TEX_SZ + px;
            dom[idx] = bf;
            str[idx] = bv;
        }
    }

    Color* pixels = (Color*)tc->img.data;
    for (int py = 0; py < TERR_TEX_SZ; py++) {
        int py_u = (py + TERR_TEX_SZ - 1) % TERR_TEX_SZ;
        int py_d = (py + 1) % TERR_TEX_SZ;
        for (int px = 0; px < TERR_TEX_SZ; px++) {
            int px_l = (px + TERR_TEX_SZ - 1) % TERR_TEX_SZ;
            int px_r = (px + 1) % TERR_TEX_SZ;
            int idx = py * TERR_TEX_SZ + px;
            int f = dom[idx];
            if (f < 0) {
                pixels[idx] = (Color){0, 0, 0, 0};
                continue;
            }
            int edge = (dom[py_u * TERR_TEX_SZ + px] != f) ||
                       (dom[py_d * TERR_TEX_SZ + px] != f) ||
                       (dom[py * TERR_TEX_SZ + px_l] != f) ||
                       (dom[py * TERR_TEX_SZ + px_r] != f);
            int edge2 = (dom[((py + TERR_TEX_SZ - 2) % TERR_TEX_SZ) * TERR_TEX_SZ + px] != f) ||
                        (dom[((py + 2) % TERR_TEX_SZ) * TERR_TEX_SZ + px] != f) ||
                        (dom[py * TERR_TEX_SZ + ((px + TERR_TEX_SZ - 2) % TERR_TEX_SZ)] != f) ||
                        (dom[py * TERR_TEX_SZ + ((px + 2) % TERR_TEX_SZ)] != f);
            Color fc = FACT_PALETTE[f & 15];
            if (edge || edge2) {
                // Crisp razor-smooth Voronoi border (brighter outer line + soft inner rim)
                unsigned char ba = edge ? 235 : 150;
                pixels[idx] = (Color){
                    (unsigned char)clampf(fc.r + (edge ? 46.0f : 18.0f), 0.0f, 255.0f),
                    (unsigned char)clampf(fc.g + (edge ? 46.0f : 18.0f), 0.0f, 255.0f),
                    (unsigned char)clampf(fc.b + (edge ? 46.0f : 18.0f), 0.0f, 255.0f),
                    ba
                };
            } else {
                // Delicate translucent faction wash so lush green terrain & rivers shine right through!
                float a = clampf(22.0f + str[idx] * 14.0f, 20.0f, 48.0f);
                pixels[idx] = (Color){fc.r, fc.g, fc.b, (unsigned char)a};
            }
        }
    }
    UpdateTexture(tc->tex, tc->img.data);
}

// -------------------- Sprite Atlas Helpers --------------------
typedef struct {
    Texture2D world;
    Texture2D units;
    Texture2D flag_cloth; // isolated grayscale cloth of cell (2,2) for crisp faction tinting
} Sprites;

static Rectangle sprite_cell(int col, int row) {
    return (Rectangle){(float)(col * 128 + 2), (float)(row * 128 + 2), 124.0f, 124.0f};
}

static void draw_sprite_grounded(Texture2D tex, int col, int row, Vector2 foot_pos,
                                 float size_px, float foot_y_frac, int flip_x, Color tint) {
    Rectangle src = sprite_cell(col, row);
    if (flip_x) src.width = -src.width;
    Rectangle dst = {foot_pos.x, foot_pos.y, size_px, size_px};
    Vector2 origin = {size_px * 0.5f, size_px * foot_y_frac};
    DrawTexturePro(tex, src, dst, origin, 0.0f, tint);
}

static Sprites load_civ_sprites(void) {
    Sprites s = {0};
    Image iw = LoadImage("resources/civ/sprites_world.png");
    Image iu = LoadImage("resources/civ/sprites_units.png");

    // Extract neutral cloth mask from sprites_world (2,2) for clean untinted pole + vibrant banner
    Image fc = ImageFromImage(iw, (Rectangle){256, 256, 128, 128});
    Color* fp = (Color*)fc.data;
    for (int y = 0; y < 128; y++) {
        for (int x = 0; x < 128; x++) {
            Color c = fp[y * 128 + x];
            int lum = (c.r * 30 + c.g * 59 + c.b * 11) / 100;
            int sat = (int)fmaxf(fmaxf(c.r, c.g), c.b) - (int)fminf(fminf(c.r, c.g), c.b);
            // White/cream flag cloth right of the wooden flagpole (x >= 47)
            if (c.a > 24 && x >= 47 && lum > 165 && sat < 48) {
                unsigned char g = (unsigned char)clampf((float)lum * 1.08f, 0.0f, 255.0f);
                fp[y * 128 + x] = (Color){g, g, g, c.a};
            } else {
                fp[y * 128 + x] = (Color){0, 0, 0, 0};
            }
        }
    }

    s.world = LoadTextureFromImage(iw);
    s.units = LoadTextureFromImage(iu);
    s.flag_cloth = LoadTextureFromImage(fc);
    GenTextureMipmaps(&s.world);
    GenTextureMipmaps(&s.units);
    GenTextureMipmaps(&s.flag_cloth);
    SetTextureFilter(s.world, TEXTURE_FILTER_TRILINEAR);
    SetTextureFilter(s.units, TEXTURE_FILTER_TRILINEAR);
    SetTextureFilter(s.flag_cloth, TEXTURE_FILTER_TRILINEAR);
    UnloadImage(iw);
    UnloadImage(iu);
    UnloadImage(fc);
    return s;
}

// -------------------- Y-Sort Drawables --------------------
enum {
    DR_BUSH = 0, DR_TREE, DR_FLINT, DR_DEER,
    DR_TENT, DR_HOUSE, DR_LONGHOUSE, DR_FIRE,
    DR_DROP_FOOD, DR_DROP_MAT, DR_FLAG, DR_FENCE,
    DR_UNIT
};

typedef struct {
    float sort_y;
    float vx, vy; // unwrapped screen-relative world tile coordinates
    int wx, wy;
    int kind;
    int aux;      // stock, slot, faction
    int aux2;     // flip, tier
} DrawItem;

#define MAX_DRAW_ITEMS 4096

static int cmp_draw_item(const void* a, const void* b) {
    const DrawItem* da = (const DrawItem*)a;
    const DrawItem* db = (const DrawItem*)b;
    if (da->sort_y < db->sort_y) return -1;
    if (da->sort_y > db->sort_y) return 1;
    return da->kind - db->kind;
}

// Draw a curved quadratic Bezier curve with animated chevron dashes (macro scale)
static void draw_macro_flow_arc(Vector2 a, Vector2 b, Color col, float phase, float alpha, float thickness) {
    float dx = b.x - a.x, dy = b.y - a.y;
    float dist = sqrtf(dx * dx + dy * dy);
    if (dist < 10.0f) return;
    float nx = -dy / dist, ny = dx / dist;
    float lift = clampf(dist * 0.28f, 18.0f, 68.0f);
    Vector2 ctrl = {(a.x + b.x) * 0.5f + nx * lift, (a.y + b.y) * 0.5f + ny * lift};

    // Subtle soft glow backing
    Color glow = col;
    glow.a = (unsigned char)(alpha * 55.0f);
    const int segs = 22;
    Vector2 prev = a;
    for (int i = 1; i <= segs; i++) {
        float t = (float)i / (float)segs;
        float it = 1.0f - t;
        Vector2 cur = {
            it * it * a.x + 2.0f * it * t * ctrl.x + t * t * b.x,
            it * it * a.y + 2.0f * it * t * ctrl.y + t * t * b.y
        };
        DrawLineEx(prev, cur, thickness + 2.6f, glow);
        prev = cur;
    }

    // Animated dashed curve
    Color dc = col;
    dc.a = (unsigned char)(alpha * 225.0f);
    for (int i = 0; i < segs; i++) {
        float t0 = (float)i / (float)segs;
        float t1 = (float)(i + 1) / (float)segs;
        float pat = fmodf(t0 * 6.0f - phase, 1.0f);
        if (pat < 0.0f) pat += 1.0f;
        if (pat > 0.62f) continue;
        float it0 = 1.0f - t0, it1 = 1.0f - t1;
        Vector2 p0 = {it0 * it0 * a.x + 2 * it0 * t0 * ctrl.x + t0 * t0 * b.x,
                      it0 * it0 * a.y + 2 * it0 * t0 * ctrl.y + t0 * t0 * b.y};
        Vector2 p1 = {it1 * it1 * a.x + 2 * it1 * t1 * ctrl.x + t1 * t1 * b.x,
                      it1 * it1 * a.y + 2 * it1 * t1 * ctrl.y + t1 * t1 * b.y};
        DrawLineEx(p0, p1, thickness, dc);
    }

    // Traveling chevron arrowhead
    float ah_t = fmodf(phase * 0.45f, 1.0f);
    if (ah_t < 0.0f) ah_t += 1.0f;
    float iat = 1.0f - ah_t;
    Vector2 tip = {iat * iat * a.x + 2 * iat * ah_t * ctrl.x + ah_t * ah_t * b.x,
                   iat * iat * a.y + 2 * iat * ah_t * ctrl.y + ah_t * ah_t * b.y};
    Vector2 tan = {2 * iat * (ctrl.x - a.x) + 2 * ah_t * (b.x - ctrl.x),
                   2 * iat * (ctrl.y - a.y) + 2 * ah_t * (b.y - ctrl.y)};
    float tl = sqrtf(tan.x * tan.x + tan.y * tan.y) + 1e-4f;
    tan.x /= tl; tan.y /= tl;
    Vector2 perp = {-tan.y, tan.x};
    Vector2 w1 = {tip.x - tan.x * 8.0f + perp.x * 4.5f, tip.y - tan.y * 8.0f + perp.y * 4.5f};
    Vector2 w2 = {tip.x - tan.x * 8.0f - perp.x * 4.5f, tip.y - tan.y * 8.0f - perp.y * 4.5f};
    DrawLineEx(w1, tip, thickness + 0.5f, dc);
    DrawLineEx(w2, tip, thickness + 0.5f, dc);
    DrawCircleV(b, 3.2f, dc);
}

static void draw_pill(Font font, const char* txt, float cx, float cy, float fsize, Color bg, Color border, Color fg) {
    Vector2 sz = MeasureTextEx(font, txt, fsize, 0.5f);
    float pw = sz.x + 12.0f, ph = sz.y + 5.0f;
    Rectangle r = {cx - pw * 0.5f, cy - ph * 0.5f, pw, ph};
    DrawRectangleRounded(r, 0.55f, 8, bg);
    if (border.a > 0) DrawRectangleRoundedLinesEx(r, 0.55f, 8, 1.0f, border);
    DrawTextEx(font, txt, (Vector2){r.x + 6.0f, r.y + 2.5f}, fsize, 0.5f, fg);
}

// Helper for role string
static const char* citizen_role(const uint8_t* p) {
    if (p[P_STAT] & ST_JUV) return "Child";
    if (p[P_FOLL] > 0) return "Chief";
    if (p[P_ARMOR] >= 2 || p[P_WEAP] >= 2) return "Champion";
    if (p[P_WEAP] >= 1 || p[P_ARMOR] == 1) return "Hunter";
    return "Villager";
}

// -------------------- Main Frame Render --------------------
typedef struct {
    int act_idx;            // 0..3
    float cam_x, cam_y;     // world coords
    float zoom_px;
    float realm_cx, realm_cy; // strategic 64x64 frame center (usually town centroid)
    int hero_slot;
    float time_sec;
    int frame_idx;
    float sub_t;
} RenderState;

static void draw_godgame_frame(Font font_ui, Font font_mono, const Sprites* sp,
                               TerrainCache* tc, TerritoryCache* trc,
                               const CivWorld* w, VisualFX* fx, NameTable* nt,
                               const RenderState* rs) {
    int season = (int)((w->tick / 256) & 3);
    float season_pos = (float)w->tick / 256.0f;
    float season_frac = (float)(w->tick & 255) / 256.0f;
    float zoom = rs->zoom_px;
    float macro_a = smoothstep(26.0f, 13.0f, zoom);
    float close_a = 1.0f - macro_a;
    float name_a = smoothstep(20.0f, 30.0f, zoom);

    ClearBackground((Color){18, 28, 34, 255});

    // 1. Seamless Wrapped Painterly Terrain Texture (single GPU textured quad!)
    float half_w_tiles = (VID_W * 0.5f) / zoom;
    float half_h_tiles = (VID_H * 0.5f) / zoom;
    Rectangle t_src = {
        (rs->cam_x - half_w_tiles) * TEX_PX_PER_TILE,
        (rs->cam_y - half_h_tiles) * TEX_PX_PER_TILE,
        (half_w_tiles * 2.0f) * TEX_PX_PER_TILE,
        (half_h_tiles * 2.0f) * TEX_PX_PER_TILE
    };
    DrawTexturePro(tc->tex, t_src, (Rectangle){0, 0, VID_W, VID_H}, (Vector2){0, 0}, 0.0f, WHITE);

    // 2. Visible torus-wrapped cell bounds
    int vx0 = (int)floorf(rs->cam_x - half_w_tiles) - 2;
    int vx1 = (int)ceilf(rs->cam_x + half_w_tiles) + 2;
    int vy0 = (int)floorf(rs->cam_y - half_h_tiles) - 2;
    int vy1 = (int)ceilf(rs->cam_y + half_h_tiles) + 2;

    // 3. Water animated ripple shimmer + ground decals + stepping planks (under Y-sorted sprites)
    for (int vy = vy0; vy <= vy1; vy++) {
        int wy = wrap64i(vy);
        for (int vx = vx0; vx <= vx1; vx++) {
            int wx = wrap64i(vx);
            int idx = wy * 64 + wx;
            uint8_t tb0 = w->tiles[idx * 4 + 0];
            uint8_t tb1 = w->tiles[idx * 4 + 1];
            int terr = tb0 & 3;
            int kd = (tb0 >> 2) & 7;
            int stock = (tb0 >> 5) & 7;
            int st = (tb1 >> 2) & 3;
            float sx = VID_W * 0.5f + ((float)vx + 0.5f - rs->cam_x) * zoom;
            float sy = VID_H * 0.5f + ((float)vy + 0.5f - rs->cam_y) * zoom;
            uint32_t h = hash32((uint32_t)wx, (uint32_t)wy, w->seed + 303);

            if (terr == 3) {
                // Soft organic animated water shimmer (no rigid horizontal bars!)
                if (zoom >= 13.0f && (h & 1) == 0) {
                    float ph = rs->time_sec * 2.0f + (float)(h & 255) * 0.07f;
                    float wave = sinf(ph);
                    float rw = zoom * (0.20f + 0.08f * wave);
                    float ox = (float)((int)((h >> 8) & 15) - 7) * 0.03f * zoom;
                    float oy = (float)((int)((h >> 12) & 15) - 7) * 0.025f * zoom;
                    Color wc = {220, 245, 255, (unsigned char)(28 + 34 * (wave * 0.5f + 0.5f))};
                    DrawLineEx((Vector2){sx + ox - rw * 0.5f, sy + oy},
                               (Vector2){sx + ox + rw * 0.5f, sy + oy + wave * 1.4f},
                               clampf(zoom * 0.045f, 1.0f, 2.0f), wc);
                }
                // Iconic spaced wooden footbridges ONLY at well-traveled river crossings (never 12 ladders in a row!)
                float h_here = fx->foot_heat[idx];
                int is_bridge = (h_here >= 6.0f);
                if (is_bridge) {
                    for (int bx = -2; bx <= 2 && is_bridge; bx++) {
                        if (bx == 0) continue;
                        int nx = wrap64i(wx + bx);
                        for (int by = -1; by <= 1; by++) {
                            int ny = wrap64i(wy + by);
                            int ni2 = ny * 64 + nx;
                            if ((w->tiles[ni2 * 4 + 0] & 3) == 3) {
                                float nh = fx->foot_heat[ni2];
                                if (nh > h_here || (nh == h_here && bx < 0)) { is_bridge = 0; break; }
                            }
                        }
                    }
                }
                if (is_bridge) {
                    float bw = zoom * 0.68f;
                    float bh = zoom * 0.14f;
                    DrawRectangle((int)(sx - bw * 0.40f), (int)(sy - zoom * 0.36f), (int)fmaxf(2.0f, zoom * 0.07f), (int)(zoom * 0.72f), (Color){92, 62, 34, 230});
                    DrawRectangle((int)(sx + bw * 0.33f), (int)(sy - zoom * 0.36f), (int)fmaxf(2.0f, zoom * 0.07f), (int)(zoom * 0.72f), (Color){92, 62, 34, 230});
                    for (int p = -1; p <= 1; p++) {
                        Rectangle pr = {sx - bw * 0.5f, sy + p * zoom * 0.22f - bh * 0.5f, bw, bh};
                        DrawRectangleRounded(pr, 0.25f, 4, (Color){136, 94, 54, 242});
                        DrawRectangle((int)(pr.x + 1), (int)(pr.y + 1), (int)fmaxf(1.0f, pr.width - 2), (int)fmaxf(1.0f, pr.height * 0.35f), (Color){176, 130, 82, 210});
                    }
                } else if (zoom >= 16.0f && (h & 15) == 0) {
                    // Lily pad decal
                    float ls = zoom * 0.62f;
                    draw_sprite_grounded(sp->units, 2, 3, (Vector2){sx, sy}, ls, 0.55f, (h >> 8) & 1,
                                         season == 3 ? (Color){180, 200, 205, 180} : (Color){255, 255, 255, 225});
                }
            } else if (zoom >= 14.0f && kd == R_EMPTY && st == 0 && stock == 0 && (tb1 & B1_FIRE) == 0) {
                if (season == 2 && (h & 15) == 1 && terr >= 1) {
                    draw_sprite_grounded(sp->units, 3, 3, (Vector2){sx, sy}, zoom * 0.66f, 0.58f, (h >> 7) & 1, (Color){255, 240, 215, 235});
                } else if ((terr == 1 || terr == 2) && (h & 15) == 2) {
                    Color fl = season == 3 ? (Color){215, 228, 232, 165} : (Color){255, 255, 255, 235};
                    draw_sprite_grounded(sp->units, 0, 3, (Vector2){sx, sy}, zoom * 0.68f, 0.64f, (h >> 7) & 1, fl);
                } else if (terr == 0 && (h & 15) == 3) {
                    Color pb = season == 3 ? (Color){225, 232, 240, 220} : (Color){255, 255, 255, 225};
                    draw_sprite_grounded(sp->units, 1, 3, (Vector2){sx, sy}, zoom * 0.62f, 0.60f, (h >> 7) & 1, pb);
                }
            }
        }
    }

    // 4. Macro Territory Influence Heatmap + Crisp Voronoi Borders (fades in as you zoom out!)
    if (macro_a > 0.01f) {
        Rectangle tr_src = {
            (rs->cam_x - half_w_tiles) * TERR_TEX_SCALE,
            (rs->cam_y - half_h_tiles) * TERR_TEX_SCALE,
            (half_w_tiles * 2.0f) * TERR_TEX_SCALE,
            (half_h_tiles * 2.0f) * TERR_TEX_SCALE
        };
        DrawTexturePro(trc->tex, tr_src, (Rectangle){0, 0, VID_W, VID_H}, (Vector2){0, 0}, 0.0f,
                       (Color){255, 255, 255, (unsigned char)(macro_a * 235.0f)});
    }

    // Precompute settlement clusters for smart hut tiers + macro pins
    Settlement sets[MAX_SETTLEMENTS];
    int n_sets = compute_settlements(w, sets);

    // 5. Build Y-Sorted World Entities List
    static DrawItem items[MAX_DRAW_ITEMS];
    int ni = 0;

    for (int vy = vy0; vy <= vy1; vy++) {
        int wy = wrap64i(vy);
        for (int vx = vx0; vx <= vx1; vx++) {
            int wx = wrap64i(vx);
            int idx = wy * 64 + wx;
            uint8_t tb0 = w->tiles[idx * 4 + 0];
            uint8_t tb1 = w->tiles[idx * 4 + 1];
            int kd = (tb0 >> 2) & 7;
            int stock = (tb0 >> 5) & 7;
            int st = (tb1 >> 2) & 3;
            int fire = (tb1 & B1_FIRE) != 0;
            uint32_t h = hash32((uint32_t)wx, (uint32_t)wy, w->seed + 505);

            if (ni < MAX_DRAW_ITEMS - 8) {
                if (kd == R_FRUIT && stock > 0)
                    items[ni++] = (DrawItem){(float)vy + 0.56f, (float)vx + 0.5f, (float)vy + 0.58f, wx, wy, DR_BUSH, stock, (int)(h & 1)};
                else if (kd == R_TIMBER && stock > 0)
                    items[ni++] = (DrawItem){(float)vy + 0.62f, (float)vx + 0.5f, (float)vy + 0.62f, wx, wy, DR_TREE, stock, (int)(h & 1)};
                else if (kd == R_FLINT && stock > 0)
                    items[ni++] = (DrawItem){(float)vy + 0.54f, (float)vx + 0.5f, (float)vy + 0.54f, wx, wy, DR_FLINT, stock, (int)(h & 1)};
                else if (kd == R_GAME && stock > 0)
                    items[ni++] = (DrawItem){(float)vy + 0.58f, (float)vx + 0.5f, (float)vy + 0.58f, wx, wy, DR_DEER, stock, (int)(h & 1)};
                else if (kd == R_DROP_FOOD && stock > 0)
                    items[ni++] = (DrawItem){(float)vy + 0.52f, (float)vx + 0.5f, (float)vy + 0.52f, wx, wy, DR_DROP_FOOD, stock, 0};
                else if (kd == R_DROP_MAT && stock > 0)
                    items[ni++] = (DrawItem){(float)vy + 0.52f, (float)vx + 0.5f, (float)vy + 0.52f, wx, wy, DR_DROP_MAT, stock, 0};

                if (st > 0) {
                    int owner = w->tiles[idx * 4 + 3] & 31;
                    int fact = 15, tier = 0;
                    if (owner < 16 && w->people_u8[owner * 32 + P_SLOT_MODE] == SM_ALIVE) {
                        fact = w->people_u8[owner * 32 + P_FACT] & 15;
                        if (w->people_u8[owner * 32 + P_FOLL] > 0) tier = 2;
                    }
                    // Elevate tier inside settlement clusters
                    for (int k = 0; k < n_sets; k++) {
                        float dx = torus_deltaf((float)wx + 0.5f, sets[k].cx);
                        float dy = torus_deltaf((float)wy + 0.5f, sets[k].cy);
                        if (dx * dx + dy * dy <= 25.0f) {
                            if (sets[k].tier > tier) tier = sets[k].tier;
                            if (owner >= 16) fact = sets[k].fact;
                            break;
                        }
                    }
                    int bkind = (tier == 2) ? DR_LONGHOUSE : (tier == 1 ? DR_HOUSE : DR_TENT);
                    items[ni++] = (DrawItem){(float)vy + 0.68f, (float)vx + 0.45f, (float)vy + 0.68f, wx, wy, bkind, fact, tier};
                    // Pennant flagpole right beside the structure
                    items[ni++] = (DrawItem){(float)vy + 0.72f, (float)vx - 0.14f, (float)vy + 0.72f, wx, wy, DR_FLAG, fact, 0};
                    // Occasional town fence/signpost dressing
                    if (tier >= 1 && (h & 3) == 0 && zoom >= 16.0f) {
                        items[ni++] = (DrawItem){(float)vy + 0.80f, (float)vx + 1.05f, (float)vy + 0.80f, wx, wy, DR_FENCE, 0, 0};
                    }
                }
                if (fire) {
                    float fvx = st > 0 ? (float)vx + 0.92f : (float)vx + 0.5f;
                    float fvy = st > 0 ? (float)vy + 0.76f : (float)vy + 0.58f;
                    items[ni++] = (DrawItem){fvy, fvx, fvy, wx, wy, DR_FIRE, st, 0};
                }
            }
        }
    }

    // Add living citizens (wrapped into every copy inside frustum — usually 1 copy)
    for (int i = 0; i < 16; i++) {
        const uint8_t* p = &w->people_u8[i * 32];
        if (p[P_SLOT_MODE] != SM_ALIVE) continue;
        float ix = fx->interp_x[i];
        float iy = fx->interp_y[i];
        // Choose nearest wrapped copy(s) inside screen
        for (int ox = -64; ox <= 64; ox += 64) {
            float rx = wrap64f(ix) + (float)ox;
            // shift relative to cam_x
            float best_dx = torus_deltaf(rs->cam_x, ix) + (float)ox;
            if (fabsf(best_dx) > half_w_tiles + 2.0f) continue;
            for (int oy = -64; oy <= 64; oy += 64) {
                float best_dy = torus_deltaf(rs->cam_y, iy) + (float)oy;
                if (fabsf(best_dy) > half_h_tiles + 2.0f) continue;
                float u_vx = rs->cam_x + best_dx;
                float u_vy = rs->cam_y + best_dy;
                (void)rx;
                if (ni < MAX_DRAW_ITEMS) {
                    items[ni++] = (DrawItem){u_vy + 0.16f, u_vx, u_vy + 0.16f, (int)p[P_X], (int)p[P_Y], DR_UNIT, i, 0};
                }
            }
        }
    }

    qsort(items, (size_t)ni, sizeof(DrawItem), cmp_draw_item);

    // 6. Subtle faction ground rings + elliptical shadows pass under citizens/campfires (warmup glow!)
    for (int k = 0; k < ni; k++) {
        const DrawItem* it = &items[k];
        if (it->kind != DR_FIRE) continue;
        Vector2 pos = {VID_W * 0.5f + (it->vx - rs->cam_x) * zoom, VID_H * 0.5f + (it->vy - rs->cam_y) * zoom};
        float pulse = 0.92f + 0.10f * sinf(rs->time_sec * 6.5f + (float)(it->wx + it->wy));
        float halo_r = zoom * (season == 3 ? 2.15f : 1.45f) * pulse;
        unsigned char ga = (unsigned char)(season == 3 ? 96 : 62);
        DrawCircleGradient((int)pos.x, (int)(pos.y - zoom * 0.14f), halo_r,
                           (Color){255, 172, 62, ga}, (Color){255, 120, 28, 0});
    }

    // 7. Y-Sorted Render Pass!
    Color tree_tint = (season == 2) ? (Color){255, 206, 152, 255}
                    : (season == 3) ? (Color){212, 224, 236, 255}
                    : (season == 1) ? (Color){255, 250, 226, 255} : WHITE;
    Color bldg_tint = (season == 3) ? (Color){226, 232, 240, 255} : WHITE;

    for (int k = 0; k < ni; k++) {
        const DrawItem* it = &items[k];
        Vector2 pos = {VID_W * 0.5f + (it->vx - rs->cam_x) * zoom, VID_H * 0.5f + (it->vy - rs->cam_y) * zoom};

        switch (it->kind) {
            case DR_BUSH: {
                float sz = zoom * (0.86f + 0.045f * it->aux);
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.30f, sz * 0.11f, (Color){18, 28, 16, 85});
                draw_sprite_grounded(sp->world, 0, 0, pos, sz, 103.0f / 128.0f, it->aux2, tree_tint);
                break;
            }
            case DR_TREE: {
                float sz = zoom * (1.28f + 0.055f * it->aux);
                float sway = sinf(rs->time_sec * 1.4f + it->wx * 1.3f + it->wy * 0.7f) * zoom * 0.02f;
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.32f, sz * 0.11f, (Color){16, 26, 14, 95});
                draw_sprite_grounded(sp->world, 1, 0, (Vector2){pos.x + sway * 0.4f, pos.y}, sz, 115.0f / 128.0f, it->aux2, tree_tint);
                break;
            }
            case DR_FLINT: {
                float sz = zoom * (0.90f + 0.04f * it->aux);
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.32f, sz * 0.11f, (Color){22, 24, 28, 85});
                draw_sprite_grounded(sp->world, 2, 0, pos, sz, 108.0f / 128.0f, it->aux2, bldg_tint);
                break;
            }
            case DR_DEER: {
                float bob = sinf(rs->time_sec * 2.6f + it->wx * 2.1f) * zoom * 0.03f;
                float sz = zoom * 1.05f;
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.28f, sz * 0.10f, (Color){18, 28, 16, 90});
                draw_sprite_grounded(sp->world, 3, 0, (Vector2){pos.x, pos.y + bob}, sz, 112.0f / 128.0f, it->aux2, WHITE);
                break;
            }
            case DR_DROP_FOOD: {
                float bob = fabsf(sinf(rs->time_sec * 2.8f + it->wx)) * zoom * 0.05f;
                float sz = zoom * 0.72f;
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.28f, sz * 0.10f, (Color){18, 24, 16, 80});
                draw_sprite_grounded(sp->world, 0, 2, (Vector2){pos.x, pos.y - bob}, sz, 104.0f / 128.0f, 0, WHITE);
                break;
            }
            case DR_DROP_MAT: {
                float sz = zoom * 0.76f;
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.30f, sz * 0.10f, (Color){18, 24, 16, 80});
                draw_sprite_grounded(sp->world, 1, 2, pos, sz, 104.0f / 128.0f, 0, WHITE);
                break;
            }
            case DR_TENT: {
                float sz = zoom * 1.48f;
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.36f, sz * 0.12f, (Color){16, 20, 14, 105});
                draw_sprite_grounded(sp->world, 0, 1, pos, sz, 111.0f / 128.0f, 0, bldg_tint);
                break;
            }
            case DR_HOUSE: {
                float sz = zoom * 1.72f;
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.38f, sz * 0.13f, (Color){16, 20, 14, 112});
                draw_sprite_grounded(sp->world, 1, 1, pos, sz, 117.0f / 128.0f, 0, bldg_tint);
                break;
            }
            case DR_LONGHOUSE: {
                float sz = zoom * 1.88f;
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.40f, sz * 0.14f, (Color){16, 20, 14, 118});
                draw_sprite_grounded(sp->world, 2, 1, pos, sz, 115.0f / 128.0f, 0, bldg_tint);
                break;
            }
            case DR_FLAG: {
                float sz = zoom * 1.05f;
                Color fc = FACT_PALETTE[it->aux & 15];
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.14f, sz * 0.06f, (Color){16, 20, 14, 90});
                draw_sprite_grounded(sp->world, 2, 2, pos, sz, 110.0f / 128.0f, 0, WHITE);
                // Tinted banner cloth overlay (exact cell alignment)
                Rectangle src = {2.0f, 2.0f, 124.0f, 124.0f};
                Rectangle dst = {pos.x, pos.y, sz, sz};
                Vector2 orig = {sz * 0.5f, sz * (110.0f / 128.0f)};
                DrawTexturePro(sp->flag_cloth, src, dst, orig, 0.0f, fc);
                break;
            }
            case DR_FENCE: {
                float sz = zoom * 0.90f;
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.28f, sz * 0.08f, (Color){16, 20, 14, 75});
                draw_sprite_grounded(sp->world, 3, 2, pos, sz, 107.0f / 128.0f, 0, bldg_tint);
                break;
            }
            case DR_FIRE: {
                float flick = 1.0f + 0.08f * sinf(rs->time_sec * 12.0f + (float)(it->wx * 3 + it->wy));
                float sz = zoom * 0.88f * flick;
                DrawEllipse((int)pos.x, (int)pos.y, sz * 0.30f, sz * 0.12f, (Color){24, 18, 12, 95});
                draw_sprite_grounded(sp->world, 3, 1, pos, sz, 108.0f / 128.0f, 0, WHITE);
                break;
            }
            case DR_UNIT: {
                int s = it->aux;
                const uint8_t* p = &w->people_u8[s * 32];
                int fact = p[P_FACT] & 15;
                Color fc = FACT_PALETTE[fact];
                int is_hero = (s == rs->hero_slot);
                int is_juv = (p[P_STAT] & ST_JUV) != 0;
                int is_lead = p[P_FOLL] > 0;
                int moving = (fabsf(torus_deltaf(fx->prev_x[s], fx->cur_x[s])) > 0.02f ||
                              fabsf(torus_deltaf(fx->prev_y[s], fx->cur_y[s])) > 0.02f);

                // Faction-colored ground ring + Hero highlight pulse
                float ring_rx = zoom * (is_juv ? 0.28f : 0.36f);
                float ring_ry = ring_rx * 0.42f;
                if (is_hero && close_a > 0.05f) {
                    float hp = 1.0f + 0.18f * sinf(rs->time_sec * 5.0f);
                    DrawEllipseLines((int)pos.x, (int)pos.y, ring_rx * 1.45f * hp, ring_ry * 1.45f * hp,
                                     (Color){255, 224, 106, (unsigned char)(210 * close_a)});
                }
                DrawEllipse((int)pos.x, (int)pos.y, ring_rx * 1.15f, ring_ry * 1.15f,
                            (Color){fc.r, fc.g, fc.b, 85});
                DrawEllipseLines((int)pos.x, (int)pos.y, ring_rx, ring_ry,
                                 (Color){fc.r, fc.g, fc.b, 230});
                DrawEllipse((int)pos.x, (int)pos.y, ring_rx * 0.85f, ring_ry * 0.85f,
                            (Color){12, 18, 12, 110});

                // Select crisp unit sprite (P_SEX == 0 is FEMALE, P_SEX == 1 is MALE!)
                int col = 0, row = 0;
                if (is_juv) { col = 0; row = 1; }
                else if (is_lead) { col = 1; row = 1; }
                else if (p[P_ARMOR] >= 2 || p[P_WEAP] >= 2) { col = 3; row = 1; }
                else if (p[P_WEAP] >= 1 || p[P_ARMOR] == 1) { col = 2; row = 1; }
                else {
                    int walk_frame = moving && (sinf(rs->sub_t * 3.14159f * 2.0f) > 0.0f || (rs->frame_idx & 4));
                    if (p[P_SEX] == 0) { col = walk_frame ? 3 : 2; row = 0; } // Female
                    else { col = walk_frame ? 1 : 0; row = 0; }               // Male
                }

                float hop = moving ? fabsf(sinf(rs->sub_t * 3.14159f)) * zoom * 0.11f : 0.0f;
                float sz = zoom * (is_juv ? 0.96f : (is_lead ? 1.32f : 1.22f));
                Color utint = (fx->hit_flash[s] > 0.15f) ? (Color){255, 165, 155, 255} : WHITE;
                int flip_x = !fx->face_right[s];
                draw_sprite_grounded(sp->units, col, row, (Vector2){pos.x, pos.y - hop}, sz, 111.0f / 128.0f, flip_x, utint);

                // Golden crown above leaders (P_FOLL > 0) + subtle pulsing expecting-mother ring
                if (is_lead && zoom >= 14.0f) {
                    float cb = sinf(rs->time_sec * 3.2f + s) * zoom * 0.025f;
                    draw_sprite_grounded(sp->units, 1, 2, (Vector2){pos.x, pos.y - sz * 0.90f - hop + cb},
                                         zoom * 0.38f, 0.5f, 0, WHITE);
                }
                if ((p[P_STAT] & ST_GEST) && close_a > 0.1f) {
                    float gp = 1.0f + 0.12f * sinf(rs->time_sec * 4.5f + s);
                    DrawEllipseLines((int)pos.x, (int)pos.y, ring_rx * 1.32f * gp, ring_ry * 1.32f * gp,
                                     (Color){248, 128, 182, (unsigned char)(200 * close_a)});
                }

                // Macro crisp faction dot when zoomed far out so units stay unmistakable
                if (macro_a > 0.15f) {
                    float r = clampf(zoom * 0.38f, 3.8f, 5.5f);
                    DrawCircleV((Vector2){pos.x, pos.y - zoom * 0.22f}, r + 1.5f, (Color){16, 22, 26, (unsigned char)(macro_a * 220)});
                    DrawCircleV((Vector2){pos.x, pos.y - zoom * 0.22f}, r, (Color){fc.r, fc.g, fc.b, (unsigned char)(macro_a * 240)});
                }
                break;
            }
        }
    }

    // 8. Ambient World Particles (delicate translucent smoke, sparks, petals, leaves, snow!)
    for (int i = 0; i < fx->n_parts; i++) {
        const Particle* pt = &fx->parts[i];
        float life_f = pt->life / pt->max_life;
        float alpha = (pt->kind == 0) ? (1.0f - life_f) * 0.34f : (1.0f - life_f);
        if (pt->kind == 3) alpha = sinf(life_f * 3.14159f) * 0.46f;
        Vector2 sp_pos = world_to_screen(pt->x, pt->y, rs->cam_x, rs->cam_y, zoom);
        if (sp_pos.x < -20 || sp_pos.x > VID_W + 20 || sp_pos.y < -20 || sp_pos.y > VID_H + 20) continue;
        Color c = pt->col;
        c.a = (unsigned char)clampf(alpha * (float)pt->col.a, 0.0f, 255.0f);
        float scale = clampf(zoom / 40.0f, 0.45f, 1.1f);
        if (pt->kind == 3) {
            // Gentle horizontal flutter & tilted petal/leaf ellipse (never opaque polka-dots!)
            float sway = sinf(rs->time_sec * 3.1f + (float)i * 1.7f) * 5.0f * scale;
            float rx = pt->size * scale * 1.15f;
            float ry = pt->size * scale * 0.60f;
            DrawEllipse((int)(sp_pos.x + sway), (int)sp_pos.y, rx, ry, c);
        } else {
            float sz = pt->size * (pt->kind == 0 ? (0.65f + 1.35f * life_f) : 1.0f);
            DrawCircleV(sp_pos, sz * scale, c);
        }
    }

    // 9. Close-Zoom Live Tossed-Item Arcs (0.3s, tracks live citizen positions!)
    if (close_a > 0.05f) {
        for (int i = 0; i < fx->n_toss; i++) {
            const TossArc* ta = &fx->toss[i];
            float t = (float)ta->age / (float)ta->max_age;
            int src = (ta->src_slot >= 0 && w->people_u8[ta->src_slot * 32 + P_SLOT_MODE] == SM_ALIVE) ? ta->src_slot : -1;
            int dst = (ta->dst_slot >= 0 && w->people_u8[ta->dst_slot * 32 + P_SLOT_MODE] == SM_ALIVE) ? ta->dst_slot : -1;
            float sx = src >= 0 ? fx->interp_x[src] : ta->sx0;
            float sy = src >= 0 ? fx->interp_y[src] : ta->sy0;
            float dx = dst >= 0 ? fx->interp_x[dst] : ta->dx0;
            float dy = dst >= 0 ? fx->interp_y[dst] : ta->dy0;
            float ddx = torus_deltaf(sx, dx), ddy = torus_deltaf(sy, dy);
            if (fabsf(ddx) > 10.0f || fabsf(ddy) > 10.0f) continue;
            float cur_wx = wrap64f(sx + ddx * t);
            float cur_wy = wrap64f(sy + ddy * t);
            Vector2 p = world_to_screen(cur_wx, cur_wy, rs->cam_x, rs->cam_y, zoom);
            p.y -= zoom * 0.45f + sinf(t * 3.14159f) * zoom * 0.95f;
            float isz = zoom * 0.54f;
            Color tint = {255, 255, 255, (unsigned char)(close_a * 255)};
            if (ta->kind == R_DROP_FOOD) draw_sprite_grounded(sp->world, 0, 2, p, isz, 0.5f, 0, tint);
            else if (ta->kind == R_DROP_MAT) draw_sprite_grounded(sp->world, 1, 2, p, isz, 0.5f, 0, tint);
            else draw_sprite_grounded(sp->world, 2, 3, p, isz, 0.5f, 0, tint);
        }
    }

    // 10. Close-Zoom Floating Action Icon Bubbles (NO giant lasers, de-stacked per citizen!)
    if (close_a > 0.05f) {
        int b_count_tok[16] = {0};
        for (int i = 0; i < fx->n_bubbles; i++) {
            const ActionBubble* b = &fx->bubbles[i];
            float t = (float)b->age / (float)b->max_age;
            int dst = (b->dst_slot >= 0 && w->people_u8[b->dst_slot * 32 + P_SLOT_MODE] == SM_ALIVE) ? b->dst_slot : -1;
            float wx = dst >= 0 ? fx->interp_x[dst] : b->x;
            float wy = dst >= 0 ? fx->interp_y[dst] : b->y;
            Vector2 p = world_to_screen(wx, wy, rs->cam_x, rs->cam_y, zoom);
            float pop = t < 0.16f ? (0.5f + 0.72f * (t / 0.16f)) : (t < 0.28f ? lerpf(1.22f, 1.0f, (t - 0.16f) / 0.12f) : 1.0f);
            float fade = (t > 0.65f ? (1.0f - (t - 0.65f) / 0.35f) : 1.0f) * close_a;
            float rad = clampf(zoom * 0.31f, 10.0f, 15.5f) * pop;
            // Clear chief crown & injured HP bar cleanly; fan multiple different bubbles left/right!
            float extra_h = (dst >= 0 && w->people_u8[dst * 32 + P_FOLL] > 0) ? 0.42f : 0.18f;
            int slot_ord = (dst >= 0) ? b_count_tok[dst]++ : 0;
            float fan_x = (slot_ord == 0) ? 0.0f : ((slot_ord & 1) ? 1.0f : -1.0f) * (14.0f * (float)((slot_ord + 1) / 2));
            p.x += fan_x;
            p.y -= zoom * (1.22f + extra_h) + t * 28.0f;

            // Soft cream circular bubble with colored rim
            Color ec = event_accent(b->kind);
            DrawCircleV((Vector2){p.x, p.y + 2}, rad, (Color){12, 18, 22, (unsigned char)(fade * 95)});
            DrawCircleV(p, rad, (Color){250, 244, 228, (unsigned char)(fade * 242)});
            DrawCircleLines((int)p.x, (int)p.y, rad, (Color){ec.r, ec.g, ec.b, (unsigned char)(fade * 245)});

            // Crisp icon inside bubble from sprites_world/sprites_units
            Texture2D tex = sp->world;
            int col = 1, row = 3;
            if (b->kind == EV_DAMAGE) { tex = sp->world; col = 0; row = 3; }
            else if (b->kind == EV_RECV_FOOD || b->kind == EV_RECV_MAT) { tex = sp->world; col = 1; row = 3; }
            else if (b->kind == EV_TRADE) { tex = sp->world; col = 2; row = 3; }
            else if (b->kind == EV_PROTECT) { tex = sp->world; col = 3; row = 3; }
            else if (b->kind == VEV_BIRTH || b->kind == VEV_CONCEIVE) { tex = sp->units; col = 0; row = 2; }
            else if (b->kind == EV_RECRUIT) { tex = sp->units; col = 1; row = 2; }
            else if (b->kind == EV_HEAL) { tex = sp->units; col = 2; row = 2; }
            else if (b->kind == VEV_DEATH) { tex = sp->units; col = 3; row = 2; }
            draw_sprite_grounded(tex, col, row, p, rad * 1.72f, 0.52f, 0, (Color){255, 255, 255, (unsigned char)(fade * 255)});
        }
    }

    // 11. Close-Zoom Citizen Nameplates & Injured-Only HP Bars
    if (name_a > 0.04f) {
        Vector2 placed[16];
        int n_placed = 0;
        for (int i = 0; i < 16; i++) {
            const uint8_t* p = &w->people_u8[i * 32];
            if (p[P_SLOT_MODE] != SM_ALIVE) continue;
            Vector2 sp_pos = world_to_screen(fx->interp_x[i], fx->interp_y[i], rs->cam_x, rs->cam_y, zoom);
            if (sp_pos.x < -60 || sp_pos.x > VID_W + 60 || sp_pos.y < 36 || sp_pos.y > VID_H + 30) continue;

            const char* name = get_slot_name(nt, w, i);
            int is_hero = (i == rs->hero_slot);
            float ly = clampf(sp_pos.y + 18.0f, 62.0f, VID_H - 18.0f);
            // Gentle de-overlap nudge if another nameplate sits close
            for (int k = 0; k < n_placed; k++) {
                if (fabsf(placed[k].x - sp_pos.x) < 56.0f && fabsf(placed[k].y - ly) < 17.0f) {
                    ly = placed[k].y + 17.0f;
                }
            }
            if (n_placed < 16) placed[n_placed++] = (Vector2){sp_pos.x, ly};

            // Injured-only compact HP bar above head (below bubble!)
            if (p[P_HP] < 26 || fx->hit_flash[i] > 0.05f) {
                float hpf = clampf((float)p[P_HP] / 32.0f, 0.0f, 1.0f);
                float bw = 28.0f;
                float bx = sp_pos.x - bw * 0.5f;
                float by = sp_pos.y - zoom * (p[P_FOLL] > 0 ? 1.38f : 1.08f);
                if (by > 52.0f) {
                    DrawRectangleRounded((Rectangle){bx - 1, by - 1, bw + 2, 6}, 0.5f, 4,
                                         (Color){12, 16, 20, (unsigned char)(name_a * 210)});
                    Color hc = hpf > 0.45f ? (Color){78, 212, 108, (unsigned char)(name_a * 245)}
                                           : (Color){236, 76, 68, (unsigned char)(name_a * 245)};
                    DrawRectangleRounded((Rectangle){bx, by, bw * hpf, 4}, 0.5f, 4, hc);
                }
            }

            // Crisp translucent nameplate pill
            Color fc = FACT_PALETTE[p[P_FACT] & 15];
            Vector2 tsz = MeasureTextEx(font_ui, name, 12.0f, 0.3f);
            float pw = tsz.x + 18.0f, ph = 16.0f;
            Rectangle pr = {sp_pos.x - pw * 0.5f, ly - ph * 0.5f, pw, ph};
            Color bg = is_hero ? (Color){44, 34, 16, (unsigned char)(name_a * 228)}
                               : (Color){14, 22, 28, (unsigned char)(name_a * 204)};
            Color bd = is_hero ? (Color){246, 206, 98, (unsigned char)(name_a * 240)}
                               : (Color){fc.r, fc.g, fc.b, (unsigned char)(name_a * 170)};
            DrawRectangleRounded(pr, 0.5f, 6, bg);
            DrawRectangleRoundedLinesEx(pr, 0.5f, 6, 1.0f, bd);
            DrawCircle((int)(pr.x + 6.5f), (int)(pr.y + ph * 0.5f), 2.8f,
                       (Color){fc.r, fc.g, fc.b, (unsigned char)(name_a * 255)});
            DrawTextEx(font_ui, name, (Vector2){pr.x + 12.5f, pr.y + 2.0f}, 12.0f, 0.3f,
                       (Color){246, 248, 250, (unsigned char)(name_a * 255)});
        }
    }

    // 12. Strategic God-Game Map Overlays (macro_alpha!)
    if (macro_a > 0.04f) {
        // 12a. Dimmed seamless torus wings outside the brass 64x64 cartographic realm box!
        Vector2 r_tl = world_to_screen(rs->realm_cx - 32.0f, rs->realm_cy - 32.0f, rs->cam_x, rs->cam_y, zoom);
        float rw = 64.0f * zoom, rh = 64.0f * zoom;
        // Handle edge case when zoomed out at 11.25 -> rw == 720, rh == 720!
        if (r_tl.x > 0.0f) DrawRectangle(0, 0, (int)r_tl.x, VID_H, (Color){12, 18, 24, (unsigned char)(macro_a * 138)});
        if (r_tl.x + rw < VID_W) DrawRectangle((int)(r_tl.x + rw), 0, (int)(VID_W - (r_tl.x + rw) + 2), VID_H, (Color){12, 18, 24, (unsigned char)(macro_a * 138)});
        if (r_tl.y > 0.0f) DrawRectangle((int)fmaxf(0, r_tl.x), 0, (int)rw, (int)r_tl.y, (Color){12, 18, 24, (unsigned char)(macro_a * 138)});
        if (r_tl.y + rh < VID_H) DrawRectangle((int)fmaxf(0, r_tl.x), (int)(r_tl.y + rh), (int)rw, (int)(VID_H - (r_tl.y + rh) + 2), (Color){12, 18, 24, (unsigned char)(macro_a * 138)});

        // Brass cartographic realm border + coordinate ticks
        Color brass = {224, 192, 118, (unsigned char)(macro_a * 220)};
        Color brass_dim = {224, 192, 118, (unsigned char)(macro_a * 95)};
        DrawRectangleLinesEx((Rectangle){r_tl.x, r_tl.y, rw, rh}, 2.0f, brass);
        DrawRectangleLinesEx((Rectangle){r_tl.x - 4, r_tl.y - 4, rw + 8, rh + 8}, 1.0f, brass_dim);
        for (int g = 0; g <= 64; g += 16) {
            float gx = r_tl.x + g * zoom;
            float gy = r_tl.y + g * zoom;
            if (g > 0 && g < 64) {
                DrawLine((int)gx, (int)fmaxf(0, r_tl.y), (int)gx, (int)fminf(VID_H, r_tl.y + rh), (Color){255, 242, 200, (unsigned char)(macro_a * 24)});
                DrawLine((int)fmaxf(0, r_tl.x), (int)gy, (int)fminf(VID_W, r_tl.x + rw), (int)gy, (Color){255, 242, 200, (unsigned char)(macro_a * 24)});
                char lbl[8];
                int wx_lbl = wrap64i((int)roundf(rs->realm_cx - 32.0f) + g);
                snprintf(lbl, sizeof(lbl), "%02d", wx_lbl);
                DrawTextEx(font_mono, lbl, (Vector2){gx - 8, VID_H - 18}, 10.5f, 0.5f, brass);
                int wy_lbl = wrap64i((int)roundf(rs->realm_cy - 32.0f) + g);
                snprintf(lbl, sizeof(lbl), "%02d", wy_lbl);
                DrawTextEx(font_mono, lbl, (Vector2){r_tl.x + 5, gy - 6}, 10.5f, 0.5f, brass);
            }
        }

        // 12b. Pulsing Seasonal Resource Hotspot Contours + Exact tri_wave(q+1) Migration Arrows!
        for (int k = 0; k < NUM_HOTSPOTS; k++) {
            const uint8_t* hb = &w->hotspots[k * 8];
            float hx = (float)hb[0] + 0.5f;
            float hy = (float)hb[1] + 0.5f;
            int q = hb[4] & 63;
            int kind = hb[5] & 7;
            // Exact next-step velocity direction from ocean/civ/blood_pkg/lib.blood
            float vx = (float)(tri_wave(q + 1) - tri_wave(q));
            float vy = (float)(tri_wave(q + 17) - tri_wave(q + 16));
            float vlen = sqrtf(vx * vx + vy * vy);
            if (vlen < 0.01f) { vx = 1.0f; vy = 0.0f; vlen = 1.0f; }
            vx /= vlen; vy /= vlen;

            Color hc = (kind == R_FRUIT) ? (Color){236, 98, 108, 255}
                     : (kind == R_GAME)  ? (Color){232, 162, 68, 255}
                     : (kind == R_TIMBER)? (Color){88, 206, 122, 255}
                     :                     (Color){132, 182, 232, 255};
            const char* hname = (kind == R_FRUIT) ? "FRUIT GROVE"
                              : (kind == R_GAME)  ? "GAME HERD"
                              : (kind == R_TIMBER)? "TIMBER STAND"
                              :                     "FLINT VEIN";
            Vector2 hp = world_to_screen(hx, hy, rs->cam_x, rs->cam_y, zoom);
            if (hp.x < r_tl.x - 40 || hp.x > r_tl.x + rw + 40) continue;
            float pulse = 1.0f + 0.06f * sinf(rs->time_sec * 3.0f + k * 1.4f);
            float rad = 5.4f * zoom * pulse;

            // Pulsing soft dashed circle contour
            Color ring_c = {hc.r, hc.g, hc.b, (unsigned char)(macro_a * 175)};
            Color fill_c = {hc.r, hc.g, hc.b, (unsigned char)(macro_a * 22)};
            DrawCircleV(hp, rad, fill_c);
            const int dsegs = 28;
            for (int d = 0; d < dsegs; d += 2) {
                float a0 = (float)d * (6.28318f / dsegs) + rs->time_sec * 0.15f;
                float a1 = (float)(d + 1.2f) * (6.28318f / dsegs) + rs->time_sec * 0.15f;
                Vector2 p0 = {hp.x + cosf(a0) * rad, hp.y + sinf(a0) * rad};
                Vector2 p1 = {hp.x + cosf(a1) * rad, hp.y + sinf(a1) * rad};
                DrawLineEx(p0, p1, 1.8f, ring_c);
            }
            // Migration velocity arrow
            Vector2 a0 = {hp.x + vx * (rad * 0.45f), hp.y + vy * (rad * 0.45f)};
            Vector2 a1 = {hp.x + vx * (rad + 22.0f), hp.y + vy * (rad + 22.0f)};
            Vector2 perp = {-vy, vx};
            Color ac = {hc.r, hc.g, hc.b, (unsigned char)(macro_a * 235)};
            DrawLineEx(a0, a1, 2.2f, ac);
            DrawTriangle(a1,
                         (Vector2){a1.x - vx * 8.5f - perp.x * 4.5f, a1.y - vy * 8.5f - perp.y * 4.5f},
                         (Vector2){a1.x - vx * 8.5f + perp.x * 4.5f, a1.y - vy * 8.5f + perp.y * 4.5f}, ac);
            draw_pill(font_mono, hname, hp.x, hp.y + rad + 10.0f, 9.5f,
                      (Color){14, 22, 28, (unsigned char)(macro_a * 195)},
                      (Color){hc.r, hc.g, hc.b, (unsigned char)(macro_a * 175)},
                      (Color){hc.r, hc.g, hc.b, (unsigned char)(macro_a * 255)});
        }

        // 12c. Strategic Curved Quadratic Bezier Flow Arcs (clipped strictly inside the 64x64 realm box!)
        BeginScissorMode((int)fmaxf(0.0f, r_tl.x), (int)fmaxf(0.0f, r_tl.y), (int)fminf(VID_W, rw), (int)fminf(VID_H, rh));
        for (int i = 0; i < fx->n_flows; i++) {
            const MacroFlowArc* fl = &fx->flows[i];
            float fade = (1.0f - (float)fl->age / (float)fl->max_age);
            if (fade <= 0.0f) continue;
            fade = clampf(fade * 1.4f, 0.0f, 1.0f) * macro_a;
            int src = (fl->src_slot >= 0 && w->people_u8[fl->src_slot * 32 + P_SLOT_MODE] == SM_ALIVE) ? fl->src_slot : -1;
            int dst = (fl->dst_slot >= 0 && w->people_u8[fl->dst_slot * 32 + P_SLOT_MODE] == SM_ALIVE) ? fl->dst_slot : -1;
            float sx = src >= 0 ? fx->interp_x[src] : fl->sx0;
            float sy = src >= 0 ? fx->interp_y[src] : fl->sy0;
            float dx = dst >= 0 ? fx->interp_x[dst] : fl->dx0;
            float dy = dst >= 0 ? fx->interp_y[dst] : fl->dy0;
            float ddx = torus_deltaf(sx, dx), ddy = torus_deltaf(sy, dy);
            if (fabsf(ddx) < 0.8f && fabsf(ddy) < 0.8f) continue;
            Vector2 pa = world_to_screen(sx, sy, rs->cam_x, rs->cam_y, zoom);
            Vector2 pb = {pa.x + ddx * zoom, pa.y + ddy * zoom};
            // Skip arcs that wrap out past the cartographic frame border!
            if (pa.x < r_tl.x + 8 || pa.x > r_tl.x + rw - 8 || pb.x < r_tl.x + 8 || pb.x > r_tl.x + rw - 8) continue;
            if (pa.y < r_tl.y + 8 || pa.y > r_tl.y + rh - 8 || pb.y < r_tl.y + 8 || pb.y > r_tl.y + rh - 8) continue;
            Color ac = event_accent(fl->kind);
            draw_macro_flow_arc(pa, pb, ac, rs->time_sec * 1.6f + i * 0.37f, fade, 2.0f);
        }
        EndScissorMode();

        // Macro pill collision-avoidance tracker
        Rectangle placed_m[32];
        int n_pm = 0;

        // 12d. Named Settlement Pins over camp clusters (clamped clear of top bar!)
        for (int k = 0; k < n_sets; k++) {
            Vector2 sp_pos = world_to_screen(sets[k].cx, sets[k].cy, rs->cam_x, rs->cam_y, zoom);
            if (sp_pos.x < r_tl.x + 12 || sp_pos.x > r_tl.x + rw - 12) continue;
            Color fc = FACT_PALETTE[sets[k].fact & 15];
            DrawCircleV(sp_pos, 5.5f, (Color){16, 22, 26, (unsigned char)(macro_a * 240)});
            DrawCircleV(sp_pos, 3.8f, (Color){fc.r, fc.g, fc.b, (unsigned char)(macro_a * 255)});
            float px = clampf(sp_pos.x, r_tl.x + 62.0f, r_tl.x + rw - 62.0f);
            float py = clampf(sp_pos.y - 16.0f, 64.0f, VID_H - 22.0f);
            for (int m = 0; m < n_pm; m++) {
                if (fabsf(placed_m[m].x - px) < 110.0f && fabsf(placed_m[m].y - py) < 20.0f) {
                    py = (py > VID_H - 52.0f) ? placed_m[m].y - 22.0f : placed_m[m].y + 22.0f;
                }
            }
            if (px < 420.0f && py > 576.0f) py = 576.0f; // clear bottom-left Chronicle card
            py = clampf(py, 64.0f, VID_H - 22.0f);
            if (n_pm < 32) placed_m[n_pm++] = (Rectangle){px, py, 108.0f, 18.0f};
            draw_pill(font_ui, sets[k].name, px, py, 11.0f,
                      (Color){14, 22, 28, (unsigned char)(macro_a * 224)},
                      (Color){224, 192, 118, (unsigned char)(macro_a * 195)},
                      (Color){248, 244, 232, (unsigned char)(macro_a * 255)});
        }

        // 12e. Clan Territory Emblem Pills at each active faction's centroid (ASCII safe!)
        int fcnt[16] = {0};
        float fsx[16] = {0}, fsy[16] = {0}, frefx[16] = {0}, frefy[16] = {0};
        for (int i = 0; i < 16; i++) {
            const uint8_t* p = &w->people_u8[i * 32];
            if (p[P_SLOT_MODE] != SM_ALIVE) continue;
            int f = p[P_FACT] & 15;
            if (fcnt[f] == 0) { frefx[f] = fx->interp_x[i]; frefy[f] = fx->interp_y[i]; }
            fsx[f] += torus_deltaf(frefx[f], fx->interp_x[i]);
            fsy[f] += torus_deltaf(frefy[f], fx->interp_y[i]);
            fcnt[f]++;
        }
        for (int f = 0; f < 16; f++) {
            if (fcnt[f] < 2) continue;
            float cx = wrap64f(frefx[f] + fsx[f] / fcnt[f]);
            float cy = wrap64f(frefy[f] + fsy[f] / fcnt[f]);
            Vector2 cp = world_to_screen(cx, cy, rs->cam_x, rs->cam_y, zoom);
            if (cp.x < r_tl.x + 12 || cp.x > r_tl.x + rw - 12) continue;
            float px = clampf(cp.x, r_tl.x + 56.0f, r_tl.x + rw - 56.0f);
            float py = clampf(cp.y + 22.0f, 64.0f, VID_H - 22.0f);
            for (int m = 0; m < n_pm; m++) {
                if (fabsf(placed_m[m].x - px) < 104.0f && fabsf(placed_m[m].y - py) < 21.0f) {
                    py = (placed_m[m].y > VID_H - 50.0f) ? placed_m[m].y - 22.0f : placed_m[m].y + 22.0f;
                }
            }
            if (px < 420.0f && py > 576.0f) py = 576.0f;
            py = clampf(py, 64.0f, VID_H - 22.0f);
            if (n_pm < 32) placed_m[n_pm++] = (Rectangle){px, py, 98.0f, 18.0f};
            Color fc = FACT_PALETTE[f];
            char tag[32];
            snprintf(tag, sizeof(tag), "%s | %d", CLAN_NAMES[f], fcnt[f]);
            draw_pill(font_mono, tag, px, py, 10.5f,
                      (Color){(unsigned char)(fc.r / 4), (unsigned char)(fc.g / 4), (unsigned char)(fc.b / 4), (unsigned char)(macro_a * 232)},
                      (Color){fc.r, fc.g, fc.b, (unsigned char)(macro_a * 245)},
                      (Color){250, 252, 255, (unsigned char)(macro_a * 255)});
        }
    }

    // -------------------- Sleek Minimal God-Game HUD --------------------
    int alive_cnt = 0;
    for (int i = 0; i < 16; i++) if (w->people_u8[i * 32 + P_SLOT_MODE] == SM_ALIVE) alive_cnt++;
    int camp_cnt = 0;
    for (int i = 0; i < MAP_N; i++) if (((w->tiles[i * 4 + 1] >> 2) & 3) > 0) camp_cnt++;

    // Soft top & bottom subtle vignette strip for ultra-clean readability
    DrawRectangleGradientV(0, 0, VID_W, 74, (Color){10, 16, 20, 130}, (Color){10, 16, 20, 0});
    DrawRectangleGradientV(0, VID_H - 96, VID_W, 96, (Color){10, 16, 20, 0}, (Color){10, 16, 20, 120});

    // Top Floating Translucent Glass Bar (38px tall)
    Rectangle topbar = {16, 10, VID_W - 32, 38};
    DrawRectangleRounded(topbar, 0.35f, 8, (Color){14, 22, 28, 212});
    DrawRectangleRoundedLinesEx(topbar, 0.35f, 8, 1.0f, (Color){222, 192, 122, 115});

    static const char* ACT_TITLES[4] = {
        "ACT I  |  DAWN IN THE VALLEY",
        "ACT II |  THE LIVING REALM",
        "ACT III |  HEART OF THE CLAN",
        "ACT IV |  TURNING SEASONS"
    };
    DrawCircle(34, 29, 5.0f, (Color){238, 196, 98, 255});
    DrawTextEx(font_ui, "PUFFER CIVILIZATION", (Vector2){46, 20}, 15.0f, 0.5f, (Color){248, 244, 232, 255});
    DrawCircle(227, 29, 2.2f, (Color){168, 178, 186, 220});
    DrawTextEx(font_mono, ACT_TITLES[rs->act_idx & 3], (Vector2){238, 22}, 11.5f, 0.35f, (Color){224, 196, 128, 245});

    // Center Season Badge + Year + Progress Bar
    int year = (int)(w->tick / 1024) + 1;
    Rectangle sb = {504, 18, 72, 22};
    DrawRectangleRounded(sb, 0.5f, 6, SEASON_BADGE_COLS[season]);
    Vector2 ssz = MeasureTextEx(font_mono, SEASON_NAMES[season], 11.0f, 0.4f);
    DrawTextEx(font_mono, SEASON_NAMES[season], (Vector2){sb.x + (sb.width - ssz.x) * 0.5f, sb.y + 5.5f}, 11.0f, 0.4f, WHITE);

    char clk[40];
    snprintf(clk, sizeof(clk), "YR %d | t%04u", year, w->tick);
    DrawTextEx(font_mono, clk, (Vector2){586, 21}, 12.0f, 0.35f, (Color){236, 240, 244, 250});
    // Slim seasonal progress bar
    Rectangle ptrack = {692, 26, 92, 6};
    DrawRectangleRounded(ptrack, 0.5f, 4, (Color){255, 255, 255, 42});
    DrawRectangleRounded((Rectangle){ptrack.x, ptrack.y, ptrack.width * season_frac, ptrack.height}, 0.5f, 4, SEASON_BADGE_COLS[season]);

    // Right Compact Counters
    char stats[128];
    snprintf(stats, sizeof(stats), "POP %2d   CAMPS %2d   GIFTS %3u   BARTER %2u   BIRTHS %2u",
             alive_cnt, camp_cnt, w->ep_gifts, w->ep_barters, w->ep_births);
    Vector2 stsz = MeasureTextEx(font_mono, stats, 11.5f, 0.35f);
    DrawTextEx(font_mono, stats, (Vector2){VID_W - 30 - stsz.x, 22}, 11.5f, 0.35f, (Color){232, 238, 242, 245});

    // Bottom-Left Hero Citizen Focus Card (fades smoothly out at macro zoom)
    if (close_a > 0.05f && rs->hero_slot >= 0 && rs->hero_slot < 16) {
        int hs = rs->hero_slot;
        if (w->people_u8[hs * 32 + P_SLOT_MODE] == SM_ALIVE) {
            const uint8_t* hp = &w->people_u8[hs * 32];
            Color fc = FACT_PALETTE[hp[P_FACT] & 15];
            Rectangle card = {16, 496, 304, 88};
            DrawRectangleRounded(card, 0.16f, 8, (Color){14, 22, 28, (unsigned char)(close_a * 218)});
            DrawRectangleRoundedLinesEx(card, 0.16f, 8, 1.0f, (Color){224, 192, 118, (unsigned char)(close_a * 165)});

            // Portrait frame
            Rectangle av = {28, 509, 62, 62};
            DrawRectangleRounded(av, 0.22f, 8, (Color){(unsigned char)(fc.r / 3), (unsigned char)(fc.g / 3), (unsigned char)(fc.b / 3), (unsigned char)(close_a * 235)});
            DrawRectangleRoundedLinesEx(av, 0.22f, 8, 1.5f, (Color){fc.r, fc.g, fc.b, (unsigned char)(close_a * 230)});
            int pcol = 0, prow = 0;
            if (hp[P_STAT] & ST_JUV) { pcol = 0; prow = 1; }
            else if (hp[P_FOLL] > 0) { pcol = 1; prow = 1; }
            else if (hp[P_ARMOR] >= 2 || hp[P_WEAP] >= 2) { pcol = 3; prow = 1; }
            else if (hp[P_WEAP] >= 1 || hp[P_ARMOR] == 1) { pcol = 2; prow = 1; }
            else if (hp[P_SEX] == 0) { pcol = 2; prow = 0; }
            draw_sprite_grounded(sp->units, pcol, prow, (Vector2){av.x + av.width * 0.5f, av.y + av.height - 6},
                                 58.0f, 111.0f / 128.0f, 0, (Color){255, 255, 255, (unsigned char)(close_a * 255)});

            const char* hname = get_slot_name(nt, w, hs);
            char head[48];
            snprintf(head, sizeof(head), "%s  (%c)", hname, hp[P_SEX] == 0 ? 'F' : 'M'); // FIXED: 0=Female, 1=Male!
            DrawTextEx(font_ui, head, (Vector2){102, 508}, 16.0f, 0.3f, (Color){250, 246, 236, (unsigned char)(close_a * 255)});

            char sub[48];
            snprintf(sub, sizeof(sub), "%s | %s", citizen_role(hp), CLAN_NAMES[hp[P_FACT] & 15]);
            DrawTextEx(font_mono, sub, (Vector2){102, 528}, 10.5f, 0.35f, (Color){fc.r, fc.g, fc.b, (unsigned char)(close_a * 255)});

            // Compact HP & Food bars
            float hpf = clampf((float)hp[P_HP] / 32.0f, 0.0f, 1.0f);
            float fdf = clampf((float)hp[P_FOOD] / 16.0f, 0.0f, 1.0f);
            DrawTextEx(font_mono, "HP", (Vector2){102, 545}, 10.0f, 0.2f, (Color){188, 198, 206, (unsigned char)(close_a * 240)});
            DrawRectangleRounded((Rectangle){122, 547, 74, 6}, 0.5f, 4, (Color){255, 255, 255, (unsigned char)(close_a * 38)});
            DrawRectangleRounded((Rectangle){122, 547, 74 * hpf, 6}, 0.5f, 4, (Color){78, 212, 118, (unsigned char)(close_a * 245)});
            DrawTextEx(font_mono, "FD", (Vector2){206, 545}, 10.0f, 0.2f, (Color){188, 198, 206, (unsigned char)(close_a * 240)});
            DrawRectangleRounded((Rectangle){226, 547, 74, 6}, 0.5f, 4, (Color){255, 255, 255, (unsigned char)(close_a * 38)});
            DrawRectangleRounded((Rectangle){226, 547, 74 * fdf, 6}, 0.5f, 4, (Color){244, 184, 58, (unsigned char)(close_a * 245)});

            char gear[64];
            snprintf(gear, sizeof(gear), "W%d/A%d | ITM %d | FOL %d | AGE %u",
                     hp[P_WEAP], hp[P_ARMOR], hp[P_FRUIT] + hp[P_MEAT] + hp[P_TIMB] + hp[P_FLINT],
                     hp[P_FOLL], w->people_age[hs]);
            DrawTextEx(font_mono, gear, (Vector2){102, 563}, 10.0f, 0.25f, (Color){206, 214, 222, (unsigned char)(close_a * 240)});
        }
    }

    // Bottom-Left 4-Line Poetic Chronicle
    Rectangle ch = {16, 596, 372, 108};
    DrawRectangleRounded(ch, 0.14f, 8, (Color){14, 22, 28, 206});
    DrawRectangleRoundedLinesEx(ch, 0.14f, 8, 1.0f, (Color){222, 192, 122, 95});
    DrawTextEx(font_mono, "CHRONICLE", (Vector2){28, 604}, 10.0f, 0.8f, (Color){222, 192, 122, 225});
    for (int i = 0; i < fx->n_chron && i < 4; i++) {
        float row_a = (i == 0) ? 1.0f : (i == 1 ? 0.84f : (i == 2 ? 0.68f : 0.52f));
        Color ec = event_accent(fx->chron[i].kind);
        float ry = 621.0f + i * 19.5f;
        DrawCircle(32, (int)(ry + 6.5f), 3.2f, (Color){ec.r, ec.g, ec.b, (unsigned char)(row_a * 255)});
        DrawTextEx(font_ui, fx->chron[i].text, (Vector2){42, ry}, 12.5f, 0.25f, (Color){242, 244, 246, (unsigned char)(row_a * 255)});
    }

    // Bottom-Right 136x136 Mini-Radar (smoothly fades out as zoom pulls into Strategic God Map!)
    if (close_a > 0.04f) {
        const float rsz = 136.0f;
        Rectangle frame = {VID_W - 16 - (rsz + 10), VID_H - 16 - (rsz + 10), rsz + 10, rsz + 10};
        Rectangle mrect = {frame.x + 5, frame.y + 5, rsz, rsz};
        DrawRectangleRounded(frame, 0.08f, 6, (Color){14, 22, 28, (unsigned char)(close_a * 224)});
        DrawRectangleRoundedLinesEx(frame, 0.08f, 6, 1.2f, (Color){222, 192, 122, (unsigned char)(close_a * 190)});

        // Centered around realm_cx, realm_cy
        Rectangle r_src = {
            (rs->realm_cx - 32.0f) * TEX_PX_PER_TILE,
            (rs->realm_cy - 32.0f) * TEX_PX_PER_TILE,
            64.0f * TEX_PX_PER_TILE,
            64.0f * TEX_PX_PER_TILE
        };
        DrawTexturePro(tc->tex, r_src, mrect, (Vector2){0, 0}, 0.0f,
                       (Color){255, 255, 255, (unsigned char)(close_a * 240)});
        DrawTexturePro(trc->tex,
                       (Rectangle){(rs->realm_cx - 32.0f) * TERR_TEX_SCALE, (rs->realm_cy - 32.0f) * TERR_TEX_SCALE, 64.0f * TERR_TEX_SCALE, 64.0f * TERR_TEX_SCALE},
                       mrect, (Vector2){0, 0}, 0.0f,
                       (Color){255, 255, 255, (unsigned char)(close_a * 165)});

        float scale = rsz / 64.0f;
        for (int i = 0; i < 16; i++) {
            const uint8_t* p = &w->people_u8[i * 32];
            if (p[P_SLOT_MODE] != SM_ALIVE) continue;
            float rx = wrap64f(fx->interp_x[i] - (rs->realm_cx - 32.0f));
            float ry = wrap64f(fx->interp_y[i] - (rs->realm_cy - 32.0f));
            Color fc = FACT_PALETTE[p[P_FACT] & 15];
            DrawCircle((int)(mrect.x + rx * scale), (int)(mrect.y + ry * scale), 2.5f,
                       (Color){fc.r, fc.g, fc.b, (unsigned char)(close_a * 255)});
        }
        // Camera viewport box (torus-clamped preview inside radar)
        float vcx = wrap64f(rs->cam_x - (rs->realm_cx - 32.0f));
        float vcy = wrap64f(rs->cam_y - (rs->realm_cy - 32.0f));
        float vw = clampf((half_w_tiles * 2.0f) * scale, 4.0f, rsz);
        float vh = clampf((half_h_tiles * 2.0f) * scale, 4.0f, rsz);
        BeginScissorMode((int)mrect.x, (int)mrect.y, (int)mrect.width, (int)mrect.height);
        for (int ox = -64; ox <= 64; ox += 64) {
            for (int oy = -64; oy <= 64; oy += 64) {
                Rectangle vr = {mrect.x + (vcx + ox) * scale - vw * 0.5f, mrect.y + (vcy + oy) * scale - vh * 0.5f, vw, vh};
                DrawRectangleLinesEx(vr, 1.3f, (Color){255, 246, 206, (unsigned char)(close_a * 240)});
            }
        }
        EndScissorMode();
    }
}

// -------------------- Town Cluster & Choreography Analysis --------------------
typedef struct {
    int seed;
    int t_start;
    int t_peak;
    float town_cx, town_cy;
    int hero_slot;
    uint32_t hero_tok;
    float score;
    int gifts, barters, camps, births, recruits, kills, protects, alive_min, alive_end;
} SeedPlan;

static void find_densest_cluster_window(const CivWorld* hist, int t0, int t1, float* out_cx, float* out_cy) {
    float best_score = -1.0f;
    float bcx = 32.0f, bcy = 32.0f;
    for (int gy = 0; gy < 64; gy += 2) {
        for (int gx = 0; gx < 64; gx += 2) {
            float tx = (float)gx + 1.0f, ty = (float)gy + 1.0f;
            float cit_w = 0.0f, camp_w = 0.0f, lush_w = 0.0f;
            int samples = 0;
            for (int t = t0; t <= t1; t += 10) {
                const CivWorld* w = &hist[t];
                for (int i = 0; i < 16; i++) {
                    const uint8_t* p = &w->people_u8[i * 32];
                    if (p[P_SLOT_MODE] != SM_ALIVE) continue;
                    float dx = fabsf(torus_deltaf(tx, (float)p[P_X] + 0.5f));
                    float dy = fabsf(torus_deltaf(ty, (float)p[P_Y] + 0.5f));
                    if (dx <= 10.0f && dy <= 5.5f) cit_w += 1.0f;
                    else if (dx <= 13.0f && dy <= 7.5f) cit_w += 0.35f;
                }
                samples++;
            }
            if (samples > 0) cit_w /= (float)samples;
            const CivWorld* wm = &hist[(t0 + t1) / 2];
            for (int dy = -6; dy <= 6; dy++) {
                for (int dx = -10; dx <= 10; dx++) {
                    int wx = wrap64i(gx + dx), wy = wrap64i(gy + dy);
                    uint8_t tb0 = wm->tiles[(wy * 64 + wx) * 4 + 0];
                    uint8_t tb1 = wm->tiles[(wy * 64 + wx) * 4 + 1];
                    int terr = tb0 & 3;
                    if (((tb1 >> 2) & 3) > 0) camp_w += 1.0f;
                    if (terr == 3) lush_w += 0.12f;
                    else if (terr == 2) lush_w += 0.05f;
                }
            }
            float sc = cit_w * 20.0f + fminf(camp_w, 3.0f) * 2.5f + fminf(lush_w, 6.0f) * 0.4f;
            if (sc > best_score) { best_score = sc; bcx = tx; bcy = ty; }
        }
    }
    *out_cx = bcx;
    *out_cy = bcy;
}

static int count_distinct_clans(const CivWorld* w, int min_members) {
    int cnt[16] = {0};
    for (int i = 0; i < 16; i++) {
        const uint8_t* p = &w->people_u8[i * 32];
        if (p[P_SLOT_MODE] == SM_ALIVE) cnt[p[P_FACT] & 15]++;
    }
    int d = 0;
    for (int f = 0; f < 16; f++) if (cnt[f] >= min_members) d++;
    return d;
}

static int count_camps(const CivWorld* w) {
    int c = 0;
    for (int i = 0; i < MAP_N; i++) if (((w->tiles[i * 4 + 1] >> 2) & 3) > 0) c++;
    return c;
}

static int count_alive(const CivWorld* w) {
    int c = 0;
    for (int i = 0; i < 16; i++) if (w->people_u8[i * 32 + P_SLOT_MODE] == SM_ALIVE) c++;
    return c;
}

static SeedPlan analyze_history(const CivWorld* hist, int n_ticks, int seed) {
    SeedPlan sp = {0};
    sp.seed = seed;
    sp.t_start = 180;
    if (n_ticks < 1620) sp.t_start = 100;

    // Pick best t_start in [160..280] with rich town cluster & living pop
    float best_open = -1.0f;
    for (int t = 160; t <= 280 && t + 1440 < n_ticks; t += 10) {
        const CivWorld* w = &hist[t];
        int al = count_alive(w), ca = count_camps(w);
        float sc = ca * 6.0f + al * 3.0f;
        for (int k = t; k < t + 120; k++) {
            for (int i = 0; i < 16; i++) {
                for (int l = 0; l < 8; l++) {
                    int kd = hist[k].events[(i * 8 + l) * 10 + 4];
                    if (kd > 0) sc += (kd == EV_TRADE ? 3.5f : (kd == EV_DAMAGE ? 2.5f : 1.0f));
                }
            }
        }
        if (sc > best_open) { best_open = sc; sp.t_start = t; }
    }

    int a1_end = sp.t_start + 225;
    if (a1_end >= n_ticks) a1_end = n_ticks - 1;
    find_densest_cluster_window(hist, sp.t_start, a1_end, &sp.town_cx, &sp.town_cy);

    // Search peak drama window inside Act 3 (ticks [t_start + 450 .. t_start + 720])
    int a3_0 = sp.t_start + 450;
    int a3_1 = sp.t_start + 720;
    if (a3_1 >= n_ticks) a3_1 = n_ticks - 1;
    int ev_per_tok_n = 0;
    uint32_t ev_toks[128] = {0};
    float ev_scores[128] = {0};

    sp.t_peak = (a3_0 + a3_1) / 2;
    float best_win = -1.0f;
    for (int t = a3_0; t < a3_1 - 90; t += 10) {
        float ws = 0.0f;
        for (int k = t; k < t + 90 && k < n_ticks; k++) {
            const CivWorld* w = &hist[k];
            for (int i = 0; i < 16; i++) {
                const uint8_t* p = &w->people_u8[i * 32];
                if (p[P_SLOT_MODE] != SM_ALIVE) continue;
                uint32_t tok = w->people_tok[i];
                for (int l = 0; l < 8; l++) {
                    const uint8_t* eb = &w->events[(i * 8 + l) * 10];
                    int kd = eb[4];
                    if (kd <= 0) continue;
                    float pts = (kd == EV_TRADE) ? 8.0f : (kd == EV_DAMAGE ? 6.0f : (kd == EV_RECRUIT ? 5.0f : (kd == EV_PROTECT ? 4.0f : 2.0f)));
                    ws += pts;
                    int found = -1;
                    for (int m = 0; m < ev_per_tok_n; m++) if (ev_toks[m] == tok) { found = m; break; }
                    if (found < 0 && ev_per_tok_n < 128) { found = ev_per_tok_n++; ev_toks[found] = tok; }
                    if (found >= 0) ev_scores[found] += pts;
                }
            }
        }
        if (ws > best_win) { best_win = ws; sp.t_peak = t + 45; }
    }

    // Pick Hero citizen SLOT (0..15) who is alive for MOST of Act 3 and has highest drama score!
    float slot_scores[16] = {0};
    for (int k = a3_0; k <= a3_1 && k < n_ticks; k++) {
        const CivWorld* w = &hist[k];
        for (int i = 0; i < 16; i++) {
            const uint8_t* p = &w->people_u8[i * 32];
            if (p[P_SLOT_MODE] != SM_ALIVE) continue;
            for (int l = 0; l < 8; l++) {
                int kd = w->events[(i * 8 + l) * 10 + 4];
                if (kd <= 0) continue;
                slot_scores[i] += (kd == EV_TRADE) ? 8.0f : (kd == EV_DAMAGE ? 6.0f : (kd == EV_RECRUIT ? 5.0f : 2.0f));
            }
        }
    }
    int hero_slot = 0;
    float best_hero = -1.0f;
    for (int i = 0; i < 16; i++) {
        int alive_ticks = 0;
        for (int k = a3_0; k <= a3_1 && k < n_ticks; k++) {
            if (hist[k].people_u8[i * 32 + P_SLOT_MODE] == SM_ALIVE) alive_ticks++;
        }
        float hs = (slot_scores[i] + 1.0f) * (0.4f + (float)alive_ticks / 270.0f);
        if (alive_ticks >= 90 && hs > best_hero) { best_hero = hs; hero_slot = i; }
    }
    sp.hero_slot = hero_slot;
    sp.hero_tok = hist[a3_0].people_tok[hero_slot];

    const CivWorld* wend = &hist[n_ticks - 1];
    sp.gifts = (int)wend->ep_gifts;
    sp.barters = (int)wend->ep_barters;
    sp.births = (int)wend->ep_births;
    sp.recruits = (int)wend->ep_recruits;
    sp.kills = (int)wend->ep_pvp_kills;
    sp.protects = (int)wend->ep_protections;
    sp.camps = count_camps(wend);
    sp.alive_end = count_alive(wend);
    sp.alive_min = 16;
    for (int t = sp.t_start; t < n_ticks; t += 16) {
        int a = count_alive(&hist[t]);
        if (a < sp.alive_min) sp.alive_min = a;
    }

    // Bonus for multi-clan territory variety at mid-episode!
    int clans_mid = count_distinct_clans(&hist[(sp.t_start + 420 < n_ticks) ? sp.t_start + 420 : n_ticks - 1], 2);

    // Overall cinematic quality score
    float s = 0.0f;
    s += fminf((float)sp.gifts, 250.0f) * 0.35f;
    s += fminf((float)sp.barters, 40.0f) * 12.0f;
    s += fminf((float)sp.births, 20.0f) * 6.0f;
    s += fminf((float)sp.recruits, 30.0f) * 3.0f;
    s += fminf((float)sp.protects, 60.0f) * 0.6f;
    s += fminf((float)sp.kills, 12.0f) * 2.5f;
    s += fminf((float)sp.camps, 12.0f) * 5.0f;
    s += (float)(clans_mid > 1 ? clans_mid * 35 : 0);
    if (sp.alive_end >= 8) s += 40.0f;
    if (sp.alive_min >= 8) s += 30.0f;
    s += best_win * 0.35f;
    sp.score = s;
    return sp;
}

static void find_live_town_focus(const CivWorld* w, float* out_cx, float* out_cy, int* out_cnt) {
    float best_sc = -1.0f, bcx = 32.0f, bcy = 32.0f;
    int bcnt = 0;
    for (int i = 0; i < 16; i++) {
        const uint8_t* a = &w->people_u8[i * 32];
        if (a[P_SLOT_MODE] != SM_ALIVE) continue;
        float ax = (float)a[P_X] + 0.5f, ay = (float)a[P_Y] + 0.5f;
        float sx = 0.0f, sy = 0.0f, wt = 0.0f;
        int cnt = 0;
        for (int j = 0; j < 16; j++) {
            const uint8_t* b = &w->people_u8[j * 32];
            if (b[P_SLOT_MODE] != SM_ALIVE) continue;
            float dx = torus_deltaf(ax, (float)b[P_X] + 0.5f);
            float dy = torus_deltaf(ay, (float)b[P_Y] + 0.5f);
            if (fabsf(dx) <= 10.0f && fabsf(dy) <= 5.5f) {
                sx += dx; sy += dy; wt += 1.0f; cnt++;
            }
        }
        float sc = (float)cnt * 10.0f;
        // Gentle camp & river beauty tiebreaker
        for (int dy = -6; dy <= 6; dy++) {
            for (int dx = -10; dx <= 10; dx++) {
                int wx = wrap64i((int)a[P_X] + dx), wy = wrap64i((int)a[P_Y] + dy);
                uint8_t tb0 = w->tiles[(wy * 64 + wx) * 4 + 0];
                uint8_t tb1 = w->tiles[(wy * 64 + wx) * 4 + 1];
                if (((tb1 >> 2) & 3) > 0) sc += 2.2f;
                if ((tb0 & 3) == 3) sc += 0.12f;
            }
        }
        if (sc > best_sc) {
            best_sc = sc;
            bcx = wrap64f(ax + (wt > 0 ? sx / wt : 0.0f));
            bcy = wrap64f(ay + (wt > 0 ? sy / wt : 0.0f));
            bcnt = cnt;
        }
    }
    *out_cx = bcx; *out_cy = bcy;
    if (out_cnt) *out_cnt = bcnt;
}

// Compute camera & zoom for exact 4-Act 60s (3600 frames @ 60fps) choreography
static void compute_camera(const CivWorld* hist, int cur_tick, int frame_idx,
                           const SeedPlan* plan, RenderState* rs) {
    const float z_close = 48.0f;
    const float z_hero = 46.0f;
    const float z_macro = 11.25f;

    rs->realm_cx = plan->town_cx;
    rs->realm_cy = plan->town_cy;
    rs->hero_slot = plan->hero_slot;

    // Smoothly track the live densest village cluster during Act 1 & launch of Act 2!
    static int ema_init = 0;
    static float ema_cx = 32.0f, ema_cy = 32.0f;
    static float a1_end_cx = 32.0f, a1_end_cy = 32.0f;
    if (frame_idx == 0) ema_init = 0;
    if (frame_idx < 900) {
        float lx, ly;
        int lc = 0;
        find_live_town_focus(&hist[cur_tick], &lx, &ly, &lc);
        if (!ema_init) { ema_cx = lx; ema_cy = ly; ema_init = 1; }
        else {
            ema_cx = wrap64f(ema_cx + torus_deltaf(ema_cx, lx) * 0.03f);
            ema_cy = wrap64f(ema_cy + torus_deltaf(ema_cy, ly) * 0.03f);
        }
        a1_end_cx = ema_cx; a1_end_cy = ema_cy;
    }

    int hs = (plan->hero_slot >= 0 && hist[cur_tick].people_u8[plan->hero_slot * 32 + P_SLOT_MODE] == SM_ALIVE) ? plan->hero_slot : -1;
    float hx = hs >= 0 ? (float)hist[cur_tick].people_u8[hs * 32 + P_X] + 0.5f : plan->town_cx;
    float hy = hs >= 0 ? (float)hist[cur_tick].people_u8[hs * 32 + P_Y] + 0.5f : plan->town_cy;

    // In Act 1 & Act 2, spotlight a living citizen actually ON SCREEN inside the current camera view!
    if (frame_idx < 1800) {
        float vis_cx = (frame_idx < 900) ? ema_cx : a1_end_cx;
        float vis_cy = (frame_idx < 900) ? ema_cy : a1_end_cy;
        if (frame_idx >= 900) {
            float u = (float)(frame_idx - 900) / 720.0f;
            float e = ease_in_out_cubic(clampf(u, 0.0f, 1.0f));
            vis_cx = wrap64f(a1_end_cx + torus_deltaf(a1_end_cx, plan->town_cx) * e);
            vis_cy = wrap64f(a1_end_cy + torus_deltaf(a1_end_cy, plan->town_cy) * e);
        }
        float best_d = 999.0f;
        int vis_s = -1;
        const CivWorld* cw = &hist[cur_tick];
        for (int i = 0; i < 16; i++) {
            const uint8_t* p = &cw->people_u8[i * 32];
            if (p[P_SLOT_MODE] != SM_ALIVE) continue;
            float dx = torus_deltaf(vis_cx, (float)p[P_X] + 0.5f);
            float dy = torus_deltaf(vis_cy, (float)p[P_Y] + 0.5f);
            float d = dx * dx + dy * dy;
            if (p[P_FOLL] > 0) d *= 0.45f;
            if (d < best_d) { best_d = d; vis_s = i; }
        }
        if (vis_s >= 0) rs->hero_slot = vis_s;
    }

    if (frame_idx < 900) {
        rs->act_idx = 0;
        rs->zoom_px = z_close;
        float drift = sinf((float)frame_idx * 0.0055f) * 0.9f;
        float drifty = cosf((float)frame_idx * 0.0042f) * 0.5f;
        rs->cam_x = wrap64f(ema_cx + drift);
        rs->cam_y = wrap64f(ema_cy + drifty);
    } else if (frame_idx < 1800) {
        rs->act_idx = 1;
        float u = (float)(frame_idx - 900) / 720.0f;
        float e = ease_in_out_cubic(clampf(u, 0.0f, 1.0f));
        rs->zoom_px = expf(lerpf(logf(z_close), logf(z_macro), e));
        float sx = wrap64f(a1_end_cx + sinf(900.0f * 0.0055f) * 0.9f);
        float sy = wrap64f(a1_end_cy + cosf(900.0f * 0.0042f) * 0.5f);
        rs->cam_x = wrap64f(sx + torus_deltaf(sx, plan->town_cx) * e);
        rs->cam_y = wrap64f(sy + torus_deltaf(sy, plan->town_cy) * e);
    } else if (frame_idx < 2880) {
        rs->act_idx = 2;
        float u = (float)(frame_idx - 1800) / 270.0f; // 4.5s dive onto hero, 13.5s close drama!
        float e = ease_in_out_cubic(clampf(u, 0.0f, 1.0f));
        rs->zoom_px = expf(lerpf(logf(z_macro), logf(z_hero), e));
        rs->cam_x = wrap64f(plan->town_cx + torus_deltaf(plan->town_cx, hx) * e);
        rs->cam_y = wrap64f(plan->town_cy + torus_deltaf(plan->town_cy, hy) * e);
    } else {
        rs->act_idx = 3;
        float u = (float)(frame_idx - 2880) / 360.0f; // 6s pullback to macro, 6s seasonal sweep!
        float e = ease_in_out_cubic(clampf(u, 0.0f, 1.0f));
        rs->zoom_px = expf(lerpf(logf(z_hero), logf(z_macro), e));
        rs->cam_x = wrap64f(hx + torus_deltaf(hx, plan->town_cx) * e);
        rs->cam_y = wrap64f(hy + torus_deltaf(hy, plan->town_cy) * e);
    }
}

static void save_plan(const char* path, const SeedPlan* sp) {
    FILE* f = fopen(path, "w");
    if (!f) { fprintf(stderr, "Failed to write plan %s\n", path); return; }
    fprintf(f, "seed=%d\nt_start=%d\nt_peak=%d\ntown_cx=%.2f\ntown_cy=%.2f\nhero_tok=%u\nscore=%.2f\n",
            sp->seed, sp->t_start, sp->t_peak, sp->town_cx, sp->town_cy, sp->hero_tok, sp->score);
    fprintf(f, "gifts=%d\nbarters=%d\ncamps=%d\nbirths=%d\nrecruits=%d\nkills=%d\nprotects=%d\nalive_min=%d\nalive_end=%d\n",
            sp->gifts, sp->barters, sp->camps, sp->births, sp->recruits, sp->kills, sp->protects, sp->alive_min, sp->alive_end);
    fclose(f);
}

static int load_plan(const char* path, int* seed_out) {
    FILE* f = fopen(path, "r");
    if (!f) return 0;
    char line[128];
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "seed=%d", seed_out) == 1) { fclose(f); return 1; }
    }
    fclose(f);
    return 0;
}

static void emit_ambient_particles(const CivWorld* w, VisualFX* fx, const RenderState* rs, float dt) {
    int season = (int)((w->tick / 256) & 3);
    // Campfire smoke puffs
    if ((rs->frame_idx % 5) == 0) {
        for (int y = 0; y < 64; y++) {
            for (int x = 0; x < 64; x++) {
                uint8_t tb1 = w->tiles[(y * 64 + x) * 4 + 1];
                if ((tb1 & B1_FIRE) == 0) continue;
                float fwx = (float)x + (((tb1 >> 2) & 3) > 0 ? 0.92f : 0.5f);
                float fwy = (float)y + (((tb1 >> 2) & 3) > 0 ? 0.72f : 0.54f);
                if (fabsf(torus_deltaf(rs->cam_x, fwx)) > 20.0f || fabsf(torus_deltaf(rs->cam_y, fwy)) > 14.0f) continue;
                if (hash01((uint32_t)x, (uint32_t)y, (uint32_t)rs->frame_idx) < 0.35f) {
                    spawn_particle(fx, fwx, fwy - 0.38f, 0.16f, -0.78f, 5.0f, 1.55f, (Color){222, 224, 228, 175}, 0);
                }
            }
        }
    }
    // Seasonal floating atmosphere (subtle delicate petals, pollen, autumn leaves, snowflakes)
    int spawn_n = (season == 3) ? 2 : 1;
    if ((rs->frame_idx % 6) == 0) {
        for (int k = 0; k < spawn_n; k++) {
            float half_w = (VID_W * 0.5f) / rs->zoom_px;
            float half_h = (VID_H * 0.5f) / rs->zoom_px;
            float rx = wrap64f(rs->cam_x + (hash01((uint32_t)rs->frame_idx, (uint32_t)k, 13) * 2.0f - 1.0f) * half_w);
            float ry = wrap64f(rs->cam_y - half_h * 0.95f + hash01((uint32_t)rs->frame_idx, (uint32_t)k, 29) * half_h * 1.4f);
            if (season == 0) spawn_particle(fx, rx, ry, 0.42f, 0.30f, 3.0f, 3.8f, (Color){255, 206, 224, 170}, 3);
            else if (season == 1) spawn_particle(fx, rx, ry, 0.22f, -0.14f, 2.2f, 3.4f, (Color){255, 244, 168, 140}, 3);
            else if (season == 2) spawn_particle(fx, rx, ry, 0.58f, 0.50f, 3.4f, 4.0f, (k & 1) ? (Color){232, 132, 48, 195} : (Color){242, 188, 62, 195}, 3);
            else spawn_particle(fx, rx, ry, 0.28f, 0.85f, 2.6f, 4.2f, (Color){242, 248, 255, 195}, 3);
        }
    }
    (void)dt;
}

int main(int argc, char** argv) {
    const char* model_path = NULL;
    const char* out_mp4 = "/mnt/d/YouTube/civ/civ_godgame_1p5b.mp4";
    const char* preview_dir = NULL;
    const char* plan_path = NULL;
    int scout_only = 0;
    int seed = 8001;
    int scout_seeds = 24;
    int scout_ticks = 1650;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_mp4 = argv[++i];
        else if (!strcmp(argv[i], "--preview-dir") && i + 1 < argc) preview_dir = argv[++i];
        else if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan_path = argv[++i];
        else if (!strcmp(argv[i], "--scout-only")) scout_only = 1;
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--scout-seeds") && i + 1 < argc) scout_seeds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--scout-ticks") && i + 1 < argc) scout_ticks = atoi(argv[++i]);
    }
    if (!model_path) {
        fprintf(stderr, "Usage: %s --model <ckpt.bin> [--scout-only --plan plan.txt] [--preview-dir dir] [--out out.mp4]\n", argv[0]);
        return 1;
    }

    // ---------- PASS 1: Fast Parallel 24-Seed Scout ----------
    if (scout_only) {
        char total_s[32], seed_s[32];
        snprintf(total_s, sizeof(total_s), "%d", scout_seeds * NUM_AGENTS);
        snprintf(seed_s, sizeof(seed_s), "%d", seed);
        Ini ini = {0};
        puf_ini_load_env(&ini, "civ", 0, NULL);
        puf_ini_put(&ini, "base.load_model_path", model_path);
        puf_ini_put(&ini, "base.seed", seed_s);
        puf_ini_put(&ini, "base.telemetry", "");
        puf_ini_put(&ini, "base.cudagraphs", "1");
        puf_ini_put(&ini, "base.async", "0");
        puf_ini_put(&ini, "vec.total_agents", total_s);
        puf_ini_put(&ini, "vec.num_buffers", "1");
        puf_ini_put(&ini, "vec.num_threads", "4");
        puf_ini_put(&ini, "train.horizon", "1");
        puf_ini_put(&ini, "train.verb_eps", "0");
        TrainContext ctx = {.world_size = 1, .artifact_owner = 1};
        PuffeRL* p = eval_make(&ini, &ctx, EVAL_SCORE, 0);

        // Assign deterministic seeds seed..seed+scout_seeds-1
        for (int s = 0; s < scout_seeds; s++) {
            p->vec->envs[s].rng = (unsigned int)(seed + s);
        }
        civ_blood_reset_batch(p->vec->envs, scout_seeds, p->vec->observations, p->vec->action_mask);

        CivWorld* all_hist = (CivWorld*)malloc((size_t)scout_seeds * (size_t)scout_ticks * sizeof(CivWorld));
        assert(all_hist && "scout alloc failed");
        CivWorld* pool = p->vec->envs[0].world_pool;
        for (int t = 0; t < scout_ticks; t++) {
            rollouts(p);
            for (int s = 0; s < scout_seeds; s++) {
                all_hist[(size_t)s * scout_ticks + t] = pool[s];
            }
        }

        SeedPlan best = {0};
        best.score = -1e9f;
        fprintf(stderr, "[SCOUT] Evaluated %d seeds x %d ticks:\n", scout_seeds, scout_ticks);
        for (int s = 0; s < scout_seeds; s++) {
            const CivWorld* sh = &all_hist[(size_t)s * scout_ticks];
            SeedPlan sp = analyze_history(sh, scout_ticks, seed + s);
            int mid_t = (sp.t_start + 420 < scout_ticks) ? sp.t_start + 420 : scout_ticks - 1;
            int clans = count_distinct_clans(&sh[mid_t], 2);
            fprintf(stderr, "  seed=%d score=%6.1f | clans=%d alive=%2d(min %2d) camps=%2d gifts=%3d barters=%2d births=%2d rec=%2d kills=%2d prot=%3d | town=(%.1f,%.1f) t=%d..%d\n",
                    sp.seed, sp.score, clans, sp.alive_end, sp.alive_min, sp.camps, sp.gifts, sp.barters,
                    sp.births, sp.recruits, sp.kills, sp.protects, sp.town_cx, sp.town_cy, sp.t_start, sp.t_peak);
            if (sp.score > best.score) best = sp;
        }
        fprintf(stderr, "[SCOUT BEST] seed=%d score=%.1f town=(%.2f,%.2f) t_start=%d t_peak=%d hero_tok=%u gifts=%d barters=%d camps=%d births=%d kills=%d\n",
                best.seed, best.score, best.town_cx, best.town_cy, best.t_start, best.t_peak,
                best.hero_tok, best.gifts, best.barters, best.camps, best.births, best.kills);
        if (plan_path) save_plan(plan_path, &best);

        free(all_hist);
        close_pufferl(p);
        puf_ini_free(&ini);
        return 0;
    }

    // ---------- PASS 2: Exact Single-World Rollout -> Pure OpenGL Render ----------
    if (plan_path) load_plan(plan_path, &seed);
    char seed_s[32];
    snprintf(seed_s, sizeof(seed_s), "%d", seed);
    Ini ini = {0};
    puf_ini_load_env(&ini, "civ", 0, NULL);
    puf_ini_put(&ini, "base.load_model_path", model_path);
    puf_ini_put(&ini, "base.seed", seed_s);
    puf_ini_put(&ini, "base.telemetry", "");
    puf_ini_put(&ini, "base.cudagraphs", "-1");
    puf_ini_put(&ini, "base.async", "0");
    TrainContext ctx = {.world_size = 1, .artifact_owner = 1};

    PuffeRL* p = eval_make(&ini, &ctx, EVAL_SCORE, 1);
    Env* env = &p->vec->envs[0];
    env->rng = (unsigned int)seed;
    civ_blood_reset_batch(env, 1, p->vec->observations, p->vec->action_mask);
    CivWorld* w_live = &env->world_pool[env->world_idx];

    const int n_sim = 1800;
    CivWorld* hist = (CivWorld*)malloc((size_t)n_sim * sizeof(CivWorld));
    assert(hist && "hist alloc failed");
    fprintf(stderr, "[SIM] Rolling out seed=%d for %d ticks...\n", seed, n_sim);
    for (int t = 0; t < n_sim; t++) {
        rollouts(p);
        hist[t] = *w_live;
    }
    SeedPlan plan = analyze_history(hist, n_sim, seed);
    // Guard bounds for 1440 recorded ticks (Act1:225 + Act2:225 + Act3:270 + Act4:720)
    if (plan.t_start + 1440 >= n_sim) plan.t_start = n_sim - 1441;
    fprintf(stderr, "[PLAN] seed=%d t_start=%d t_peak=%d town=(%.2f,%.2f) hero_tok=%u | alive=%d(min %d) camps=%d gifts=%d barters=%d births=%d rec=%d kills=%d\n",
            plan.seed, plan.t_start, plan.t_peak, plan.town_cx, plan.town_cy, plan.hero_tok,
            plan.alive_end, plan.alive_min, plan.camps, plan.gifts, plan.barters, plan.births, plan.recruits, plan.kills);

    // Precompute schedule of (tick_idx, sub_t) for all 3600 frames
    static int frame_tick[MAX_FRAMES];
    static float frame_sub[MAX_FRAMES];
    int cur_t = plan.t_start;
    for (int f = 0; f < MAX_FRAMES; f++) {
        int mult = (f < 2880) ? 4 : 1;
        if (f == 0) { frame_tick[f] = cur_t; frame_sub[f] = 0.0f; }
        else if (mult == 4) {
            int sub = f & 3;
            if (sub == 0 && cur_t + 1 < n_sim) cur_t++;
            frame_tick[f] = cur_t;
            frame_sub[f] = (float)sub / 4.0f;
        } else {
            if (cur_t + 1 < n_sim) cur_t++;
            frame_tick[f] = cur_t;
            frame_sub[f] = 1.0f;
        }
    }

    // Open headless Raylib OpenGL context AFTER CUDA sim is completely done!
    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_WINDOW_HIDDEN);
    InitWindow(VID_W, VID_H, "Civ God-Game v2");
    Font font_ui = LoadFontEx("resources/shared/Montserrat-Regular.ttf", 36, NULL, 0);
    Font font_mono = LoadFontEx("resources/shared/JetBrainsMono-Bold.ttf", 32, NULL, 0);
    SetTextureFilter(font_ui.texture, TEXTURE_FILTER_BILINEAR);
    SetTextureFilter(font_mono.texture, TEXTURE_FILTER_BILINEAR);
    Sprites sp = load_civ_sprites();
    RenderTexture2D rt = LoadRenderTexture(VID_W, VID_H);

    // Terrain & Territory dynamic caches
    TerrainCache tc = {0};
    tc.img = GenImageColor(TERRAIN_TEX_SZ, TERRAIN_TEX_SZ, (Color){100, 160, 80, 255});
    tc.tex = LoadTextureFromImage(tc.img);
    SetTextureWrap(tc.tex, TEXTURE_WRAP_REPEAT);
    SetTextureFilter(tc.tex, TEXTURE_FILTER_BILINEAR);
    tc.last_season_bucket = -999;

    TerritoryCache trc = {0};
    trc.img = GenImageColor(TERR_TEX_SZ, TERR_TEX_SZ, (Color){0, 0, 0, 0});
    trc.tex = LoadTextureFromImage(trc.img);
    SetTextureWrap(trc.tex, TEXTURE_WRAP_REPEAT);
    SetTextureFilter(trc.tex, TEXTURE_FILTER_BILINEAR);

    static VisualFX fx;
    memset(&fx, 0, sizeof(fx));
    NameTable nt = {0};

    // Warm up footpath heat & camp flags silently up to t_start so footpaths look lived-in at frame 0!
    for (int t = 0; t < plan.t_start; t++) {
        ingest_world_tick(&hist[t], &fx, &nt, 0);
    }
    // Seed a couple initial ambient chronicle lines from last 40 ticks before t_start
    for (int t = (plan.t_start > 40 ? plan.t_start - 40 : 0); t < plan.t_start; t++) {
        ingest_world_tick(&hist[t], &fx, &nt, 1);
    }

    FILE* ff = NULL;
    if (!preview_dir) {
        char cmd[1024];
        snprintf(cmd, sizeof(cmd),
                 "/home/felix/.local/bin/ffmpeg -y -loglevel warning "
                 "-f rawvideo -pix_fmt rgba -s %dx%d -r 60 -i - "
                 "-c:v libx264 -preset fast -crf 17 -pix_fmt yuv420p -movflags +faststart \"%s\"",
                 VID_W, VID_H, out_mp4);
        ff = popen(cmd, "w");
        assert(ff && "failed to open ffmpeg");
    }

    int last_ingested_t = plan.t_start - 1;
    int last_terr_t = -999;
    int frames_to_run = preview_dir ? 1681 : MAX_FRAMES; // QA still 3 is at frame 1680 (full strategic map)
    long written = 0;

    for (int f = 0; f < frames_to_run; f++) {
        int t = frame_tick[f];
        while (last_ingested_t < t) {
            last_ingested_t++;
            ingest_world_tick(&hist[last_ingested_t], &fx, &nt, 1);
        }
        const CivWorld* w = &hist[t];

        int save_this = 0;
        const char* save_name = NULL;
        if (preview_dir) {
            if (f == 240) { save_this = 1; save_name = "still_1_town_close.png"; }
            else if (f == 1240) { save_this = 1; save_name = "still_2_mid_transition.png"; }
            else if (f == 1680) { save_this = 1; save_name = "still_3_strategic_map.png"; }
        }

        // Rebuild terrain texture when season shifts or periodically for footpaths
        int sb = (int)(w->tick / 12);
        if ((!preview_dir && (sb != tc.last_season_bucket || f == 0)) || (preview_dir && save_this)) {
            rebuild_terrain_texture(&tc, w, fx.foot_heat, (float)w->tick / 256.0f);
            tc.last_season_bucket = sb;
            fx.foot_dirty = 0.0f;
        }
        if ((!preview_dir && (t - last_terr_t >= 6 || f == 0)) || (preview_dir && save_this)) {
            rebuild_territory_texture(&trc, w);
            last_terr_t = t;
        }

        RenderState rs = {0};
        rs.time_sec = (float)f / 60.0f;
        rs.frame_idx = f;
        rs.sub_t = frame_sub[f];
        compute_camera(hist, t, f, &plan, &rs);

        emit_ambient_particles(w, &fx, &rs, 1.0f / 60.0f);
        step_fx_frame(w, &fx, 1.0f / 60.0f, rs.sub_t, (int)((w->tick / 256) & 3), 0.0f);

        if (preview_dir && !save_this) continue;
        if (preview_dir && f == 1240) {
            for (int ci = 0; ci < 16; ci++) {
                const uint8_t* cp = &w->people_u8[ci * 32];
                if (cp[P_SLOT_MODE] != SM_ALIVE) continue;
                fprintf(stderr, "  [CITIZEN] s=%2d tok=%u sex=%d fact=%d pos=(%d,%d) name=%s\n",
                        ci, w->people_tok[ci], cp[P_SEX], cp[P_FACT] & 15, cp[P_X], cp[P_Y],
                        lookup_slot_name_const(&nt, ci) ? lookup_slot_name_const(&nt, ci) : "?");
            }
        }

        BeginTextureMode(rt);
        draw_godgame_frame(font_ui, font_mono, &sp, &tc, &trc, w, &fx, &nt, &rs);
        EndTextureMode();

        Image img = LoadImageFromTexture(rt.texture);
        ImageFlipVertical(&img);
        if (save_this && save_name) {
            char pbuf[512];
            snprintf(pbuf, sizeof(pbuf), "%s/%s", preview_dir, save_name);
            ExportImage(img, pbuf);
            fprintf(stderr, "[PREVIEW] Exported %s (frame=%d, tick=%u, zoom=%.2f)\n", pbuf, f, w->tick, rs.zoom_px);
        }
        if (ff) {
            fwrite(img.data, 1, (size_t)VID_W * VID_H * 4, ff);
            written++;
        }
        UnloadImage(img);
        if (!preview_dir && (f % 300 == 0 || f == MAX_FRAMES - 1)) {
            fprintf(stderr, "[RENDER] frame %4d / %d (tick=%u, act=%d, zoom=%.2f)\n",
                    f + 1, MAX_FRAMES, w->tick, rs.act_idx + 1, rs.zoom_px);
        }
    }

    if (ff) pclose(ff);
    fprintf(stderr, "[DONE] %s (frames=%ld, seed=%d, t_start=%d..%d)\n",
            preview_dir ? preview_dir : out_mp4, written, seed, plan.t_start, frame_tick[frames_to_run - 1]);

    UnloadImage(tc.img); UnloadTexture(tc.tex);
    UnloadImage(trc.img); UnloadTexture(trc.tex);
    UnloadTexture(sp.world); UnloadTexture(sp.units); UnloadTexture(sp.flag_cloth);
    UnloadRenderTexture(rt);
    UnloadFont(font_ui); UnloadFont(font_mono);
    CloseWindow();
    free(hist);
    close_pufferl(p);
    puf_ini_free(&ini);
    return 0;
}
