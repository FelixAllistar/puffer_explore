// Cinematic 1280x720 60fps Neural MMO 3.0 Video Recorder (v2 — Smooth Multi-Scale God-Game Camera)
// Fixes:
//   1. Exact GAME_W x GAME_H (960x704) viewport shader + texel-centered UVs + zero seam bleed
//      -> 0.00px terrain/sprite drift at every zoom level (no GetRenderWidth() 160px desync!).
//   2. True sub-tick (prev -> cur) position interpolation + spring-damped camera + log smoothstep zoom
//      -> butter-smooth motion and unbroken Act 3 -> Act 4 God-Game zoom-out with zero jumpiness.
//   3. Land-verified Act 1 hotspot scouting (terrain < 12, >=70% walkable land in view, live agents)
//      -> starts right on a bustling inhabited frontier, never an empty lake.
//   4. Real-engagement attack animation filtering (suppresses empty-air whiff spam while preserving
//      every real combat strike, hit flash, damage popup, and trade beacon).
//   5. Semantic zoom LOD: crisp sprites + UI close-up; smooth cross-fade into anti-aliased world map
//      + elemental markers + pulsing Gold Trade Beacons + Crimson Combat Clashes at macro zoom.

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>

#include "src/pufferl.cu"

#define VID_W 1280
#define VID_H 720
#define GAME_W SCREEN_WIDTH   // 960
#define GAME_H SCREEN_HEIGHT  // 704
#define HUD_X  960
#define HUD_W  320
#define MAX_ENTS 4096

static const char* ELEM_NAMES[5] = {"Neutral", "Fire", "Water", "Earth", "Air"};
static const Color ELEM_COLORS[5] = {
    {210, 215, 225, 255},
    {255, 110,  75, 255},
    { 75, 185, 255, 255},
    {130, 215,  95, 255},
    {235, 215, 110, 255}
};

static const char* ITEM_TYPE_NAMES[18] = {
    "None", "Helm", "Chest", "Legs", "Sword", "Bow", "Tool",
    "Earth", "Fire", "Air", "Water", "Herb", "Ore", "Wood",
    "Hilt", "Silver", "Gold", "Gem"
};

static const char* ATN_NAMES[26] = {
    "DOWN", "UP", "RIGHT", "LEFT", "NOOP", "ATTACK", "ACT6", "UI",
    "SLOT 1", "SLOT 2", "SLOT 3", "SLOT 4", "SLOT 5", "SLOT 6",
    "SLOT 7", "SLOT 8", "SLOT 9", "SLOT 0", "SLOT -", "SLOT =",
    "BUY", "SELL", "SPRINT D", "SPRINT U", "SPRINT R", "SPRINT L"
};

// Fixed fragment shader: exact viewport resolution, texel-centered terrain lookup,
// clean OOB dark border, half-texel tile-UV inset (zero atlas seam bleed), continuous water time.
static const char* NMMO3_FIXED_MAP_FS =
"#version 330\n"
"in vec2 fragTexCoord;\n"
"in vec4 fragColor;\n"
"uniform sampler2D terrain;\n"
"uniform sampler2D texture_tiles;\n"
"uniform vec3 resolution;\n"
"uniform float time;\n"
"uniform float camera_x;\n"
"uniform float camera_y;\n"
"uniform float map_width;\n"
"uniform float map_height;\n"
"out vec4 outputColor;\n"
"const float TILE_SIZE = 64.0;\n"
"void main() {\n"
"    float ts = TILE_SIZE * resolution.z;\n"
"    vec2 pixelPos = gl_FragCoord.xy;\n"
"    float x_offset = camera_x / TILE_SIZE + (pixelPos.x - resolution.x * 0.5) / ts;\n"
"    float y_offset = camera_y / TILE_SIZE + (resolution.y * 0.5 - pixelPos.y) / ts;\n"
"    float x_floor = floor(x_offset);\n"
"    float y_floor = floor(y_offset);\n"
"    if (x_floor < 0.0 || x_floor >= map_width || y_floor < 0.0 || y_floor >= map_height) {\n"
"        outputColor = vec4(0.045, 0.058, 0.082, 1.0);\n"
"        return;\n"
"    }\n"
"    float x_frac = clamp(x_offset - x_floor, 0.008, 0.992);\n"
"    float y_frac = clamp(y_offset - y_floor, 0.008, 0.992);\n"
"    vec2 uv = vec2((x_floor + 0.5) / map_width, (y_floor + 0.5) / map_height);\n"
"    vec2 tile_rg = texture(terrain, uv).rg;\n"
"    int tile_hi = int(tile_rg.r * 255.0 + 0.5);\n"
"    int tile_lo = int(tile_rg.g * 255.0 + 0.5);\n"
"    int tile = tile_hi * 64 + tile_lo;\n"
"    if (tile >= 240 && tile < 240 + 4 * 4 * 4 * 4) {\n"
"        tile += int(mod(floor(time * 4.0), 4.0));\n"
"    }\n"
"    int row = tile / 64;\n"
"    int col = tile - row * 64;\n"
"    vec2 tile_uv = vec2((float(col) + x_frac) / 64.0, (float(row) + y_frac) / 64.0);\n"
"    outputColor = texture(texture_tiles, tile_uv);\n"
"}\n";

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float smoothstepf(float t) {
    t = clampf(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline float smootherstepf(float t) {
    t = clampf(t, 0.0f, 1.0f);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

static inline float log_zoom(float z0, float z1, float u) {
    return expf(logf(z0) + (logf(z1) - logf(z0)) * smootherstepf(u));
}

typedef struct {
    int tick;
    int pid;
    int is_buy; // 1=buy, 0=sell
    int gold_delta;
    int comb_lvl;
    int prof_lvl;
    int is_hero;
} TradeEvent;

#define MAX_FEED 10
typedef struct {
    TradeEvent items[MAX_FEED];
    int count;
    long total_buys;
    long total_sells;
    long total_gold_vol;
    int hero_flash_frames;
    char hero_flash_text[96];
} TradeTracker;

#define MAX_WORLD_FX 512
typedef struct {
    float wx, wy;
    int age, max_age;
    int kind;   // 0=buy, 1=sell, 2=hit, 3=kill
    int amount;
    int pid;
} WorldFx;

typedef struct {
    WorldFx fx[MAX_WORLD_FX];
    int head;
} FxPool;

static void fx_push(FxPool* p, float wx, float wy, int kind, int amount, int pid, int max_age) {
    WorldFx* e = &p->fx[p->head % MAX_WORLD_FX];
    p->head++;
    e->wx = wx;
    e->wy = wy;
    e->age = 0;
    e->max_age = max_age;
    e->kind = kind;
    e->amount = amount;
    e->pid = pid;
}

static void fx_step(FxPool* p) {
    for (int i = 0; i < MAX_WORLD_FX; i++) {
        if (p->fx[i].max_age > 0 && p->fx[i].age < p->fx[i].max_age) {
            p->fx[i].age++;
        }
    }
}

typedef struct {
    int prev_purchases[2048];
    int prev_sales[2048];
    int prev_gold[2048];
    int prev_life_gen[2048];
    int prev_r[MAX_ENTS];
    int prev_c[MAX_ENTS];
    int prev_hp[MAX_ENTS];
    int hit_flash[MAX_ENTS];
    unsigned char engaged_this_tick[MAX_ENTS];
} EntityStateSnap;

static void snap_all(const MMO* env, EntityStateSnap* s) {
    int np = env->num_agents < 2048 ? env->num_agents : 2048;
    for (int i = 0; i < np; i++) {
        const Entity* e = &env->players[i];
        s->prev_purchases[i] = e->purchases;
        s->prev_sales[i] = e->sales;
        s->prev_gold[i] = e->gold;
        s->prev_life_gen[i] = e->life_gen;
    }
    int ne = env->num_agents + env->num_enemies;
    if (ne > MAX_ENTS) ne = MAX_ENTS;
    for (int eid = 0; eid < ne; eid++) {
        const Entity* e = get_entity((MMO*)env, eid);
        s->prev_r[eid] = e->r;
        s->prev_c[eid] = e->c;
        s->prev_hp[eid] = e->hp;
    }
}

static void push_feed(TradeTracker* tr, TradeEvent ev) {
    int lim = tr->count < MAX_FEED ? tr->count : MAX_FEED - 1;
    for (int i = lim; i > 0; i--) tr->items[i] = tr->items[i - 1];
    tr->items[0] = ev;
    if (tr->count < MAX_FEED) tr->count++;
}

static void update_events_and_combat(const MMO* env, EntityStateSnap* s,
                                     TradeTracker* tr, FxPool* fx,
                                     int tick, int hero_pid) {
    int np = env->num_agents < 2048 ? env->num_agents : 2048;
    int ne = env->num_agents + env->num_enemies;
    if (ne > MAX_ENTS) ne = MAX_ENTS;
    memset(s->engaged_this_tick, 0, (size_t)ne);

    // 1. Trades
    for (int i = 0; i < np; i++) {
        const Entity* e = &env->players[i];
        if (e->life_gen != s->prev_life_gen[i]) continue;
        int db = e->purchases - s->prev_purchases[i];
        int ds = e->sales - s->prev_sales[i];
        int dg = e->gold - s->prev_gold[i];
        float wx = ((float)e->c + 0.5f) * TILE_SIZE;
        float wy = ((float)e->r + 0.5f) * TILE_SIZE;
        if (db > 0) {
            tr->total_buys += db;
            int spent = dg < 0 ? -dg : 1;
            tr->total_gold_vol += spent;
            TradeEvent ev = {tick, i, 1, spent, e->comb_lvl, e->prof_lvl, i == hero_pid};
            push_feed(tr, ev);
            fx_push(fx, wx, wy, 0, spent, i, i == hero_pid ? 68 : 48);
            if (i == hero_pid) {
                tr->hero_flash_frames = 54;
                snprintf(tr->hero_flash_text, sizeof(tr->hero_flash_text),
                         "HERO #%d BOUGHT GEAR (-$%d)", i, spent);
            }
        }
        if (ds > 0) {
            tr->total_sells += ds;
            int earned = dg > 0 ? dg : 1;
            tr->total_gold_vol += earned;
            TradeEvent ev = {tick, i, 0, earned, e->comb_lvl, e->prof_lvl, i == hero_pid};
            push_feed(tr, ev);
            fx_push(fx, wx, wy, 1, earned, i, i == hero_pid ? 68 : 48);
            if (i == hero_pid) {
                tr->hero_flash_frames = 54;
                snprintf(tr->hero_flash_text, sizeof(tr->hero_flash_text),
                         "HERO #%d SOLD ON MARKET (+$%d)", i, earned);
            }
        }
    }

    // 2. Real combat damage / kills & real engagement tagging (eliminates empty-air attack spam!)
    for (int eid = 0; eid < ne; eid++) {
        const Entity* e = get_entity((MMO*)env, eid);
        int respawned = (eid < np && e->life_gen != s->prev_life_gen[eid])
                     || (abs(e->r - s->prev_r[eid]) + abs(e->c - s->prev_c[eid]) > 3);
        if (!respawned && e->hp < s->prev_hp[eid]) {
            int dmg = s->prev_hp[eid] - e->hp;
            s->hit_flash[eid] = 12;
            s->engaged_this_tick[eid] = 1;
            float wx = ((float)e->c + 0.5f) * TILE_SIZE;
            float wy = ((float)e->r + 0.5f) * TILE_SIZE;
            fx_push(fx, wx, wy, e->hp == 0 ? 3 : 2, dmg, eid, e->hp == 0 ? 44 : 26);
        }
        // Real attack engagement: attack() sets in_combat = IN_COMBAT_TICKS (5) on BOTH attacker & defender
        if (e->in_combat >= IN_COMBAT_TICKS) {
            s->engaged_this_tick[eid] = 1;
        }
    }
}

static Client* make_video_client(MMO* env) {
    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_WINDOW_HIDDEN);
    InitWindow(VID_W, VID_H, "NMMO3 Video v2");

    Client* client = (Client*)calloc(1, sizeof(Client));
    client->start_time = 42;
    client->frame = 0;
    client->command_len = 0;

    client->terrain = (int*)calloc((size_t)env->height * env->width, sizeof(int));
    unsigned int r_rng = 73;
    render_conversion(env->terrain, client->terrain, env->height, env->width, &r_rng);

    // Load our fixed terrain shader from memory (exact viewport res + texel-centered UVs!)
    client->shader = LoadShaderFromMemory(NULL, NMMO3_FIXED_MAP_FS);
    client->shader_map_width_loc = GetShaderLocation(client->shader, "map_width");
    client->shader_map_height_loc = GetShaderLocation(client->shader, "map_height");
    client->shader_camera_x_loc = GetShaderLocation(client->shader, "camera_x");
    client->shader_camera_y_loc = GetShaderLocation(client->shader, "camera_y");
    client->shader_time_loc = GetShaderLocation(client->shader, "time");
    client->shader_resolution_loc = GetShaderLocation(client->shader, "resolution");
    client->shader_texture_tiles_loc = GetShaderLocation(client->shader, "texture_tiles");
    client->shader_terrain_loc = GetShaderLocation(client->shader, "terrain");

    Image img = GenImageColor(env->width, env->height, WHITE);
    ImageFormat(&img, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
    client->shader_terrain = LoadTextureFromImage(img);
    SetTextureFilter(client->shader_terrain, TEXTURE_FILTER_POINT);
    SetTextureWrap(client->shader_terrain, TEXTURE_WRAP_CLAMP);
    UnloadImage(img);
    client->shader_terrain_data = (unsigned char*)malloc((size_t)env->width * env->height * 4);
    for (int i = 0; i < env->width * env->height; i++) {
        int tile = client->terrain[i];
        client->shader_terrain_data[4 * i + 0] = (unsigned char)(tile / 64);
        client->shader_terrain_data[4 * i + 1] = (unsigned char)(tile % 64);
        client->shader_terrain_data[4 * i + 2] = 0;
        client->shader_terrain_data[4 * i + 3] = 255;
    }
    UpdateTexture(client->shader_terrain, client->shader_terrain_data);

    client->render_mode = RENDER_MODE_CENTERED;
    client->tiles = LoadTexture("resources/nmmo3/merged_sheet.png");
    SetTextureFilter(client->tiles, TEXTURE_FILTER_POINT);
    client->items = LoadTexture("resources/nmmo3/items_condensed.png");
    SetTextureFilter(client->items, TEXTURE_FILTER_POINT);
    client->inventory = LoadTexture("resources/nmmo3/inventory_64.png");
    client->inventory_equip = LoadTexture("resources/nmmo3/inventory_64_selected.png");
    client->inventory_selected = LoadTexture("resources/nmmo3/inventory_64_press.png");
    client->font = LoadFontEx("resources/shared/JetBrainsMono-Bold.ttf", 28, NULL, 0);
    SetTextureFilter(client->font.texture, TEXTURE_FILTER_BILINEAR);
    for (int i = 0; i < NUM_PLAYER_TEXTURES; i++) {
        client->players[0][i] = LoadTexture(TextFormat("resources/nmmo3/neutral_%d.png", i));
        client->players[1][i] = LoadTexture(TextFormat("resources/nmmo3/fire_%d.png", i));
        client->players[2][i] = LoadTexture(TextFormat("resources/nmmo3/water_%d.png", i));
        client->players[3][i] = LoadTexture(TextFormat("resources/nmmo3/earth_%d.png", i));
        client->players[4][i] = LoadTexture(TextFormat("resources/nmmo3/air_%d.png", i));
    }

    client->camera = (Camera2D){
        .offset = {.x = GAME_W / 2.0f, .y = GAME_H / 2.0f},
        .target = {.x = env->width / 2.0f * TILE_SIZE, .y = env->height / 2.0f * TILE_SIZE},
        .rotation = 0.0f,
        .zoom = 1.0f,
    };
    return client;
}

static Texture2D build_world_map_tex(const MMO* env, int smooth) {
    Image im = GenImageColor(env->width, env->height, BLACK);
    ImageFormat(&im, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
    unsigned char* px = (unsigned char*)im.data;
    int W = env->width, H = env->height;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            int i = y * W + x;
            int t = env->terrain[i];
            int r = env->rendered[3 * i + 0];
            int g = env->rendered[3 * i + 1];
            int b = env->rendered[3 * i + 2];
            if (smooth) {
                // Crisp, refined dark-atlas God-Game cartography palette (no harsh neon blobs!)
                int is_water = (t >= 12);
                if (is_water) {
                    r = 24; g = 52; b = 88;
                } else {
                    // Muted natural cartographic elevation tones (emerald / olive / warm ochre / slate rock / snow)
                    r = (r * 65 + 26 * 35) / 100;
                    g = (g * 68 + 34 * 32) / 100;
                    b = (b * 62 + 38 * 38) / 100;
                }
                // Crisp 1-tile shoreline & biome contour edge darkening for sharp topographic readability!
                int edge = 0;
                if (x > 0 && (env->terrain[i - 1] >= 12) != is_water) edge = 2;
                else if (x + 1 < W && (env->terrain[i + 1] >= 12) != is_water) edge = 2;
                else if (y > 0 && (env->terrain[i - W] >= 12) != is_water) edge = 2;
                else if (y + 1 < H && (env->terrain[i + W] >= 12) != is_water) edge = 2;
                else if ((x > 0 && env->terrain[i - 1] != t) || (y > 0 && env->terrain[i - W] != t)) edge = 1;
                if (edge == 2) {
                    r = is_water ? 48 : 182;
                    g = is_water ? 92 : 172;
                    b = is_water ? 136 : 138;
                } else if (edge == 1) {
                    r = (r * 86) / 100;
                    g = (g * 86) / 100;
                    b = (b * 86) / 100;
                }
            }
            px[4 * i + 0] = (unsigned char)r;
            px[4 * i + 1] = (unsigned char)g;
            px[4 * i + 2] = (unsigned char)b;
            px[4 * i + 3] = 255;
        }
    }
    Texture2D tex = LoadTextureFromImage(im);
    // Crisp point filtering avoids blurry low-res smudges on the 512x512 map!
    SetTextureFilter(tex, TEXTURE_FILTER_POINT);
    SetTextureWrap(tex, TEXTURE_WRAP_CLAMP);
    UnloadImage(im);
    return tex;
}

// Compute exact smooth world center of an entity using actual prev -> cur delta!
static Vector2 entity_smooth_center(const MMO* env, const EntityStateSnap* s, int eid, float delta) {
    const Entity* e = get_entity((MMO*)env, eid);
    int pr = s->prev_r[eid];
    int pc = s->prev_c[eid];
    float cr = (float)e->r;
    float cc = (float)e->c;
    if (abs(e->r - pr) + abs(e->c - pc) <= 2) {
        cr = (float)pr + ((float)(e->r - pr)) * delta;
        cc = (float)pc + ((float)(e->c - pc)) * delta;
    }
    return (Vector2){(cc + 0.5f) * TILE_SIZE, (cr + 0.5f) * TILE_SIZE};
}

// Draw clean entity sprite with whiff-spam filtering + sub-pixel positioning + semantic LOD!
static void draw_entity_clean(Client* client, MMO* env, const EntityStateSnap* s,
                              int eid, float delta, float zoom, int hero_pid,
                              int show_hero_ring, float macro_blend) {
    Entity* e = get_entity(env, eid);
    if (e->hp <= 0) return;

    Vector2 ctr = entity_smooth_center(env, s, eid, delta);
    int is_player = (e->type == ENTITY_PLAYER);
    int is_hero = (is_player && eid == hero_pid && show_hero_ring);
    int el = (e->element >= 0 && e->element < 5) ? e->element : 0;

    // 1. Sprite pass (fades cleanly out as zoom goes deep macro < 0.24)
    float sprite_alpha = clampf((zoom - 0.16f) / 0.18f, 0.0f, 1.0f);
    if (sprite_alpha > 0.02f) {
        // Filter empty-air whiff animations: only show attack swings when genuinely engaged!
        int eff_anim = e->anim;
        if (eff_anim == ANIM_ATTACK || eff_anim == ANIM_SWORD || eff_anim == ANIM_BOW) {
            int engaged = s->engaged_this_tick[eid] || (!is_player && e->in_combat > 0);
            if (!engaged) {
                eff_anim = ANIM_IDLE;
            }
        }
        // If entity actually moved this tick, ensure smooth walk anim
        if (eff_anim == ANIM_IDLE && (e->r != s->prev_r[eid] || e->c != s->prev_c[eid])
            && abs(e->r - s->prev_r[eid]) + abs(e->c - s->prev_c[eid]) <= 2) {
            eff_anim = ANIM_MOVE;
        }

        Animation* animation = &ANIMATIONS[eff_anim];
        int hashed = simple_hash(eid + client->start_time % 100);
        Texture2D* tex = &client->players[el][hashed % NUM_PLAYER_TEXTURES];
        int frame = (int)(delta * animation->num_frames);
        if (frame >= animation->num_frames) frame = animation->num_frames - 1;
        if (frame < 0) frame = 0;

        Rectangle source_rect = {
            .x = (float)(SPRITE_SIZE * animation->frames[frame]),
            .y = (float)(SPRITE_SIZE * (animation->offset + e->dir)),
            .width = (float)SPRITE_SIZE,
            .height = (float)SPRITE_SIZE,
        };

        // Ground shadow + hero highlight ring
        if (is_hero) {
            DrawRing((Vector2){ctr.x, ctr.y + 12.0f}, 24.0f, 30.0f, 0, 360, 28,
                     (Color){245, 194, 72, (unsigned char)(220.0f * sprite_alpha)});
        } else {
            DrawEllipse((int)ctr.x, (int)(ctr.y + 16.0f), 16.0f, 7.0f,
                        (Color){8, 12, 18, (unsigned char)(95.0f * sprite_alpha)});
        }

        Color tint = WHITE;
        if (s->hit_flash[eid] > 0) {
            tint = (Color){255, 125, 115, 255};
        }
        tint.a = (unsigned char)(255.0f * sprite_alpha);

        Vector2 pos = {ctr.x - TILE_SIZE, ctr.y - TILE_SIZE};
        DrawTextureRec(*tex, source_rect, pos, tint);

        // Clean health bar (visible at close/mid zoom, fades out smoothly below 0.55)
        float ui_alpha = clampf((zoom - 0.42f) / 0.25f, 0.0f, 1.0f);
        if (ui_alpha > 0.05f && (is_hero || is_player || e->hp < e->hp_max || zoom > 0.72f)) {
            float bar_w = (float)HEALTH_BAR_WIDTH;
            float bar_h = 5.0f;
            float bx = ctr.x - bar_w * 0.5f;
            float by = ctr.y - TILE_SIZE * 0.68f;
            unsigned char ua = (unsigned char)(235.0f * ui_alpha);
            DrawRectangle((int)bx - 1, (int)by - 1, (int)bar_w + 2, (int)bar_h + 2,
                          (Color){12, 15, 22, ua});
            float frac = e->hp_max > 0 ? clampf((float)e->hp / (float)e->hp_max, 0.0f, 1.0f) : 0.0f;
            Color hc = is_player ? (Color){86, 224, 128, ua} : (Color){238, 86, 86, ua};
            DrawRectangle((int)bx, (int)by, (int)(bar_w * frac), (int)bar_h, hc);

            // Overhead level label ONLY when zoomed in enough to read cleanly (no text soup!)
            float lbl_alpha = clampf((zoom - 0.68f) / 0.22f, 0.0f, 1.0f);
            if (lbl_alpha > 0.05f && (is_player || zoom > 0.85f)) {
                const char* txt = is_player
                    ? TextFormat(is_hero ? "HERO #%d  Lv %d/%d" : "#%d  %d/%d",
                                 eid, e->comb_lvl, e->prof_lvl)
                    : TextFormat("Lv %d", e->comb_lvl);
                Color tc = is_hero ? (Color){250, 210, 90, (unsigned char)(255.0f * lbl_alpha)}
                    : (is_player ? (Color){215, 245, 225, (unsigned char)(220.0f * lbl_alpha)}
                                 : (Color){255, 145, 140, (unsigned char)(200.0f * lbl_alpha)});
                float fsz = is_hero ? 15.0f : 13.0f;
                Vector2 sz = MeasureTextEx(client->font, txt, fsz, 0.5f);
                float tx = ctr.x - sz.x * 0.5f;
                float ty = by - fsz - 3.0f;
                DrawRectangle((int)tx - 3, (int)ty - 1, (int)sz.x + 6, (int)sz.y + 2,
                              (Color){12, 16, 24, (unsigned char)(165.0f * lbl_alpha)});
                DrawTextEx(client->font, txt, (Vector2){tx, ty}, fsz, 0.5f, tc);
            }
        }
    }

    // 2. God-Game Strategic Map Markers (fade smoothly IN as camera pulls out!)
    if (macro_blend > 0.04f) {
        float inv_z = 1.0f / fmaxf(zoom, 0.025f);
        if (is_player) {
            float r_dot = (is_hero ? 5.5f : 2.4f) * inv_z;
            Color mc = is_hero ? (Color){252, 212, 82, 255} : ELEM_COLORS[el];
            mc.a = (unsigned char)(238.0f * macro_blend);
            DrawCircleV(ctr, r_dot * 1.9f, (Color){mc.r, mc.g, mc.b, (unsigned char)(64.0f * macro_blend)});
            DrawCircleV(ctr, r_dot, mc);
            if (is_hero) {
                DrawRing(ctr, r_dot * 1.7f, r_dot * 2.3f, 0, 360, 24,
                         (Color){255, 224, 110, (unsigned char)(245.0f * macro_blend)});
            }
        } else {
            // Subtle crimson dots for enemies on strategic map
            float r_en = 1.35f * inv_z;
            DrawCircleV(ctr, r_en, (Color){230, 72, 72, (unsigned char)(95.0f * macro_blend)});
        }
    }
}

// Render smooth, zero-drift game viewport (960x704) at ANY camera target & zoom!
static void render_nmmo3_world(Client* client, MMO* env, const EntityStateSnap* s,
                               const FxPool* fx, Texture2D world_smooth,
                               float cam_x, float cam_y, float zoom,
                               float delta, float water_time,
                               int hero_pid, int hero_action, int show_ui,
                               int show_hero_ring) {
    client->camera.offset = (Vector2){GAME_W * 0.5f, GAME_H * 0.5f};
    client->camera.target = (Vector2){cam_x, cam_y};
    client->camera.rotation = 0.0f;
    client->camera.zoom = zoom;

    float half_w = (GAME_W * 0.5f) / zoom;
    float half_h = (GAME_H * 0.5f) / zoom;
    int start_c = (int)floorf((cam_x - half_w) / TILE_SIZE) - 1;
    int end_c   = (int)ceilf ((cam_x + half_w) / TILE_SIZE) + 1;
    int start_r = (int)floorf((cam_y - half_h) / TILE_SIZE) - 1;
    int end_r   = (int)ceilf ((cam_y + half_h) / TILE_SIZE) + 1;
    if (start_c < 0) start_c = 0;
    if (start_r < 0) start_r = 0;
    if (end_c > env->width)  end_c = env->width;
    if (end_r > env->height) end_r = env->height;

    // Semantic zoom blends:
    // macro_blend: 0.0 at close zoom (>=0.38), rises smoothly to 1.0 by zoom=0.14
    float macro_blend = smoothstepf((0.38f - zoom) / 0.24f);
    // map_blend: keep crisp pixel-art shader down to 0.16, smoothly cross-fade into topographic atlas 0.16 -> 0.065
    float map_blend   = smoothstepf((0.16f - zoom) / 0.095f);

    BeginMode2D(client->camera);

    // 1. Pixel-art tile shader (with exact GAME_W x GAME_H resolution — ZERO desync!)
    if (map_blend < 0.99f) {
        client->shader_resolution[0] = (float)GAME_W;
        client->shader_resolution[1] = (float)GAME_H;
        client->shader_resolution[2] = zoom;
        client->shader_camera_x = cam_x;
        client->shader_camera_y = cam_y;
        client->shader_time = water_time;

        float map_w = (float)env->width;
        float map_h = (float)env->height;
        BeginShaderMode(client->shader);
        SetShaderValue(client->shader, client->shader_map_width_loc, &map_w, SHADER_UNIFORM_FLOAT);
        SetShaderValue(client->shader, client->shader_map_height_loc, &map_h, SHADER_UNIFORM_FLOAT);
        SetShaderValue(client->shader, client->shader_camera_x_loc, &client->shader_camera_x, SHADER_UNIFORM_FLOAT);
        SetShaderValue(client->shader, client->shader_camera_y_loc, &client->shader_camera_y, SHADER_UNIFORM_FLOAT);
        SetShaderValue(client->shader, client->shader_time_loc, &client->shader_time, SHADER_UNIFORM_FLOAT);
        SetShaderValue(client->shader, client->shader_resolution_loc, client->shader_resolution, SHADER_UNIFORM_VEC3);
        SetShaderValueTexture(client->shader, client->shader_texture_tiles_loc, client->tiles);
        SetShaderValueTexture(client->shader, client->shader_terrain_loc, client->shader_terrain);
        DrawRectangleRec((Rectangle){cam_x - half_w - 4.0f, cam_y - half_h - 4.0f,
                                     half_w * 2.0f + 8.0f, half_h * 2.0f + 8.0f}, WHITE);
        EndShaderMode();
    }

    // 2. Anti-aliased satellite map cross-fade for wide strategic zoom-out (zero pixel moire!)
    if (map_blend > 0.01f) {
        Rectangle wsrc = {0.0f, 0.0f, (float)env->width, (float)env->height};
        Rectangle wdst = {0.0f, 0.0f, (float)env->width * TILE_SIZE, (float)env->height * TILE_SIZE};
        DrawTexturePro(world_smooth, wsrc, wdst, (Vector2){0, 0}, 0.0f,
                       (Color){255, 255, 255, (unsigned char)(255.0f * map_blend)});
        // Subtle cartographic grid lines & border frame on macro map
        unsigned char ga = (unsigned char)(46.0f * map_blend);
        float lw = 1.0f / fmaxf(zoom, 0.025f);
        for (int g = 64; g < env->width; g += 64) {
            DrawLineEx((Vector2){(float)g * TILE_SIZE, 0.0f},
                       (Vector2){(float)g * TILE_SIZE, (float)env->height * TILE_SIZE}, lw, (Color){180, 210, 255, ga});
            DrawLineEx((Vector2){0.0f, (float)g * TILE_SIZE},
                       (Vector2){(float)env->width * TILE_SIZE, (float)g * TILE_SIZE}, lw, (Color){180, 210, 255, ga});
        }
        DrawRectangleLinesEx(wdst, 2.5f * lw, (Color){245, 194, 72, (unsigned char)(210.0f * map_blend)});
    }

    // 3. Ground items & resources (visible at close/mid zoom)
    float item_alpha = clampf((zoom - 0.24f) / 0.22f, 0.0f, 1.0f);
    if (item_alpha > 0.02f) {
        Color itint = {255, 255, 255, (unsigned char)(255.0f * item_alpha)};
        for (int r = start_r; r < end_r; r++) {
            int row_off = r * env->width;
            for (int c = start_c; c < end_c; c++) {
                int item_id = env->items[row_off + c];
                if (item_id != 0) {
                    int item_tier = ITEMS[item_id].tier;
                    int item_type = ITEMS[item_id].type;
                    Rectangle srect = {
                        (float)((item_tier - 1) * TILE_SIZE),
                        (float)((item_type - 1) * TILE_SIZE),
                        (float)TILE_SIZE, (float)TILE_SIZE
                    };
                    DrawTextureRec(client->items, srect,
                                   (Vector2){(float)c * TILE_SIZE, (float)r * TILE_SIZE}, itint);
                }
            }
        }
    }

    // 4. Entities (enemies first, then players, then hero on top for crisp readability)
    int ne = env->num_agents + env->num_enemies;
    for (int eid = env->num_agents; eid < ne; eid++) {
        Entity* e = get_entity(env, eid);
        if (e->r < start_r - 1 || e->r > end_r + 1 || e->c < start_c - 1 || e->c > end_c + 1) continue;
        draw_entity_clean(client, env, s, eid, delta, zoom, hero_pid, show_hero_ring, macro_blend);
    }
    for (int eid = 0; eid < env->num_agents; eid++) {
        if (eid == hero_pid && show_hero_ring) continue;
        Entity* e = get_entity(env, eid);
        if (e->r < start_r - 1 || e->r > end_r + 1 || e->c < start_c - 1 || e->c > end_c + 1) continue;
        draw_entity_clean(client, env, s, eid, delta, zoom, hero_pid, show_hero_ring, macro_blend);
    }
    if (show_hero_ring && hero_pid >= 0 && hero_pid < env->num_agents) {
        draw_entity_clean(client, env, s, hero_pid, delta, zoom, hero_pid, 1, macro_blend);
    }

    // 5. World FX: Floating Trade Badges (close-up), Gold Trade Beacons (macro), Real Combat Hits!
    float inv_z = 1.0f / fmaxf(zoom, 0.025f);
    for (int i = 0; i < MAX_WORLD_FX; i++) {
        const WorldFx* f = &fx->fx[i];
        if (f->max_age <= 0 || f->age >= f->max_age) continue;
        if (f->wx < cam_x - half_w - 128.0f * inv_z || f->wx > cam_x + half_w + 128.0f * inv_z ||
            f->wy < cam_y - half_h - 128.0f * inv_z || f->wy > cam_y + half_h + 128.0f * inv_z) continue;

        float t = (float)f->age / (float)f->max_age;
        float fade = 1.0f - t * t;
        if (f->kind == 0 || f->kind == 1) {
            // Trade beacon ring (great at EVERY zoom, especially God-Game continent overview!)
            Color bc = (f->kind == 0) ? (Color){92, 224, 255, 255} : (Color){248, 206, 82, 255};
            float rad = (zoom < 0.45f) ? ((3.0f + 13.0f * t) * inv_z) : (10.0f + 26.0f * t);
            float thick = (zoom < 0.45f) ? (1.8f * inv_z) : 2.5f;
            DrawRing((Vector2){f->wx, f->wy}, rad, rad + thick, 0, 360, 20,
                     (Color){bc.r, bc.g, bc.b, (unsigned char)(235.0f * fade)});
            // Crisp rising text pill when zoomed in
            if (zoom > 0.55f) {
                const char* lbl = (f->kind == 0)
                    ? TextFormat("BUY -$%d", f->amount)
                    : TextFormat("SELL +$%d", f->amount);
                float fsz = 15.0f;
                Vector2 sz = MeasureTextEx(client->font, lbl, fsz, 0.5f);
                float px = f->wx - sz.x * 0.5f;
                float py = f->wy - 48.0f - 34.0f * t;
                DrawRectangle((int)px - 4, (int)py - 2, (int)sz.x + 8, (int)sz.y + 4,
                              (Color){14, 22, 18, (unsigned char)(215.0f * fade)});
                DrawRectangleLines((int)px - 4, (int)py - 2, (int)sz.x + 8, (int)sz.y + 4,
                                   (Color){bc.r, bc.g, bc.b, (unsigned char)(220.0f * fade)});
                DrawTextEx(client->font, lbl, (Vector2){px, py}, fsz, 0.5f,
                           (Color){bc.r, bc.g, bc.b, (unsigned char)(255.0f * fade)});
            }
        } else {
            // Real combat hit / kill ring + floating damage number close-up
            Color hc = (f->kind == 3) ? (Color){255, 90, 75, 255} : (Color){255, 165, 85, 255};
            float rad = (zoom < 0.45f) ? ((2.5f + (f->kind == 3 ? 11.0f : 6.0f) * t) * inv_z)
                                       : (8.0f + (f->kind == 3 ? 28.0f : 14.0f) * t);
            DrawRing((Vector2){f->wx, f->wy}, rad, rad + (zoom < 0.45f ? 1.5f * inv_z : 2.0f), 0, 360, 18,
                     (Color){hc.r, hc.g, hc.b, (unsigned char)(210.0f * fade)});
            if (zoom > 0.65f && f->amount > 0) {
                const char* dlbl = (f->kind == 3) ? "KILL!" : TextFormat("-%d", f->amount);
                float py = f->wy - 36.0f - 26.0f * t;
                DrawTextEx(client->font, dlbl, (Vector2){f->wx - 12.0f, py}, 15.0f, 0.5f,
                           (Color){hc.r, hc.g, hc.b, (unsigned char)(245.0f * fade)});
            }
        }
    }

    EndMode2D();

    // 6. Close-up Inventory / Buy / Sell UI overlay (fades cleanly out as zoom < 0.95)
    if (show_ui && zoom > 0.92f && hero_pid >= 0 && hero_pid < env->num_agents) {
        draw_ui(client, env, &env->players[hero_pid], hero_action);
    }

    // 7. Macro God-Game Legend Bar at top-left when zoomed out
    if (macro_blend > 0.15f) {
        unsigned char la = (unsigned char)(220.0f * macro_blend);
        DrawRectangle(14, 14, 520, 30, (Color){14, 18, 28, la});
        DrawRectangleLines(14, 14, 520, 30, (Color){72, 96, 134, la});
        DrawCircle(30, 29, 5.0f, (Color){248, 206, 82, la});
        DrawTextEx(client->font, "SELL", (Vector2){40, 22}, 13, 0, (Color){248, 206, 82, la});
        DrawCircle(96, 29, 5.0f, (Color){92, 224, 255, la});
        DrawTextEx(client->font, "BUY", (Vector2){106, 22}, 13, 0, (Color){92, 224, 255, la});
        DrawCircle(156, 29, 5.0f, (Color){255, 95, 80, la});
        DrawTextEx(client->font, "COMBAT", (Vector2){166, 22}, 13, 0, (Color){255, 130, 120, la});
        DrawTextEx(client->font, TextFormat("|  ZOOM %.2fx  |  512x512 WORLD", zoom),
                   (Vector2){244, 22}, 13, 0, (Color){220, 230, 245, la});
    }
}

static void draw_hud_panel(Font font, const MMO* env, Texture2D minimap,
                           const TradeTracker* tr, int tick, int hero_pid,
                           int hero_action, const char* act_banner,
                           const char* subtitle,
                           float cam_x, float cam_y, float zoom, int is_macro) {
    Color bg      = {14, 17, 24, 255};
    Color card    = {22, 27, 38, 255};
    Color border  = {46, 56, 78, 255};
    Color accent  = {245, 194, 72, 255};
    Color cyan    = {88, 206, 250, 255};
    Color green   = {96, 224, 136, 255};
    Color muted   = {148, 160, 184, 255};
    Color white   = {238, 242, 248, 255};

    DrawRectangle(HUD_X, 0, HUD_W, VID_H, bg);
    DrawLine(HUD_X, 0, HUD_X, VID_H, border);

    int x = HUD_X + 12;
    int w = HUD_W - 24;
    int y = 8;

    DrawTextEx(font, "NEURAL MMO 3.0", (Vector2){(float)x, (float)y}, 20, 1, accent);
    y += 21;
    DrawTextEx(font, subtitle, (Vector2){(float)x, (float)y}, 13, 0, cyan);
    y += 15;
    DrawTextEx(font, "reward_market = 0.0 (Pure Emergent)", (Vector2){(float)x, (float)y}, 12, 0, green);
    y += 16;

    // Act banner pill
    DrawRectangle(x, y, w, 22, (Color){32, 42, 62, 255});
    DrawRectangleLines(x, y, w, 22, cyan);
    DrawTextEx(font, act_banner, (Vector2){(float)(x + 8), (float)(y + 4)}, 13, 0, white);
    y += 27;

    // World Economy Card
    int active_listings = 0;
    int num_market = (MAX_TIERS + 1) * (I_N + 1);
    for (int i = 0; i < num_market; i++) active_listings += env->market[i].stock;

    long world_gold = 0;
    int max_min_lvl = 0;
    for (int i = 0; i < env->num_agents; i++) {
        world_gold += env->players[i].gold;
        int m = env->players[i].comb_lvl < env->players[i].prof_lvl
              ? env->players[i].comb_lvl : env->players[i].prof_lvl;
        if (m > max_min_lvl) max_min_lvl = m;
    }

    DrawRectangle(x, y, w, 78, card);
    DrawRectangleLines(x, y, w, 78, border);
    DrawTextEx(font, TextFormat("WORLD TICK %d   (1024 Agents)", tick), (Vector2){(float)(x + 8), (float)(y + 5)}, 13, 0, accent);
    DrawTextEx(font, TextFormat("Buys: %-5ld   Sells: %-5ld", tr->total_buys, tr->total_sells), (Vector2){(float)(x + 8), (float)(y + 23)}, 13, 0, green);
    DrawTextEx(font, TextFormat("Listings: %-4d   Peak Lv: %d", active_listings, max_min_lvl), (Vector2){(float)(x + 8), (float)(y + 41)}, 13, 0, white);
    DrawTextEx(font, TextFormat("Trade Vol: $%-5ld  Gold: $%ld", tr->total_gold_vol, world_gold), (Vector2){(float)(x + 8), (float)(y + 59)}, 13, 0, cyan);
    y += 84;

    // Minimap + Exact Live Camera Viewport Box + Hero Card
    int mm = 108;
    DrawRectangle(x, y, w, mm + 8, card);
    DrawRectangleLines(x, y, w, mm + 8, border);
    Rectangle src = {0, 0, (float)minimap.width, (float)minimap.height};
    Rectangle dst = {(float)(x + 4), (float)(y + 4), (float)mm, (float)mm};
    DrawTexturePro(minimap, src, dst, (Vector2){0, 0}, 0.0f, WHITE);
    for (int i = 0; i < env->num_agents; i += 2) {
        int px = x + 4 + (env->players[i].c * mm) / env->width;
        int py = y + 4 + (env->players[i].r * mm) / env->height;
        DrawPixel(px, py, (Color){110, 235, 255, 220});
    }
    // Exact camera frustum rectangle on minimap!
    float world_px_w = (float)env->width * TILE_SIZE;
    float world_px_h = (float)env->height * TILE_SIZE;
    float vw_tiles = (GAME_W / fmaxf(zoom, 0.020f)) / world_px_w * (float)mm;
    float vh_tiles = (GAME_H / fmaxf(zoom, 0.020f)) / world_px_h * (float)mm;
    if (vw_tiles < 4.0f) vw_tiles = 4.0f;
    if (vh_tiles < 4.0f) vh_tiles = 4.0f;
    float mcx = (float)(x + 4) + (cam_x / world_px_w) * (float)mm;
    float mcy = (float)(y + 4) + (cam_y / world_px_h) * (float)mm;
    Rectangle vrect = {
        clampf(mcx - vw_tiles * 0.5f, (float)(x + 4), (float)(x + 4 + mm) - vw_tiles),
        clampf(mcy - vh_tiles * 0.5f, (float)(y + 4), (float)(y + 4 + mm) - vh_tiles),
        fminf(vw_tiles, (float)mm),
        fminf(vh_tiles, (float)mm)
    };
    DrawRectangleLinesEx(vrect, 1.5f, accent);

    const Entity* h = &env->players[hero_pid];
    int hx = x + mm + 12;
    int hy = y + 5;
    if (is_macro) {
        DrawTextEx(font, "GOD CAMERA", (Vector2){(float)hx, (float)hy}, 14, 0, accent);
        DrawTextEx(font, "512x512 World", (Vector2){(float)hx, (float)(hy + 17)}, 12, 0, white);
        DrawTextEx(font, "1024 Agents", (Vector2){(float)hx, (float)(hy + 33)}, 12, 0, cyan);
        DrawTextEx(font, "2048 Enemies", (Vector2){(float)hx, (float)(hy + 49)}, 12, 0, muted);
        DrawTextEx(font, "5 Item Tiers", (Vector2){(float)hx, (float)(hy + 65)}, 12, 0, muted);
        DrawTextEx(font, "Grand Exchange", (Vector2){(float)hx, (float)(hy + 81)}, 12, 0, green);
    } else {
        int el = (h->element >= 0 && h->element < 5) ? h->element : 0;
        DrawTextEx(font, TextFormat("HERO #%d", hero_pid), (Vector2){(float)hx, (float)hy}, 14, 0, ELEM_COLORS[el]);
        DrawTextEx(font, TextFormat("%s | Lv %d/%d", ELEM_NAMES[el], h->comb_lvl, h->prof_lvl), (Vector2){(float)hx, (float)(hy + 17)}, 12, 0, white);
        DrawTextEx(font, TextFormat("HP %d/%d  $%d", h->hp, h->hp_max, h->gold), (Vector2){(float)hx, (float)(hy + 33)}, 12, 0, green);
        DrawTextEx(font, TextFormat("ATK %d  DEF %d", h->equipment_attack, h->equipment_defense), (Vector2){(float)hx, (float)(hy + 49)}, 12, 0, cyan);
        DrawTextEx(font, TextFormat("Buy %d  Sell %d", h->purchases, h->sales), (Vector2){(float)hx, (float)(hy + 65)}, 12, 0, accent);
        const char* mode_s = h->ui_mode == MODE_PLAY ? "PLAY"
            : (h->ui_mode == MODE_BUY_TIER || h->ui_mode == MODE_BUY_ITEM) ? "BUY UI" : "SELL UI";
        const char* act_s = (hero_action >= 0 && hero_action < 26) ? ATN_NAMES[hero_action] : "?";
        DrawTextEx(font, TextFormat("%s | %s", mode_s, act_s), (Vector2){(float)hx, (float)(hy + 82)}, 12, 0,
                   h->ui_mode != MODE_PLAY ? accent : muted);
    }
    y += mm + 14;

    // Grand Exchange Order Book
    DrawRectangle(x, y, w, 114, card);
    DrawRectangleLines(x, y, w, 114, border);
    DrawTextEx(font, "GRAND EXCHANGE ORDER BOOK", (Vector2){(float)(x + 8), (float)(y + 5)}, 13, 0, accent);
    int top_ids[5] = {0}, top_rank[5] = {0};
    for (int t = 1; t <= MAX_TIERS; t++) {
        for (int it = 1; it <= 14; it++) {
            int id = item_index(it, t);
            int st = env->market[id].stock;
            if (st <= 0) continue;
            int rank = t * 1000 + (it <= 6 ? 200 : 0) + st;
            for (int k = 0; k < 5; k++) {
                if (rank > top_rank[k]) {
                    for (int m = 4; m > k; m--) { top_rank[m] = top_rank[m-1]; top_ids[m] = top_ids[m-1]; }
                    top_rank[k] = rank;
                    top_ids[k] = id;
                    break;
                }
            }
        }
    }
    for (int k = 0; k < 5; k++) {
        int ry = y + 23 + k * 17;
        if (top_ids[k] > 0) {
            int id = top_ids[k];
            int price = peek_price(&env->market[id]);
            int it = ITEMS[id].type;
            const char* nm = (it >= 0 && it < 18) ? ITEM_TYPE_NAMES[it] : "Item";
            DrawTextEx(font, TextFormat("T%d %-6s  Ask $%-2d  Qty %2d",
                       ITEMS[id].tier, nm, price, env->market[id].stock),
                       (Vector2){(float)(x + 8), (float)ry}, 13, 0, white);
        } else if (k == 0) {
            DrawTextEx(font, "Warming up order book...", (Vector2){(float)(x + 8), (float)ry}, 12, 0, muted);
        }
    }
    y += 120;

    // Live Trade Feed
    DrawRectangle(x, y, w, 152, card);
    DrawRectangleLines(x, y, w, 152, border);
    DrawTextEx(font, "LIVE TRADE FEED (REAL-TIME)", (Vector2){(float)(x + 8), (float)(y + 5)}, 13, 0, green);
    int show_f = tr->count < 7 ? tr->count : 7;
    for (int k = 0; k < show_f; k++) {
        const TradeEvent* ev = &tr->items[k];
        int ry = y + 23 + k * 18;
        Color c = ev->is_hero ? accent : (ev->is_buy ? cyan : green);
        DrawTextEx(font, TextFormat("t%-4d #%-4d %-4s $%-2d Lv%d/%d",
                   ev->tick, ev->pid, ev->is_buy ? "BUY" : "SELL",
                   ev->gold_delta, ev->comb_lvl, ev->prof_lvl),
                   (Vector2){(float)(x + 8), (float)ry}, 12, 0, c);
    }
    y += 158;

    // Top-5 World Leaderboard
    int lb_h = VID_H - y - 8;
    DrawRectangle(x, y, w, lb_h, card);
    DrawRectangleLines(x, y, w, lb_h, border);
    DrawTextEx(font, "TOP AGENTS (Lv | ATK | Trades)", (Vector2){(float)(x + 8), (float)(y + 5)}, 13, 0, accent);
    int best_p[5] = {-1,-1,-1,-1,-1};
    int best_s[5] = {-1,-1,-1,-1,-1};
    for (int i = 0; i < env->num_agents; i++) {
        const Entity* e = &env->players[i];
        int m = e->comb_lvl < e->prof_lvl ? e->comb_lvl : e->prof_lvl;
        int sc = m * 100 + e->equipment_attack + (e->purchases + e->sales) * 3;
        for (int k = 0; k < 5; k++) {
            if (sc > best_s[k]) {
                for (int j = 4; j > k; j--) { best_s[j] = best_s[j-1]; best_p[j] = best_p[j-1]; }
                best_s[k] = sc; best_p[k] = i;
                break;
            }
        }
    }
    for (int k = 0; k < 5 && best_p[k] >= 0; k++) {
        int pid = best_p[k];
        const Entity* e = &env->players[pid];
        int ry = y + 23 + k * 18;
        Color c = (pid == hero_pid && !is_macro) ? accent : white;
        DrawTextEx(font, TextFormat("#%-4d %2d/%-2d ATK%-2d B%-2d S%-2d",
                   pid, e->comb_lvl, e->prof_lvl, e->equipment_attack,
                   e->purchases, e->sales),
                   (Vector2){(float)(x + 8), (float)ry}, 12, 0, c);
    }
}

static float land_fraction(const MMO* env, int cr, int cc, int rad_r, int rad_c) {
    int land = 0, tot = 0;
    for (int r = cr - rad_r; r <= cr + rad_r; r += 2) {
        if (r < 0 || r >= env->height) continue;
        for (int c = cc - rad_c; c <= cc + rad_c; c += 2) {
            if (c < 0 || c >= env->width) continue;
            tot++;
            if (env->terrain[r * env->width + c] < 12) land++;
        }
    }
    return tot > 0 ? (float)land / (float)tot : 0.0f;
}

int main(int argc, char** argv) {
    const char* model_path = NULL;
    const char* out_mp4 = "/mnt/d/YouTube/nmmo3/nmmo3_emergent_markets.mp4";
    const char* qa_dir = NULL;
    const char* encoder_name = "cnn";
    const char* subtitle = "Forward-KL Log-Barrier (PufferLib 5.0)";
    int seed = 8001;
    int scout_ticks = 1400;
    int frames_per_tick = 4; // 60 fps / 4 = 15 ticks/sec
    int is_pass2 = 0;
    int hotspot_r = 256, hotspot_c = 256, act1_start = 180;
    int hero1 = 0, act2_start = 400, act2_end = 610;
    int hero2 = 1, act3_start = 660, act3_end = 825;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_mp4 = argv[++i];
        else if (strcmp(argv[i], "--qa-dir") == 0 && i + 1 < argc) qa_dir = argv[++i];
        else if (strcmp(argv[i], "--encoder") == 0 && i + 1 < argc) encoder_name = argv[++i];
        else if (strcmp(argv[i], "--subtitle") == 0 && i + 1 < argc) subtitle = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ticks") == 0 && i + 1 < argc) scout_ticks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--scout-only") == 0) { /* Pass 1 default when --plan omitted */ }
        else if (strcmp(argv[i], "--plan") == 0 && i + 9 < argc) {
            is_pass2   = 1;
            hotspot_r  = atoi(argv[++i]);
            hotspot_c  = atoi(argv[++i]);
            act1_start = atoi(argv[++i]);
            hero1      = atoi(argv[++i]);
            act2_start = atoi(argv[++i]);
            act2_end   = atoi(argv[++i]);
            hero2      = atoi(argv[++i]);
            act3_start = atoi(argv[++i]);
            act3_end   = atoi(argv[++i]);
        }
    }
    if (!model_path) {
        fprintf(stderr, "Usage: %s --model <ckpt.bin> [--out out.mp4] [--qa-dir /tmp/qa] [--encoder cnn|spatial] [--seed 8001]\n", argv[0]);
        return 1;
    }

    char seed_s[32];
    snprintf(seed_s, sizeof(seed_s), "%d", seed);

    Ini ini = {0};
    puf_ini_load_env(&ini, "nmmo3", 0, NULL);
    puf_ini_put(&ini, "base.load_model_path", model_path);
    puf_ini_put(&ini, "base.seed", seed_s);
    puf_ini_put(&ini, "base.telemetry", "");
    if (is_pass2) puf_ini_put(&ini, "base.cudagraphs", "-1");
    puf_ini_put(&ini, "policy.encoder", encoder_name);
    TrainContext ctx = {.world_size = 1, .artifact_owner = 1};

    if (!is_pass2) {
        // ===== PASS 1: Land-Verified Frontier + Alive-Streak Trader/Warrior Scout =====
        fprintf(stderr, "[Pass 1] Scouting %d ticks across 1024 agents (model=%s, encoder=%s)...\n",
                scout_ticks, model_path, encoder_name);
        PuffeRL* p1 = eval_make(&ini, &ctx, EVAL_SCORE, 1);
        MMO* env1 = p1->vec->envs;

        int np = env1->num_agents;
        int* alive_run = (int*)calloc((size_t)np, sizeof(int));
        int* win_buys  = (int*)calloc((size_t)np, sizeof(int));
        int* win_sells = (int*)calloc((size_t)np, sizeof(int));
        int* win_hits  = (int*)calloc((size_t)np, sizeof(int));

        int best_h1 = 0, best_h1_sc = -1, best_h1_t = 580;
        int best_h2 = 1, best_h2_sc = -1, best_h2_t = 920;

        int best_spot_sc = -1;
        hotspot_r = env1->height / 2;
        hotspot_c = env1->width / 2;
        act1_start = 180;

        long scout_buys = 0, scout_sells = 0;
        EntityStateSnap snap1 = {0};
        snap_all(env1, &snap1);

        // Sliding window trade/combat counters over last ~180 ticks
        for (int t = 1; t <= scout_ticks; t++) {
            rollouts(p1);
            for (int i = 0; i < np; i++) {
                const Entity* e = &env1->players[i];
                if (e->life_gen != snap1.prev_life_gen[i]) {
                    alive_run[i] = 0;
                    win_buys[i] = 0;
                    win_sells[i] = 0;
                    win_hits[i] = 0;
                } else {
                    alive_run[i]++;
                    int db = e->purchases - snap1.prev_purchases[i];
                    int ds = e->sales - snap1.prev_sales[i];
                    if (db > 0) { scout_buys += db; win_buys[i] += db; }
                    if (ds > 0) { scout_sells += ds; win_sells[i] += ds; }
                    if (e->in_combat >= IN_COMBAT_TICKS) win_hits[i]++;
                }

                // Act 2 Trader candidate (must stay alive >= 220 ticks, have real buys AND sells!)
                if (t >= 560 && t <= scout_ticks - 420 && alive_run[i] >= 220) {
                    int ml = e->comb_lvl < e->prof_lvl ? e->comb_lvl : e->prof_lvl;
                    int two_sided = (win_buys[i] > 0 && win_sells[i] > 0) ? 350 : 0;
                    int sc = two_sided + win_buys[i] * 70 + win_sells[i] * 25
                           + ml * 18 + e->equipment_attack * 4 + win_hits[i] * 2;
                    if (sc > best_h1_sc) {
                        best_h1_sc = sc;
                        best_h1 = i;
                        best_h1_t = t;
                    }
                }
                // Act 3 Warrior candidate (alive >= 200 ticks, high combat/gear/engagements, after Act 2)
                if (t >= 860 && t <= scout_ticks - 170 && alive_run[i] >= 200) {
                    int ml = e->comb_lvl < e->prof_lvl ? e->comb_lvl : e->prof_lvl;
                    int sc = e->comb_lvl * 35 + ml * 25 + e->equipment_attack * 8
                           + e->equipment_defense * 5 + win_hits[i] * 6 + win_buys[i] * 20;
                    if (i != best_h1 && sc > best_h2_sc) {
                        best_h2_sc = sc;
                        best_h2 = i;
                        best_h2_t = t;
                    }
                }
            }

            // Land-verified Act 1 hotspot check at t = 220 (center of Act 1 window 160..295!)
            if (t == 220) {
                for (int r = 28; r < env1->height - 28; r += 4) {
                    for (int c = 28; c < env1->width - 28; c += 4) {
                        // Center MUST be walkable land & surrounding viewport >= 72% walkable land!
                        if (env1->terrain[r * env1->width + c] >= 12) continue;
                        float lf = land_fraction(env1, r, c, 9, 12);
                        if (lf < 0.72f) continue;

                        int p_close = 0, p_mid = 0, en_close = 0, act_bonus = 0;
                        for (int i = 0; i < np; i++) {
                            int dr = abs(env1->players[i].r - r);
                            int dc = abs(env1->players[i].c - c);
                            if (dr <= 6 && dc <= 8) {
                                p_close++;
                                act_bonus += (env1->players[i].purchases + env1->players[i].sales) * 2
                                           + (env1->players[i].in_combat > 0 ? 4 : 0);
                            } else if (dr <= 11 && dc <= 15) {
                                p_mid++;
                            }
                        }
                        for (int i = 0; i < env1->num_enemies; i++) {
                            int dr = abs(env1->enemies[i].r - r);
                            int dc = abs(env1->enemies[i].c - c);
                            if (dr <= 7 && dc <= 9) en_close++;
                        }
                        int sc = p_close * 18 + p_mid * 5 + en_close * 4 + act_bonus + (int)(lf * 30.0f);
                        if (sc > best_spot_sc) {
                            best_spot_sc = sc;
                            hotspot_r = r;
                            hotspot_c = c;
                        }
                    }
                }
                fprintf(stderr, "  Land-verified Act 1 hotspot @ (%d,%d) land=%.0f%% score=%d\n",
                        hotspot_r, hotspot_c, 100.0f * land_fraction(env1, hotspot_r, hotspot_c, 9, 12), best_spot_sc);
            }
            snap_all(env1, &snap1);
        }

        act1_start = 160;
        act2_end = best_h1_t;
        act2_start = act2_end - 210;
        if (act2_start < act1_start + 145) {
            act2_start = act1_start + 145;
            act2_end = act2_start + 210;
        }
        act3_end = best_h2_t;
        act3_start = act3_end - 165;
        if (act3_start < act2_end + 15) {
            act3_start = act2_end + 15;
            act3_end = act3_start + 165;
        }
        if (act3_end + 150 > scout_ticks) {
            act3_end = scout_ticks - 150;
            act3_start = act3_end - 165;
        }

        fprintf(stderr, "[Scout Done] World Buys=%ld Sells=%ld | Act1=(%d,%d)@%d | Hero1=#%d (sc=%d, %d..%d) | Hero2=#%d (sc=%d, %d..%d + 150 macro)\n",
                scout_buys, scout_sells, hotspot_r, hotspot_c, act1_start,
                best_h1, best_h1_sc, act2_start, act2_end,
                best_h2, best_h2_sc, act3_start, act3_end);
        printf("--plan %d %d %d %d %d %d %d %d %d\n",
               hotspot_r, hotspot_c, act1_start,
               best_h1, act2_start, act2_end,
               best_h2, act3_start, act3_end);
        fflush(stdout);
        return 0;
    }

    // ===== PASS 2: Clean Process Deterministic Replay + 1280x720 60fps Video Render =====
    PuffeRL* p2 = eval_make(&ini, &ctx, EVAL_SCORE, 1);
    MMO* env = p2->vec->envs;
    Client* client = make_video_client(env);
    Texture2D minimap = build_world_map_tex(env, 0);
    Texture2D world_smooth = build_world_map_tex(env, 1);
    RenderTexture2D game_rt  = LoadRenderTexture(GAME_W, GAME_H);
    RenderTexture2D frame_rt = LoadRenderTexture(VID_W, VID_H);

    int act1_len = 135; // 9.0s
    int act1_end = act1_start + act1_len;
    int act4_len = 150; // 10.0s unbroken God-Game zoom-out from Act 3 end!
    int act4_end = act3_end + act4_len;

    FILE* ff = NULL;
    if (out_mp4 && strcmp(out_mp4, "none") != 0) {
        char cmd[1024];
        snprintf(cmd, sizeof(cmd),
                 "/home/felix/.local/bin/ffmpeg -y -loglevel warning "
                 "-f rawvideo -pix_fmt rgba -s %dx%d -r 60 -i - "
                 "-c:v libx264 -preset fast -crf 17 -pix_fmt yuv420p -movflags +faststart \"%s\"",
                 VID_W, VID_H, out_mp4);
        ff = popen(cmd, "w");
        assert(ff && "failed to open ffmpeg pipe");
    }

    TradeTracker tr = {0};
    FxPool fx = {0};
    EntityStateSnap snap2 = {0};
    snap_all(env, &snap2);

    float cam_x = ((float)hotspot_c + 0.5f) * TILE_SIZE;
    float cam_y = ((float)hotspot_r + 0.5f) * TILE_SIZE;
    float act4_start_x = cam_x, act4_start_y = cam_y;
    int cam_inited_act = 0;

    int saved_qa[4] = {0, 0, 0, 0};
    long total_frames = 0;
    float water_time = 0.0f;

    for (int t = 1; t <= act4_end; t++) {
        // Snapshot pre-step state BEFORE stepping so we can interpolate prev -> cur!
        snap_all(env, &snap2);
        rollouts(p2);

        int active_hero = (t < act3_start) ? hero1 : hero2;
        update_events_and_combat(env, &snap2, &tr, &fx, t, active_hero);

        int in_act1 = (t >= act1_start && t < act1_end);
        int in_act2 = (t >= act2_start && t < act2_end);
        int in_act3 = (t >= act3_start && t < act3_end);
        int in_act4 = (t >= act3_end   && t <= act4_end);
        int act_id = in_act1 ? 1 : (in_act2 ? 2 : (in_act3 ? 3 : (in_act4 ? 4 : 0)));
        if (act_id == 0) {
            for (int f = 0; f < frames_per_tick; f++) fx_step(&fx);
            continue;
        }

        // Reset damped camera cleanly ONLY on deliberate scene cuts (Act 1, Act 2, Act 3)
        // Act 4 continues unbroken from Act 3's exact camera coordinates!
        if (act_id != cam_inited_act) {
            if (act_id == 1) {
                cam_x = ((float)hotspot_c + 0.5f) * TILE_SIZE;
                cam_y = ((float)hotspot_r + 0.5f) * TILE_SIZE;
            } else if (act_id == 2 || act_id == 3) {
                Vector2 hc = entity_smooth_center(env, &snap2, active_hero, 0.0f);
                cam_x = hc.x;
                cam_y = hc.y;
            } else if (act_id == 4) {
                act4_start_x = cam_x;
                act4_start_y = cam_y;
            }
            cam_inited_act = act_id;
        }

        int hero_action = (int)env->agents[active_hero].actions[0];
        char banner[96];
        if (in_act1)      snprintf(banner, sizeof(banner), "ACT 1: 1024-AGENT FRONTIER HUB");
        else if (in_act2) snprintf(banner, sizeof(banner), "ACT 2: GRAND EXCHANGE TRADER #%d", hero1);
        else if (in_act3) snprintf(banner, sizeof(banner), "ACT 3: ENDGAME WARRIOR #%d", hero2);
        else              snprintf(banner, sizeof(banner), "ACT 4: 512x512 GOD-GAME OVERVIEW");

        for (int f = 0; f < frames_per_tick; f++) {
            float delta = (float)f / (float)frames_per_tick;
            water_time += 1.0f / 60.0f;
            fx_step(&fx);
            if (tr.hero_flash_frames > 0) tr.hero_flash_frames--;
            for (int eid = 0; eid < env->num_agents + env->num_enemies && eid < MAX_ENTS; eid++) {
                if (snap2.hit_flash[eid] > 0) snap2.hit_flash[eid]--;
            }

            // Compute exact smooth camera target & logarithmic zoom per act!
            float zoom = 1.0f;
            int show_ui = 0;
            int show_hero_ring = 0;
            int is_macro = 0;

            if (in_act1) {
                float u = ((float)(t - act1_start) + delta) / (float)act1_len;
                // Starts framed on bustling frontier (0.50x) -> smoothly pushes into crisp 1.00x!
                zoom = log_zoom(0.50f, 1.00f, u);
                // Gently track local living player centroid around hotspot (zero jump, keeps action centered)
                float sx = 0.0f, sy = 0.0f;
                int cnt = 0;
                float hx0 = ((float)hotspot_c + 0.5f) * TILE_SIZE;
                float hy0 = ((float)hotspot_r + 0.5f) * TILE_SIZE;
                for (int i = 0; i < env->num_agents; i++) {
                    if (env->players[i].hp <= 0) continue;
                    Vector2 pc = entity_smooth_center(env, &snap2, i, delta);
                    if (fabsf(pc.x - hx0) < 9.0f * TILE_SIZE && fabsf(pc.y - hy0) < 7.0f * TILE_SIZE) {
                        sx += pc.x; sy += pc.y; cnt++;
                    }
                }
                float tx = cnt > 0 ? (0.65f * hx0 + 0.35f * (sx / (float)cnt)) : hx0;
                float ty = cnt > 0 ? (0.65f * hy0 + 0.35f * (sy / (float)cnt)) : hy0;
                cam_x += (tx - cam_x) * 0.035f;
                cam_y += (ty - cam_y) * 0.035f;
                is_macro = (zoom < 0.72f);
            } else if (in_act2 || in_act3) {
                zoom = 1.00f;
                show_ui = 1;
                show_hero_ring = 1;
                Vector2 hc = entity_smooth_center(env, &snap2, active_hero, delta);
                // Critically damped tracking: locks tight on smooth walks, glides smoothly on sprints/teleports!
                float dist = hypotf(hc.x - cam_x, hc.y - cam_y);
                float alpha = (dist < 2.2f * TILE_SIZE) ? 0.32f : 0.10f;
                cam_x += (hc.x - cam_x) * alpha;
                cam_y += (hc.y - cam_y) * alpha;
            } else {
                // Act 4: Pure unbroken logarithmic God-Game pull-back (1.00 -> 0.028 full continent!)
                float u = ((float)(t - act3_end) + delta) / (float)act4_len;
                zoom = log_zoom(1.00f, 0.028f, u);
                float target_x = (float)env->width * 0.5f * TILE_SIZE;
                float target_y = (float)env->height * 0.5f * TILE_SIZE;
                // Blend smoothly from Act 3's final camera position toward world center
                // so the map stays nicely centered inside the viewport as we reach full continent scale!
                float pull = smootherstepf(clampf((u - 0.05f) / 0.85f, 0.0f, 1.0f));
                cam_x = act4_start_x + (target_x - act4_start_x) * pull;
                cam_y = act4_start_y + (target_y - act4_start_y) * pull;
                show_hero_ring = 1;
                is_macro = (zoom < 0.45f);
            }

            // Clamp camera cleanly inside world bounds when zoomed in, center smoothly when near full map
            float half_w = (GAME_W * 0.5f) / zoom;
            float half_h = (GAME_H * 0.5f) / zoom;
            float world_w = (float)env->width * TILE_SIZE;
            float world_h = (float)env->height * TILE_SIZE;
            if (half_w * 2.0f < world_w) {
                cam_x = clampf(cam_x, half_w, world_w - half_w);
            } else {
                cam_x = world_w * 0.5f;
            }
            if (half_h * 2.0f < world_h) {
                cam_y = clampf(cam_y, half_h, world_h - half_h);
            } else {
                cam_y = world_h * 0.5f;
            }

            // Render game viewport into 960x704 RT
            BeginTextureMode(game_rt);
            ClearBackground((Color){11, 15, 21, 255});
            render_nmmo3_world(client, env, &snap2, &fx, world_smooth,
                               cam_x, cam_y, zoom, delta, water_time,
                               active_hero, hero_action, show_ui, show_hero_ring);

            // Hero trade banner pill at top center of viewport
            if (tr.hero_flash_frames > 0 && !is_macro && (in_act2 || in_act3)) {
                int bw = 390;
                DrawRectangle((GAME_W - bw) / 2, 14, bw, 34, (Color){16, 28, 22, 232});
                DrawRectangleLines((GAME_W - bw) / 2, 14, bw, 34, (Color){245, 194, 72, 255});
                DrawTextEx(client->font, tr.hero_flash_text,
                           (Vector2){(float)((GAME_W - bw) / 2 + 16), 22.0f}, 16, 0.5f,
                           (Color){245, 194, 72, 255});
            }

            // Subtle scene-cut fade (ONLY at start/end of Acts 1 & 2, and start of Act 3; Act 3->4 is unbroken!)
            float fade_alpha = 0.0f;
            float fade_ticks = 4.5f;
            if (in_act1) {
                float p0 = (float)(t - act1_start) + delta;
                float p1 = (float)(act1_end - t) - delta;
                if (p0 < fade_ticks) fade_alpha = 1.0f - p0 / fade_ticks;
                if (p1 < fade_ticks) fade_alpha = fmaxf(fade_alpha, 1.0f - p1 / fade_ticks);
            } else if (in_act2) {
                float p0 = (float)(t - act2_start) + delta;
                float p1 = (float)(act2_end - t) - delta;
                if (p0 < fade_ticks) fade_alpha = 1.0f - p0 / fade_ticks;
                if (p1 < fade_ticks) fade_alpha = fmaxf(fade_alpha, 1.0f - p1 / fade_ticks);
            } else if (in_act3) {
                float p0 = (float)(t - act3_start) + delta;
                if (p0 < fade_ticks) fade_alpha = 1.0f - p0 / fade_ticks;
            } else if (in_act4) {
                float p1 = (float)(act4_end - t) - delta;
                if (p1 < 6.0f) fade_alpha = 1.0f - clampf(p1 / 6.0f, 0.0f, 1.0f);
            }
            if (fade_alpha > 0.005f) {
                DrawRectangle(0, 0, GAME_W, GAME_H, (Color){10, 13, 19, (unsigned char)(255.0f * clampf(fade_alpha, 0.0f, 1.0f))});
            }
            EndTextureMode();

            // Composite final 1280x720 frame
            BeginTextureMode(frame_rt);
            ClearBackground((Color){10, 13, 19, 255});
            Rectangle gsrc = {0, 0, (float)GAME_W, -(float)GAME_H};
            Rectangle gdst = {0, 8.0f, (float)GAME_W, (float)GAME_H};
            DrawTexturePro(game_rt.texture, gsrc, gdst, (Vector2){0, 0}, 0.0f, WHITE);
            draw_hud_panel(client->font, env, minimap, &tr, t, active_hero, hero_action,
                           banner, subtitle, cam_x, cam_y, zoom, is_macro);
            EndTextureMode();

            // Export QA stills or stream to ffmpeg
            int want_qa = -1;
            if (qa_dir) {
                if (!saved_qa[0] && in_act1 && t == act1_start + 25 && f == 0) want_qa = 0;
                else if (!saved_qa[1] && in_act2 && t == act2_start + 90 && f == 0) want_qa = 1;
                else if (!saved_qa[2] && in_act3 && t == act3_start + 70 && f == 0) want_qa = 2;
                else if (!saved_qa[3] && in_act4 && t == act3_end + 125 && f == 0) want_qa = 3;
            }
            if (ff || want_qa >= 0) {
                Image out_img = LoadImageFromTexture(frame_rt.texture);
                ImageFlipVertical(&out_img);
                if (want_qa >= 0) {
                    static const char* qa_names[4] = {
                        "still_1_act1_frontier.png",
                        "still_2_act2_trader.png",
                        "still_3_act3_warrior.png",
                        "still_4_act4_macro.png"
                    };
                    char pbuf[512];
                    snprintf(pbuf, sizeof(pbuf), "%s/%s", qa_dir, qa_names[want_qa]);
                    ExportImage(out_img, pbuf);
                    saved_qa[want_qa] = 1;
                    fprintf(stderr, "Saved QA still -> %s (tick=%d, zoom=%.2f)\n", pbuf, t, zoom);
                }
                if (ff) {
                    fwrite(out_img.data, 1, (size_t)VID_W * VID_H * 4, ff);
                }
                UnloadImage(out_img);
            }
            total_frames++;
        }
        if (!ff && qa_dir && saved_qa[0] && saved_qa[1] && saved_qa[2] && saved_qa[3]) break;
    }

    if (ff) pclose(ff);
    fprintf(stderr, "[DONE] Rendered %ld frames (%.1fs @ 60fps) -> %s | Total Trades: Buys=%ld Sells=%ld\n",
            total_frames, (double)total_frames / 60.0, ff ? out_mp4 : qa_dir,
            tr.total_buys, tr.total_sells);

    UnloadTexture(minimap);
    UnloadTexture(world_smooth);
    UnloadRenderTexture(game_rt);
    UnloadRenderTexture(frame_rt);
    close_client(client);
    close_pufferl(p2);
    puf_ini_free(&ini);
    return 0;
}
