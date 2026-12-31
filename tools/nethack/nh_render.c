/* Cinematic 1920x1080 30fps NetHack Mastery Broadcast Renderer (v2).
 * Features:
 *  - Dynamic cinematic pacing: fast-cruises empty corridors, smoothly slows down
 *    (with lead-in/lead-out windows) for combat, clutch survival saves, deep descents,
 *    and milestone moments + live speed indicator pill (SLOW-MO / COMBAT / CRUISE).
 *  - Xbox/Steam-style "ACHIEVEMENT UNLOCKED" slide-in toast popups with rarity themes,
 *    custom pixel-art emblems, smooth cubic animation, and clean FIFO stacking.
 *  - Spam-filtered curated event & highlight log (kills, loot, prayers, IDs, milestones).
 *  - Crisp anti-aliased 80x21 ANSI NetHack terminal + live 6-component Mastery HUD +
 *    near-death crimson danger vignette + final Episode Mastery Autopsy Card.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#include "nh_tape_fmt.h"
#include "nh_font_atlas.h"

#define W 1920
#define H 1080
#define FPS 30

typedef struct { uint8_t r, g, b; } RGB;

static inline RGB rgb(uint8_t r, uint8_t g, uint8_t b) { RGB c = {r, g, b}; return c; }

/* Authentic NetHack / XTerm 16-color terminal palette (tuned for dark broadcast slate) */
static const RGB NH_ANSI[16] = {
    { 30,  36,  48}, /* 0  CLR_BLACK */
    {224,  72,  72}, /* 1  CLR_RED */
    { 78, 204, 108}, /* 2  CLR_GREEN */
    {196, 138,  72}, /* 3  CLR_BROWN */
    { 92, 152, 245}, /* 4  CLR_BLUE */
    {200, 108, 224}, /* 5  CLR_MAGENTA */
    { 72, 206, 214}, /* 6  CLR_CYAN */
    {196, 204, 216}, /* 7  CLR_GRAY */
    {120, 130, 148}, /* 8  NO_COLOR */
    {255, 136,  64}, /* 9  CLR_ORANGE */
    {124, 242, 144}, /* 10 CLR_BRIGHT_GREEN */
    {250, 224,  92}, /* 11 CLR_YELLOW */
    {132, 188, 255}, /* 12 CLR_BRIGHT_BLUE */
    {238, 146, 255}, /* 13 CLR_BRIGHT_MAGENTA */
    {122, 242, 248}, /* 14 CLR_BRIGHT_CYAN */
    {248, 250, 255}, /* 15 CLR_WHITE */
};

/* Broadcast UI theme colors */
#define COL_BG         rgb( 11,  14,  20)
#define COL_PANEL      rgb( 17,  22,  32)
#define COL_PANEL2     rgb( 23,  30,  44)
#define COL_HEADER     rgb( 15,  20,  30)
#define COL_BORDER     rgb( 46,  58,  80)
#define COL_TEXT       rgb(232, 238, 248)
#define COL_MUTED      rgb(138, 152, 176)
#define COL_DIM        rgb( 86,  98, 120)
#define COL_GOLD       rgb(250, 204,  72)
#define COL_GREEN      rgb( 74, 222, 128)
#define COL_AMBER      rgb(251, 176,  59)
#define COL_RED        rgb(248,  88,  88)
#define COL_CYAN       rgb( 56, 212, 232)
#define COL_BLUE       rgb( 96, 165, 250)
#define COL_PURPLE     rgb(192, 132, 252)
#define COL_BAR_BG     rgb( 30,  38,  54)

static uint8_t g_fb[W * H * 3];

static inline void fill_rect(int x, int y, int w, int h, RGB c) {
    int x0 = x < 0 ? 0 : x;
    int y0 = y < 0 ? 0 : y;
    int x1 = x + w > W ? W : x + w;
    int y1 = y + h > H ? H : y + h;
    for (int yy = y0; yy < y1; yy++) {
        uint8_t* row = g_fb + ((size_t)yy * W + x0) * 3;
        for (int xx = x0; xx < x1; xx++) {
            row[0] = c.r; row[1] = c.g; row[2] = c.b;
            row += 3;
        }
    }
}

static inline void fill_rect_alpha(int x, int y, int w, int h, RGB c, int alpha) {
    if (alpha <= 0) return;
    if (alpha >= 255) { fill_rect(x, y, w, h, c); return; }
    int x0 = x < 0 ? 0 : x;
    int y0 = y < 0 ? 0 : y;
    int x1 = x + w > W ? W : x + w;
    int y1 = y + h > H ? H : y + h;
    int inv = 255 - alpha;
    for (int yy = y0; yy < y1; yy++) {
        uint8_t* row = g_fb + ((size_t)yy * W + x0) * 3;
        for (int xx = x0; xx < x1; xx++) {
            row[0] = (uint8_t)((row[0] * inv + c.r * alpha) >> 8);
            row[1] = (uint8_t)((row[1] * inv + c.g * alpha) >> 8);
            row[2] = (uint8_t)((row[2] * inv + c.b * alpha) >> 8);
            row += 3;
        }
    }
}

static inline void stroke_rect(int x, int y, int w, int h, int t, RGB c) {
    fill_rect(x, y, w, t, c);
    fill_rect(x, y + h - t, w, t, c);
    fill_rect(x, y, t, h, c);
    fill_rect(x + w - t, y, t, h, c);
}

static inline void stroke_rect_alpha(int x, int y, int w, int h, int t, RGB c, int alpha) {
    fill_rect_alpha(x, y, w, t, c, alpha);
    fill_rect_alpha(x, y + h - t, w, t, c, alpha);
    fill_rect_alpha(x, y + t, t, h - 2 * t, c, alpha);
    fill_rect_alpha(x + w - t, y + t, t, h - 2 * t, c, alpha);
}

static inline void draw_glyph_alpha(int x, int y, char ch, RGB fg, int alpha,
                                    const uint8_t* atlas, int cw, int ch_h) {
    if (ch < 32 || ch > 126) ch = ' ';
    if (ch == ' ' || alpha <= 0) return;
    const uint8_t* g = atlas + (size_t)(ch - 32) * (size_t)(cw * ch_h);
    for (int gy = 0; gy < ch_h; gy++) {
        int py = y + gy;
        if ((unsigned)py >= (unsigned)H) continue;
        uint8_t* row = g_fb + (size_t)py * W * 3;
        const uint8_t* grow = g + gy * cw;
        for (int gx = 0; gx < cw; gx++) {
            uint32_t a = grow[gx];
            if (!a) continue;
            if (alpha < 255) a = (a * (uint32_t)alpha) >> 8;
            if (!a) continue;
            int px = x + gx;
            if ((unsigned)px >= (unsigned)W) continue;
            uint8_t* p = row + px * 3;
            if (a >= 255) {
                p[0] = fg.r; p[1] = fg.g; p[2] = fg.b;
            } else {
                uint32_t inv = 255u - a;
                p[0] = (uint8_t)((p[0] * inv + fg.r * a) >> 8);
                p[1] = (uint8_t)((p[1] * inv + fg.g * a) >> 8);
                p[2] = (uint8_t)((p[2] * inv + fg.b * a) >> 8);
            }
        }
    }
}

static inline void draw_glyph(int x, int y, char ch, RGB fg,
                              const uint8_t* atlas, int cw, int ch_h) {
    draw_glyph_alpha(x, y, ch, fg, 255, atlas, cw, ch_h);
}

static void draw_str_hud_a(int x, int y, const char* s, RGB fg, int a) {
    for (; *s; s++, x += NH_FONT_HUD_W)
        draw_glyph_alpha(x, y, *s, fg, a, &NH_FONT_HUD[0][0], NH_FONT_HUD_W, NH_FONT_HUD_H);
}
static void draw_str_msg_a(int x, int y, const char* s, RGB fg, int a) {
    for (; *s; s++, x += NH_FONT_MSG_W)
        draw_glyph_alpha(x, y, *s, fg, a, &NH_FONT_MSG[0][0], NH_FONT_MSG_W, NH_FONT_MSG_H);
}
static void draw_str_hud(int x, int y, const char* s, RGB fg) { draw_str_hud_a(x, y, s, fg, 255); }
static void draw_str_msg(int x, int y, const char* s, RGB fg) { draw_str_msg_a(x, y, s, fg, 255); }
static void draw_str_big(int x, int y, const char* s, RGB fg) {
    for (; *s; s++, x += NH_FONT_BIG_W)
        draw_glyph(x, y, *s, fg, &NH_FONT_BIG[0][0], NH_FONT_BIG_W, NH_FONT_BIG_H);
}

static void draw_bar(int x, int y, int w, int h, float frac, RGB fill_col) {
    if (frac < 0.0f) frac = 0.0f;
    if (frac > 1.0f) frac = 1.0f;
    fill_rect(x, y, w, h, COL_BAR_BG);
    int fw = (int)roundf(frac * (float)w);
    if (fw > 0) fill_rect(x, y, fw, h, fill_col);
    stroke_rect(x, y, w, h, 1, COL_BORDER);
}

static void draw_badge(int x, int y, int w, int h, const char* txt, int active, RGB on_col) {
    RGB bg = active ? rgb(on_col.r / 4, on_col.g / 4, on_col.b / 4) : COL_PANEL2;
    RGB bd = active ? on_col : COL_BORDER;
    RGB fg = active ? on_col : COL_DIM;
    fill_rect(x, y, w, h, bg);
    stroke_rect(x, y, w, h, active ? 2 : 1, bd);
    int tw = (int)strlen(txt) * NH_FONT_MSG_W;
    draw_str_msg(x + (w - tw) / 2, y + (h - NH_FONT_MSG_H) / 2, txt, fg);
}

/* ===== 9x9 Pixel-Art Achievement Emblems (scaled 4x = 36x36) ===== */
enum {
    ICON_TROPHY = 0,
    ICON_CROWN,
    ICON_SHIELD,
    ICON_SWORD,
    ICON_HEART,
    ICON_STAIRS,
    ICON_STAR,
};

static const char* ICON_BITS[7][9] = {
    /* TROPHY */
    { "#########", "#.#####.#", "#.#####.#", "..#####..", "...###...", "....#....", "...###...", "..#####..", "........." },
    /* CROWN */
    { ".........", "#...#...#", "##.###.##", "#########", "#########", ".#######.", ".#######.", ".........", "........." },
    /* SHIELD */
    { ".#######.", "#########", "###.#.###", "##.###.##", "###.#.###", ".#######.", "..#####..", "...###...", "....#...." },
    /* SWORD */
    { "......###", ".....####", "....####.", "...####..", ".#.###...", "..###....", ".###.#...", "##.......", "#........" },
    /* HEART / SAVE */
    { ".........", ".##...##.", "####.####", "#########", "#########", ".#######.", "..#####..", "...###...", "....#...." },
    /* STAIRS / DEPTH */
    { "##.......", "###......", "..###....", "...###...", "....###..", ".....###.", "......###", ".......##", "........." },
    /* STAR / DISCOVERY */
    { "....#....", "....#....", "...###...", "#########", ".#######.", "..#####..", ".###.###.", ".#.....#.", "........." },
};

static void draw_emblem(int x, int y, int icon, RGB col, int alpha) {
    if (icon < 0 || icon >= 7) icon = 0;
    int s = 4;
    for (int r = 0; r < 9; r++) {
        for (int c = 0; c < 9; c++) {
            if (ICON_BITS[icon][r][c] == '#') {
                fill_rect_alpha(x + c * s, y + r * s, s, s, col, alpha);
            }
        }
    }
}

/* ===== Achievement System & Slide-In Toast Queue ===== */
enum {
    ACH_FIRST_BLOOD = 0,
    ACH_DEPTH_5,
    ACH_DEPTH_10,
    ACH_DEPTH_15,
    ACH_DEPTH_20,
    ACH_DEPTH_25,
    ACH_MINES,
    ACH_MINES_DEEP,
    ACH_MINETOWN,
    ACH_SOKOBAN,
    ACH_SOKOBAN_2,
    ACH_SOKOBAN_ALL,
    ACH_ORACLE,
    ACH_QUEST,
    ACH_MEDUSA,
    ACH_CASTLE,
    ACH_GEHENNOM,
    ACH_XL_5,
    ACH_XL_10,
    ACH_XL_14,
    ACH_AC_0,
    ACH_AC_M5,
    ACH_AC_M10,
    ACH_PRAY_SAVE,
    ACH_HEAL_SAVE,
    ACH_INTRINSIC,
    ACH_DISC_5,
    ACH_DISC_12,
    ACH_BIG_KILL,
    ACH_SCORE_5K,
    ACH_SCORE_15K,
    ACH_SCORE_30K,
    ACH_SCORE_50K,
    ACH_ASCEND,
    ACH_COUNT
};

typedef struct {
    char title[64];
    char subtitle[96];
    RGB col;
    int icon;
    int major;   /* 1 = triggers longer slow-mo hold */
} AchEvent;

#define MAX_TOAST_Q 32
typedef struct {
    AchEvent ev;
    int age;      /* output video frames elapsed since display start */
    int duration; /* total display video frames (slide in + hold + slide out) */
    int active;
} ActiveToast;

static uint64_t g_ach_mask = 0;
static int g_ach_total = 0;
static AchEvent g_toast_q[MAX_TOAST_Q];
static int g_tq_head = 0, g_tq_tail = 0;
static ActiveToast g_toasts[2];

static int ci_contains(const char* hay, const char* needle) {
    if (!hay || !needle || !needle[0]) return 0;
    size_t nl = strlen(needle);
    for (const char* p = hay; *p; p++) {
        size_t k = 0;
        while (k < nl && p[k] && tolower((unsigned char)p[k]) == tolower((unsigned char)needle[k])) k++;
        if (k == nl) return 1;
    }
    return 0;
}

static void enqueue_toast(const char* title, const char* subtitle, RGB col, int icon, int major) {
    if ((g_tq_tail - g_tq_head) >= MAX_TOAST_Q) return;
    AchEvent* e = &g_toast_q[g_tq_tail % MAX_TOAST_Q];
    g_tq_tail++;
    snprintf(e->title, sizeof(e->title), "%s", title);
    snprintf(e->subtitle, sizeof(e->subtitle), "%s", subtitle);
    e->col = col;
    e->icon = icon;
    e->major = major;
}

static void tick_toasts(void) {
    for (int i = 0; i < 2; i++) {
        if (g_toasts[i].active) {
            g_toasts[i].age++;
            if (g_toasts[i].age >= g_toasts[i].duration) {
                g_toasts[i].active = 0;
            }
        }
    }
    /* Promote slot 1 -> slot 0 cleanly only when slot 0 is free & queue non-empty */
    for (int i = 0; i < 2; i++) {
        if (!g_toasts[i].active && g_tq_head < g_tq_tail) {
            g_toasts[i].ev = g_toast_q[g_tq_head % MAX_TOAST_Q];
            g_tq_head++;
            g_toasts[i].age = 0;
            g_toasts[i].duration = g_toasts[i].ev.major ? 96 : 78; /* 3.2s / 2.6s @ 30fps */
            g_toasts[i].active = 1;
        }
    }
}

static float ease_out_cubic(float t) {
    if (t < 0.0f) return 0.0f;
    if (t > 1.0f) return 1.0f;
    float u = 1.0f - t;
    return 1.0f - u * u * u;
}

static void draw_toasts(void) {
    const int tw = 640, th = 88;
    const int tx = (1440 - tw) / 2; /* centered over 1440px dungeon viewport */
    for (int i = 0; i < 2; i++) {
        if (!g_toasts[i].active) continue;
        const ActiveToast* st = &g_toasts[i];
        int in_f = 11, out_f = 11;
        float vis = 1.0f;
        float slide = 1.0f;
        if (st->age < in_f) {
            float u = (float)st->age / (float)in_f;
            slide = ease_out_cubic(u);
            vis = slide;
        } else if (st->age > st->duration - out_f) {
            float u = (float)(st->duration - st->age) / (float)out_f;
            slide = ease_out_cubic(u);
            vis = slide;
        }
        int alpha = (int)roundf(240.0f * vis);
        int text_a = (int)roundf(255.0f * vis);
        int base_y = 92 + i * (th + 10);
        int ty = base_y - (int)roundf((1.0f - slide) * 44.0f);

        RGB col = st->ev.col;
        /* Drop shadow + dark obsidian card */
        fill_rect_alpha(tx + 5, ty + 6, tw, th, rgb(0, 0, 0), (int)(150.0f * vis));
        fill_rect_alpha(tx, ty, tw, th, rgb(14, 19, 29), alpha);
        /* Subtle top rarity glow band */
        fill_rect_alpha(tx, ty, tw, 4, col, text_a);
        /* Left icon plinth */
        fill_rect_alpha(tx, ty + 4, 72, th - 4, rgb(col.r / 6 + 10, col.g / 6 + 12, col.b / 6 + 18), alpha);
        stroke_rect_alpha(tx, ty, tw, th, 2, col, text_a);

        /* Emblem icon */
        draw_emblem(tx + 18, ty + 26, st->ev.icon, col, text_a);

        /* Text block */
        draw_str_msg_a(tx + 88, ty + 11, "ACHIEVEMENT UNLOCKED", col, text_a);
        draw_str_hud_a(tx + 88, ty + 32, st->ev.title, COL_TEXT, text_a);
        draw_str_msg_a(tx + 88, ty + 61, st->ev.subtitle, COL_MUTED, text_a);
    }
}

/* ===== Rolling Curated Highlight Log (Spam Filtered!) ===== */
#define LOG_RING 10
typedef struct {
    char text[NH_REC_MSG_LEN];
    int turn;
    RGB col;
    int is_ach;
} LogLine;

static LogLine g_log[LOG_RING];
static int g_log_n = 0;

static int is_spam_msg(const char* m) {
    if (!m || !m[0]) return 1;
    if (strcmp(m, "Never mind.") == 0) return 1;
    if (strstr(m, "It's solid stone") || strstr(m, "It's a wall")) return 1;
    if (strstr(m, "There is nothing here") || strstr(m, "Nothing happens")) return 1;
    if (strstr(m, "In what direction") || strstr(m, "What do you want to")) return 1;
    if (strstr(m, "You don't have anything to")) return 1;
    if (strstr(m, "You hear someone counting money") || strstr(m, "You hear the chime")) return 1;
    if (strstr(m, "You miss") && g_log_n > 0 && strstr(g_log[g_log_n - 1].text, "You miss")) return 1;
    return 0;
}

static RGB classify_msg_color(const char* m) {
    if (strstr(m, "You die") || strstr(m, "killed by") || strstr(m, "starve") || strstr(m, "poison"))
        return COL_RED;
    if (strstr(m, "You kill") || strstr(m, "You destroy") || strstr(m, "Welcome to experience level"))
        return COL_GREEN;
    if (strstr(m, "hits!") || strstr(m, "bites!") || strstr(m, "strikes!") || strstr(m, "weak"))
        return COL_AMBER;
    if (strstr(m, "You hit"))
        return COL_CYAN;
    if (strstr(m, "You pray") || strstr(m, "surrounded by") || strstr(m, "more confident") || strstr(m, "feel "))
        return COL_GOLD;
    return COL_TEXT;
}

static void push_log_msg(const char* m, int turn, int force, RGB force_col) {
    if (!m || !m[0]) return;
    if (!force && is_spam_msg(m)) return;
    if (g_log_n > 0 && strcmp(g_log[g_log_n - 1].text, m) == 0 && g_log[g_log_n - 1].turn == turn) return;
    RGB c = force ? force_col : classify_msg_color(m);
    if (g_log_n < LOG_RING) {
        snprintf(g_log[g_log_n].text, NH_REC_MSG_LEN, "%s", m);
        g_log[g_log_n].turn = turn;
        g_log[g_log_n].col = c;
        g_log[g_log_n].is_ach = force;
        g_log_n++;
    } else {
        for (int i = 1; i < LOG_RING; i++) g_log[i - 1] = g_log[i];
        snprintf(g_log[LOG_RING - 1].text, NH_REC_MSG_LEN, "%s", m);
        g_log[LOG_RING - 1].turn = turn;
        g_log[LOG_RING - 1].col = c;
        g_log[LOG_RING - 1].is_ach = force;
    }
}

static int scan_frame_achievements(const NhRecFrame* prev, const NhRecFrame* fr,
                                   uint64_t* mask, int emit) {
    int tier = 0;
    char sub[96];

    #define UNLOCKF(id, ttl, col, ico, maj, fmt, ...) do { \
        if (!((*mask) & (1ULL << (id)))) { \
            (*mask) |= (1ULL << (id)); \
            int t_add = (maj) ? 2 : 1; \
            if (t_add > tier) tier = t_add; \
            if (emit) { \
                g_ach_total++; \
                snprintf(sub, sizeof(sub), fmt, ##__VA_ARGS__); \
                enqueue_toast((ttl), sub, (col), (ico), (maj)); \
                char lbuf[NH_REC_MSG_LEN]; \
                snprintf(lbuf, sizeof(lbuf), "* UNLOCKED: %.32s -- %.48s", (ttl), sub); \
                push_log_msg(lbuf, fr->turn, 1, (col)); \
            } \
        } \
    } while (0)

    if (fr->event_flags & NH_EV_ASCEND)
        UNLOCKF(ACH_ASCEND, "ASCENDED!!", COL_GOLD, ICON_CROWN, 1,
                "Mastery 100.0 | Score %d | Turn %d", fr->score, fr->turn);

    if (fr->special_seen & 64)
        UNLOCKF(ACH_MINETOWN, "MINETOWN REACHED!", COL_GOLD, ICON_CROWN, 1,
                "Arrived at Minetown (D%d, XL %d, AC %+d)", fr->depth, fr->xl, fr->ac);
    if (fr->dnum == 2 || (fr->special_seen & 8))
        UNLOCKF(ACH_MINES, "GNOMISH MINES", COL_AMBER, ICON_STAIRS, 1,
                "Entered the Gnomish Mines (D%d, XL %d)", fr->depth, fr->xl);
    if (fr->mines_floors >= 2)
        UNLOCKF(ACH_MINES_DEEP, "DEEP IN THE MINES", COL_AMBER, ICON_STAIRS, 1,
                "Reached Mines Floor %d (D%d, XL %d)", fr->mines_floors, fr->depth, fr->xl);

    if (fr->dnum == 4 || (fr->special_seen & 4))
        UNLOCKF(ACH_SOKOBAN, "SOKOBAN BRANCH", COL_PURPLE, ICON_STAIRS, 1,
                "Entered the Sokoban Puzzles (D%d, XL %d)", fr->depth, fr->xl);
    if (fr->soko_floors >= 2)
        UNLOCKF(ACH_SOKOBAN_2, "SOKOBAN CLIMBER", COL_PURPLE, ICON_STAR, 1,
                "Reached Sokoban Floor %d/4 (XL %d)", fr->soko_floors, fr->xl);
    if (fr->soko_floors >= 4)
        UNLOCKF(ACH_SOKOBAN_ALL, "SOKOBAN MASTER!", COL_GOLD, ICON_TROPHY, 1,
                "Cleared all 4 Sokoban Floors! (XL %d)", fr->xl);

    if (fr->dnum == 3)
        UNLOCKF(ACH_QUEST, "THE ROLE QUEST!", COL_PURPLE, ICON_CROWN, 1,
                "Entered the Role Quest Branch (XL %d)", fr->xl);
    if (fr->special_seen & 1)
        UNLOCKF(ACH_MEDUSA, "MEDUSA'S ISLAND!", COL_CYAN, ICON_CROWN, 1,
                "Reached Medusa's Lair (D%d, XL %d)", fr->depth, fr->xl);
    if (fr->special_seen & 2)
        UNLOCKF(ACH_CASTLE, "THE CASTLE!", COL_GOLD, ICON_CROWN, 1,
                "Stormed the Castle (D%d, XL %d, AC %+d)", fr->depth, fr->xl, fr->ac);
    if (fr->special_seen & (16 | 32))
        UNLOCKF(ACH_GEHENNOM, "GEHENNOM REACHED!", COL_RED, ICON_CROWN, 1,
                "Entered the Valley / Gehennom (D%d, XL %d)", fr->depth, fr->xl);

    /* Depth milestones */
    if (fr->max_depth >= 5)
        UNLOCKF(ACH_DEPTH_5, "DUNGEON DEPTH 5", COL_CYAN, ICON_STAIRS, 0,
                "Descended to D5 (XL %d, AC %+d)", fr->xl, fr->ac);
    if (fr->max_depth >= 10)
        UNLOCKF(ACH_DEPTH_10, "DOUBLE-DIGIT DEPTH", COL_CYAN, ICON_STAIRS, 1,
                "Reached Dungeon Depth 10 (XL %d, AC %+d)", fr->xl, fr->ac);
    if (fr->max_depth >= 15)
        UNLOCKF(ACH_DEPTH_15, "DEEP DELVER (D15)", COL_GOLD, ICON_STAIRS, 1,
                "Reached Dungeon Depth 15 (XL %d, Score %d)", fr->xl, fr->score);
    if (fr->max_depth >= 20)
        UNLOCKF(ACH_DEPTH_20, "ABYSSAL EXPLORER (D20!)", COL_GOLD, ICON_TROPHY, 1,
                "Reached Dungeon Depth 20+ (XL %d, Score %d)", fr->xl, fr->score);
    if (fr->max_depth >= 25)
        UNLOCKF(ACH_DEPTH_25, "THE DEEPEST REACHES (D25!)", COL_RED, ICON_CROWN, 1,
                "Reached Depth %d (XL %d, Score %d)", fr->max_depth, fr->xl, fr->score);

    /* Level milestones */
    if (fr->xl >= 5)
        UNLOCKF(ACH_XL_5, "SEASONED ADVENTURER", COL_GREEN, ICON_STAR, 0,
                "Reached Experience Level 5 (HP %d, D%d)", fr->hpmax, fr->depth);
    if (fr->xl >= 10)
        UNLOCKF(ACH_XL_10, "DUNGEON VETERAN (XL 10)", COL_GREEN, ICON_TROPHY, 1,
                "Reached Experience Level 10 (HP %d, AC %+d)", fr->hpmax, fr->ac);
    if (fr->xl >= 14)
        UNLOCKF(ACH_XL_14, "HEROIC CHAMPION (XL 14!)", COL_GOLD, ICON_CROWN, 1,
                "Reached Experience Level %d (HP %d, AC %+d)", fr->xl, fr->hpmax, fr->ac);

    /* Armor milestones */
    if (fr->min_ac <= 0 && prev && prev->min_ac > 0)
        UNLOCKF(ACH_AC_0, "ARMORED UP (AC 0)", COL_CYAN, ICON_SHIELD, 0,
                "Improved Armor Class to AC %+d (D%d)", fr->ac, fr->depth);
    if (fr->min_ac <= -5 && prev && prev->min_ac > -5)
        UNLOCKF(ACH_AC_M5, "STEEL FORTRESS (AC -5)", COL_GOLD, ICON_SHIELD, 1,
                "Improved Armor Class to AC %+d (D%d)", fr->ac, fr->depth);
    if (fr->min_ac <= -10 && prev && prev->min_ac > -10)
        UNLOCKF(ACH_AC_M10, "UNTOUCHABLE (AC -10!)", COL_GOLD, ICON_SHIELD, 1,
                "Improved Armor Class to AC %+d (D%d)", fr->ac, fr->depth);

    /* Discovery milestones */
    if (fr->discoveries >= 5)
        UNLOCKF(ACH_DISC_5, "DUNGEON SCHOLAR", COL_BLUE, ICON_STAR, 0,
                "Identified %d item types (T:%d)", fr->discoveries, fr->turn);
    if (fr->discoveries >= 12)
        UNLOCKF(ACH_DISC_12, "GRAND ARCHIVIST", COL_CYAN, ICON_TROPHY, 1,
                "Identified %d item types (T:%d)", fr->discoveries, fr->turn);

    /* Score milestones */
    if (fr->score >= 5000)
        UNLOCKF(ACH_SCORE_5K, "5,000 SCORE MILESTONE", COL_GOLD, ICON_TROPHY, 0,
                "Score %d on D%d (XL %d)", fr->score, fr->depth, fr->xl);
    if (fr->score >= 15000)
        UNLOCKF(ACH_SCORE_15K, "15,000 SCORE MILESTONE!", COL_GOLD, ICON_TROPHY, 1,
                "Score %d on D%d (XL %d, AC %+d)", fr->score, fr->depth, fr->xl, fr->ac);
    if (fr->score >= 30000)
        UNLOCKF(ACH_SCORE_30K, "30,000 SCORE LEGEND!", COL_GOLD, ICON_CROWN, 1,
                "Score %d on D%d (XL %d, AC %+d)", fr->score, fr->depth, fr->xl, fr->ac);
    if (fr->score >= 50000)
        UNLOCKF(ACH_SCORE_50K, "50,000 SCORE SOTA!", COL_GOLD, ICON_CROWN, 1,
                "Score %d on D%d (XL %d, AC %+d)", fr->score, fr->depth, fr->xl, fr->ac);

    /* First Blood */
    if ((fr->event_flags & NH_EV_KILL) && fr->decision > 0)
        UNLOCKF(ACH_FIRST_BLOOD, "FIRST BLOOD", COL_GREEN, ICON_SWORD, 0,
                "First dungeon kill on D%d (T:%d)", fr->depth, fr->turn);

    /* Clutch Emergency Prayer / Heal Saves! */
    if (prev && prev->hpmax > 0 && prev->hp > 0 && fr->hp > prev->hp) {
        float prev_f = (float)prev->hp / (float)prev->hpmax;
        float gain_f = (float)(fr->hp - prev->hp) / (float)prev->hpmax;
        if (prev_f <= 0.35f && gain_f >= 0.25f) {
            if (fr->verb == 10) {
                UNLOCKF(ACH_PRAY_SAVE, "DIVINE INTERVENTION!", COL_GOLD, ICON_HEART, 1,
                        "Clutch Prayer Save: HP %d -> %d/%d on D%d!", prev->hp, fr->hp, fr->hpmax, fr->depth);
            } else if (fr->verb == 9 || fr->verb == 25) {
                UNLOCKF(ACH_HEAL_SAVE, "CLUTCH SURVIVAL SAVE!", COL_GREEN, ICON_HEART, 1,
                        "Emergency %s: HP %d -> %d/%d on D%d!",
                        fr->verb == 9 ? "Healing Potion" : "Heal Spell",
                        prev->hp, fr->hp, fr->hpmax, fr->depth);
            }
        }
    }

    /* Message-driven achievements: Oracle, Permanent Intrinsics, Big-Game Boss/Elite Kills */
    for (int m = 0; m < fr->msg_count; m++) {
        const char* msg = fr->msgs[m];
        if (ci_contains(msg, "Oracle")) {
            UNLOCKF(ACH_ORACLE, "THE ORACLE OF DELPHI", COL_CYAN, ICON_STAR, 1,
                    "Discovered the Oracle on D%d (T:%d)", fr->depth, fr->turn);
        }
        if (ci_contains(msg, "You feel ") &&
            (ci_contains(msg, "warm") || ci_contains(msg, "cool") || ci_contains(msg, "tough") ||
             ci_contains(msg, "fast") || ci_contains(msg, "healthy") || ci_contains(msg, "stealthy") ||
             ci_contains(msg, "shock") || ci_contains(msg, "fire") || ci_contains(msg, "cold") ||
             ci_contains(msg, "poison") || ci_contains(msg, "telepathic") || ci_contains(msg, "awake"))) {
            UNLOCKF(ACH_INTRINSIC, "INTRINSIC GAINED!", COL_PURPLE, ICON_STAR, 1,
                    "%s", msg);
        }
        if (ci_contains(msg, "You kill") || ci_contains(msg, "You destroy")) {
            static const char* BIG_FOES[] = {
                "dragon", "troll", "minotaur", "mind flayer", "mumak", "ogre",
                "vampire", "lich", "centaur", "captain", "sergeant", "lieutenant",
                "wraith", "giant", "cockatrice", "shopkeeper", "demon", "elemental",
                "owlbear", "yeti", "leocrotta", "wumpus", "ettin", "titan", NULL
            };
            for (int k = 0; BIG_FOES[k]; k++) {
                if (ci_contains(msg, BIG_FOES[k])) {
                    UNLOCKF(ACH_BIG_KILL, "ELITE MONSTER SLAIN!", COL_AMBER, ICON_SWORD, 1,
                            "%s (D%d)", msg, fr->depth);
                    break;
                }
            }
        }
    }

    #undef UNLOCKF
    return tier;
}

static const char* speed_badge_for(uint32_t ev, int reps, int ach_tier, int is_danger, RGB* out_col) {
    if (ev & NH_EV_ASCEND)     { *out_col = COL_GOLD;   return "ASCENDED!!"; }
    if (ev & NH_EV_DEATH)      { *out_col = COL_RED;    return "FATAL IMPACT"; }
    if (ach_tier >= 2)         { *out_col = COL_GOLD;   return "0.2x MILESTONE"; }
    if (ach_tier == 1)         { *out_col = COL_CYAN;   return "0.3x UNLOCK"; }
    if (is_danger)             { *out_col = COL_RED;    return "0.3x DANGER!"; }
    if (reps >= 5)             { *out_col = COL_AMBER;  return "0.4x SLOW-MO"; }
    if (reps >= 3)             { *out_col = COL_CYAN;   return "0.6x COMBAT"; }
    if (reps == 2)             { *out_col = COL_TEXT;   return "1.0x PLAY"; }
    *out_col = COL_MUTED;
    return "3.0x CRUISE";
}

static void render_frame(const NhRecHeader* rh, const NhRecFrame* fr, int reps,
                         int ach_tier, int out_frame_idx, int show_end_card) {
    fill_rect(0, 0, W, H, COL_BG);

    float hp_f = fr->hpmax > 0 ? (float)fr->hp / (float)fr->hpmax : 0.0f;
    int is_danger = (fr->hp > 0 && hp_f <= 0.30f) || ((fr->event_flags & NH_EV_DAMAGE_BIG) != 0);

    /* ===== 1. TOP HEADER BAR (1920 x 76) ===== */
    fill_rect(0, 0, W, 76, COL_HEADER);
    fill_rect(0, 75, W, 2, COL_BORDER);

    draw_str_big(20, 18, "NETHACK", COL_GOLD);
    char hbuf[256];
    snprintf(hbuf, sizeof(hbuf), "%s  |  EP #%u  |  SEED %08llx",
             NH_ROLE_FULL[rh->role_idx % 13], rh->episode_id,
             (unsigned long long)(rh->game_seed & 0xFFFFFFFFULL));
    draw_str_hud(215, 26, hbuf, COL_TEXT);

    const char* br = ((unsigned)fr->dnum < 9) ? NH_BRANCH_NAME[fr->dnum] : "Other";
    char loc[64];
    if (fr->dnum == 0) snprintf(loc, sizeof(loc), "MAIN D%d", fr->dlevel);
    else if (fr->dnum == 2) snprintf(loc, sizeof(loc), "MINES M%d (D%d)", fr->dlevel, fr->depth);
    else if (fr->dnum == 4) snprintf(loc, sizeof(loc), "SOKOBAN S%d (D%d)", 5 - fr->dlevel, fr->depth);
    else snprintf(loc, sizeof(loc), "%s L%d (D%d)", br, fr->dlevel, fr->depth);
    draw_badge(770, 16, 235, 44, loc, 1,
               fr->dnum == 4 ? COL_PURPLE : (fr->dnum == 2 ? COL_AMBER : COL_CYAN));

    snprintf(hbuf, sizeof(hbuf), "T:%-6d  DEC:%-5u", fr->turn, fr->decision);
    draw_str_hud(1022, 26, hbuf, COL_MUTED);

    char abuf[32];
    snprintf(abuf, sizeof(abuf), "ACH %d", g_ach_total);
    draw_badge(1308, 16, 112, 44, abuf, g_ach_total > 0, COL_GOLD);

    RGB pcol = COL_MUTED;
    const char* ptag = speed_badge_for(fr->event_flags, reps, ach_tier, is_danger, &pcol);
    draw_badge(1432, 16, 200, 44, ptag, (reps >= 3 || ach_tier > 0 || is_danger), pcol);

    char mstr[64];
    snprintf(mstr, sizeof(mstr), "MAST %5.1f", fr->mastery);
    draw_str_big(1655, 18, mstr, COL_GOLD);

    /* ===== 2. MAIN 80x21 TERMINAL MAP (1440 x 764 @ x=0, y=77) ===== */
    int map_x = 9, map_y = 82;
    fill_rect(0, 77, 1440, 764, rgb(8, 10, 15));
    stroke_rect(0, 77, 1440, 764, 1, COL_BORDER);

    for (int r = 0; r < NH_REC_ROWS; r++) {
        int cy = map_y + r * NH_FONT_MAP_H;
        for (int c = 0; c < NH_REC_COLS; c++) {
            int idx = r * NH_REC_COLS + c;
            unsigned char ch = fr->chars[idx];
            if (!ch || ch == ' ') continue;
            int cx = map_x + c * NH_FONT_MAP_W;
            uint8_t col_i = fr->colors[idx] & 15u;
            RGB fg = NH_ANSI[col_i ? col_i : 7];
            if (c == fr->hero_x && r == fr->hero_y) {
                RGB hbg = is_danger ? rgb(75, 18, 18) : rgb(55, 44, 14);
                RGB hbd = is_danger ? COL_RED : COL_GOLD;
                fill_rect(cx - 1, cy + 1, NH_FONT_MAP_W + 2, NH_FONT_MAP_H - 2, hbg);
                stroke_rect(cx - 1, cy + 1, NH_FONT_MAP_W + 2, NH_FONT_MAP_H - 2, 1, hbd);
                fg = rgb(255, 250, 190);
            }
            draw_glyph(cx, cy, (char)ch, fg, &NH_FONT_MAP[0][0], NH_FONT_MAP_W, NH_FONT_MAP_H);
        }
    }

    /* Pulsing crimson danger border when HP <= 30% or big hit lands */
    if (is_danger && !show_end_card) {
        float pulse = 0.55f + 0.45f * sinf((float)out_frame_idx * 0.35f);
        int pa = (int)(170.0f * pulse);
        stroke_rect_alpha(2, 79, 1436, 760, 5, COL_RED, pa);
    }

    /* Xbox/Steam-style ACHIEVEMENT UNLOCKED Toasts! */
    if (!show_end_card) {
        draw_toasts();
    }

    /* Death/Ascension banner over bottom of map */
    if (fr->event_flags & (NH_EV_DEATH | NH_EV_ASCEND)) {
        int is_asc = (fr->event_flags & NH_EV_ASCEND) != 0;
        RGB bc = is_asc ? COL_GOLD : COL_RED;
        fill_rect_alpha(20, 745, 1400, 78, rgb(14, 8, 10), 224);
        stroke_rect(20, 745, 1400, 78, 2, bc);
        char btxt[180];
        if (is_asc) snprintf(btxt, sizeof(btxt), "ASCENDED!!  MASTERY 100.0 / 100  |  SCORE %d", rh->final_score);
        else snprintf(btxt, sizeof(btxt), "SLAIN: %s  (%s on %s, XL %d, AC %+d)",
                      rh->killer, nh_how_name(rh->how_done), loc, fr->xl, fr->ac);
        draw_str_hud(42, 772, btxt, bc);
    }

    /* ===== 3. BOTTOM CURATED HIGHLIGHT & MESSAGE FEED (1440 x 238 @ x=0, y=842) ===== */
    fill_rect(0, 842, 1440, 238, COL_PANEL);
    stroke_rect(0, 842, 1440, 238, 1, COL_BORDER);

    draw_str_hud(18, 850, "CURATED EVENT & ACHIEVEMENT FEED", COL_MUTED);
    char actbuf[96];
    if (fr->verb >= 0 && fr->verb < 26) {
        if (fr->dirkey > 0) snprintf(actbuf, sizeof(actbuf), "ACTION: %s (dir '%c')", NH_VERB_NAME[fr->verb], (char)fr->dirkey);
        else snprintf(actbuf, sizeof(actbuf), "ACTION: %s", NH_VERB_NAME[fr->verb]);
    } else {
        snprintf(actbuf, sizeof(actbuf), "EPISODE START");
    }
    draw_badge(1020, 848, 400, 30, actbuf, 1, COL_BLUE);

    int start_i = g_log_n > 8 ? g_log_n - 8 : 0;
    for (int i = start_i; i < g_log_n; i++) {
        int row = i - start_i;
        int ly = 886 + row * 23;
        char line[132];
        snprintf(line, sizeof(line), "[T%5d] %s", g_log[i].turn, g_log[i].text);
        RGB lc = (i == g_log_n - 1 || g_log[i].is_ach) ? g_log[i].col : COL_MUTED;
        draw_str_msg(20, ly, line, lc);
    }

    /* ===== 4. RIGHT SIDEBAR: HERO VITALS + LIVE MASTERY + BRANCHES ===== */
    int sx = 1442, sw = 478;
    fill_rect(sx, 77, sw, 1003, COL_PANEL);
    stroke_rect(sx, 77, sw, 1003, 1, COL_BORDER);

    int px = sx + 18, pw = sw - 36;
    int y = 94;

    draw_str_hud(px, y, "HERO VITALS", COL_CYAN);
    y += 30;
    RGB hp_col = hp_f <= 0.25f ? COL_RED : (hp_f <= 0.55f ? COL_AMBER : COL_GREEN);
    char vbuf[128];
    snprintf(vbuf, sizeof(vbuf), "HP  %3d / %-3d", fr->hp, fr->hpmax);
    draw_str_hud(px, y, vbuf, hp_col);
    draw_bar(px + 185, y + 4, pw - 185, 16, hp_f, hp_col);
    y += 30;

    float en_f = fr->enemax > 0 ? (float)fr->ene / (float)fr->enemax : 0.0f;
    snprintf(vbuf, sizeof(vbuf), "ENE %3d / %-3d", fr->ene, fr->enemax);
    draw_str_hud(px, y, vbuf, COL_BLUE);
    draw_bar(px + 185, y + 4, pw - 185, 16, en_f, COL_BLUE);
    y += 34;

    snprintf(vbuf, sizeof(vbuf), "XL %-2d (max %-2d)   AC %+3d (min %+3d)", fr->xl, fr->max_xp, fr->ac, fr->min_ac);
    draw_str_msg(px, y, vbuf, COL_TEXT);
    y += 24;
    snprintf(vbuf, sizeof(vbuf), "GOLD %-6d      SCORE %-8d", fr->gold, fr->score);
    draw_str_msg(px, y, vbuf, COL_GOLD);
    y += 24;
    const char* hname = ((unsigned)fr->hunger < 7) ? NH_HUNGER_NAME[fr->hunger] : "?";
    RGB hcol = fr->hunger >= 3 ? COL_RED : (fr->hunger == 2 ? COL_AMBER : COL_GREEN);
    snprintf(vbuf, sizeof(vbuf), "HUNGER %-9s PRAY %s", hname, fr->prayer_timeout == 0 ? "READY" : "CD");
    draw_str_msg(px, y, vbuf, hcol);
    y += 24;
    snprintf(vbuf, sizeof(vbuf), "FOOD %-2d  HEAL %-2d  DISC %-2d  ENH %-2d",
             fr->food_units, fr->heal_pots, fr->discoveries, fr->enhances);
    draw_str_msg(px, y, vbuf, COL_MUTED);
    y += 34;

    fill_rect(px, y, pw, 1, COL_BORDER);
    y += 14;

    draw_str_hud(px, y, "MASTERY SYSTEM (0..100)", COL_GOLD);
    y += 32;
    snprintf(vbuf, sizeof(vbuf), "%5.2f / 100", fr->mastery);
    draw_str_big(px, y, vbuf, COL_GOLD);
    snprintf(vbuf, sizeof(vbuf), "BALROG %.3f", fr->balrog);
    draw_str_msg(px + 280, y + 12, vbuf, COL_CYAN);
    y += 46;
    draw_bar(px, y, pw, 18, fr->mastery / 100.0f, COL_GOLD);
    y += 28;

    int req_xl = 1 + ((fr->depth > 1 ? fr->depth : 1) - 1) / 2;
    if (req_xl > 12) req_xl = 12;
    int is_ready = (fr->xl >= req_xl);
    if (is_ready) snprintf(vbuf, sizeof(vbuf), "READINESS GATE: READY (XL %d >= %d)", fr->xl, req_xl);
    else snprintf(vbuf, sizeof(vbuf), "UNDERLEVELED! XL %d < %d (D%d)", fr->xl, req_xl, fr->depth);
    draw_badge(px, y, pw, 32, vbuf, 1, is_ready ? COL_GREEN : COL_RED);
    y += 44;

    struct { const char* name; float val; float mx; RGB col; } comps[6] = {
        {"5d   Explore",   fr->c_explore,  5.0f, COL_BLUE},
        {"35m  Readiness", fr->c_ready,   35.0f, COL_GREEN},
        {"15dx Depth*XL",  fr->c_dx,      15.0f, COL_CYAN},
        {"10ma Armor",     fr->c_armor,   10.0f, COL_AMBER},
        {"mB   Branches",  fr->c_branch,  15.0f, COL_PURPLE},
        {"10gx Gehennom",  fr->c_deep,    10.0f, COL_RED},
    };
    for (int i = 0; i < 6; i++) {
        snprintf(vbuf, sizeof(vbuf), "%-15s %5.2f / %4.1f", comps[i].name, comps[i].val, comps[i].mx);
        draw_str_msg(px, y, vbuf, COL_TEXT);
        y += 22;
        draw_bar(px, y, pw, 12, comps[i].val / comps[i].mx, comps[i].col);
        y += 20;
    }

    y += 10;
    fill_rect(px, y, pw, 1, COL_BORDER);
    y += 14;

    draw_str_hud(px, y, "DUNGEON MILESTONES", COL_PURPLE);
    y += 32;
    int bw = (pw - 12) / 2, bh = 36;
    char sbuf[32];
    snprintf(sbuf, sizeof(sbuf), "MINES (%d fl)", fr->mines_floors);
    draw_badge(px, y, bw, bh, sbuf, (fr->special_seen & 8) != 0, COL_AMBER);
    draw_badge(px + bw + 12, y, bw, bh, "MINETOWN", (fr->special_seen & 64) != 0, COL_GOLD);
    y += 44;

    snprintf(sbuf, sizeof(sbuf), "SOKOBAN (%d/4)", fr->soko_floors);
    draw_badge(px, y, bw, bh, sbuf, (fr->special_seen & 4) != 0, COL_PURPLE);
    draw_badge(px + bw + 12, y, bw, bh, "ALL 4 SOKO", fr->soko_floors >= 4, COL_GREEN);
    y += 44;

    draw_badge(px, y, bw, bh, "MEDUSA", (fr->special_seen & 1) != 0, COL_CYAN);
    draw_badge(px + bw + 12, y, bw, bh, "CASTLE", (fr->special_seen & 2) != 0, COL_GOLD);
    y += 44;

    draw_badge(px, y, bw, bh, "VALLEY / GEH", (fr->special_seen & (16 | 32)) != 0, COL_RED);
    draw_badge(px + bw + 12, y, bw, bh, "ASCENSION", (fr->event_flags & NH_EV_ASCEND) != 0, COL_GOLD);
    y += 48;

    snprintf(vbuf, sizeof(vbuf), "MAX DEPTH: D%-2d   LABEL: %s", fr->max_depth, rh->label);
    draw_str_msg(px, y, vbuf, COL_MUTED);

    /* ===== FINAL AUTOPSY CARD OVERLAY ===== */
    if (show_end_card) {
        fill_rect_alpha(180, 160, 1080, 580, rgb(10, 14, 22), 238);
        stroke_rect(180, 160, 1080, 580, 3, (rh->how_done == 15) ? COL_GOLD : COL_CYAN);
        int cx = 230, cy = 198;
        draw_str_big(cx, cy, "EPISODE MASTERY AUTOPSY", COL_GOLD);
        cy += 56;
        snprintf(vbuf, sizeof(vbuf), "Role: %-14s | Episode #%u | Seed %016llx",
                 NH_ROLE_FULL[rh->role_idx % 13], rh->episode_id, (unsigned long long)rh->game_seed);
        draw_str_hud(cx, cy, vbuf, COL_TEXT);
        cy += 40;
        snprintf(vbuf, sizeof(vbuf), "OUTCOME: %-12s | KILLER: %s", nh_how_name(rh->how_done), rh->killer);
        draw_str_hud(cx, cy, vbuf, (rh->how_done == 15) ? COL_GREEN : COL_RED);
        cy += 48;
        snprintf(vbuf, sizeof(vbuf), "MASTERY: %6.2f / 100   |   BALROG: %.4f   |   SCORE: %d",
                 rh->mastery, rh->balrog, rh->final_score);
        draw_str_hud(cx, cy, vbuf, COL_GOLD);
        cy += 40;
        snprintf(vbuf, sizeof(vbuf), "Max Depth: D%-2d | Max XL: %-2d | Best AC: %+3d | Turns: %d | Achievements: %d",
                 rh->max_depth, rh->max_xp, rh->min_ac, rh->final_turns, g_ach_total);
        draw_str_hud(cx, cy, vbuf, COL_CYAN);
        cy += 46;
        snprintf(vbuf, sizeof(vbuf), "Breakdown: 5d=%.2f | 35m=%.2f | 15dx=%.2f | 10ma=%.2f | mB=%.2f | 10gx=%.2f",
                 fr->c_explore, fr->c_ready, fr->c_dx, fr->c_armor, fr->c_branch, fr->c_deep);
        draw_str_msg(cx, cy, vbuf, COL_TEXT);
        cy += 38;
        snprintf(vbuf, sizeof(vbuf), "Branches: Mines=%d fl (%s) | Sokoban=%d/4 | Medusa=%s | Castle=%s | Geh=%s",
                 rh->mines_floors, (rh->special_seen & 64) ? "Minetown!" : "no MT",
                 rh->soko_floors,
                 (rh->special_seen & 1) ? "YES" : "no",
                 (rh->special_seen & 2) ? "YES" : "no",
                 (rh->special_seen & (16 | 32)) ? "YES" : "no");
        draw_str_msg(cx, cy, vbuf, COL_PURPLE);
    }
}

static void save_ppm(const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    fwrite(g_fb, 1, (size_t)W * H * 3, f);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in.nhrec> <out.mp4> [--max-seconds S] [--qa-dir DIR]\n", argv[0]);
        return 1;
    }
    const char* rec_path = argv[1];
    const char* mp4_path = argv[2];
    double max_seconds = 135.0;
    const char* qa_dir = NULL;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--max-seconds") == 0 && i + 1 < argc) max_seconds = atof(argv[++i]);
        else if (strcmp(argv[i], "--qa-dir") == 0 && i + 1 < argc) qa_dir = argv[++i];
    }

    FILE* rf = fopen(rec_path, "rb");
    if (!rf) { perror(rec_path); return 1; }
    NhRecHeader rh;
    if (fread(&rh, sizeof(rh), 1, rf) != 1 || rh.magic != NHREC_MAGIC || rh.version != NHREC_VER) {
        fprintf(stderr, "Invalid .nhrec file: %s\n", rec_path);
        fclose(rf);
        return 1;
    }
    NhRecFrame* frames = (NhRecFrame*)malloc((size_t)(rh.num_frames > 0 ? rh.num_frames : 1) * sizeof(NhRecFrame));
    if (rh.num_frames > 0 && fread(frames, sizeof(NhRecFrame), rh.num_frames, rf) != rh.num_frames) {
        fprintf(stderr, "Truncated .nhrec file: %s\n", rec_path);
        fclose(rf);
        return 1;
    }
    fclose(rf);

    /* Pass 1: Pre-scan achievements & build dynamic slow-motion pacing curve! */
    int* ach_tiers = (int*)calloc((size_t)rh.num_frames, sizeof(int));
    int* reps      = (int*)calloc((size_t)rh.num_frames, sizeof(int));
    uint64_t scan_mask = 0;
    int total_ach = 0;
    for (uint32_t i = 0; i < rh.num_frames; i++) {
        const NhRecFrame* prev = (i > 0) ? &frames[i - 1] : NULL;
        int at = scan_frame_achievements(prev, &frames[i], &scan_mask, 0);
        ach_tiers[i] = at;
        if (at > 0) total_ach++;
    }

    /* Assign generous, truly watchable slow-mo repeats (and protect them from compression!) */
    for (uint32_t i = 0; i < rh.num_frames; i++) {
        const NhRecFrame* fr = &frames[i];
        uint32_t ev = fr->event_flags;
        int r = 1;
        if (i == 0) r = 30;
        if (ev & NH_EV_ASCEND)     r = 150;
        else if (ev & NH_EV_DEATH) r = 60;
        else {
            if (ach_tiers[i] >= 2)     r = r < 24 ? 24 : r; /* 0.80s beat on major achievement! */
            else if (ach_tiers[i] == 1)r = r < 16 ? 16 : r; /* 0.53s beat on normal unlock */
            if (ev & NH_EV_SPECIAL)    r = r < 22 ? 22 : r;
            if (ev & NH_EV_NEW_BRANCH) r = r < 20 ? 20 : r;
            if (ev & NH_EV_LEVEL_UP)   r = r < 14 ? 14 : r;
            if (ev & NH_EV_NEW_FLOOR)  r = r < 10 ? 10 : r;
            if (ev & NH_EV_AC_IMPROVE) r = r < 9  ? 9  : r;
            if (ev & NH_EV_DAMAGE_BIG) r = r < 8  ? 8  : r;
            if (ev & NH_EV_KILL)       r = r < 6  ? 6  : r;
            if (ev & NH_EV_LOW_HP)     r = r < 5  ? 5  : r;
            if (ev & NH_EV_COMBAT)     r = r < 3  ? 3  : r;
            if (ev & NH_EV_ITEM_ACTION)r = r < 3  ? 3  : r;
        }
        reps[i] = r;
    }

    /* Lead-in & lead-out slow-motion ramp around every Achievement, Major Milestone, & Death!
     * This ensures the viewer ACTUALLY SEES the fight, prayer, or stair descent unfold smoothly! */
    for (uint32_t i = 0; i < rh.num_frames; i++) {
        int is_peak = (ach_tiers[i] >= 1) || ((frames[i].event_flags & (NH_EV_DEATH | NH_EV_ASCEND | NH_EV_SPECIAL | NH_EV_NEW_BRANCH)) != 0);
        if (!is_peak) continue;
        int lead_pre  = (ach_tiers[i] >= 2 || (frames[i].event_flags & NH_EV_DEATH)) ? 8 : 5;
        int lead_post = (ach_tiers[i] >= 2) ? 12 : 7;
        for (int k = 1; k <= lead_pre && (int)i - k >= 1; k++) {
            int floor_r = (k <= 3) ? 5 : 3;
            if (reps[i - (uint32_t)k] < floor_r) reps[i - (uint32_t)k] = floor_r;
        }
        for (int k = 1; k <= lead_post && i + (uint32_t)k < rh.num_frames; k++) {
            int floor_r = (k <= 5) ? 5 : 3;
            if (reps[i + (uint32_t)k] < floor_r) reps[i + (uint32_t)k] = floor_r;
        }
    }

    /* Budget fitting: NEVER crush slow-mo milestones! First thin boring 1-frame corridor walks! */
    long end_card_frames = 120;
    long cap_frames = (max_seconds > 0.0) ? ((long)(max_seconds * (double)FPS) - end_card_frames) : 0;
    long tot_out = 0;
    for (uint32_t i = 0; i < rh.num_frames; i++) tot_out += reps[i];

    if (cap_frames > 450 && tot_out > cap_frames) {
        /* Pass A: thin boring 1-frame corridor walks (up to 4x cruise speed) */
        long plain_cnt = 0;
        for (uint32_t i = 1; i + 1 < rh.num_frames; i++) {
            if (reps[i] == 1 && frames[i].event_flags == 0 && ach_tiers[i] == 0) plain_cnt++;
        }
        long need_drop = tot_out - cap_frames;
        if (plain_cnt > 0 && need_drop > 0) {
            double keep_p = 1.0 - (double)need_drop / (double)plain_cnt;
            if (keep_p < 0.22) keep_p = 0.22;
            double acc = 0.0;
            tot_out = 0;
            for (uint32_t i = 0; i < rh.num_frames; i++) {
                if (i > 0 && i + 1 < rh.num_frames && reps[i] == 1 && frames[i].event_flags == 0 && ach_tiers[i] == 0) {
                    acc += keep_p;
                    if (acc >= 1.0) { acc -= 1.0; reps[i] = 1; }
                    else reps[i] = 0;
                }
                tot_out += reps[i];
            }
        }
        /* Pass B: if STILL over cap, gently scale non-achievement combat/walk holds while keeping achievements >= 14f */
        if (tot_out > cap_frames) {
            double scale = (double)cap_frames / (double)tot_out;
            tot_out = 0;
            for (uint32_t i = 0; i < rh.num_frames; i++) {
                uint32_t ev = frames[i].event_flags;
                if (ev & (NH_EV_DEATH | NH_EV_ASCEND)) {
                    /* keep full impact */
                } else if (ach_tiers[i] >= 2) {
                    int nr = (int)round((double)reps[i] * scale);
                    reps[i] = nr < 16 ? 16 : nr;
                } else if (ach_tiers[i] == 1 || (ev & (NH_EV_SPECIAL | NH_EV_NEW_BRANCH))) {
                    int nr = (int)round((double)reps[i] * scale);
                    reps[i] = nr < 12 ? 12 : nr;
                } else if (reps[i] > 2) {
                    int nr = (int)round((double)reps[i] * scale);
                    reps[i] = nr < 2 ? 2 : nr;
                }
                tot_out += reps[i];
            }
        }
    }

    char cmd[1024];
    snprintf(cmd, sizeof(cmd),
             "/home/felix/.local/bin/ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i - "
             "-c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p -movflags +faststart \"%s\"",
             W, H, FPS, mp4_path);
    FILE* ff = popen(cmd, "w");
    if (!ff) { perror("popen ffmpeg"); return 1; }

    /* Pass 2: Render frames with live animated Achievement Toasts! */
    g_ach_mask = 0;
    g_ach_total = 0;
    g_tq_head = g_tq_tail = 0;
    memset(g_toasts, 0, sizeof(g_toasts));
    g_log_n = 0;

    long written = 0;
    int saved_toast_qa = 0;
    uint32_t qa_mid = rh.num_frames / 2;
    uint32_t qa_hi = rh.num_frames > 2 ? rh.num_frames - 2 : 0;

    for (uint32_t i = 0; i < rh.num_frames; i++) {
        const NhRecFrame* prev = (i > 0) ? &frames[i - 1] : NULL;
        for (int m = 0; m < frames[i].msg_count; m++) {
            push_log_msg(frames[i].msgs[m], frames[i].turn, 0, COL_TEXT);
        }
        int at = scan_frame_achievements(prev, &frames[i], &g_ach_mask, 1);
        if (reps[i] <= 0) continue;

        for (int r = 0; r < reps[i]; r++) {
            tick_toasts();
            render_frame(&rh, &frames[i], reps[i], at, (int)written, 0);
            if (qa_dir) {
                char qp[512];
                if (i == 0 && r == 0) {
                    snprintf(qp, sizeof(qp), "%s/qa_01_start.ppm", qa_dir); save_ppm(qp);
                } else if (!saved_toast_qa && g_toasts[0].active && g_toasts[0].age == 14) {
                    snprintf(qp, sizeof(qp), "%s/qa_02_achievement_toast.ppm", qa_dir); save_ppm(qp);
                    saved_toast_qa = 1;
                } else if (i == qa_mid && r == 0) {
                    snprintf(qp, sizeof(qp), "%s/qa_03_mid.ppm", qa_dir); save_ppm(qp);
                } else if (i == qa_hi && r == 0) {
                    snprintf(qp, sizeof(qp), "%s/qa_04_predeath.ppm", qa_dir); save_ppm(qp);
                } else if (i + 1 == rh.num_frames && r == 0) {
                    snprintf(qp, sizeof(qp), "%s/qa_05_impact.ppm", qa_dir); save_ppm(qp);
                }
            }
            if (fwrite(g_fb, 1, (size_t)W * H * 3, ff) != (size_t)W * H * 3) {
                fprintf(stderr, "ffmpeg pipe error\n");
                pclose(ff);
                return 1;
            }
            written++;
        }
    }

    /* Final 4-second Mastery Autopsy Card */
    if (rh.num_frames > 0) {
        render_frame(&rh, &frames[rh.num_frames - 1], 120, 0, (int)written, 1);
        if (qa_dir) {
            char qp[512];
            snprintf(qp, sizeof(qp), "%s/qa_06_autopsy_card.ppm", qa_dir);
            save_ppm(qp);
        }
        for (int r = 0; r < end_card_frames; r++) {
            fwrite(g_fb, 1, (size_t)W * H * 3, ff);
            written++;
        }
    }

    int rc = pclose(ff);
    fprintf(stderr, "[nh_render v2] Rendered %s | %u decisions -> %ld frames (%.1fs @ 30fps) | %d achievements unlocked | rc=%d\n",
            mp4_path, rh.num_frames, written, (double)written / (double)FPS, g_ach_total, rc);
    free(ach_tiers);
    free(reps);
    free(frames);
    return rc == 0 ? 0 : 1;
}
