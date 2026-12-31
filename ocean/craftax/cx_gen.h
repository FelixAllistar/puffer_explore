// cx_gen.h (12-04): Craftax floor-start generator, "like a player would have". Included by the game header after the game
// code (needs State, Craftax, generate_world, puf_step, max_*). The same function runs in training (school v3) and in the
// check tool, so what is checked is what trains.
//
// A start on floor k (1-8): a world (one of the training worlds, or a fresh one), the player's way through floors 0..k-1
// simulated with the game's own recipes, costs and chest loot table (every quantity below follows craftax.h), each choice
// drawn at random around a per-start skill q in [0, 1] and a style, then the player put on floor k-1's ladder down with
// that floor cleared, and the game's own DESCEND step takes them to floor k (moves them, gives the floor's achievement and
// the xp, runs the first tick). Nothing here is shown to the policy that a real arrival would not show.
// Floor 0's start is the game's own new game; it is not made here.
#ifndef CX_GEN_H
#define CX_GEN_H

typedef struct { unsigned s; } CxR;
static inline unsigned cxg_u(CxR* r) { unsigned x = r->s ? r->s : 0x9e3779b9u; x ^= x << 13; x ^= x >> 17; x ^= x << 5; r->s = x; return x; }
static inline float cxg_f(CxR* r) { return (cxg_u(r) >> 8) * (1.0f / 16777216.0f); }        // [0, 1)
static inline int cxg_i(CxR* r, int lo, int hi) { return lo + (int)(cxg_u(r) % (unsigned)(hi - lo + 1)); }   // [lo, hi]
static inline int cxg_p(CxR* r, float p) { return cxg_f(r) < p; }
static inline float cxg_lerp(float a, float b, float q) { return a + (b - a) * q; }
static inline int cxg_amount(CxR* r, float lo, float hi, float q) {   // a count that grows with skill, with spread
    float m = cxg_lerp(lo, hi, q); int v = (int)(m * (0.5f + cxg_f(r)) + 0.5f); return v < 0 ? 0 : v > 99 ? 99 : v;
}

// One chest, exactly as craftax.h opens it (same chances and amounts), with our dice.
static void cxg_chest(State* s, int level, CxR* r) {
    Inventory* inv = &s->inventory;
    int torch = cxg_f(r) < 0.6f, torches = cxg_i(r, 4, 8);
    int ore = cxg_f(r) < 0.6f;
    float w[5] = {0.3f, 0.3f, 0.15f, 0.125f, 0.125f}; float u = cxg_f(r), c = 0; int ore_id = 4;
    for (int i = 0; i < 5; i++) { c += w[i]; if (u < c) { ore_id = i; break; } }
    int amt[5] = {cxg_i(r, 1, 4), cxg_i(r, 1, 3), cxg_i(r, 1, 2), cxg_i(r, 1, 2), cxg_i(r, 1, 2)};
    int potion = cxg_f(r) < 0.5f, potion_id = cxg_i(r, 0, 5), potion_n = cxg_i(r, 1, 3);
    int arrows = cxg_f(r) < 0.25f, arrow_n = cxg_i(r, 1, 5);
    int tool = cxg_f(r) < 0.2f, tool_id = cxg_i(r, 0, 1);
    float tw[4] = {0.4f, 0.3f, 0.2f, 0.1f}; int lv = 1; u = cxg_f(r); c = 0;
    for (int i = 0; i < 4; i++) { c += tw[i]; if (u < c) { lv = i + 1; break; } }
    int* ore_inv[5] = {&inv->coal, &inv->iron, &inv->diamond, &inv->sapphire, &inv->ruby};
    inv->torches += torch * torches;
    if (ore) *ore_inv[ore_id] += amt[ore_id];
    inv->potions[potion_id] += potion * potion_n;
    inv->arrows += arrows * arrow_n;
    if (tool && tool_id == 0 && lv > inv->pickaxe) inv->pickaxe = lv;
    if (tool && tool_id == 1 && lv > inv->sword) inv->sword = lv;
    if (!s->chests_opened[level]) {
        if (level == 1) inv->bow = 1;
        if (level == 3 || level == 4) inv->books += 1;
    }
    s->chests_opened[level] = 1;
    s->achievements[ACH_OPEN_CHEST] = 1;
}

// Crafting at a table (and furnace), as craftax.h: returns 1 if made. A player can place a table (2 wood) and a furnace
// (1 stone) on any floor, so crafting is limited by materials only; placing them is counted when it happens.
static int cxg_table(State* s) {   // make sure a table is there: 2 wood the first time on this "visit"
    Inventory* v = &s->inventory; if (v->wood < 2) return 0; v->wood -= 2; s->achievements[ACH_PLACE_TABLE] = 1; return 1;
}
static int cxg_furnace(State* s) {
    Inventory* v = &s->inventory; if (v->stone < 1) return 0; v->stone -= 1; s->achievements[ACH_PLACE_FURNACE] = 1; return 1;
}

typedef struct {
    float q;            // skill: 0 does the least that still goes down, 1 the tutorial's route
    int style;          // 0 balanced, 1 fighter (strength), 2 caster (intelligence), 3 survivor (dexterity), 4 keeps points
    int prepare_fire;   // gets ice damage for floor 6 (ice sword / spell / armour)
    int prepare_ice;    // gets fire damage for floor 7
} CxProfile;

// A crafting session: uses what the player carries, the better things first, as a player at a table would.
static void cxg_craft(State* s, CxR* r, float q, int furnace_ok, int consumables) {
    Inventory* v = &s->inventory; int* a = s->achievements;
    if (v->wood < 1) return;
    // pickaxe and sword upgrades
    for (int pass = 0; pass < 2; pass++) {
        int* tool = pass == 0 ? &v->pickaxe : &v->sword;
        int ach[5] = {-1, pass == 0 ? ACH_MAKE_WOOD_PICKAXE : ACH_MAKE_WOOD_SWORD, pass == 0 ? ACH_MAKE_STONE_PICKAXE : ACH_MAKE_STONE_SWORD,
            pass == 0 ? ACH_MAKE_IRON_PICKAXE : ACH_MAKE_IRON_SWORD, pass == 0 ? ACH_MAKE_DIAMOND_PICKAXE : ACH_MAKE_DIAMOND_SWORD};
        int need_dia = pass == 0 ? 3 : 2;
        if (*tool < 4 && v->wood >= 1 && v->diamond >= need_dia && cxg_p(r, 0.3f + 0.7f * q)) { v->wood--; v->diamond -= need_dia; *tool = 4; a[ach[4]] = 1; }
        if (*tool < 3 && furnace_ok && v->wood >= 1 && v->stone >= 1 && v->iron >= 1 && v->coal >= 1 && cxg_p(r, 0.4f + 0.6f * q)) {
            v->wood--; v->stone--; v->iron--; v->coal--; *tool = 3; a[ach[3]] = 1; }
        if (*tool < 2 && v->wood >= 1 && v->stone >= 1 && cxg_p(r, 0.6f + 0.4f * q)) { v->wood--; v->stone--; *tool = 2; a[ach[2]] = 1; }
        if (*tool < 1 && v->wood >= 1) { v->wood--; *tool = 1; a[ach[1]] = 1; }
    }
    // armour: diamond first, then iron (each piece: 3 diamonds, or 3 iron + 3 coal with a furnace)
    for (int k = 0; k < 4; k++) {
        if (v->armour[k] < 2 && v->diamond >= 3 && cxg_p(r, 0.2f + 0.7f * q)) { v->diamond -= 3; v->armour[k] = 2; a[ACH_MAKE_DIAMOND_ARMOUR] = 1; }
        else if (v->armour[k] < 1 && furnace_ok && v->iron >= 3 && v->coal >= 3 && cxg_p(r, 0.15f + 0.75f * q)) { v->iron -= 3; v->coal -= 3; v->armour[k] = 1; a[ACH_MAKE_IRON_ARMOUR] = 1; }
    }
    // arrows (2 per wood + stone) and torches (4 per wood + coal)
    int na = consumables && cxg_p(r, 0.3f + 0.6f * q) ? cxg_i(r, 1, 1 + (int)(8 * q)) : 0;
    for (int i = 0; i < na && v->wood >= 1 && v->stone >= 1 && v->arrows < 99; i++) { v->wood--; v->stone--; v->arrows += 2; a[ACH_MAKE_ARROW] = 1; }
    int nt = consumables && cxg_p(r, 0.3f + 0.6f * q) ? cxg_i(r, 1, 1 + (int)(4 * q)) : 0;
    for (int i = 0; i < nt && v->wood >= 1 && v->coal >= 1 && v->torches < 99; i++) { v->wood--; v->coal--; v->torches += 4; a[ACH_MAKE_TORCH] = 1; }
}

// Mining on a floor: what the floor has (craftax.h LEVEL_CONFIGS / SMOOTH_LEVEL_CONFIGS) and the pickaxe allows.
static void cxg_mine(State* s, int f, CxR* r, float q) {
    Inventory* v = &s->inventory; int pk = v->pickaxe;
    //                   coal  iron  diamond sapphire ruby   (rough yield of a visit, scaled by skill; 0 where the floor has none)
    static const float Y[9][5] = {
        {8, 8, 0.5f, 0, 0}, {2, 3, 1.0f, 0, 0}, {2, 3, 2.0f, 1.0f, 1.0f}, {2, 3, 1.0f, 0, 0}, {2, 3, 1.0f, 0, 0},
        {2, 4, 5.0f, 3.0f, 3.0f}, {3, 0, 0, 0, 4.0f}, {0, 0, 3.0f, 4.0f, 0}, {0, 0, 0, 0, 0}};
    if (pk >= 1) { v->coal += cxg_amount(r, 0.2f * Y[f][0], Y[f][0], q); v->stone += f == 0 ? cxg_amount(r, 2, 25, q) : cxg_amount(r, 1, 6, q); }
    if (pk >= 2) v->iron += cxg_amount(r, 0.1f * Y[f][1], Y[f][1], q);
    if (pk >= 3 && Y[f][2] > 0 && cxg_p(r, 0.15f + 0.8f * q)) v->diamond += cxg_amount(r, 0.2f * Y[f][2], Y[f][2], q);
    if (pk >= 4 && Y[f][3] > 0 && cxg_p(r, 0.2f + 0.7f * q)) v->sapphire += cxg_amount(r, 0.3f * Y[f][3], Y[f][3], q);
    if (pk >= 4 && Y[f][4] > 0 && cxg_p(r, 0.2f + 0.7f * q)) v->ruby += cxg_amount(r, 0.3f * Y[f][4], Y[f][4], q);
    int* a = s->achievements;
    if (v->stone > 0) a[ACH_COLLECT_STONE] = 1; if (v->coal > 0) a[ACH_COLLECT_COAL] = 1; if (v->iron > 0) a[ACH_COLLECT_IRON] = 1;
    if (v->diamond > 0) a[ACH_COLLECT_DIAMOND] = 1; if (v->sapphire > 0) a[ACH_COLLECT_SAPPHIRE] = 1; if (v->ruby > 0) a[ACH_COLLECT_RUBY] = 1;
    if (v->stone > 0 && cxg_p(r, 0.5f + 0.4f * q)) a[ACH_PLACE_STONE] = 1;
}

// Enchant at a table the player has passed (ice: floor 3, fire: floor 4), 9 mana and one gem each; mana is assumed to have
// come back between enchants (a player waits or sleeps). The choice of element follows what the player prepares for.
static void cxg_enchant(State* s, CxR* r, const CxProfile* p, int deepest_done) {
    Inventory* v = &s->inventory; int* a = s->achievements;
    int can_ice = deepest_done >= 3, can_fire = deepest_done >= 4;
    if (max_mana(s) < 9) return;
    int arm = v->armour[0] + v->armour[1] + v->armour[2] + v->armour[3];
    for (int item = 0; item < 6; item++) {   // 0 sword, 1 bow, 2-5 four tries at the armour (the game picks the slot)
        int have = item == 0 ? v->sword > 0 : item == 1 ? v->bow > 0 : arm > 0;
        if (!have || !cxg_p(r, 0.15f + 0.75f * p->q)) continue;
        int want = 0;   // 1 fire, 2 ice
        if (p->prepare_fire && can_ice && v->sapphire > 0 && (!p->prepare_ice || cxg_p(r, 0.6f))) want = 2;
        else if (p->prepare_ice && can_fire && v->ruby > 0) want = 1;
        else if (can_ice && v->sapphire > 0 && cxg_p(r, 0.5f)) want = 2;
        else if (can_fire && v->ruby > 0) want = 1;
        if (!want) continue;
        if (want == 2) v->sapphire--; else v->ruby--;
        if (item == 0) { s->sword_enchantment = want; a[ACH_ENCHANT_SWORD] = 1; }
        else if (item == 1) s->bow_enchantment = want;
        else {   // craftax.h: a random slot among the unenchanted ones; when none is left, among the opposite element's
            int unen = 0; float cand[4]; for (int i = 0; i < 4; i++) unen += s->armour_enchantments[i] == 0;
            int nc = 0; for (int i = 0; i < 4; i++) { int opp = s->armour_enchantments[i] != 0 && s->armour_enchantments[i] != want;
                cand[i] = (s->armour_enchantments[i] == 0 || (unen == 0 && opp)) ? 1.0f : 0.0f; nc += cand[i] > 0; }
            if (nc == 0) { if (want == 2) v->sapphire++; else v->ruby++; continue; }   // the game would still spend the gem; a player would not try
            int pick = cxg_i(r, 0, nc - 1), slot = 0; for (; slot < 4; slot++) if (cand[slot] > 0 && pick-- == 0) break;
            s->armour_enchantments[slot] = want; a[ACH_ENCHANT_ARMOUR] = 1; }
    }
}

// The player's way down to floor k-1's ladder. On return the state stands on floor k-1's ladder down, ready to DESCEND.
static void cxg_history(State* s, int k, CxR* r, const CxProfile* p) {
    Inventory* v = &s->inventory; int* a = s->achievements; float q = p->q;
    static const int DEF[9][2] = {{ACH_DEFEAT_ZOMBIE, ACH_DEFEAT_SKELETON}, {ACH_DEFEAT_ORC_SOLIDER, ACH_DEFEAT_ORC_MAGE},
        {ACH_DEFEAT_GNOME_WARRIOR, ACH_DEFEAT_GNOME_ARCHER}, {ACH_DEFEAT_LIZARD, ACH_DEFEAT_KOBOLD}, {ACH_DEFEAT_KNIGHT, ACH_DEFEAT_ARCHER},
        {ACH_DEFEAT_TROLL, ACH_DEFEAT_DEEP_THING}, {ACH_DEFEAT_PIGMAN, ACH_DEFEAT_FIRE_ELEMENTAL}, {ACH_DEFEAT_FROST_TROLL, ACH_DEFEAT_ICE_ELEMENTAL}, {-1, -1}};
    static const int EAT[9] = {ACH_EAT_COW, ACH_EAT_SNAIL, ACH_EAT_BAT, ACH_EAT_SNAIL, ACH_EAT_SNAIL, ACH_EAT_BAT, ACH_EAT_BAT, -1, -1};
    static const int ENTER[9] = {-1, ACH_ENTER_DUNGEON, ACH_ENTER_GNOMISH_MINES, ACH_ENTER_SEWERS, ACH_ENTER_VAULT, ACH_ENTER_TROLL_MINES,
        ACH_ENTER_FIRE_REALM, ACH_ENTER_ICE_REALM, ACH_ENTER_GRAVEYARD};
    int timestep = s->timestep;
    for (int f = s->player_level; f < k; f++) {
        if (f > 0) { a[ENTER[f]] = 1; }   // entered earlier floors (the xp for them is spent below)
        if (f == 0) {
            // the overworld: wood, saplings and plants, table and tools, stone, coal, iron, furnace, food, water, sleep
            v->wood += cxg_amount(r, 4, 45, q) + 3;   // the tutorial: take plenty of wood down, it is rare below
            a[ACH_COLLECT_WOOD] = 1;
            if (cxg_p(r, 0.3f + 0.6f * q)) { v->sapling += cxg_i(r, 1, 4); a[ACH_COLLECT_SAPLING] = 1;
                if (cxg_p(r, 0.4f + 0.5f * q)) { v->sapling--; a[ACH_PLACE_PLANT] = 1; if (cxg_p(r, 0.1f + 0.3f * q)) a[ACH_EAT_PLANT] = 1; } }
            if (cxg_p(r, 0.03f * (1.0f - q))) { /* goes down with wood only: no table, no tools */ }
            else {
                cxg_table(s); v->pickaxe = v->pickaxe > 1 ? v->pickaxe : 1; v->wood--; a[ACH_MAKE_WOOD_PICKAXE] = 1;
                if (cxg_p(r, 0.7f + 0.3f * q)) { v->wood--; if (v->sword < 1) v->sword = 1; a[ACH_MAKE_WOOD_SWORD] = 1; }
                v->stone += cxg_amount(r, 3, 25, q); a[ACH_COLLECT_STONE] = 1;
            }
            if (v->wood < 0) v->wood = 0;
        } else {
            v->wood += f == 6 || f == 7 ? cxg_amount(r, 0, 10, q) : cxg_p(r, 0.2f) ? cxg_i(r, 0, 2) : 0;   // fire trees, ice shrubs
        }
        // mine, then craft at a table: floor 0's own table, or a new one placed here (2 wood); a furnace (1 stone) beside it
        // two rounds, so a better pickaxe made in the first round mines in the second (wood -> stone -> iron -> diamond)
        int table = (f == 0 && v->pickaxe > 0) || (f > 0 && cxg_p(r, 0.3f + 0.6f * q) && cxg_table(s));
        int furnace = table && (f == 0 || cxg_p(r, 0.4f + 0.5f * q)) && cxg_furnace(s);
        for (int round = 0; round < 2; round++) {
            cxg_mine(s, f, r, q * (round ? 1.0f : 0.6f));
            if (table) cxg_craft(s, r, q, furnace, f == 0 && round == 1);
        }
        // before going down a skilled player crafts what the floor gave (a table placed now if none was: 2 wood)
        if (cxg_p(r, q) && (table || cxg_table(s))) cxg_craft(s, r, q, furnace, cxg_p(r, 0.5f));
        // chests: dungeons 1, 3, 4 have rooms with chests; caves have a few too
        int chests = (f == 1 || f == 3 || f == 4) ? cxg_amount(r, 0.5f, 4, q) + (cxg_p(r, 0.75f + 0.25f * q) ? 1 : 0) : cxg_p(r, 0.2f + 0.3f * q) ? cxg_i(r, 1, 2) : 0;
        if (f == 0 || f == 8) chests = 0;
        for (int c = 0; c < chests; c++) cxg_chest(s, f, r);
        if (v->books > 0 && cxg_p(r, 0.5f + 0.5f * q)) {   // read now (the game picks the spell not yet known)
            while (v->books > 0 && !(s->learned_spells[0] && s->learned_spells[1])) {
                int sp = s->learned_spells[0] ? 1 : s->learned_spells[1] ? 0 : cxg_i(r, 0, 1);
                v->books--; s->learned_spells[sp] = 1; a[sp == 0 ? ACH_LEARN_FIREBALL : ACH_LEARN_ICEBALL] = 1;
                if (cxg_p(r, 0.7f + 0.3f * q)) a[sp == 0 ? ACH_CAST_FIREBALL : ACH_CAST_ICEBALL] = 1;
            }
        }
        // food, water, sleep, potions, the bow
        if (EAT[f] >= 0 && cxg_p(r, f == 0 ? 0.9f : 0.3f + 0.6f * q)) a[EAT[f]] = 1;
        if (f != 6 && f != 8 && cxg_p(r, 0.9f)) a[ACH_COLLECT_DRINK] = 1;
        if (cxg_p(r, f == 0 ? 0.5f + 0.5f * q : 0.2f + 0.4f * q)) a[ACH_WAKE_UP] = 1;
        for (int i = 0; i < NUM_POTIONS; i++) if (v->potions[i] > 0 && cxg_p(r, 0.2f + 0.5f * q)) { v->potions[i]--; a[ACH_DRINK_POTION] = 1; }
        if (v->bow && v->arrows > 0 && cxg_p(r, 0.5f + 0.5f * q)) { v->arrows -= cxg_i(r, 1, v->arrows); a[ACH_FIRE_BOW] = 1; }
        if (v->torches > 0 && (f == 2 || f == 5 || f == 7 || cxg_p(r, 0.3f)) && cxg_p(r, 0.4f + 0.6f * q)) { v->torches -= cxg_i(r, 1, v->torches < 6 ? v->torches : 6); a[ACH_PLACE_TORCH] = 1; }
        if (v->stone > 0 && cxg_p(r, 0.6f)) { v->stone -= cxg_i(r, 0, v->stone); a[ACH_PLACE_STONE] = 1; }
        if (v->coal > 0 && cxg_p(r, 0.5f)) v->coal -= cxg_i(r, 0, v->coal);
        if (v->wood > 0 && cxg_p(r, 0.4f)) v->wood -= cxg_i(r, 0, v->wood);
        // the floor's fighters: at least 8 kills to open the ladder (the overworld starts with 10), at least one of the two kinds
        if (f >= 1) {
            s->monsters_killed[f] = 8 + (cxg_p(r, 0.5f) ? cxg_i(r, 0, 6) : 0);
            int kinds = cxg_p(r, 0.6f + 0.3f * q) ? 3 : 1 + (int)(cxg_u(r) & 1);
            if (kinds & 1) a[DEF[f][0]] = 1;
            if (kinds & 2) a[DEF[f][1]] = 1;
        } else {
            if (cxg_p(r, 0.6f + 0.35f * q)) a[ACH_DEFEAT_ZOMBIE] = 1;
            if (cxg_p(r, 0.2f + 0.5f * q)) a[ACH_DEFEAT_SKELETON] = 1;
        }
        // spells cast and enchanting once the tables have been passed (a player can climb back to them)
        cxg_enchant(s, r, p, f);
        timestep += cxg_i(r, 150, 400 + (int)(600 * q)) + (f == 0 ? cxg_i(r, 200, 900) : 0);
    }
    // attributes: one point per floor entered before this one; the arrival step gives the next
    int points = s->player_xp + k - 1 - s->player_level;
    s->player_xp = 0;
    for (int i = 0; i < points; i++) {
        int want; float u = cxg_f(r);
        switch (p->style) {
            case 1: want = u < 0.7f ? 0 : u < 0.85f ? 1 : u < 0.95f ? 2 : 3; break;   // 0 str, 1 dex, 2 int, 3 keep
            case 2: want = u < 0.7f ? 2 : u < 0.85f ? 0 : u < 0.95f ? 1 : 3; break;
            case 3: want = u < 0.7f ? 1 : u < 0.85f ? 0 : u < 0.95f ? 2 : 3; break;
            case 4: want = u < 0.6f ? 3 : cxg_i(r, 0, 2); break;
            default: want = cxg_i(r, 0, 3) == 3 && cxg_p(r, 0.4f) ? 3 : cxg_i(r, 0, 2); break;
        }
        int* t = want == 0 ? &s->player_strength : want == 1 ? &s->player_dexterity : want == 2 ? &s->player_intelligence : &s->player_xp;
        if (t != &s->player_xp && *t >= MAX_ATTRIBUTE) t = &s->player_xp;
        (*t)++;
    }
    // the record of what the kit implies (as the game's end-of-step does)
    if (v->wood > 0) a[ACH_COLLECT_WOOD] = 1; if (v->stone > 0) a[ACH_COLLECT_STONE] = 1; if (v->coal > 0) a[ACH_COLLECT_COAL] = 1;
    if (v->iron > 0) a[ACH_COLLECT_IRON] = 1; if (v->diamond > 0) a[ACH_COLLECT_DIAMOND] = 1; if (v->sapphire > 0) a[ACH_COLLECT_SAPPHIRE] = 1;
    if (v->ruby > 0) a[ACH_COLLECT_RUBY] = 1; if (v->sapling > 0) a[ACH_COLLECT_SAPLING] = 1; if (v->bow > 0) a[ACH_FIND_BOW] = 1;
    if (v->arrows > 0) a[ACH_MAKE_ARROW] = 1; if (v->torches > 0) a[ACH_MAKE_TORCH] = 1;
    static const int SW[5] = {-1, ACH_MAKE_WOOD_SWORD, ACH_MAKE_STONE_SWORD, ACH_MAKE_IRON_SWORD, ACH_MAKE_DIAMOND_SWORD};
    static const int PK[5] = {-1, ACH_MAKE_WOOD_PICKAXE, ACH_MAKE_STONE_PICKAXE, ACH_MAKE_IRON_PICKAXE, ACH_MAKE_DIAMOND_PICKAXE};
    for (int l = 1; l <= v->sword; l++) a[SW[l]] = 1;     // the game marks every tier at or below the one carried
    for (int l = 1; l <= v->pickaxe; l++) a[PK[l]] = 1;
    // anything spent above was collected first
    if (a[ACH_MAKE_IRON_PICKAXE] || a[ACH_MAKE_IRON_SWORD] || a[ACH_MAKE_IRON_ARMOUR]) { a[ACH_COLLECT_IRON] = 1; a[ACH_COLLECT_COAL] = 1; }
    if (a[ACH_MAKE_TORCH]) a[ACH_COLLECT_COAL] = 1;
    if (a[ACH_MAKE_DIAMOND_ARMOUR]) a[ACH_COLLECT_DIAMOND] = 1;
    if (s->sword_enchantment == 1 || s->bow_enchantment == 1) a[ACH_COLLECT_RUBY] = 1;
    if (s->sword_enchantment == 2 || s->bow_enchantment == 2) a[ACH_COLLECT_SAPPHIRE] = 1;
    for (int i = 0; i < 4; i++) { if (s->armour_enchantments[i] == 1) a[ACH_COLLECT_RUBY] = 1; if (s->armour_enchantments[i] == 2) a[ACH_COLLECT_SAPPHIRE] = 1; }
    // needs on the way down: from nearly spent to full; the skilled keep them higher
    float lo = 0.25f + 0.65f * q;   // real arrivals carry 65-97% of max health; the skilled keep their needs up
    s->player_health = (float)cxg_i(r, 1 + (int)(lo * (max_health(s) - 1)), max_health(s));
    s->player_food = cxg_i(r, (int)(lo * 0.7f * max_need(s)), max_need(s));
    s->player_drink = cxg_i(r, (int)(lo * 0.7f * max_need(s)), max_need(s));
    s->player_energy = cxg_i(r, (int)(lo * 0.7f * max_need(s)), max_need(s));
    s->player_mana = cxg_i(r, 0, max_mana(s));
    s->player_hunger = cxg_f(r) * 25.0f; s->player_thirst = cxg_f(r) * 20.0f; s->player_fatigue = cxg_f(r) * 30.0f;
    s->player_recover = cxg_f(r) * 25.0f; s->player_recover_mana = cxg_f(r) * 30.0f;
    s->is_sleeping = 0; s->is_resting = 0;
    // clamp the stacks as the game does
    int* st[14] = {&v->wood, &v->stone, &v->coal, &v->iron, &v->diamond, &v->sapling, &v->pickaxe, &v->sword, &v->bow, &v->arrows,
        &v->torches, &v->ruby, &v->sapphire, &v->books};
    for (int i = 0; i < 14; i++) { if (*st[i] < 0) *st[i] = 0; if (*st[i] > 99) *st[i] = 99; }
    for (int i = 0; i < NUM_POTIONS; i++) if (v->potions[i] > 99) v->potions[i] = 99;
    s->timestep = timestep;
    // stand on floor k-1's ladder down, that floor cleared
    s->player_level = k - 1;
    if (s->monsters_killed[k - 1] < MONSTERS_KILLED_TO_CLEAR_LEVEL) s->monsters_killed[k - 1] = MONSTERS_KILLED_TO_CLEAR_LEVEL;
    s->player_position[0] = s->down_ladders[k - 1][0]; s->player_position[1] = s->down_ladders[k - 1][1];
    s->player_direction = ACTION_DOWN;
}

static void cxg_profile(CxProfile* p, int k, CxR* r) {
    // skill spread over the whole range; a third of the starts are well prepared, as the tutorial's route would leave them
    float u = cxg_f(r);
    p->q = u < 0.33f ? 0.75f + 0.25f * cxg_f(r) : cxg_f(r);
    p->style = cxg_i(r, 0, 4);
    p->prepare_fire = k >= 6 ? cxg_p(r, 0.3f + 0.6f * p->q) : cxg_p(r, 0.3f);
    p->prepare_ice = k >= 7 ? cxg_p(r, 0.3f + 0.6f * p->q) : cxg_p(r, 0.3f);
}

// Make one start on floor k (1-8) into tmp->state. world: a fresh game or the previous arrival.
// tmp: a scratch env whose hooks are off (as cx_burst makes one). Returns 0 on success; -1 if the game's DESCEND did not
// take the player to floor k alive (should not happen; counted by the caller, never used).
static int cx_gen_start(Craftax* tmp, const State* world, int k, unsigned seed) {
    CxR r = {seed * 2654435761u + 12345u}; cxg_u(&r);
    CxProfile p; cxg_profile(&p, k, &r);
    // Keep the same skill and style across a chain, with fresh rolls per floor.
    r.s ^= (unsigned)world->player_level * 2246822519u;
    tmp->state = *world;
    State* s = &tmp->state;
    cxg_history(s, k, &r, &p);
    tmp->rng = cxg_u(&r);
    tmp->agents[0].actions[0] = (float)ACTION_DESCEND; tmp->agents[0].terminals[0] = 0;
    puf_step(tmp);
    if (tmp->agents[0].terminals[0] > 0.5f || tmp->state.player_level != k) return -1;
    return 0;
}

// ---- The rules every start must pass (the 26 floor-6 rules of genstart.c, for any floor k) ----
#define CXG_NRULES 27
static const char* CXG_RULE[CXG_NRULES] = {
    "on floor k, on its up ladder or next to it", "floors 1..k entered", "no floor below k entered",
    "kills >= 8 on floors 0..k-1", "a fighter of each floor 1..k-1 defeated", "nothing killed on floors k..8",
    "points: (str-1)+(dex-1)+(int-1)+xp = floors entered", "attributes 1..5", "health 0 < h <= max", "food, drink, energy 0..max",
    "mana 0..max", "sword level -> made it", "pickaxe level -> made it", "armour level -> made it",
    "enchanted -> enchant achievement", "enchantment only with the thing (armour: any piece)", "spell known -> learn achievement",
    "bow -> found bow", "a tool -> wood or a chest", "iron gear -> iron, coal (tools: or a chest)", "diamond gear -> diamond (tools: or a chest)",
    "not sleeping or resting", "counts 0..99", "timestep > 0",
    "bow exactly when floor 1's chest was opened", "spells known + books = first chests of floors 3 and 4 opened",
    "fire enchant -> floor 5 reached and a ruby; ice -> floor 4 reached and a sapphire"};
static int cxg_rules(const State* s, unsigned* fail) {
    *fail = 0; const Inventory* v = &s->inventory; const int* a = s->achievements; int k = s->player_level;
    static const int ENTER[9] = {-1, ACH_ENTER_DUNGEON, ACH_ENTER_GNOMISH_MINES, ACH_ENTER_SEWERS, ACH_ENTER_VAULT, ACH_ENTER_TROLL_MINES,
        ACH_ENTER_FIRE_REALM, ACH_ENTER_ICE_REALM, ACH_ENTER_GRAVEYARD};
    static const int DEF[9][2] = {{ACH_DEFEAT_ZOMBIE, ACH_DEFEAT_SKELETON}, {ACH_DEFEAT_ORC_SOLIDER, ACH_DEFEAT_ORC_MAGE},
        {ACH_DEFEAT_GNOME_WARRIOR, ACH_DEFEAT_GNOME_ARCHER}, {ACH_DEFEAT_LIZARD, ACH_DEFEAT_KOBOLD}, {ACH_DEFEAT_KNIGHT, ACH_DEFEAT_ARCHER},
        {ACH_DEFEAT_TROLL, ACH_DEFEAT_DEEP_THING}, {ACH_DEFEAT_PIGMAN, ACH_DEFEAT_FIRE_ELEMENTAL}, {ACH_DEFEAT_FROST_TROLL, ACH_DEFEAT_ICE_ELEMENTAL}, {-1, -1}};
    #define R(i, cond) if (!(cond)) *fail |= 1u << (i)
    int dr = abs(s->player_position[0] - s->up_ladders[k][0]), dc = abs(s->player_position[1] - s->up_ladders[k][1]);
    R(0, k >= 1 && dr <= 1 && dc <= 1);
    int ent = 0; for (int f = 1; f <= k; f++) ent += a[ENTER[f]] != 0;
    R(1, ent == k);
    int below = 0; for (int f = k + 1; f < NUM_LEVELS; f++) below += a[ENTER[f]] != 0;
    R(2, below == 0);
    int k8 = 1; for (int f = 0; f < k; f++) k8 &= s->monsters_killed[f] >= MONSTERS_KILLED_TO_CLEAR_LEVEL;
    R(3, k8);
    int def = 1; for (int f = 1; f < k; f++) def &= a[DEF[f][0]] || a[DEF[f][1]];
    R(4, def);
    int later = 0; for (int f = k; f < NUM_LEVELS; f++) later += s->monsters_killed[f];
    R(5, later == 0);
    R(6, (s->player_strength - 1) + (s->player_dexterity - 1) + (s->player_intelligence - 1) + s->player_xp == ent);
    R(7, s->player_strength >= 1 && s->player_strength <= MAX_ATTRIBUTE && s->player_dexterity >= 1 && s->player_dexterity <= MAX_ATTRIBUTE
        && s->player_intelligence >= 1 && s->player_intelligence <= MAX_ATTRIBUTE);
    R(8, s->player_health > 0 && s->player_health <= max_health(s));
    R(9, s->player_food >= 0 && s->player_food <= max_need(s) && s->player_drink >= 0 && s->player_drink <= max_need(s)
        && s->player_energy >= 0 && s->player_energy <= max_need(s));
    R(10, s->player_mana >= 0 && s->player_mana <= max_mana(s));
    static const int SW[5] = {-1, ACH_MAKE_WOOD_SWORD, ACH_MAKE_STONE_SWORD, ACH_MAKE_IRON_SWORD, ACH_MAKE_DIAMOND_SWORD};
    static const int PK[5] = {-1, ACH_MAKE_WOOD_PICKAXE, ACH_MAKE_STONE_PICKAXE, ACH_MAKE_IRON_PICKAXE, ACH_MAKE_DIAMOND_PICKAXE};
    R(11, v->sword >= 0 && v->sword <= 4 && (v->sword == 0 || a[SW[v->sword]]));
    R(12, v->pickaxe >= 0 && v->pickaxe <= 4 && (v->pickaxe == 0 || a[PK[v->pickaxe]]));
    int arm_ok = 1; for (int i = 0; i < 4; i++) { if (v->armour[i] < 0 || v->armour[i] > 2) arm_ok = 0; if (v->armour[i] == 1 && !a[ACH_MAKE_IRON_ARMOUR]) arm_ok = 0; if (v->armour[i] == 2 && !a[ACH_MAKE_DIAMOND_ARMOUR]) arm_ok = 0; }
    R(13, arm_ok);
    int ae = 0; for (int i = 0; i < 4; i++) ae |= s->armour_enchantments[i] != 0;
    R(14, (s->sword_enchantment == 0 || a[ACH_ENCHANT_SWORD]) && (!ae || a[ACH_ENCHANT_ARMOUR]));
    int eo = (s->sword_enchantment == 0 || v->sword > 0) && (s->bow_enchantment == 0 || v->bow > 0);
    int any_arm = v->armour[0] + v->armour[1] + v->armour[2] + v->armour[3] > 0;
    eo &= !ae || any_arm;   // the game enchants a random slot, even an empty one, once any armour is worn
    R(15, eo);
    R(16, (!s->learned_spells[0] || a[ACH_LEARN_FIREBALL]) && (!s->learned_spells[1] || a[ACH_LEARN_ICEBALL]));
    R(17, v->bow == 0 || a[ACH_FIND_BOW]);
    int chest = a[ACH_OPEN_CHEST] != 0;
    R(18, !(v->sword || v->pickaxe) || a[ACH_COLLECT_WOOD] || chest);
    int iron_a = 0, dia_a = 0; for (int i = 0; i < 4; i++) { iron_a |= v->armour[i] == 1; dia_a |= v->armour[i] == 2; }
    int ironok = a[ACH_COLLECT_IRON] && a[ACH_COLLECT_COAL];
    R(19, (!iron_a || ironok) && (!(v->sword == 3 || v->pickaxe == 3) || ironok || chest));
    R(20, (!dia_a || a[ACH_COLLECT_DIAMOND]) && (!(v->sword == 4 || v->pickaxe == 4) || a[ACH_COLLECT_DIAMOND] || chest));
    R(21, !s->is_sleeping && !s->is_resting);
    int neg = 0;
    int cnt[14] = {v->wood, v->stone, v->coal, v->iron, v->diamond, v->sapling, v->pickaxe, v->sword, v->bow, v->arrows, v->torches, v->ruby, v->sapphire, v->books};
    for (int i = 0; i < 14; i++) {
        neg |= cnt[i] < 0 || cnt[i] > 99;
    }
    for (int i = 0; i < NUM_POTIONS; i++) {
        neg |= v->potions[i] < 0 || v->potions[i] > 99;
    }
    R(22, !neg);
    R(23, s->timestep > 0);
    R(24, (v->bow > 0) == (s->chests_opened[1] != 0));
    R(25, s->learned_spells[0] + s->learned_spells[1] + v->books == (s->chests_opened[3] != 0) + (s->chests_opened[4] != 0));
    int fire = s->sword_enchantment == 1 || s->bow_enchantment == 1, ice = s->sword_enchantment == 2 || s->bow_enchantment == 2;
    for (int i = 0; i < 4; i++) { fire |= s->armour_enchantments[i] == 1; ice |= s->armour_enchantments[i] == 2; }
    R(26, (!fire || (k >= 5 && a[ACH_COLLECT_RUBY])) && (!ice || (k >= 4 && a[ACH_COLLECT_SAPPHIRE])));
    #undef R
    return __builtin_popcount(*fail);
}
#endif
