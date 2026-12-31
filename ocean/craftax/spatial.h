#pragma once
#include "constants.h"
#include <cstdlib>

namespace cx_spatial {
constexpr int cells = OBS_ROWS * OBS_COLS;
constexpr int radar = cells * 12;
constexpr int entities = radar + 20 * 9 * 3;
constexpr int tail = entities + 14 * 16;
constexpr int width = tail + INVENTORY_OBS_SIZE + 9;
static_assert(OBS_SIZE == 879 && width == 2048 && OBS_COLS == 11 && OBS_ROWS == 9);
static_assert(MAX_MELEE_MOBS == 3 && MAX_PASSIVE_MOBS == 3 && MAX_RANGED_MOBS == 2
    && MAX_MOB_PROJECTILES == 3 && MAX_PLAYER_PROJECTILES == 3 && NUM_MOB_TYPES == 8);

#ifdef __CUDACC__
#define CX_INLINE __host__ __device__ inline
#else
#define CX_INLINE inline
#endif

CX_INLINE int block_category(int b) {
    switch (b) {
        case BLOCK_TREE: case BLOCK_FIRE_TREE: case BLOCK_ICE_SHRUB: return 0;
        case BLOCK_STONE: case BLOCK_STALAGMITE: return 1;
        case BLOCK_COAL: return 2;
        case BLOCK_IRON: return 3;
        case BLOCK_DIAMOND: return 4;
        case BLOCK_SAPPHIRE: return 5;
        case BLOCK_RUBY: return 6;
        case BLOCK_WATER: return 7;
        case BLOCK_FOUNTAIN: return 8;
        case BLOCK_RIPE_PLANT: return 9;
        case BLOCK_CHEST: return 10;
        case BLOCK_CRAFTING_TABLE: return 11;
        case BLOCK_FURNACE: return 12;
        case BLOCK_ENCHANTMENT_TABLE_FIRE: return 13;
        case BLOCK_ENCHANTMENT_TABLE_ICE: return 14;
        case BLOCK_GRAVE: case BLOCK_GRAVE2: case BLOCK_GRAVE3: return 18;
        case BLOCK_NECROMANCER: case BLOCK_NECROMANCER_VULNERABLE: return 19;
        default: return -1;
    }
}

CX_INLINE int item_category(int item) {
    return item >= ITEM_LADDER_DOWN && item <= ITEM_LADDER_DOWN_BLOCKED
        ? 15 + item - ITEM_LADDER_DOWN : -1;
}

// Matches is_solid_block in craftax.h (BLOCK_ICE_SHRUB is walkable/shootable).
CX_INLINE bool solid(int b) {
    switch (b) {
        case BLOCK_STONE: case BLOCK_TREE: case BLOCK_COAL:
        case BLOCK_IRON: case BLOCK_DIAMOND: case BLOCK_CRAFTING_TABLE:
        case BLOCK_FURNACE: case BLOCK_PLANT: case BLOCK_RIPE_PLANT:
        case BLOCK_WALL: case BLOCK_WALL_MOSS: case BLOCK_STALAGMITE:
        case BLOCK_RUBY: case BLOCK_SAPPHIRE: case BLOCK_CHEST:
        case BLOCK_FOUNTAIN: case BLOCK_FIRE_TREE:
        case BLOCK_ENCHANTMENT_TABLE_FIRE: case BLOCK_ENCHANTMENT_TABLE_ICE:
        case BLOCK_GRAVE: case BLOCK_GRAVE2: case BLOCK_GRAVE3:
        case BLOCK_NECROMANCER: return true;
        default: return false;
    }
}

// Resolves BLOCK_FIRE_TREE <-> BLOCK_ICE_SHRUB under mirror_worlds using floor scalar (floor 6 = 0.6f).
CX_INLINE bool solid_on_floor(int b, bool is_floor6) {
    if (b == BLOCK_FIRE_TREE || b == BLOCK_ICE_SHRUB) return is_floor6;
    return solid(b);
}

CX_INLINE int first_slot(int c) { return 3 * c - (c > 2); }
CX_INLINE int sign(int n) { return (n > 0) - (n < 0); }
#undef CX_INLINE
} // namespace cx_spatial
