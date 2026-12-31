#pragma once
#include <algorithm>
#include <cmath>
#include <tuple>
#include "spatial.h"

namespace cx_spatial {
// Scalar reference. Input and output are FP32, so BF16 tests round the
// packed observation before calling this and round the result afterwards.
inline void reference(const float* obs, float* out) {
    std::fill_n(out, width, 0.f);
    std::copy_n(obs + cells*8, INVENTORY_OBS_SIZE, out + tail);
    bool is_floor6 = std::fabs(obs[cells*8 + 48] - 0.6f) < 0.05f;
    int best[180];
    std::fill_n(best, 180, 1000);
    struct Entity { int x, y, type; };
    Entity lists[5][cells];
    int count[5] = {};
    for (int i = 0; i < cells; ++i) {
        auto t = obs + i*8;
        if (!std::isfinite(t[2]) || !t[2]) continue;
        int raw_b = int(t[0]), raw_item = int(t[1]) - 1;
        int b = (unsigned)raw_b < 37 ? raw_b : 0;
        int item = (unsigned)raw_item < 5 ? raw_item : 0;
        int x = i%11-5, y = i/11-4;
        bool mob_block = false;
        for (int c = 0; c < 3; ++c) {
            int type = int(t[3+c]) - 1;
            if ((unsigned)type < 8) mob_block = true;
        }
        float* f = out + i*12;
        f[0] = 1;
        f[2] = solid_on_floor(b, is_floor6) || mob_block;
        f[1] = f[2] || b == BLOCK_LAVA || b == BLOCK_WATER;
        for (int j = 0; j < 6; ++j) f[3+j] = ((unsigned)b >> j) & 1u;
        for (int j = 0; j < 3; ++j) f[9+j] = ((unsigned)item >> j) & 1u;
        for (int cat : {block_category(b), item_category(item)}) {
            if (cat < 0) continue;
            int j = 9*cat + 3*(1+sign(y)) + 1+sign(x);
            int score = 10*(abs(x)+abs(y)) + abs(x);
            if (score >= best[j]) continue;
            best[j] = score;
            out[radar+3*j] = 1;
            out[radar+3*j+1] = x/5.f;
            out[radar+3*j+2] = y/4.f;
        }
        for (int c = 0; c < 5; ++c) {
            int type = int(t[3+c])-1;
            if ((unsigned)type < 8) lists[c][count[c]++] = {x,y,type};
        }
    }
    auto order = [](Entity e) {
        return std::make_tuple(abs(e.x)+abs(e.y), abs(e.x), e.type, e.y, e.x);
    };
    for (int c = 0; c < 5; ++c) {
        std::sort(lists[c], lists[c]+count[c], [&](Entity a, Entity b) { return order(a) < order(b); });
        for (int j = 0; j < count[c] && first_slot(c)+j < first_slot(c+1); ++j) {
            auto [x,y,type] = lists[c][j];
            int d = abs(x)+abs(y);
            float* r = out + entities + 16*(first_slot(c)+j);
            r[type] = 1;
            r[8] = x/5.f; r[9] = y/4.f;
            r[10] = abs(x)/5.f; r[11] = abs(y)/4.f;
            r[12] = y == 0; r[13] = x == 0;
            r[14] = d == 4 || d == 5;
            if (x && y) continue;
            r[15] = 1;
            for (int k = 1; k < d; ++k) {
                const float* mid = out + 12*((4+k*sign(y))*11 + 5+k*sign(x));
                if (mid[2]) { r[15] = -1; break; }
                if (!mid[0]) r[15] = 0;
            }
        }
    }
}
} // namespace cx_spatial
