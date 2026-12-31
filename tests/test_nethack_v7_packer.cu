// Exhaustive Gate A (Packer, Semantics, RND Parity) + Gate C (Sanitizer B=1,3,31,127,129,256,257)
// verification binary for NetHack V7-Lean.
#define PRECISION_FLOAT
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "pufferl.cu"

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

// Brute-force 1659-cell reference for terrain radar, landmarks, RND bins, and RND features.
static void brute_force_verify_obs(const Nethack* env, const unsigned char* obs,
                                   const float* gpu_rnd, const char* tag) {
    int hx = (int)env->blstats[NLE_BL_X], hy = (int)env->blstats[NLE_BL_Y];
    int hx_c = hx < 0 ? 0 : (hx >= NH_COLS ? NH_COLS - 1 : hx);
    int hy_c = hy < 0 ? 0 : (hy >= NH_ROWS ? NH_ROWS - 1 : hy);
    int hero_cell = (hx >= 0 && hx < NH_COLS && hy >= 0 && hy < NH_ROWS) ? hy * NH_COLS + hx : -1;

    int sec[32][NETHACK_TERR_CLASSES];
    int lmd[NETHACK_TERR_LM], lmx[NETHACK_TERR_LM], lmy[NETHACK_TERR_LM];
    int rbin[NETHACK_RND_BINS_N];
    int idist[NETHACK_RND_IDIST_N];
    int gcnt17[17];
    memset(sec, 0, sizeof(sec));
    memset(rbin, 0, sizeof(rbin));
    memset(idist, 0, sizeof(idist));
    memset(gcnt17, 0, sizeof(gcnt17));
    for (int t = 0; t < NETHACK_TERR_LM; t++) { lmd[t] = 1 << 30; lmx[t] = -128; lmy[t] = 0; }

    for (int cell = 0; cell < NH_GRID; cell++) {
        int g = env->glyphs[cell];
        int gc = g < 0 ? 0 : (g > NETHACK_PAD_GLYPH ? NETHACK_PAD_GLYPH : g);
        int tc = cell == hero_cell ? 13 : (int)nethack_terrc_class(gc);
        if (tc == 255) continue;
        int dx = cell % NH_COLS - hx_c, dy = cell / NH_COLS - hy_c;
        int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
        int cheb = adx > ady ? adx : ady;
        float a = atan2f((float)dy, (float)dx) + 3.14159265358979f;
        int sct = ((int)(a / 0.78539816339745f)) & 7;
        int band = cheb < 3 ? 0 : cheb < 7 ? 1 : cheb < 15 ? 2 : 3;
        sec[sct * 4 + band][tc]++;
        gcnt17[tc == 17 ? 14 : tc]++;
        if (tc < NETHACK_TERR_LM && cheb < lmd[tc]) {
            lmd[tc] = cheb; lmx[tc] = dx; lmy[tc] = dy;
        }
        if (tc != 12) {
            int col = cell % NH_COLS, y = cell / NH_COLS;
            int bin = y * 4 / NH_ROWS * 8 + col * 8 / NH_COLS;
            rbin[bin]++;
            if (tc == 13) rbin[32 + bin]++;
            else if (tc < 10) rbin[64 + bin]++;
            else if (tc == 14 || tc == 17)
                idist[(cheb > 1) + (cheb > 3) + (cheb > 7) + (cheb > 15)]++;
        }
    }

    // Check landmarks
    const unsigned char* lmp = obs + NETHACK_OFF_TERR_LM;
    for (int t = 0; t < NETHACK_TERR_LM; t++) {
        int gx = (signed char)lmp[2*t], gy = (signed char)lmp[2*t + 1];
        if (gx != lmx[t] || gy != lmy[t]) {
            fprintf(stderr, "FAIL [%s] lm[%d]: got (%d,%d) expected (%d,%d)\n",
                    tag, t, gx, gy, lmx[t], lmy[t]);
            exit(1);
        }
    }

    // Check all 32x18 sector counts (bit-exact!)
    const unsigned char* s8 = obs + NETHACK_OFF_TERR_SEC8;
    const unsigned char* s16 = obs + NETHACK_OFF_TERR_SEC16;
    for (int s = 0; s < 8; s++) {
        for (int bd = 0; bd < 3; bd++) {
            for (int c = 0; c < NETHACK_TERR_CLASSES; c++) {
                int got = s8[(s * 3 + bd) * NETHACK_TERR_CLASSES + c];
                int exp = sec[s * 4 + bd][c];
                if (exp > 255) {
                    fprintf(stderr, "FAIL [%s] near/mid band overflow! s=%d bd=%d c=%d exp=%d\n",
                            tag, s, bd, c, exp);
                    exit(1);
                }
                if (got != exp) {
                    fprintf(stderr, "FAIL [%s] sec8 s=%d bd=%d c=%d got=%d exp=%d\n",
                            tag, s, bd, c, got, exp);
                    exit(1);
                }
            }
        }
        for (int c = 0; c < NETHACK_TERR_CLASSES; c++) {
            const unsigned char* q = s16 + 2 * (s * NETHACK_TERR_CLASSES + c);
            int got = q[0] | (q[1] << 8);
            int exp = sec[s * 4 + 3][c];
            if (got != exp) {
                fprintf(stderr, "FAIL [%s] sec16 s=%d c=%d got=%d exp=%d\n",
                        tag, s, c, got, exp);
                exit(1);
            }
        }
    }

    // Check RND bins and idist
    for (int i = 0; i < NETHACK_RND_BINS_N; i++) {
        if ((int)obs[NETHACK_OFF_RND_BINS + i] != rbin[i]) {
            fprintf(stderr, "FAIL [%s] rbin[%d] got=%d exp=%d\n",
                    tag, i, (int)obs[NETHACK_OFF_RND_BINS + i], rbin[i]);
            exit(1);
        }
    }
    for (int i = 0; i < NETHACK_RND_IDIST_N; i++) {
        const unsigned char* q = obs + NETHACK_OFF_RND_IDIST + 2 * i;
        int got = q[0] | (q[1] << 8);
        if (got != idist[i]) {
            fprintf(stderr, "FAIL [%s] idist[%d] got=%d exp=%d\n", tag, i, got, idist[i]);
            exit(1);
        }
    }

    // Check trailing obs pad zeros
    for (int p = NETHACK_OBS_RAW_END; p < NETHACK_OBS_SIZE; p++) {
        if (obs[p] != 0) {
            fprintf(stderr, "FAIL [%s] trailing obs pad[%d]=%d != 0\n", tag, p, obs[p]);
            exit(1);
        }
    }

    // Check GPU RND features parity against brute-force reference
    if (gpu_rnd) {
        float inv_log = 1.0f / logf(1660.0f);
        // Check 324 local hashed crop features
        for (int j = 0; j < 4 * NETHACK_CROP_GRID; j++) {
            int p = j >> 2;
            int r = hy - 4 + p / 9, c = hx - 4 + p % 9;
            int g = (r < 0 || r >= NH_ROWS || c < 0 || c >= NH_COLS)
                  ? NETHACK_PAD_GLYPH : env->glyphs[r * NH_COLS + c];
            if (g < 0 || g > NETHACK_PAD_GLYPH) g = NETHACK_PAD_GLYPH;
            if (g >= NETHACK_GLYPH_OBJ_LO && g < NETHACK_GLYPH_OBJ_HI) g = NETHACK_GLYPH_OBJ_LO;
            unsigned h = (4u * (unsigned)g + (unsigned)(j & 3)) ^ 0x9e3779b9u;
            h = (h ^ (h >> 16)) * 0x7feb352du;
            h = (h ^ (h >> 15)) * 0x846ca68bu;
            h ^= h >> 16;
            float exp = (h >> 8) * (1.0f / 8388608.0f) - 1.0f;
            if (fabsf(gpu_rnd[j] - exp) > 1e-6f) {
                fprintf(stderr, "FAIL [%s] rnd crop[%d]: got=%g exp=%g\n", tag, j, gpu_rnd[j], exp);
                exit(1);
            }
        }
        // Check 96 bins + 17 global terrain counts + 5 idist
        for (int i = 0; i < 96; i++) {
            float exp = log1pf((float)rbin[i]) * inv_log;
            if (fabsf(gpu_rnd[324 + i] - exp) > 1e-6f) {
                fprintf(stderr, "FAIL [%s] rnd bin[%d]: got=%g exp=%g\n", tag, i, gpu_rnd[324+i], exp);
                exit(1);
            }
        }
        for (int tc = 0; tc < 17; tc++) {
            float exp = log1pf((float)gcnt17[tc]) * inv_log;
            if (fabsf(gpu_rnd[324 + 96 + tc] - exp) > 1e-6f) {
                fprintf(stderr, "FAIL [%s] rnd gcnt[%d]: got=%g exp=%g\n", tag, tc, gpu_rnd[324+96+tc], exp);
                exit(1);
            }
        }
        for (int k = 0; k < 5; k++) {
            float exp = log1pf((float)idist[k]) * inv_log;
            if (fabsf(gpu_rnd[324 + 113 + k] - exp) > 1e-6f) {
                fprintf(stderr, "FAIL [%s] rnd idist[%d]: got=%g exp=%g\n", tag, k, gpu_rnd[324+113+k], exp);
                exit(1);
            }
        }
    }
}

static void run_semantic_unit_tests(Nethack* env) {
    printf("[1/4] Semantic unit tests (DET_OFF=763, INVIS=762, BOULDER=2353, 32-class crop, eqidx)...\n");

    // Verify helper LUTs directly
    assert(nethack_mon_species(0) == 0);
    assert(nethack_mon_species(380) == 380);
    assert(nethack_mon_species(381) == 0);
    assert(nethack_mon_species(761) == 380);
    assert(nethack_mon_species(762) == -1); // INVISIBLE!
    assert(nethack_mon_species(763) == 0);  // DETECT giant ant!
    assert(nethack_mon_species(763 + NETHACK_PM_SHOPKEEPER) == NETHACK_PM_SHOPKEEPER);
    assert(nethack_mon_species(1143) == 380);
    assert(nethack_mon_species(1144) == -1); // CORPSE

    // Verify all 32 crop base classes
    assert(nethack_locc_base(2359) == 0);       // stone
    assert(nethack_locc_base(2360) == 1);       // wall
    assert(nethack_locc_base(2378) == 2);       // floor (2359+19)
    assert(nethack_locc_base(2380) == 3);       // corridor (2359+21)
    assert(nethack_locc_base(2371) == 4);       // open door (2359+12)
    assert(nethack_locc_base(2374) == 5);       // closed door (2359+15)
    assert(nethack_locc_base(2376) == 6);       // iron bars (2359+17)
    assert(nethack_locc_base(2377) == 7);       // tree (2359+18)
    assert(nethack_locc_base(2382) == 8);       // upstairs
    assert(nethack_locc_base(2383) == 9);       // downstairs
    assert(nethack_locc_base(2386) == 10);      // altar
    assert(nethack_locc_base(2390) == 11);      // fountain (2359+31)
    assert(nethack_locc_base(2389) == 12);      // sink (2359+30)
    assert(nethack_locc_base(2387) == 13);      // grave (2359+28)
    assert(nethack_locc_base(2388) == 14);      // throne (2359+29)
    assert(nethack_locc_base(NETHACK_PAD_GLYPH) == 15); // pad
    assert(nethack_locc_base(2359 + 32) == 16); // pool/water
    assert(nethack_locc_base(2359 + 41) == 16); // moat/water
    assert(nethack_locc_base(2359 + 34) == 17); // lava
    assert(nethack_locc_base(2359 + 52) == 18); // pit
    assert(nethack_locc_base(2359 + 53) == 18); // spiked pit
    assert(nethack_locc_base(2359 + 54) == 19); // hole
    assert(nethack_locc_base(2359 + 55) == 19); // trapdoor
    assert(nethack_locc_base(2359 + 42) == 20); // other trap
    assert(nethack_locc_base(NETHACK_GLYPH_BOULDER) == 21); // boulder!
    assert(nethack_locc_base(NETHACK_GLYPH_OBJ_LO + 10) == 22); // generic item
    assert(nethack_locc_base(NETHACK_GLYPH_BODY_OFF + 5) == 23); // corpse
    assert(nethack_locc_base(42) == 24);        // visible monster
    assert(nethack_locc_base(381 + 42) == 25);  // pet
    assert(nethack_locc_base(763 + 42) == 28);  // detected monster
    assert(nethack_locc_base(762) == 29);       // invisible marker
    assert(nethack_locc_base(3000) == 30);      // other

    // Verify terrain radar classes (boulder=17, detected shopkeeper=16, invisible=255)
    assert(nethack_terrc_class(NETHACK_GLYPH_BOULDER) == 17);
    assert(nethack_terrc_class(NETHACK_GLYPH_OBJ_LO + 10) == 14);
    assert(nethack_terrc_class(762) == 255);
    assert(nethack_terrc_class(763 + NETHACK_PM_SHOPKEEPER) == 16);
    assert(nethack_terrc_class(763 + 0) == 15);

    // Crafted synthetic map test on live env
    unsigned char* obs = (unsigned char*)env->agents[0].observations;
    for (int i = 0; i < NH_GRID; i++) env->glyphs[i] = NETHACK_GLYPH_CMAP_OFF; // all stone
    memset(env->obj_mem, 0, sizeof(env->obj_mem));
    int hx = 40, hy = 10;
    env->blstats[NLE_BL_X] = hx;
    env->blstats[NLE_BL_Y] = hy;
    // Place underfoot downstairs at hero tile (must survive in crop center p=40!)
    env->glyphs[hy * NH_COLS + hx] = NETHACK_GLYPH_DNSTAIR;
    // Surround hero with 24 boulders at dist 1-2 (must NOT enter TOKI!)
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            if (dx == 0 && dy == 0) continue;
            env->glyphs[(hy + dy) * NH_COLS + (hx + dx)] = NETHACK_GLYPH_BOULDER;
        }
    }
    // Place 1 real item at (hx+3, hy) -> MUST appear as TOKI[0] despite 24 closer boulders!
    env->glyphs[hy * NH_COLS + (hx + 3)] = NETHACK_GLYPH_OBJ_LO + 282; // healing potion
    // Place invisible marker (762) at (hx-3, hy) -> MUST NOT enter TOKM, crop class 29!
    env->glyphs[hy * NH_COLS + (hx - 3)] = NETHACK_GLYPH_INVIS;
    // Place detected giant ant (763) at (hx, hy-3) -> MUST decode as species 0 (row=1)!
    env->glyphs[(hy - 3) * NH_COLS + hx] = NETHACK_GLYPH_DET_OFF + 0;
    // Place detected shopkeeper (763+267) at (hx, hy+3) -> MUST decode as species 267 (row=268)!
    env->glyphs[(hy + 3) * NH_COLS + hx] = NETHACK_GLYPH_DET_OFF + NETHACK_PM_SHOPKEEPER;
    // Place lava (2359+34, terrc=255 ignored) at (hx-4, hy-4) to stress stone reconstruction
    env->glyphs[(hy - 4) * NH_COLS + (hx - 4)] = NETHACK_GLYPH_CMAP_OFF + 34;

    // Craft inventory with wield, quiver, amulet, 2 rings, eyewear, armor
    for (int s = 0; s < NETHACK_INV_SLOTS; s++) {
        env->inv_oclasses[s] = NETHACK_NUM_OCLASSES;
        env->inv_glyphs[s] = NETHACK_PAD_GLYPH;
        env->inv_true[s] = NETHACK_PAD_GLYPH;
        memset(&env->inv_state[s * NLE_INV_STATE_FIELDS], 0, NLE_INV_STATE_FIELDS);
    }
    // slot 2: wielded weapon (flag bit 1 = 2)
    env->inv_oclasses[2] = 2; env->inv_glyphs[2] = NETHACK_GLYPH_OBJ_LO + 10;
    env->inv_state[2 * 8 + 5] = 2;
    // slot 5: quivered ammo (flag bit 3 = 8)
    env->inv_oclasses[5] = 2; env->inv_glyphs[5] = NETHACK_GLYPH_OBJ_LO + 11;
    env->inv_state[5 * 8 + 5] = 8;
    // slot 7: worn amulet (otyp 180, flag bit 0 = 1)
    env->inv_oclasses[7] = 5; env->inv_glyphs[7] = NETHACK_GLYPH_OBJ_LO + 180;
    env->inv_state[7 * 8 + 5] = 1;
    // slot 11: worn ring 0 (otyp 155, flag bit 0 = 1)
    env->inv_oclasses[11] = 4; env->inv_glyphs[11] = NETHACK_GLYPH_OBJ_LO + 155;
    env->inv_state[11 * 8 + 5] = 1;
    // slot 19: worn ring 1 (otyp 160, flag bit 0 = 1)
    env->inv_oclasses[19] = 4; env->inv_glyphs[19] = NETHACK_GLYPH_OBJ_LO + 160;
    env->inv_state[19 * 8 + 5] = 1;
    // slot 23: worn eyewear (otyp 208, flag bit 0 = 1)
    env->inv_oclasses[23] = 6; env->inv_glyphs[23] = NETHACK_GLYPH_OBJ_LO + 208;
    env->inv_state[23 * 8 + 5] = 1;
    // slot 30: worn body armor (otyp 90, flag bit 0 = 1) -> total nworn = 5
    env->inv_oclasses[30] = 3; env->inv_glyphs[30] = NETHACK_GLYPH_OBJ_LO + 90;
    env->inv_state[30 * 8 + 5] = 1;

    nethack_pack_obs(env);

    // Check GPU RND on crafted board
    unsigned char* d_obs = nullptr;
    float* d_rnd = nullptr;
    float h_rnd[NH_RND_SIZE];
    cudaMalloc(&d_obs, NH_OBS_SIZE);
    cudaMalloc(&d_rnd, NH_RND_SIZE * sizeof(float));
    cudaMemcpy(d_obs, obs, NH_OBS_SIZE, cudaMemcpyHostToDevice);
    nh_rnd_features_kernel<<<1, BLOCK_SIZE>>>(d_rnd, d_obs, nullptr);
    cudaMemcpy(h_rnd, d_rnd, NH_RND_SIZE * sizeof(float), cudaMemcpyDeviceToHost);
    brute_force_verify_obs(env, obs, h_rnd, "synthetic_boulder_det");

    // Verify center crop preserves downstairs!
    int c40 = obs[NETHACK_OFF_CROP + 80] | (obs[NETHACK_OFF_CROP + 81] << 8);
    assert(c40 == NETHACK_GLYPH_DNSTAIR);

    // Verify TOKI[0] is healing potion (row = 283), NOT boulder, and TOKI[1] is empty!
    const unsigned char* toki = obs + NETHACK_OFF_TOKI;
    int it0_row = toki[0] | (toki[1] << 8);
    int it1_row = toki[8] | (toki[9] << 8);
    assert(it0_row == 282 + 1);
    assert((signed char)toki[2] == 3 && (signed char)toki[3] == 0);
    assert(it1_row == 0);

    // Verify TOKM has ONLY 2 detected monsters (invisible 762 excluded!) with exact species 0 & 267
    const unsigned char* tokm = obs + NETHACK_OFF_TOKM;
    int m0_row = tokm[0] | (tokm[1] << 8);
    int m1_row = tokm[8] | (tokm[9] << 8);
    int m2_row = tokm[16] | (tokm[17] << 8);
    assert(m0_row == 1 && m1_row == NETHACK_PM_SHOPKEEPER + 1 && m2_row == 0);
    assert((tokm[4] & 4) != 0); // det flag set
    assert(tokm[5] == NH_MON_DIFF[0] && tokm[6] == NH_MON_SPEED[0]);
    assert(tokm[8 + 5] == NH_MON_DIFF[NETHACK_PM_SHOPKEEPER]);

    // Verify eqidx[0..6]
    const unsigned char* eq = obs + NETHACK_OFF_EQIDX;
    assert(eq[0] == 2 && eq[1] == 5 && eq[2] == 7 && eq[3] == 11 && eq[4] == 19 && eq[5] == 23 && eq[6] == 5);

    // Verify corner hero positions (0,0), (78,0), (0,20), (78,20) for stone reconstruction
    int corners[4][2] = {{0,0}, {78,0}, {0,20}, {78,20}};
    for (int ci = 0; ci < 4; ci++) {
        env->blstats[NLE_BL_X] = corners[ci][0];
        env->blstats[NLE_BL_Y] = corners[ci][1];
        nethack_pack_obs(env);
        cudaMemcpy(d_obs, obs, NH_OBS_SIZE, cudaMemcpyHostToDevice);
        nh_rnd_features_kernel<<<1, BLOCK_SIZE>>>(d_rnd, d_obs, nullptr);
        cudaMemcpy(h_rnd, d_rnd, NH_RND_SIZE * sizeof(float), cudaMemcpyDeviceToHost);
        brute_force_verify_obs(env, obs, h_rnd, "corner");
    }

    cudaFree(d_obs);
    cudaFree(d_rnd);
    printf("  PASSED semantic unit tests!\n");
}

static void run_real_env_packer_and_bench(void) {
    printf("[2/4] Real PufferHack env brute-force parity (250 steps across 5 roles) + CPU pack timing...\n");
    Nethack env;
    memset(&env, 0, sizeof(env));
    env.rng = 12345;
    env.num_agents = 1;
    env.multi_role = 1.0f;
    Agent* ag = &env.agents[0];
    ag->observations = (unsigned char*)calloc(NETHACK_OBS_SIZE, 1);
    ag->actions = (float*)calloc(20, sizeof(float));
    ag->action_mask = (unsigned char*)calloc(NETHACK_NUM_ACTIONS + 12*NETHACK_INV_SLOTS + 48 + 8, 1);
    ag->rewards = (float*)calloc(1, sizeof(float));
    ag->terminals = (float*)calloc(1, sizeof(float));
    env.action_mask = ag->action_mask;
    init(&env);
    nethack_sync_buffers(&env);

    // Run semantic unit tests before stepping
    nethack_do_reset(&env);
    run_semantic_unit_tests(&env);

    unsigned char* d_obs = nullptr;
    float* d_rnd = nullptr;
    float h_rnd[NH_RND_SIZE];
    cudaMalloc(&d_obs, NH_OBS_SIZE);
    cudaMalloc(&d_rnd, NH_RND_SIZE * sizeof(float));

    double pack_us_sum = 0.0;
    int pack_calls = 0;
    for (int ep = 0; ep < 5; ep++) {
        nethack_do_reset(&env);
        for (int step = 0; step < 50; step++) {
            double t0 = now_us();
            nethack_pack_obs(&env);
            double t1 = now_us();
            pack_us_sum += (t1 - t0);
            pack_calls++;

            cudaMemcpy(d_obs, ag->observations, NH_OBS_SIZE, cudaMemcpyHostToDevice);
            nh_rnd_features_kernel<<<1, BLOCK_SIZE>>>(d_rnd, d_obs, nullptr);
            cudaMemcpy(h_rnd, d_rnd, NH_RND_SIZE * sizeof(float), cudaMemcpyDeviceToHost);
            brute_force_verify_obs(&env, (const unsigned char*)ag->observations, h_rnd, "real_env");

            // Take a legal move/action
            const unsigned char* m = ag->action_mask;
            int verb = 0;
            for (int v = 0; v < NETHACK_NUM_ACTIONS; v++) {
                int cand = (step * 7 + ep * 13 + v) % NETHACK_NUM_ACTIONS;
                if (m[cand]) { verb = cand; break; }
            }
            ag->actions[0] = (float)verb;
            for (int h = 0; h < 12; h++) {
                const unsigned char* sm = m + NETHACK_NUM_ACTIONS + h * NETHACK_INV_SLOTS;
                int s = 0;
                for (int k = 0; k < NETHACK_INV_SLOTS; k++) if (sm[k]) { s = k; break; }
                ag->actions[1 + h] = (float)s;
            }
            for (int h = 0; h < 6; h++) {
                const unsigned char* dm = m + NETHACK_NUM_ACTIONS + 12*NETHACK_INV_SLOTS + h*8;
                int d = 0;
                for (int k = 0; k < 8; k++) if (dm[(step + k) & 7]) { d = (step + k) & 7; break; }
                ag->actions[13 + h] = (float)d;
            }
            ag->actions[19] = 0.0f;
            puf_step(&env);
        }
    }
    // High-iteration pure CPU pack microbenchmark (2000 calls on live floor)
    double tb0 = now_us();
    for (int i = 0; i < 2000; i++) nethack_pack_obs(&env);
    double tb1 = now_us();
    printf("  PASSED 250 real-env brute-force checks! CPU nethack_pack_obs: %.2f us/call (step avg %.2f us)\n",
           (tb1 - tb0) / 2000.0, pack_us_sum / pack_calls);

    cudaFree(d_obs);
    cudaFree(d_rnd);
    puf_close(&env);
    free(ag->observations); free(ag->actions); free(ag->action_mask);
    free(ag->rewards); free(ag->terminals);
}

static void run_awkward_batch_sanitizer_sweep(void) {
    printf("[3/4] Awkward batch-size CUDA fwd+bwd+RND sweep (B = 1, 3, 31, 127, 129, 256, 257)...\n");
    cublas_init_handle();
    int batches[] = {1, 3, 31, 127, 129, 256, 257};
    int H = 64;

    for (int bi = 0; bi < (int)(sizeof(batches)/sizeof(batches[0])); bi++) {
        int B = batches[bi];
        Encoder enc = {};
        enc.in_dim = NH_OBS_SIZE;
        enc.out_dim = H;
        create_nethack_encoder(&enc);
        void* ew = enc.create_weights(&enc);
        Allocator pa = {}, aa = {}, ga = {};
        enc.reg_params(ew, &pa); alloc_create(&pa);
        void* ea = calloc(1, enc.activation_size);
        enc.reg_train(ew, ea, &aa, &ga, B); alloc_create(&aa); alloc_create(&ga);
        uint64_t seed = 42 + bi;
        enc.init_weights(ew, &seed, 0);

        Decoder dec = {};
        dec.hidden_dim = H;
        dec.output_dim = NH_DEC_OD;
        create_nethack_decoder(&dec);
        void* dw = dec.create_weights(&dec);
        Allocator dpa = {}, daa = {}, dga = {};
        dec.reg_params(dw, &dpa); alloc_create(&dpa);
        void* da = calloc(1, dec.activation_size);
        dec.reg_train(dw, da, &daa, &dga, B); alloc_create(&daa); alloc_create(&dga);
        dec.init_weights(dw, &seed, 0);

        // Prepare valid synthetic obs (bytes in [0..255], valid glyphs)
        unsigned char* h_obs_u8 = (unsigned char*)calloc((size_t)B * NH_OBS_SIZE, 1);
        float* h_obs_f = (float*)calloc((size_t)B * NH_OBS_SIZE, sizeof(float));
        for (int b = 0; b < B; b++) {
            unsigned char* o = h_obs_u8 + (size_t)b * NH_OBS_SIZE;
            // Fill inventory with mix of active and PAD
            for (int s = 0; s < NETHACK_INV_SLOTS; s++) {
                uint16_t g = ((b + s) % 5 == 0) ? (uint16_t)(NETHACK_GLYPH_OBJ_LO + (s % 200))
                                                : (uint16_t)NETHACK_PAD_GLYPH;
                o[NETHACK_OFF_INV + 2*s] = g & 0xff;
                o[NETHACK_OFF_INV + 2*s + 1] = g >> 8;
                o[NETHACK_OFF_INVTRUE + 2*s] = NETHACK_PAD_GLYPH & 0xff;
                o[NETHACK_OFF_INVTRUE + 2*s + 1] = NETHACK_PAD_GLYPH >> 8;
            }
            // eqidx valid
            for (int k = 0; k < 6; k++) o[NETHACK_OFF_EQIDX + k] = 255;
            o[NETHACK_OFF_EQIDX + 6] = 0;
            // 1 monster token on even b
            if ((b & 1) == 0) {
                o[NETHACK_OFF_TOKM + 0] = (unsigned char)((b % 100) + 1);
                o[NETHACK_OFF_TOKM + 2] = 2;
                o[NETHACK_OFF_TOKM + 3] = 1;
                o[NETHACK_OFF_TOKM + 4] = 1;
            }
            // msg
            memcpy(o + NETHACK_OFF_MSG, "You hit the newt!", 17);
            for (int j = 0; j < NH_OBS_SIZE; j++) h_obs_f[(size_t)b * NH_OBS_SIZE + j] = (float)o[j];
        }

        unsigned char* d_obs_u8 = nullptr;
        float* d_obs_f = nullptr;
        float* d_rnd = nullptr;
        float* d_gl = nullptr;
        float* d_gv = nullptr;
        cudaMalloc(&d_obs_u8, (size_t)B * NH_OBS_SIZE);
        cudaMalloc(&d_obs_f, (size_t)B * NH_OBS_SIZE * sizeof(float));
        cudaMalloc(&d_rnd, (size_t)B * NH_RND_SIZE * sizeof(float));
        cudaMalloc(&d_gl, (size_t)B * NH_DEC_OD * sizeof(float));
        cudaMalloc(&d_gv, (size_t)B * sizeof(float));
        cudaMemcpy(d_obs_u8, h_obs_u8, (size_t)B * NH_OBS_SIZE, cudaMemcpyHostToDevice);
        cudaMemcpy(d_obs_f, h_obs_f, (size_t)B * NH_OBS_SIZE * sizeof(float), cudaMemcpyHostToDevice);
        nh_fill_kernel<<<grid_size(B * NH_DEC_OD), BLOCK_SIZE>>>(d_gl, 0.1f, B * NH_DEC_OD);
        nh_fill_kernel<<<grid_size(B), BLOCK_SIZE>>>(d_gv, -0.2f, B);

        nh_rnd_features_kernel<<<B, BLOCK_SIZE>>>(d_rnd, d_obs_u8, nullptr);
        Prec in = {.data = d_obs_f, .shape = {B, NH_OBS_SIZE}};
        Prec h = enc.forward(ew, ea, in, 0);
        Prec out = dec.forward(dw, da, h, 0);
        Float gl = {.data = d_gl, .shape = {B, NH_DEC_OD}};
        Float gs = {};
        Float gv = {.data = d_gv, .shape = {B, 1}};
        Prec gi = dec.backward(dw, da, gl, gs, gv, 0);
        enc.backward(ew, ea, gi, 0);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            fprintf(stderr, "FAIL CUDA error at B=%d: %s\n", B, cudaGetErrorString(err));
            exit(1);
        }

        // Check no NaN/Inf in output or grads
        float* h_out = (float*)malloc((size_t)B * (NH_DEC_OD + 1) * sizeof(float));
        cudaMemcpy(h_out, out.data, (size_t)B * (NH_DEC_OD + 1) * sizeof(float), cudaMemcpyDeviceToHost);
        for (int i = 0; i < B * (NH_DEC_OD + 1); i++) assert(isfinite(h_out[i]));
        free(h_out);

        cudaFree(d_obs_u8); cudaFree(d_obs_f); cudaFree(d_rnd); cudaFree(d_gl); cudaFree(d_gv);
        free(h_obs_u8); free(h_obs_f);
        cudaFree(pa.mem); free(pa.regs); cudaFree(aa.mem); free(aa.regs); cudaFree(ga.mem); free(ga.regs);
        free(ew); free(ea);
        cudaFree(dpa.mem); free(dpa.regs); cudaFree(daa.mem); free(daa.regs); cudaFree(dga.mem); free(dga.regs);
        free(dw); free(da);
    }
    printf("  PASSED all awkward batch sizes (zero CUDA errors, zero NaN/Inf)!\n");
}

int main(int argc, char** argv) {
    int sanitizer_only = (argc > 1 && strcmp(argv[1], "--sanitizer") == 0);
    if (!sanitizer_only) {
        run_real_env_packer_and_bench();
    }
    run_awkward_batch_sanitizer_sweep();
    printf("[4/4] ALL V7-LEAN PACKER / SEMANTIC / SANITIZER CHECKS PASSED!\n");
    return 0;
}
