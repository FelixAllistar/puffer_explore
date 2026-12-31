// Comprehensive ASan+UBSan unit tests for strategy_lock_v2.cu gameplay core
// covering Astra R32 Gates 1, 2, 3, and Safe/Shortcut milestone isolation.
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../ocean/strategy_lock/strategy_lock.cu"

static SlCfg make_base_cfg(void) {
    SlCfg c = {
        .num_stages = 6,
        .prep_steps = 24,
        .skill_steps = 32,
        .stage_len = 56,
        .total_len = 336,
        .fork = 1,
        .decoys = 0,
        .skill_type = 2,
        .reset_on_miss = 0,
        .progress_obs = 1,
        .breadcrumbs = 1,
        .k_min = 3,
        .k_max = 8,
        .haz_min = 2,
        .haz_max = 12,
        .shift = 0,
        .prize = 100,
        .shortcut_trap = 0,
        .mem_delay = 0,
        .prev_act_obs = 1,
        .seed = 173,
        .pool = 1,
        .pool_readiness_gate = 1,
        .pool_period = 16,
    };
    return c;
}

static void test_needle_hold(void) {
    printf("[test 1] Preset 1: needle_hold (S=1, blind H=8, reset_on_miss=1)...\n");
    SlCfg c = make_base_cfg();
    c.num_stages = 1; c.prep_steps = 0; c.skill_steps = 32; c.stage_len = 32; c.total_len = 32;
    c.fork = 0; c.skill_type = 1; c.reset_on_miss = 1; c.progress_obs = 0; c.breadcrumbs = 0;
    c.k_min = 8; c.k_max = 8; c.haz_min = 0; c.haz_max = 0;

    SlState s;
    uint32_t rng = 42;
    obs_t obs[OBS_SIZE];
    unsigned char mask[SL_ACTS];
    sl_fresh_state(&c, &s, &rng);
    sl_pack_obs(&c, &s, obs, mask);
    assert(obs[29] == 0.0f);

    int done = 0, won = 0, sc = 0;
    float r = 0.0f;
    uint32_t fm = 0;
    for (int i = 0; i < 7; i++) {
        sl_step_state(&c, &s, 1, &done, &won, &r, &sc, &fm);
        assert(!done && !won && s.prog == i + 1 && r == 0.0f);
        sl_pack_obs(&c, &s, obs, mask);
        assert(obs[29] == 0.0f);
    }
    sl_step_state(&c, &s, 0, &done, &won, &r, &sc, &fm);
    assert(!done && s.prog == 0 && s.ok == 0);
    for (int i = 0; i < 8; i++) {
        sl_step_state(&c, &s, 1, &done, &won, &r, &sc, &fm);
    }
    assert(done == 1 && won == 1 && fabs(r - 100.0f) < 1e-4f);
    assert(fm & (1u << SL_MILE_WIN));
    printf("[test 1] PASSED!\n");
}

static void test_investment_ladder_and_anti_farm(void) {
    printf("[test 2] Preset 2: investment_ladder (k=12, high-water breadcrumbs, exact +100 net)...\n");
    SlCfg c = make_base_cfg();
    c.num_stages = 1; c.prep_steps = 4; c.skill_steps = 32; c.stage_len = 36; c.total_len = 36;
    c.fork = 1; c.skill_type = 0; c.reset_on_miss = 0; c.progress_obs = 1; c.breadcrumbs = 1;
    c.k_min = 12; c.k_max = 12; c.haz_min = 0; c.haz_max = 0;

    SlState s;
    uint32_t rng = 7;
    obs_t obs[OBS_SIZE];
    unsigned char mask[SL_ACTS];
    sl_fresh_state(&c, &s, &rng);
    sl_pack_obs(&c, &s, obs, mask);

    int done = 0, won = 0, sc = 0;
    float r = 0.0f, tot = 0.0f;
    uint32_t fm = 0;
    sl_step_state(&c, &s, 1, &done, &won, &r, &sc, &fm);
    assert(r == -30.0f && s.branch == 1);
    tot += r;
    for (int i = 0; i < 3; i++) {
        sl_step_state(&c, &s, 0, &done, &won, &r, &sc, &fm);
        tot += r;
    }
    sl_step_state(&c, &s, 0, &done, &won, &r, &sc, &fm);
    assert(s.prog == 0 && r == 0.0f);
    for (int p = 0; p < 12; p++) {
        int key = 1 + (p % 3);
        sl_step_state(&c, &s, key, &done, &won, &r, &sc, &fm);
        tot += r;
        if (p == 5) {
            sl_step_state(&c, &s, 0, &done, &won, &r, &sc, &fm);
            assert(s.prog == 6 && r == 0.0f);
        }
    }
    assert(done == 1 && won == 1);
    assert(fabs(tot - 100.0f) < 1e-3f);

    // Safe branch nets exact +50 and fabricates ZERO milestones even with readiness_gate=0!
    c.pool_readiness_gate = 0;
    sl_fresh_state(&c, &s, &rng);
    tot = 0.0f;
    done = 0;
    while (!done) {
        sl_step_state(&c, &s, 0, &done, &won, &r, &sc, &fm);
        tot += r;
        assert(fm == 0u);
    }
    assert(!won && fabs(tot - 50.0f) < 1e-4f && s.mile_mask == 0u);
    printf("[test 2] PASSED!\n");
}

static void test_gate2_gate3_memory_and_shortcut(void) {
    printf("[test 3] Gates 2 & 3: mem_delay=64 exact timing, memoryless <=50%%, shortcut isolation...\n");
    SlCfg c = make_base_cfg();
    c.shortcut_trap = 1;
    c.mem_delay = 64;

    SlState s;
    uint32_t rng = 99;
    obs_t obs[OBS_SIZE];
    unsigned char mask[SL_ACTS];

    // Verify 100% win rate AND exact 64-decision gap across 200 seeds with memoryful agent
    for (int ep = 0; ep < 200; ep++) {
        sl_fresh_state(&c, &s, &rng);
        sl_pack_obs(&c, &s, obs, mask);
        int done = 0, won = 0, sc = 0;
        float r = 0.0f, total_bc = 0.0f;
        uint32_t fm = 0;
        int seen_mem_cue = 0, observed_cue = 0;
        int reveal_t = -1, boss_first_t = -1;

        while (!done) {
            int u = 0;
            if (sl_is_fork(&c, &s)) {
                u = 1;
            } else if (s.haz_cue >= 0) {
                u = s.haz_cue;
            } else if (sl_is_skill(&c, &s) && !s.stage_cleared) {
                if (s.stage == c.num_stages - 1) {
                    assert(s.rev_active == 1);
                    if (boss_first_t < 0) {
                        boss_first_t = s.t;
                    }
                    u = (observed_cue > 0) ? 3 : 2;
                } else {
                    assert(s.rev_active == 0);
                    u = (s.prog & 1) ? 3 : 1;
                }
            }
            sl_step_state(&c, &s, u, &done, &won, &r, &sc, &fm);
            float bc = won ? (r - 120.0f) : r;
            if (bc > 0.0f && bc < 1.0f) {
                total_bc += bc;
            }
            if (!done) {
                sl_pack_obs(&c, &s, obs, mask);
                if (obs[26] != 0.0f) {
                    seen_mem_cue++;
                    reveal_t = s.t;
                    observed_cue = obs[26] > 0.0f ? 1 : -1;
                }
            }
        }
        assert(won == 1 && s.stage == 5 && s.gear == 5 && s.skill_wins == 6);
        assert(seen_mem_cue == 1);
        assert(boss_first_t - reveal_t == 64);
        assert(reveal_t == 240 && boss_first_t == 304);
        assert(fabs(total_bc - 10.0f) < 1e-3f);
        assert(fabs(s.ret - 142.0f) < 1e-3f);
    }

    // Gate 3: Memoryless adversarial strategies (alternating 2,3,2,3; always 2; always 3) <= 50%!
    for (int strat = 0; strat < 3; strat++) {
        int wins = 0;
        int N = 4000;
        uint32_t erng = 12345u + (uint32_t)strat * 777u;
        for (int ep = 0; ep < N; ep++) {
            sl_fresh_state(&c, &s, &erng);
            sl_pack_obs(&c, &s, obs, mask);
            int done = 0, won = 0, sc = 0, boss_step = 0;
            float r = 0.0f;
            uint32_t fm = 0;
            while (!done) {
                int u = 0;
                if (sl_is_fork(&c, &s)) {
                    u = 1;
                } else if (s.haz_cue >= 0) {
                    u = s.haz_cue;
                } else if (sl_is_skill(&c, &s) && !s.stage_cleared) {
                    if (s.stage == c.num_stages - 1) {
                        if (strat == 0) {
                            u = (boss_step & 1) ? 3 : 2; // alternating 2,3,2,3!
                        } else if (strat == 1) {
                            u = 2;
                        } else {
                            u = 3;
                        }
                        boss_step++;
                    } else {
                        u = (s.prog & 1) ? 3 : 1;
                    }
                }
                sl_step_state(&c, &s, u, &done, &won, &r, &sc, &fm);
                if (!done) {
                    sl_pack_obs(&c, &s, obs, mask);
                }
            }
            wins += won;
        }
        float rate = (float)wins / (float)N;
        printf("  memoryless strat %d win_rate = %.4f (%d/%d)\n", strat, rate, wins, N);
        assert(rate >= 0.46f && rate <= 0.54f);
    }

    // Shortcut trap: under-equipped jumper rejected by readiness gate and cannot beat Boss
    sl_fresh_state(&c, &s, &rng);
    sl_pack_obs(&c, &s, obs, mask);
    int done = 0, won = 0, sc = 0, took_shortcut = 0;
    float r = 0.0f;
    uint32_t fm = 0;
    while (!done) {
        int u = 0;
        if (sl_is_fork(&c, &s)) {
            u = 1;
        } else if (s.haz_cue >= 0) {
            u = s.haz_cue;
        } else if (obs[32] > 0.5f) {
            u = 3;
            took_shortcut = 1;
        } else if (sl_is_skill(&c, &s) && !s.stage_cleared) {
            if (s.stage == c.num_stages - 1) {
                u = s.mem_cue ? 3 : 2;
            } else {
                u = (s.prog & 1) ? 3 : 1;
            }
        }
        sl_step_state(&c, &s, u, &done, &won, &r, &sc, &fm);
        if (!done) {
            sl_pack_obs(&c, &s, obs, mask);
        }
    }
    assert(took_shortcut == 1 && s.jumped == 1 && s.stage == 5 && s.gear == 1);
    assert(sl_ready(&c, &s) == 0);
    assert(won == 0);
    // Must NOT have fabricated Stage 1..4 clear milestones!
    assert((s.mile_mask & ((1u << 1) | (1u << 2) | (1u << 3) | (1u << 4))) == 0u);
    printf("[test 3] PASSED! (sizeof(SlState)=%zu B, sizeof(SlSchool)=%zu B)\n",
        sizeof(SlState), sizeof(SlSchool));
}

static void test_safe_no_milestones_multistage(void) {
    printf("[test 4] Safe branch on S=6 (readiness ON & OFF) produces zero milestones...\n");
    for (int gate = 0; gate <= 1; gate++) {
        SlCfg c = make_base_cfg();
        c.pool_readiness_gate = gate;
        SlState s;
        uint32_t rng = 321;
        obs_t obs[OBS_SIZE];
        unsigned char mask[SL_ACTS];
        sl_fresh_state(&c, &s, &rng);
        sl_pack_obs(&c, &s, obs, mask);
        int done = 0, won = 0, sc = 0;
        float r = 0.0f, tot = 0.0f;
        uint32_t fm = 0;
        while (!done) {
            int u = (s.haz_cue >= 0) ? s.haz_cue : 0;
            sl_step_state(&c, &s, u, &done, &won, &r, &sc, &fm);
            tot += r;
            assert(fm == 0u);
            if (!done) {
                sl_pack_obs(&c, &s, obs, mask);
            }
        }
        assert(!won && s.branch == 0 && s.stage == 5 && s.mile_mask == 0u);
        assert(s.stages_seen == 1u && s.last_ready_stage == 0);
        assert(tot > 50.0f); // 50 + corridor dodge rewards
    }
    printf("[test 4] PASSED!\n");
}

static void test_traj_compression(void) {
    printf("[test 5] Trajectory log-spaced compression...\n");
    Env env;
    SlTraj tr;
    memset(&env, 0, sizeof(env));
    memset(&tr, 0, sizeof(tr));
    for (int t = 0; t < 40; t++) {
        SlState s;
        memset(&s, 0, sizeof(s));
        s.t = (int16_t)(t * 8);
        sl_traj_push(&env, &tr, &s);
    }
    assert(env.traj_len == SL_TRAJ_SNAPS);
    assert(tr.t[0] == 0 && tr.t[SL_TRAJ_SNAPS - 1] == 39 * 8);
    for (int i = 1; i < SL_TRAJ_SNAPS; i++) {
        assert(tr.t[i] > tr.t[i - 1]);
    }
    printf("[test 5] PASSED!\n");
}

int main(void) {
    test_needle_hold();
    test_investment_ladder_and_anti_farm();
    test_gate2_gate3_memory_and_shortcut();
    test_safe_no_milestones_multistage();
    test_traj_compression();
    printf("ALL STRATEGY_LOCK_V2 CPU CORE TESTS PASSED!\n");
    return 0;
}
