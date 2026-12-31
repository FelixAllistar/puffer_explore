// Unit & integration test for Craftax Mode 2 R25 School port in puffer_nethack.
// Tests:
//  1) Real PufferHack ph_ckpt capture/restore across multi_role=1 envs (high-water marks,
//     accepted school_floors_bits/school_special_seen/school_stages_seen, P1.1 scout ledger,
//     P1.4 full wrapper state, identity fidelity).
//  2) Log-spaced trajectory ring compression (NH_TRAJ_SNAPS=12) + refcount zero-leak teardown.
//  3) Predecessor chain capture, eviction, backstep (>=50% at n>=8), fwdstep (<15% at n>=16),
//     ABA version guard, and reserved frontier slot rotation.
//  4) Categorical one-hot failure-mass routing, uniform Mode 2 bucket CDF, and cosine anneal to 0.0.
//  5) R25 branch-aware 32 stages (incl. ascending Sokoban), readiness gate (XL1 Archaeologist D5
//     rejected vs XL3 accepted), tactical-readiness 32-bucket key, single-rarest milestone picker,
//     and jump-quarantine practice-win suppression.

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../ocean/nethack/nethack.h"

static void setup_env_buffers(Nethack* env) {
    env->agents[0].observations = (obs_t*)calloc(NETHACK_OBS_SIZE, 1);
    env->agents[0].actions = (float*)calloc(NUM_ATNS, sizeof(float));
    env->agents[0].rewards = (float*)calloc(1, sizeof(float));
    env->agents[0].terminals = (float*)calloc(1, sizeof(float));
    env->agents[0].action_mask = (unsigned char*)calloc(
        NETHACK_NUM_ACTIONS + 12 * NETHACK_INV_SLOTS + NETHACK_DIR_HEADS * NETHACK_NUM_DIRS + NETHACK_SPELL_SLOTS, 1);
}

static void free_env_buffers(Nethack* env) {
    free(env->agents[0].observations);
    free(env->agents[0].actions);
    free(env->agents[0].rewards);
    free(env->agents[0].terminals);
    free(env->agents[0].action_mask);
}

static void make_school_kwargs(Dict* kw, double share, double a_start, double a_end) {
    memset(kw, 0, sizeof(*kw));
    kw->name = strdup("env");
    dict_set(kw, "gold_coef", 0.0);
    dict_set(kw, "score_coef", 0.0);
    dict_set(kw, "exp_coef", 0.04);
    dict_set(kw, "descent_coef", 0.35);
    dict_set(kw, "floor_coef", 0.15);
    dict_set(kw, "scout_coef", 0.005);
    dict_set(kw, "xp_coef", 0.75);
    dict_set(kw, "death_penalty", -0.5);
    dict_set(kw, "mask_search20", 0.0);
    dict_set(kw, "mask_run", 0.0);
    dict_set(kw, "multi_role", 1.0);
    dict_set(kw, "role_valkyrie", 0.0);
    dict_set(kw, "ac_coef", 0.06);
    dict_set(kw, "special_coef", 0.30);
    dict_set(kw, "pool", 1.0);
    dict_set(kw, "pool_share", share);
    dict_set(kw, "pool_max_steps", 0.0);
    dict_set(kw, "pool_period", 16.0);
    dict_set(kw, "pool_burst", 0.0);
    dict_set(kw, "pool_burst_adaptive", 0.0);
    dict_set(kw, "pool_continue_floors", 1.0);
    dict_set(kw, "pool_line_floor", 0.0);
    dict_set(kw, "pool_line_start_min", 0.20);
    dict_set(kw, "pool_refresh_steps", 1024.0);
    dict_set(kw, "pool_anneal_start", a_start);
    dict_set(kw, "pool_anneal_end", a_end);
    dict_set(kw, "min_pool_share_ratio", 0.0);
    dict_set(kw, "pool_reseed_prob", 0.5);
}

static void test_cross_role_ckpt_and_mode2_logic(void) {
    printf("[test 1] cross-role ph_ckpt + Mode 2 R25 chains + cosine anneal...\n");
    Dict vk = {0}, ek = {0};
    vk.name = strdup("vec");
    dict_set(&vk, "total_agents", 16);
    dict_set(&vk, "num_buffers", 2);
    make_school_kwargs(&ek, 0.25, 0.50, 0.90);

    int num_envs = 0, starts[2] = {0}, counts[2] = {0};
    Env* envs = my_vec_init(&num_envs, starts, counts, &vk, &ek);
    assert(num_envs == 16 && starts[0] == 0 && counts[0] == 8 && starts[1] == 8 && counts[1] == 8);
    assert(g_nh != NULL && g_nh->buffers == 2 && g_nh->owners == 16);
    assert(fabs(g_nh->target - 0.25) < 1e-6);

    for (int i = 0; i < num_envs; i++) {
        setup_env_buffers(&envs[i]);
        nethack_sync_buffers(&envs[i]);
        nethack_do_reset(&envs[i]);
        assert(!envs[i].in_practice); // archive empty -> normal games only
        assert(envs[i].traj_len == 1); // origin snapshot pushed!
    }

    // 1) Test cross-env snapshot restore under multi_role=1 + P1.1 scout + P1.4 wrapper + R25 ledger
    Env* src = &envs[0];
    src->stats.max_depth = 7;
    src->stats.max_xp = 5;
    src->stats.min_ac = 1;
    src->stats.floors = 3;
    src->special_seen = 8; // Mines
    src->school_floors_bits[NH_DNUM_MAIN] = (1ULL << 0) | (1ULL << 6); // Main D1 & D7
    src->school_floors_bits[NH_DNUM_MINES] = (1ULL << 3); // Mines 4
    src->school_floors = 3;
    src->school_special_seen = 8;
    src->school_stages_seen = (1u << 0) | (1u << 6) | (1u << 15);
    src->last_ready_stage = 15; // M3-4
    src->stats.buys = 2;
    src->engid_tested = 5ULL;
    src->cant_hold = 1;
    src->cant_hold_t = 42;
    src->prev_action = NETHACK_ACT_ZAP;
    src->prev_dir = 3;
    src->enh_ready = 1;
    int oc_cell = 0;
    long hcell = src->blstats[NLE_BL_Y] * NH_COLS + src->blstats[NLE_BL_X];
    for (int c = 0; c < NH_GRID; c++) {
        if (src->glyphs[c] >= 0 && src->glyphs[c] < NETHACK_GLYPH_BODY_OFF && c != hcell) {
            oc_cell = c;
            break;
        }
    }
    src->obj_mem[oc_cell] = 77;
    src->terr_floor = src->prev_floor;
    src->zt_n = 1;
    src->zt_verb[0] = NETHACK_ACT_KICK;
    src->zt_slot[0] = 0;
    src->zt_dir[0] = 2;
    src->zt_cnt[0] = 1;
    src->zt_x = 10; src->zt_y = 5; src->zt_d = 2; src->zt_t = 99;
    // Mark tiles on TWO different floors to test P1.1 cross-floor scout double-pay prevention
    assert(nethack_tile_claim(src, 0, 1, 10, 5) == 1.0f);
    assert(nethack_tile_claim(src, 2, 3, 22, 8) == 1.0f);
    assert(nethack_tile_claim(src, 2, 3, 22, 8) == 0.0f);
    src->milestones_mask = nh_milestones_mask(src, 0);
    // R25: bit 5 is Main D7 (school_floors_bits[0] >> 1), bit 24 is Mines 4, bit 51 is Mines special
    assert(src->milestones_mask & (1ULL << 5));
    assert(!(src->milestones_mask & (1ULL << 4))); // Main D6 was NOT visited -> MUST be 0!
    assert(src->milestones_mask & (1ULL << 24)); // Mines 4
    assert(src->milestones_mask & (1ULL << 32)); // XL5 -> bit 29+3
    assert(src->milestones_mask & (1ULL << 44)); // AC<=2 -> bit 43+1
    assert(src->milestones_mask & (1ULL << 51)); // Mines
    assert(src->milestones_mask & (1ULL << 59)); // buys>=1

    src->paid.floors[2] = 2; src->paid.solved = 8;
    NhSnap* s = nh_capture(src);
    assert(s != NULL && s->len > 50000 && s->refs == 1);
    int src_role = src->role_idx, src_race = src->race_idx;

    // Publish bucket + arrival so stage 0 and stage 13 (M1) populate
    nh_bucket_publish(g_nh, 0, 5, nh_snap_retain(s));
    nh_arr_publish(g_nh, 13, nh_snap_retain(s));
    nh_snap_release(s);

    // 2) Test trajectory ring compression past NH_TRAJ_SNAPS=12
    Env* tr = &envs[1];
    tr->milestones_mask = 0;
    for (int step = 1; step <= 25; step++) {
        tr->ep_decisions = (uint64_t)(step * 16);
        nh_traj_push_ex(tr, NULL, 0);
    }
    assert(tr->traj_len == NH_TRAJ_SNAPS);
    assert(tr->traj_ref[0].t == 0); // origin preserved
    assert(tr->traj_ref[NH_TRAJ_SNAPS - 1].t == 25 * 16); // latest preserved
    for (int k = 1; k < NH_TRAJ_SNAPS; k++) {
        assert(tr->traj_ref[k].t > tr->traj_ref[k - 1].t); // strictly increasing
    }

    // 3) Test predecessor chain recording + frontier + backstep + fwdstep
    g_nh->normal_eps_seen = 64;
    tr->ep_decisions = 26 * 16;
    nh_pred_record(g_nh, tr, 51, 0); // Mines milestone on stage 0
    assert(g_nh->pred_n == 1 && g_nh->pred_count[0] == 1);
    NhPredChain* ch = &g_nh->pred[0];
    assert(ch->used && ch->target_mile == 51 && ch->len == NH_TRAJ_SNAPS && ch->cur_idx == NH_TRAJ_SNAPS - 1);

    // Record failure mass on stage 0 so slots target stage 0
    pthread_mutex_lock(&g_nh->lock);
    nh_observe(&g_nh->live, 0, 1u << 0, 0);
    nh_rebuild_cdf(g_nh);
    pthread_mutex_unlock(&g_nh->lock);

    // Claim practice slot on envs[2] (buffer 0 has 8 envs * 0.25 = K=2 slots!)
    // Since K=2 > 1 and pred_n == 1, frontier slot should claim pred[0]!
    nethack_do_reset(&envs[2]);
    assert(envs[2].in_practice == 1);
    assert(envs[2].pool_frontier == 1);
    assert(envs[2].pool_pred == 0);
    assert(envs[2].pool_target_mile == 51);
    assert(g_nh->slots[0].active == 1 && g_nh->slots[0].frontier == 1);

    // Claim second slot in buffer 0 -> hits bucket/pred on stage 0
    nethack_do_reset(&envs[3]);
    assert(envs[3].in_practice == 1 && g_nh->slots[0].active == 2);

    // Third claim in buffer 0 MUST be denied (K=2 cap reached -> normal game!)
    nethack_do_reset(&envs[4]);
    assert(envs[4].in_practice == 0 && g_nh->slots[0].active == 2);

    // Verify cross-role identity & R25 accepted ledger restored from src snapshot via stage 13 (M1) arrival:
    pthread_mutex_lock(&g_nh->lock);
    for (int k = 0; k < 500; k++) nh_observe(&g_nh->live, 13, (1u << 0) | (1u << 13), 0);
    nh_rebuild_cdf(g_nh);
    pthread_mutex_unlock(&g_nh->lock);
    // Reserve buffer 1 slot 0 (frontier grabs pred[0]), slot 1 grabs stage 13 arrival (src snap!)
    nethack_do_reset(&envs[8]);
    nethack_do_reset(&envs[9]);
    assert(envs[9].in_practice == 1 && envs[9].pool_pred == -1);
    assert(envs[9].role_idx == src_role && envs[9].race_idx == src_race);
    assert(envs[9].stats.max_depth == 7 && envs[9].stats.max_xp == 5 && envs[9].stats.min_ac == 1);
    assert(envs[9].stats.floors == 3 && envs[9].special_seen == 8 && envs[9].stats.buys == 2);
    // R25 accepted school ledger restored verbatim!
    assert(envs[9].school_floors == 3 && envs[9].school_special_seen == 8);
    assert(envs[9].school_floors_bits[NH_DNUM_MAIN] == ((1ULL << 0) | (1ULL << 6)));
    assert(envs[9].school_floors_bits[NH_DNUM_MINES] == (1ULL << 3));
    assert(envs[9].school_stages_seen == ((1u << 0) | (1u << 6) | (1u << 15)));
    assert(envs[9].last_ready_stage == 15);
    assert(envs[9].school_quarantined == 0);
    // P1.1: cross-floor scout reclaim MUST return 0.0f on BOTH floors!
    assert(nethack_tile_claim(&envs[9], 0, 1, 10, 5) == 0.0f);
    assert(nethack_tile_claim(&envs[9], 2, 3, 22, 8) == 0.0f);
    // Fresh unseen tile still pays 1.0f!
    assert(nethack_tile_claim(&envs[9], 2, 3, 23, 8) == 1.0f);
    // P1.4: wrapper decision/mask/object memory state MUST match exactly!
    assert(envs[9].engid_tested == 5ULL);
    assert(envs[9].cant_hold == 1 && envs[9].cant_hold_t == 42);
    assert(envs[9].prev_action == NETHACK_ACT_ZAP && envs[9].prev_dir == 3 && envs[9].enh_ready == 1);
    assert(envs[9].obj_mem[oc_cell] == 77 && envs[9].terr_floor == src->prev_floor);
    assert(envs[9].zt_n == 1 && envs[9].zt_verb[0] == NETHACK_ACT_KICK && envs[9].zt_t == 99);

    // 4) Test backstep (>=50% at n>=8) & fwdstep (<15% at n>=16) + ABA version guard
    uint64_t ver0 = ch->version;
    int cur0 = ch->cur_idx;
    pthread_mutex_lock(&g_nh->lock);
    ch->rep_n = 8;
    ch->rep_w = 4; // 50% -> backstep!
    pthread_mutex_unlock(&g_nh->lock);
    nh_refresh(g_nh);
    assert(ch->cur_idx == cur0 - 1 && ch->version == ver0 + 1 && ch->rep_n == 0);
    assert(g_nh->pred_backsteps == 1);

    // Stale outcome from envs[2] (old version ver0) MUST NOT credit ch->rep_n!
    envs[2].milestones_mask |= (1ULL << 51);
    nh_pool_after_step(&envs[2], 1, 0);
    assert(ch->rep_n == 0 && ch->rep_w == 0); // ABA guard worked!

    // Forward step (<15% at n>=16)
    pthread_mutex_lock(&g_nh->lock);
    ch->rep_n = 16;
    ch->rep_w = 1; // 6.25% < 15% -> fwdstep!
    pthread_mutex_unlock(&g_nh->lock);
    nh_refresh(g_nh);
    assert(ch->cur_idx == cur0 && g_nh->pred_fwdsteps == 1);

    // 5) Test jump-quarantine suppresses practice win on envs[9] (arrival practice)
    uint32_t lw_before = g_nh->line_win[envs[9].pool_stage0];
    uint32_t la_before = g_nh->line_att[envs[9].pool_stage0];
    envs[9].school_quarantined = 1;
    envs[9].school_floors++; // even if floors somehow bumped, quarantine blocks win credit!
    int end_q = nh_pool_after_step(&envs[9], 1, 0);
    assert(end_q == 1 && envs[9].in_practice == 0);
    assert(g_nh->line_att[envs[9].pool_stage0] == la_before + 1);
    assert(g_nh->line_win[envs[9].pool_stage0] == lw_before); // win suppressed!

    Env* e = &envs[9];
    assert(e->paid.floors[2] == 2 && e->paid.solved == 8);
    e->floor_coef=.3; e->descent_coef=.1; e->special_coef=.5;
    e->xp_coef=e->exp_coef=e->ac_coef=e->gold_coef=e->score_coef=e->scout_coef=0;
    e->ctx->soko_fills=e->ctx->soko_solved=0;
#define CHECK(dn,dl,d,x,r) do { e->blstats[NLE_BL_DNUM]=dn; e->blstats[NLE_BL_DLEVEL]=dl; e->blstats[NLE_BL_DEPTH]=d; e->blstats[NLE_BL_XP]=x; assert(fabs(nethack_reward(e)-(r))<1e-5); } while(0)
    CHECK(0,2,2,1,.4); CHECK(0,29,29,1,0); CHECK(0,5,5,2,0);
    CHECK(0,5,5,3,.4); CHECK(0,5,5,3,0); CHECK(0,4,4,3,.3);
    CHECK(2,1,4,3,0); CHECK(2,2,5,3,0); CHECK(2,5,8,4,.5);
    CHECK(4,4,7,3,0); CHECK(4,3,6,3,.5); CHECK(4,3,6,3,0);
    e->ctx->soko_fills=1; e->ctx->soko_solved=7; CHECK(4,3,6,3,2.15);
    e->ctx->soko_fills=0; CHECK(4,3,6,3,0);
    e->exp_coef=.003; e->prev_exp=100; e->blstats[NLE_BL_EXP]=50; CHECK(4,3,6,3,0);
    e->blstats[NLE_BL_EXP]=100; CHECK(4,3,6,3,0);
    e->blstats[NLE_BL_EXP]=10000; CHECK(4,3,6,3,.66); CHECK(4,3,6,3,0);
#undef CHECK
    // 6) Test cosine anneal to 0.0 over [0.50 -> 0.90]
    nh_set_train_progress(0.49);
    assert(fabs(g_nh->target - 0.25) < 1e-5);
    nh_set_train_progress(0.70); // midpoint -> cos(pi/2)=0 -> mult=0.5 -> target=0.125
    assert(fabs(g_nh->target - 0.125) < 1e-4);
    nh_set_train_progress(0.90); // end -> target=0.0 -> K=0 & anneal finished!
    assert(fabs(g_nh->target) < 1e-6);
    assert(nh_capacity(g_nh, &g_nh->slots[0]) == 0);
    assert(nh_anneal_finished(g_nh) == 1);

    // P1.2: pool_max_steps drains active practice cleanly without poisoning pred stats
    envs[8].pool_limit = 2;
    envs[8].pool_steps = 1;
    uint64_t rn_before = g_nh->pred[0].rep_n;
    int end_to = nh_pool_after_step(&envs[8], 0, 0);
    assert(end_to == 1 && envs[8].in_practice == 0);
    assert(g_nh->pred[0].rep_n == rn_before); // timeout censor neutral for pred chain

    // Release remaining active practice episodes and verify K=0 admits zero new practice & skips traj capture
    nh_pool_release(&envs[3]);
    nethack_do_reset(&envs[3]);
    assert(envs[3].in_practice == 0);
    assert(envs[3].traj_len == 0); // P1.2: no snapshot capture after anneal finished!

    // Clean teardown asserts zero active slots and frees g_nh completely
    for (int i = 0; i < num_envs; i++) {
        puf_close(&envs[i]);
        free_env_buffers(&envs[i]);
    }
    free(envs);
    assert(g_nh == NULL);
    dict_clear(&vk);
    dict_clear(&ek);
    printf("[test 1] PASSED!\n");
}

static void test_auto_fade_negative_share(void) {
    printf("[test 2] auto-fade pool_share=-1.0 + cosine anneal...\n");
    Dict vk = {0}, ek = {0};
    vk.name = strdup("vec");
    dict_set(&vk, "total_agents", 12);
    dict_set(&vk, "num_buffers", 1);
    make_school_kwargs(&ek, -1.0, 0.60, 1.00);

    int num_envs = 0, starts[1] = {0}, counts[1] = {0};
    Env* envs = my_vec_init(&num_envs, starts, counts, &vk, &ek);
    for (int i = 0; i < num_envs; i++) {
        setup_env_buffers(&envs[i]);
        nethack_sync_buffers(&envs[i]);
        nethack_do_reset(&envs[i]);
    }
    NhSnap* s = nh_capture(&envs[0]);
    nh_bucket_publish(g_nh, 0, 0, s);
    pthread_mutex_lock(&g_nh->lock);
    nh_observe(&g_nh->live, 0, 1u << 0, 0); // M = 1.0 -> base = 1/3
    nh_rebuild_cdf(g_nh);
    pthread_mutex_unlock(&g_nh->lock);
    assert(fabs(g_nh->target - 1.0 / 3.0) < 1e-4);
    assert(nh_capacity(g_nh, &g_nh->slots[0]) == 4);

    nh_set_train_progress(0.80); // midpoint -> 1/6
    assert(fabs(g_nh->target - 1.0 / 6.0) < 1e-4);
    nh_set_train_progress(1.00); // annealed to 0
    assert(fabs(g_nh->target) < 1e-6);

    for (int i = 0; i < num_envs; i++) {
        puf_close(&envs[i]);
        free_env_buffers(&envs[i]);
    }
    free(envs);
    assert(g_nh == NULL);
    dict_clear(&vk);
    dict_clear(&ek);
    printf("[test 2] PASSED!\n");
}

static void test_r25_branch_stages_readiness_and_rarest_picker(void) {
    printf("[test 3] R25 branch stages + readiness gate + tactical bucket + rarest picker...\n");

    // 1) Branch-aware 32-stage mapping
    assert(nh_sch_stage_of(NH_DNUM_MAIN, 1) == 0 && strcmp(nh_stage_name(0), "D1") == 0);
    assert(nh_sch_stage_of(NH_DNUM_MAIN, 8) == 7 && strcmp(nh_stage_name(7), "D8") == 0);
    assert(nh_sch_stage_of(NH_DNUM_MAIN, 9) == 8 && nh_sch_stage_of(NH_DNUM_MAIN, 11) == 8);
    assert(nh_sch_stage_of(NH_DNUM_MAIN, 12) == 9 && nh_sch_stage_of(NH_DNUM_MAIN, 15) == 9);
    assert(nh_sch_stage_of(NH_DNUM_MAIN, 16) == 10 && nh_sch_stage_of(NH_DNUM_MAIN, 20) == 10);
    assert(nh_sch_stage_of(NH_DNUM_MAIN, 21) == 11 && nh_sch_stage_of(NH_DNUM_MAIN, 24) == 11);
    assert(nh_sch_stage_of(NH_DNUM_MAIN, 25) == 12 && nh_sch_stage_of(NH_DNUM_MAIN, 32) == 12);

    assert(nh_sch_stage_of(NH_DNUM_MINES, 1) == 13 && strcmp(nh_stage_name(13), "M1") == 0);
    assert(nh_sch_stage_of(NH_DNUM_MINES, 2) == 14 && strcmp(nh_stage_name(14), "M2") == 0);
    assert(nh_sch_stage_of(NH_DNUM_MINES, 3) == 15 && nh_sch_stage_of(NH_DNUM_MINES, 4) == 15);
    assert(nh_sch_stage_of(NH_DNUM_MINES, 5) == 16 && nh_sch_stage_of(NH_DNUM_MINES, 8) == 16);

    // Sokoban enters at dlevel 4 and ascends to dlevel 1!
    assert(nh_sch_stage_of(NH_DNUM_SOKOBAN, 4) == 17 && strcmp(nh_stage_name(17), "S1") == 0);
    assert(nh_sch_stage_of(NH_DNUM_SOKOBAN, 3) == 18 && strcmp(nh_stage_name(18), "S2") == 0);
    assert(nh_sch_stage_of(NH_DNUM_SOKOBAN, 2) == 19 && strcmp(nh_stage_name(19), "S3") == 0);
    assert(nh_sch_stage_of(NH_DNUM_SOKOBAN, 1) == 20 && strcmp(nh_stage_name(20), "S4") == 0);

    assert(nh_sch_stage_of(NH_DNUM_QUEST, 1) == 21 && nh_sch_stage_of(NH_DNUM_QUEST, 3) == 22);
    assert(nh_sch_stage_of(NH_DNUM_QUEST, 5) == 23);
    assert(nh_sch_stage_of(NH_DNUM_GEHENNOM, 1) == 24 && nh_sch_stage_of(NH_DNUM_GEHENNOM, 16) == 27);
    assert(nh_sch_stage_of(NH_DNUM_LUDIOS, 1) == 28);
    assert(nh_sch_stage_of(NH_DNUM_VLAD, 1) == 29);
    assert(nh_sch_stage_of(NH_DNUM_PLANES, 1) == 30);

    // 2) Readiness gate: XL >= min(12, 1 + (depth - 1) / 2)
    assert(nh_school_ready(1, 1) == 1);
    assert(nh_school_ready(2, 1) == 1);
    assert(nh_school_ready(3, 1) == 0); // XL1 cannot claim D3+
    assert(nh_school_ready(3, 2) == 1);
    assert(nh_school_ready(5, 1) == 0); // XL1 Archaeologist digging to D5 BLOCKED!
    assert(nh_school_ready(5, 2) == 0);
    assert(nh_school_ready(5, 3) == 1); // XL3 hero on D5 ACCEPTED!
    assert(nh_school_ready(10, 4) == 0 && nh_school_ready(10, 5) == 1);
    assert(nh_school_ready(11, 5) == 0 && nh_school_ready(11, 6) == 1);
    assert(nh_school_ready(23, 11) == 0 && nh_school_ready(23, 12) == 1);
    assert(nh_school_ready(40, 12) == 1); // cap at XL 12

    // 3) Tactical-readiness 32-bucket key
    assert(nh_sch_bucket_of(0, 1, 20, 10, NETHACK_HUNGER_WEAK, 1) == 0);
    assert(nh_sch_bucket_of(32, 15, 20, 10, NETHACK_HUNGER_WEAK - 1, 1) == ((1 << 3) | (1 << 2) | (1 << 1) | 0));
    assert(nh_sch_bucket_of(512, 20, 20, 0, 0, 8) == 31);

    // 4) Single rarest newly unlocked milestone picker (Ascension always wins!)
    memset(g_nh_mile_ema_q, 0, sizeof(g_nh_mile_ema_q));
    g_nh_mile_ema_q[3] = 500000;
    g_nh_mile_ema_q[24] = 12000;
    g_nh_mile_ema_q[51] = 80000;
    assert(nh_pick_rarest_milestone((1ULL << 3) | (1ULL << 24) | (1ULL << 51)) == 24);
    assert(nh_pick_rarest_milestone((1ULL << 24) | (1ULL << NH_MILE_ASCENDED)) == NH_MILE_ASCENDED);
    assert(nh_pick_rarest_milestone(0ULL) == -1);

    // 5) Categorical failure-mass routing does NOT invent intermediate Main stages!
    NhRates r;
    memset(&r, 0, sizeof(r));
    uint32_t vis = (1u << 0) | (1u << 1) | (1u << 17); // D1, D2, S1 (no D9..D25, no M1..M5!)
    nh_observe(&r, 17, vis, 0);
    assert(fabs(r.reach[0] - 1.0) < 1e-9 && fabs(r.reach[17] - 1.0) < 1e-9);
    assert(fabs(r.reach[8]) < 1e-9 && fabs(r.reach[13]) < 1e-9); // non-visited stages stay 0!
    assert(fabs(r.mass[17] - 1.0) < 1e-9 && fabs(r.mass[0]) < 1e-9);
    printf("[test 3] PASSED!\n");
}

int main(void) {
    test_cross_role_ckpt_and_mode2_logic();
    test_auto_fade_negative_share();
    test_r25_branch_stages_readiness_and_rarest_picker();
    printf("ALL NETHACK MODE 2 R25 SCHOOL TESTS PASSED!\n");
    return 0;
}
