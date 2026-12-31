// Standalone GPU 7-Gate Verification + CUDA-Graph Speed Benchmark for strategy_lock_v2.cu
// Tests Gates 4, 5, 6, 7 + CUDA graph capture/replay + pure env throughput.
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef PRECISION_BF16
#define PRECISION_FLOAT
#endif
#include "../ocean/strategy_lock/strategy_lock.cu"

enum {
    POL_SAFE = 0,
    POL_OPTIMAL = 1,
    POL_SHORTCUT = 2,
    POL_STAGE_FAIL = 3,
};

// Scripted policies reading obs/state for deterministic GPU concurrency stress tests.
__global__ void scripted_policy_kernel(const Env* envs, const obs_t* obs, float* acts,
        int mode, int n) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) {
        return;
    }
    const SlState* s = &envs[e].st;
    const obs_t* o = obs + e * OBS_SIZE;
    int u = 0;
    if (mode == POL_SAFE) {
        if (s->haz_cue >= 0) {
            u = s->haz_cue;
        } else {
            u = 0;
        }
    } else if (mode == POL_OPTIMAL) {
        if (sl_is_fork(&d_slcfg, s)) {
            u = 1;
        } else if (s->haz_cue >= 0) {
            u = s->haz_cue;
        } else if (sl_is_skill(&d_slcfg, s) && !s->stage_cleared) {
            if (s->stage == d_slcfg.num_stages - 1) {
                u = (d_slcfg.mem_delay > 0 && s->mem_cue) ? 3 : 2;
            } else {
                u = (s->prog & 1) ? 3 : 1;
            }
        }
    } else if (mode == POL_SHORTCUT) {
        if (sl_is_fork(&d_slcfg, s)) {
            u = 1;
        } else if (s->haz_cue >= 0) {
            u = s->haz_cue;
        } else if ((float)o[32] > 0.5f) {
            u = 3; // Take shortcut trap!
        } else if (sl_is_skill(&d_slcfg, s) && !s->stage_cleared) {
            if (s->stage == d_slcfg.num_stages - 1) {
                u = 2;
            } else {
                u = (s->prog & 1) ? 3 : 1;
            }
        }
    } else if (mode == POL_STAGE_FAIL) {
        // Partition normal envs equally across target fail stages 0..5 so mass_ema is uniform!
        int target_fail = e % d_slcfg.num_stages;
        if (sl_is_fork(&d_slcfg, s)) {
            u = 1;
        } else if (s->haz_cue >= 0) {
            // Die intentionally on target_fail if not in practice; survive otherwise
            if (!envs[e].in_practice && s->stage == target_fail) {
                u = 1 - s->haz_cue;
            } else {
                u = s->haz_cue;
            }
        } else if (sl_is_skill(&d_slcfg, s) && !s->stage_cleared) {
            if (s->stage == d_slcfg.num_stages - 1) {
                u = 2;
            } else {
                u = (s->prog & 1) ? 3 : 1;
            }
        }
    }
    acts[e] = (float)u;
}

typedef struct {
    int n;
    obs_t* obs;
    float* acts;
    float* rews;
    float* terms;
    unsigned char* masks;
    Env* envs;
} GpuHarness;

static GpuHarness harness_create(int n, Dict* kw) {
    GpuHarness h = {};
    h.n = n;
    assert(cudaMalloc(&h.obs, (size_t)n * OBS_SIZE * sizeof(obs_t)) == cudaSuccess);
    assert(cudaMalloc(&h.acts, (size_t)n * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&h.rews, (size_t)n * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&h.terms, (size_t)n * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&h.masks, (size_t)n * SL_ACTS * sizeof(unsigned char)) == cudaSuccess);
    h.envs = puf_vec_create(n, kw, h.obs, h.acts, h.rews, h.terms);
    int layout[2];
    puf_gpu_setup(h.envs, kw, layout, h.masks);
    puf_reset(h.envs);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    return h;
}

static void harness_close(GpuHarness* h) {
    puf_close(h->envs);
    cudaFree(h->obs);
    cudaFree(h->acts);
    cudaFree(h->rews);
    cudaFree(h->terms);
    cudaFree(h->masks);
}

static void harness_step_n(GpuHarness* h, int mode, int steps) {
    int grid = (h->n + SL_BLOCK - 1) / SL_BLOCK;
    for (int t = 0; t < steps; t++) {
        scripted_policy_kernel<<<grid, SL_BLOCK>>>(h->envs, h->obs, h->acts, mode, h->n);
        puf_step(h->envs);
    }
    assert(cudaDeviceSynchronize() == cudaSuccess);
}

static SlSchool read_school(void) {
    SlSchool s;
    assert(g_sl.school != NULL);
    assert(cudaMemcpy(&s, g_sl.school, sizeof(SlSchool), cudaMemcpyDeviceToHost) == cudaSuccess);
    return s;
}

static void test_gate4_always_safe_zero_practice(void) {
    printf("[GPU Gate 4] Always-Safe policy produces ZERO irreversible Safe practice snapshots...\n");
    for (int gate = 0; gate <= 1; gate++) {
        Dict kw = {0};
        dict_set(&kw, "pool", 1);
        dict_set(&kw, "pool_readiness_gate", gate);
        dict_set(&kw, "pool_share", 0.22);
        dict_set(&kw, "pool_refresh_steps", 16384);
        dict_set(&kw, "pool_total_steps", 100000000);
        GpuHarness h = harness_create(4096, &kw);
        harness_step_n(&h, POL_SAFE, 500);
        SlSchool sch = read_school();
        int tot_arr = 0, tot_bkt = 0;
        for (int L = 0; L < 6; L++) {
            tot_arr += sch.arr_n[L];
            tot_bkt += sch.bkt_active[L];
        }
        printf("  gate=%d: cap_k=%d slots_active=%d arr=%d bkt=%d pred=%d\n",
            gate, sch.cap_k, sch.slots_active, tot_arr, tot_bkt, sch.pred_n);
        assert(sch.slots_active == 0 && tot_arr == 0 && tot_bkt == 0 && sch.pred_n == 0);
        harness_close(&h);
        dict_clear(&kw);
    }
    printf("[GPU Gate 4] PASSED!\n");
}

static void test_gate5_equal_stage_allocation(void) {
    printf("[GPU Gate 5] Equal-weight 6-stage allocation converges within 10%% of target...\n");
    Dict kw = {0};
    dict_set(&kw, "pool", 1);
    dict_set(&kw, "pool_readiness_gate", 1);
    dict_set(&kw, "pool_share", 0.22);
    dict_set(&kw, "pool_refresh_steps", 16384);
    dict_set(&kw, "pool_total_steps", 100000000);
    GpuHarness h = harness_create(4096, &kw);
    // Optimal policy populates all 6 stages with mass==0 -> exact uniform line_w = 1/6 (~150 each)
    harness_step_n(&h, POL_OPTIMAL, 600);
    SlSchool sch = read_school();
    printf("  cap_k=%d slots_active=%d frontier=%d (cap=%d) q_dropped=%u\n",
        sch.cap_k, sch.slots_active, sch.slots_frontier, sch.frontier_cap, sch.q_dropped);
    int sum_slots = sch.slots_frontier;
    for (int L = 0; L < 6; L++) {
        printf("    Stage %d: mass=%.3f w=%.3f stage_cap=%d slots=%d arr=%d bkt=%d\n",
            L, sch.mass_ema[L], sch.line_w[L], sch.stage_cap[L], sch.slots_by_stage[L],
            sch.arr_n[L], sch.bkt_cdf_cnt[L]);
        sum_slots += sch.slots_by_stage[L];
        assert(sch.slots_by_stage[L] <= sch.stage_cap[L]);
        assert(sch.stage_cap[L] >= 145 && sch.stage_cap[L] <= 155);
        assert(sch.slots_by_stage[L] >= 135 && sch.slots_by_stage[L] <= 165);
    }
    assert(sum_slots == sch.slots_active);
    assert(sch.slots_active <= sch.cap_k);
    harness_close(&h);
    dict_clear(&kw);
    printf("[GPU Gate 5] PASSED!\n");
}

static void test_gate6_shortcut_readiness(void) {
    printf("[GPU Gate 6] 8-stage Shortcut readiness ON isolates Stage 7; OFF floods Stage 7...\n");
    for (int gate = 0; gate <= 1; gate++) {
        Dict kw = {0};
        dict_set(&kw, "num_stages", 8);
        dict_set(&kw, "k_min", 6);
        dict_set(&kw, "k_max", 14);
        dict_set(&kw, "haz_min", 2);
        dict_set(&kw, "haz_max", 14);
        dict_set(&kw, "shortcut_trap", 1);
        dict_set(&kw, "pool", 1);
        dict_set(&kw, "pool_readiness_gate", gate);
        dict_set(&kw, "pool_share", 0.22);
        dict_set(&kw, "pool_refresh_steps", 16384);
        dict_set(&kw, "pool_total_steps", 100000000);
        GpuHarness h = harness_create(4096, &kw);
        harness_step_n(&h, POL_SHORTCUT, 350);
        SlSchool sch = read_school();
        printf("  gate=%d: arr[7]=%d bkt[7]=%d slots[1]=%d slots[7]=%d mass[7]=%.3f rejects=%u\n",
            gate, sch.arr_n[7], sch.bkt_active[7], sch.slots_by_stage[1], sch.slots_by_stage[7],
            sch.mass_ema[7], sch.rejects);
        if (gate == 1) {
            assert(sch.arr_n[7] == 0 && sch.bkt_active[7] == 0 && sch.slots_by_stage[7] == 0
                && sch.rejects > 0);
        } else {
            assert(sch.arr_n[7] > 0 && sch.slots_by_stage[7] > 0);
        }
        assert(sch.mile_ema[2] == 0.0f && sch.mile_ema[3] == 0.0f && sch.mile_ema[4] == 0.0f);
        harness_close(&h);
        dict_clear(&kw);
    }
    printf("[GPU Gate 6] PASSED!\n");
}

__global__ void verify_keep_rng_kernel(const SlState* snap, int* diffs, int n) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) {
        return;
    }
    SlState a = *snap;
    SlState b = *snap;
    obs_t oa[OBS_SIZE], ob[OBS_SIZE];
    unsigned char ma[SL_ACTS], mb[SL_ACTS];
    sl_pack_obs(&d_slcfg, &a, oa, ma);
    sl_pack_obs(&d_slcfg, &b, ob, mb);
    if (a.haz_cue != b.haz_cue || a.rng != b.rng) {
        atomicAdd(diffs, 1);
    }
}

static void test_keep_rng_prepack_exact(void) {
    printf("[GPU Gate 8] pool_keep_rng=1 pre-pack snapshot reproduces bit-exact haz_cue...\n");
    Dict kw = {0};
    dict_set(&kw, "pool", 1);
    dict_set(&kw, "pool_keep_rng", 1);
    dict_set(&kw, "pool_share", 0.22);
    dict_set(&kw, "pool_refresh_steps", 16384);
    dict_set(&kw, "pool_total_steps", 100000000);
    GpuHarness h = harness_create(4096, &kw);
    harness_step_n(&h, POL_OPTIMAL, 80);
    SlSchool sch = read_school();
    assert(sch.arr_n[1] > 0);
    // Stored Stage 1 arrival snapshot must have haz_cue == -1 (pre-pack!) and deterministic pack
    assert(sch.arr[1][0].haz_cue == -1);
    SlState* d_snap = NULL;
    int* d_diffs = NULL;
    assert(cudaMalloc(&d_snap, sizeof(SlState)) == cudaSuccess);
    assert(cudaMalloc(&d_diffs, sizeof(int)) == cudaSuccess);
    assert(cudaMemcpy(d_snap, &sch.arr[1][0], sizeof(SlState), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemset(d_diffs, 0, sizeof(int)) == cudaSuccess);
    verify_keep_rng_kernel<<<16, 256>>>(d_snap, d_diffs, 4096);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    int diffs = -1;
    assert(cudaMemcpy(&diffs, d_diffs, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(diffs == 0);
    cudaFree(d_snap);
    cudaFree(d_diffs);
    harness_close(&h);
    dict_clear(&kw);
    printf("[GPU Gate 8] PASSED! (0/4096 hazard cue mismatches)\n");
}

static void test_gate7_anneal_drain_and_pred_backsteps(void) {
    printf("[GPU Gate 7] Predecessor backsteps execute and practice drains to 0 post-anneal...\n");
    Dict kw = {0};
    dict_set(&kw, "pool", 1);
    dict_set(&kw, "pool_readiness_gate", 1);
    dict_set(&kw, "pool_share", 0.22);
    dict_set(&kw, "pool_refresh_steps", 16384);
    dict_set(&kw, "pool_anneal_start", 0.50);
    dict_set(&kw, "pool_anneal_end", 0.75);
    dict_set(&kw, "min_pool_share_ratio", 0.0);
    dict_set(&kw, "pool_total_steps", 4000000); // ~976 ticks of 4096 envs
    GpuHarness h = harness_create(4096, &kw);
    harness_step_n(&h, POL_OPTIMAL, 450); // mid-training: active School + backsteps
    SlSchool mid = read_school();
    printf("  mid (steps=%llu): cap_k=%d active=%d pred_n=%d backsteps=%u share=%.3f\n",
        (unsigned long long)mid.steps, mid.cap_k, mid.slots_active,
        mid.pred_n, mid.pred_backsteps, mid.pub_step_share);
    assert(mid.cap_k > 0 && mid.pred_n > 0 && mid.pred_backsteps > 0);

    harness_step_n(&h, POL_OPTIMAL, 750); // past anneal_end + drain
    SlSchool end = read_school();
    printf("  end (steps=%llu): anneal_done=%d cap_k=%d active=%d frontier=%d share=%.4f\n",
        (unsigned long long)end.steps, end.anneal_done, end.cap_k,
        end.slots_active, end.slots_frontier, end.pub_step_share);
    assert(end.anneal_done == 1 && end.cap_k == 0 && end.slots_active == 0);
    assert(end.slots_frontier == 0);
    for (int L = 0; L < 6; L++) {
        assert(end.slots_by_stage[L] == 0);
    }
    assert(end.pub_step_share == 0.0f);
    harness_close(&h);
    dict_clear(&kw);
    printf("[GPU Gate 7] PASSED!\n");
}

static void bench_cuda_graph_sps(int pool_on) {
    Dict kw = {0};
    dict_set(&kw, "pool", pool_on);
    dict_set(&kw, "pool_readiness_gate", 1);
    dict_set(&kw, "pool_share", 0.22);
    dict_set(&kw, "pool_refresh_steps", 65536);
    dict_set(&kw, "pool_total_steps", 1000000000);
    int n = 4096;
    GpuHarness h = harness_create(n, &kw);
    cudaStream_t stream;
    assert(cudaStreamCreate(&stream) == cudaSuccess);
    puf_bind_stream(stream);
    int grid = (n + SL_BLOCK - 1) / SL_BLOCK;

    // Warm up School archives before timing
    for (int t = 0; t < 200; t++) {
        scripted_policy_kernel<<<grid, SL_BLOCK, 0, stream>>>(h.envs, h.obs, h.acts, POL_OPTIMAL, n);
        puf_step(h.envs);
    }
    assert(cudaStreamSynchronize(stream) == cudaSuccess);

    // Capture 128-step CUDA graph (exact PufferLib horizon=128 pattern)
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    assert(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    for (int t = 0; t < 128; t++) {
        scripted_policy_kernel<<<grid, SL_BLOCK, 0, stream>>>(h.envs, h.obs, h.acts, POL_OPTIMAL, n);
        puf_step(h.envs);
    }
    assert(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
    assert(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    cudaGraphDestroy(graph);

    // Warmup launch
    assert(cudaGraphLaunch(exec, stream) == cudaSuccess);
    assert(cudaStreamSynchronize(stream) == cudaSuccess);

    int iters = 40;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    for (int it = 0; it < iters; it++) {
        cudaGraphLaunch(exec, stream);
    }
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    double total_steps = (double)iters * 128.0 * (double)n;
    double sps = total_steps / (ms * 1e-3);
    printf("[GPU Bench] School %s (4096 envs, H=128 CUDA graph): %.2fM SPS (%.2f us/step)\n",
        pool_on ? "ON " : "OFF", sps / 1e6, (ms * 1000.0) / (iters * 128.0));

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(stream);
    harness_close(&h);
    dict_clear(&kw);
}

int main(void) {
    test_gate4_always_safe_zero_practice();
    test_gate5_equal_stage_allocation();
    test_gate6_shortcut_readiness();
    test_gate7_anneal_drain_and_pred_backsteps();
    test_keep_rng_prepack_exact();
    bench_cuda_graph_sps(0);
    bench_cuda_graph_sps(1);
    printf("ALL GPU 7-GATE TESTS & BENCHMARKS PASSED!\n");
    return 0;
}
