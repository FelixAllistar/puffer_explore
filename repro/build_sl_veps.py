#!/usr/bin/env python3
"""
Create an isolated /workspace/puffer_veps_build copy of /workspace/puffer_explore
with Joseph's verbatim verb_eps (uniform legal-action mixture floor) enabled on
strategy_lock, compile it as /workspace/puffer_explore/puffer_sl_veps, and keep
/workspace/puffer_explore/ source files 100% clean.
"""
import os, shutil, subprocess

SRC = "/workspace/puffer_explore"
DST = "/workspace/puffer_veps_build"
if os.path.exists(DST):
    shutil.rmtree(DST)
shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns("build", "logs", "checkpoints", "puffer_*", "*.jsonl"))

# 1. Include standalone verbatim verb_eps helpers in src/ocean.cu when PUFFER_SL_VEPS is defined
veps_helper = r'''
#ifdef PUFFER_SL_VEPS
__device__ float* d_veps_dev = NULL;
static float* g_veps_dev = NULL;
static float g_veps_base = 0;
static float g_veps_start = 0.4f;
static float g_veps_end = 1.0f;

static void sl_veps_init(Ini* ini) {
    g_veps_base = puf_ini_get(ini, "train", "verb_eps");
    g_veps_start = puf_ini_get(ini, "train", "verb_eps_anneal_start");
    g_veps_end = puf_ini_get(ini, "train", "verb_eps_anneal_end");
    if (g_veps_base > 0.0f) {
        cudaMalloc(&g_veps_dev, sizeof(float));
        cudaMemcpy(g_veps_dev, &g_veps_base, sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpyToSymbol(d_veps_dev, &g_veps_dev, sizeof(g_veps_dev));
    }
}

static void sl_veps_on_rollout(long step, long total) {
    if (g_veps_base <= 0.0f || !g_veps_dev) return;
    float a = g_veps_start;
    float ae = g_veps_end;
    float eps;
    if (a > 1.0f) {
        eps = g_veps_base; // unannealed fixed control (start=2.0, end=2.0)
    } else {
        if (a > 0.99f) a = 0.99f;
        if (a < 0.0f) a = 0.0f;
        if (ae > 1.0f || ae <= 0.0f) ae = 1.0f;
        if (ae < a + 0.01f) ae = a + 0.01f;
        double frac = total > 0 ? (double)step / (double)total : 0.0;
        eps = frac < a ? g_veps_base
            : frac >= ae ? 0.0f
            : g_veps_base * (float)((ae - frac) / (ae - a));
    }
    cudaMemcpy(g_veps_dev, &eps, sizeof(float), cudaMemcpyHostToDevice);
}

__device__ float sl_veps_load(const precision_t* mask_row, int A, float* inv_K) {
    *inv_K = 0.0f;
    if (!d_veps_dev) return 0.0f;
    float eps = *d_veps_dev;
    if (eps <= 0.0f) return 0.0f;
    int K = 0;
    for (int a = 0; a < A; a++) if (to_float(mask_row[a]) != 0.0f) K++;
    if (K == 0) K = A;
    *inv_K = 1.0f / (float)K;
    return eps;
}

__device__ float sl_veps_mix(float prob, precision_t mask, float eps, float inv_K) {
    float legal = to_float(mask) != 0.0f ? 1.0f : 0.0f;
    return (1.0f - eps) * prob + eps * legal * inv_K;
}

__device__ float sl_veps_train_logp(const precision_t* mask_row, int A, float lp, float* scale) {
    if (!d_veps_dev) return lp;
    float eps = *d_veps_dev;
    if (eps <= 0.0f) return lp;
    int K = 0;
    for (int j = 0; j < A; ++j) if (to_float(mask_row[j]) != 0.0f) K++;
    if (K == 0) K = A;
    float p_act = __expf(lp);
    float p_mix = (1.0f - eps) * p_act + eps / (float)K;
    *scale = (1.0f - eps) * p_act / p_mix;
    return __logf(p_mix);
}
#endif
'''

ocean_cu = open(f"{DST}/src/ocean.cu").read()
ocean_cu = ocean_cu.replace("#ifdef PUFFER_NETHACK\n#include \"../ocean/nethack/nethack.cu\"",
                            veps_helper + "\n#ifdef PUFFER_NETHACK\n#include \"../ocean/nethack/nethack.cu\"")
open(f"{DST}/src/ocean.cu", "w").write(ocean_cu)

# 2. Wire PUFFER_SL_VEPS into src/algo.cu
algo_cu = open(f"{DST}/src/algo.cu").read()
old1 = """#else
            new_lp += cache[(int)actions[idx * NUM_ATNS + h]] - lse;
#endif"""
new1 = """#elif defined(PUFFER_SL_VEPS)
            {
                int act = (int)actions[idx * NUM_ATNS + h];
                float mix = 1.0f;
                new_lp += (h == 0)
                    ? sl_veps_train_logp(action_mask + at_base + logits_offset, A, cache[act] - lse, &mix)
                    : (cache[act] - lse);
            }
#else
            new_lp += cache[(int)actions[idx * NUM_ATNS + h]] - lse;
#endif"""
assert old1 in algo_cu, "algo old1 missing"
algo_cu = algo_cu.replace(old1, new1, 1)

old2 = """#else
                float d_logp = d_new_logp;
#endif"""
new2 = """#elif defined(PUFFER_SL_VEPS)
                float d_logp = d_new_logp;
                if (h == 0) {
                    float verb_mix_scale = 1.0f;
                    sl_veps_train_logp(
                        a.action_mask + at_base + logits_offset, A,
                        a.grad_logits[at_base + act], &verb_mix_scale);
                    d_logp *= verb_mix_scale;
                }
#else
                float d_logp = d_new_logp;
#endif"""
assert old2 in algo_cu, "algo old2 missing"
algo_cu = algo_cu.replace(old2, new2, 1)
open(f"{DST}/src/algo.cu", "w").write(algo_cu)

# 3. Wire PUFFER_SL_VEPS into src/pufferl.cu
puf_cu = open(f"{DST}/src/pufferl.cu").read()
p1_old = """#ifdef PUFFER_NETHACK
            float inv_K = 0.0f;
            float eps = h == 0 ? nethack_verb_eps_load(
                action_mask + mask_base + logits_offset, A, &inv_K) : 0.0f;
#endif"""
p1_new = p1_old + """
#ifdef PUFFER_SL_VEPS
            float inv_K = 0.0f;
            float eps = h == 0 ? sl_veps_load(
                action_mask + mask_base + logits_offset, A, &inv_K) : 0.0f;
#endif"""
assert p1_old in puf_cu, "p1_old missing"
puf_cu = puf_cu.replace(p1_old, p1_new, 1)

p2_old = """#ifdef PUFFER_NETHACK
                if (eps > 0.0f) {
                    cumsum += nethack_verb_eps_mix(expf(cache[a] - logsumexp),
                        action_mask[mask_base + logits_offset + a], eps, inv_K);
                } else
#endif"""
p2_new = p2_old + """
#ifdef PUFFER_SL_VEPS
                if (eps > 0.0f) {
                    cumsum += sl_veps_mix(expf(cache[a] - logsumexp),
                        action_mask[mask_base + logits_offset + a], eps, inv_K);
                } else
#endif"""
assert p2_old in puf_cu, "p2_old missing"
puf_cu = puf_cu.replace(p2_old, p2_new, 1)

p3_old = """#else
            total_log_prob += cache[sampled] - logsumexp;
#endif"""
p3_new = """#elif defined(PUFFER_SL_VEPS)
            if (eps > 0.0f) {
                total_log_prob += logf((1.0f - eps)
                    * expf(cache[sampled] - logsumexp) + eps * inv_K);
            } else {
                total_log_prob += cache[sampled] - logsumexp;
            }
#else
            total_log_prob += cache[sampled] - logsumexp;
#endif"""
assert p3_old in puf_cu, "p3_old missing"
puf_cu = puf_cu.replace(p3_old, p3_new, 1)

p4_old = """#ifdef PUFFER_NETHACK
    nethack_policy_init(ini);
#endif"""
p4_new = p4_old + """
#ifdef PUFFER_SL_VEPS
    sl_veps_init(ini);
#endif"""
assert p4_old in puf_cu, "p4_old missing"
puf_cu = puf_cu.replace(p4_old, p4_new, 1)

p5_old = """#ifdef PUFFER_NETHACK
    nethack_policy_on_rollout(p->global_step, p->hypers.total_timesteps);
#endif"""
p5_new = p5_old + """
#ifdef PUFFER_SL_VEPS
    sl_veps_on_rollout(p->global_step, p->hypers.total_timesteps);
#endif"""
assert p5_old in puf_cu, "p5_old missing"
puf_cu = puf_cu.replace(p5_old, p5_new, 1)
open(f"{DST}/src/pufferl.cu", "w").write(puf_cu)

# 4. Patch build.sh in DST to pass -DPUFFER_SL_VEPS
bsh = open(f"{DST}/build.sh").read()
bsh = bsh.replace("-DPUFFER_ENV_NAME=", "-DPUFFER_SL_VEPS -DPUFFER_ENV_NAME=")
open(f"{DST}/build.sh", "w").write(bsh)

subprocess.run(["bash", "build.sh", "strategy_lock", "--cu"], cwd=DST, check=True)
shutil.copy2(f"{DST}/puffer", f"{SRC}/puffer_sl_veps")
print("BUILT /workspace/puffer_explore/puffer_sl_veps OK!")
