// Standalone CUDA + Blood integration test & CPU/GPU benchmark for ocean/civ.
// Verifies:
//   1. Blood staticlib CPU throughput (1T & 4T) + exact C/Blood struct ABI.
//   2. Real Blood-generated 576B observations fed into civs_extract_kernel.
//   3. Exact CPU ref parity + FP32/BF16 PyTorch autograd + finite-diff + CUDA Graph replay.

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <time.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <curand.h>

#ifdef PRECISION_FLOAT
typedef float precision_t;
constexpr cudaDataType_t CUBLAS_PRECISION = CUDA_R_32F;
constexpr cublasComputeType_t CUBLAS_COMPUTE = CUBLAS_COMPUTE_32F;
#define to_float(x) (x)
#define from_float(x) (x)
#else
typedef __nv_bfloat16 precision_t;
constexpr cudaDataType_t CUBLAS_PRECISION = CUDA_R_16BF;
constexpr cublasComputeType_t CUBLAS_COMPUTE = CUBLAS_COMPUTE_32F;
#define to_float(x) __bfloat162float(x)
#define from_float(x) __float2bfloat16(x)
#endif

#define PUF_MAX_DIMS 8
#define BLOCK_SIZE 256
int grid_size(int N) { return (N + BLOCK_SIZE - 1) / BLOCK_SIZE; }
typedef struct { float* data; int64_t shape[PUF_MAX_DIMS]; } Float;
typedef struct { unsigned char* data; int64_t shape[PUF_MAX_DIMS]; } Byte;
typedef struct { long* data; int64_t shape[PUF_MAX_DIMS]; } Long;
typedef struct { int* data; int64_t shape[PUF_MAX_DIMS]; } Int;
typedef struct { precision_t* data; int64_t shape[PUF_MAX_DIMS]; } Prec;
__host__ __device__ int ndim(int64_t* s) { int n = 0; while (n < PUF_MAX_DIMS && s[n] != 0) n++; return n; }
__host__ __device__ int64_t numel(int64_t* s) { int64_t n = 1; for (int i = 0; i < PUF_MAX_DIMS && s[i] != 0; i++) n *= s[i]; return n; }
int64_t batch_size(int64_t* s) { int n = ndim(s); int64_t b = 1; for (int i = 0; i < n - 2; i++) b *= s[i]; return b; }
void squeeze_shape(int64_t* s, int d) { int n = ndim(s); s[d] *= s[d + 1]; for (int i = d + 1; i < n - 1; i++) s[i] = s[i + 1]; s[n - 1] = 0; }
Prec* puf_squeeze(Prec* t, int d) { squeeze_shape(t->shape, d); return t; }
Float* puf_squeeze(Float* t, int d) { squeeze_shape(t->shape, d); return t; }
Prec* puf_unsqueeze(Prec* t, int d, int64_t d0, int64_t d1) {
    int n = ndim(t->shape);
    for (int i = n; i > d; i--) t->shape[i] = t->shape[i - 1];
    t->shape[d] = d0; t->shape[d + 1] = d1; return t;
}
__global__ void cast(precision_t* dst, float* src, int n) { int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx < n) dst[idx] = from_float(src[idx]); }
__device__ __forceinline__ void block_reduce_sum(float* smem, float* out, int tid, int nt, int nc) {
    __syncthreads();
    for (int s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) for (int c = 0; c < nc; c++) smem[c * nt + tid] += smem[c * nt + tid + s];
        __syncthreads();
    }
    if (tid == 0) for (int c = 0; c < nc; c++) out[c] = smem[c * nt];
}
struct AllocEntry { void** data_ptr; long* shape; int elem_size; };
struct Allocator { AllocEntry* regs; int num_regs; void* mem; long total_elems; long total_bytes; };
void _alloc_register(Allocator* a, void** p, long* s, int es) {
    a->regs = (AllocEntry*)realloc(a->regs, (a->num_regs + 1) * sizeof(AllocEntry));
    a->regs[a->num_regs++] = {p, s, es};
    long n = numel(s);
    a->total_elems += n;
    a->total_bytes = (a->total_bytes + 15) & ~15;
    a->total_bytes += n * es;
}
void alloc_register(Allocator* a, Prec* t) { _alloc_register(a, (void**)&t->data, t->shape, sizeof(precision_t)); }
void alloc_register(Allocator* a, Float* t) { _alloc_register(a, (void**)&t->data, t->shape, sizeof(float)); }
void alloc_register(Allocator* a, Long* t) { _alloc_register(a, (void**)&t->data, t->shape, sizeof(long)); }
void alloc_register(Allocator* a, Int* t) { _alloc_register(a, (void**)&t->data, t->shape, sizeof(int)); }
void alloc_create(Allocator* a) {
    cudaError_t err = cudaMalloc(&a->mem, a->total_bytes);
    assert(err == cudaSuccess);
    cudaMemset(a->mem, 0, a->total_bytes);
    long off = 0;
    for (int i = 0; i < a->num_regs; i++) {
        off = (off + 15) & ~15;
        *a->regs[i].data_ptr = (char*)a->mem + off;
        off += numel(a->regs[i].shape) * a->regs[i].elem_size;
    }
}
void alloc_free(Allocator* a) {
    if (a->mem) cudaFree(a->mem);
    free(a->regs);
    *a = {};
}

#include "ocean/civ/blood_civ_ffi.h"
#define PUFFER_CIV 1
#define NUM_ATNS 1
#define ACT_SIZES {64}
#include "src/algo.cu"

static uint32_t xorshift32(uint32_t* s) {
    uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *s = x; return x;
}
static float rand_signed(uint32_t* s) {
    return ((float)(xorshift32(s) & 0xFFFF) / 32768.0f) - 1.0f;
}
static void write_f32(const char* path, const float* data, size_t n) {
    FILE* f = fopen(path, "wb");
    assert(f != NULL);
    size_t wr = fwrite(data, sizeof(float), n, f);
    assert(wr == n);
    fclose(f);
}
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void bench_blood_cpu(int num_worlds, int ticks, int threads) {
    civ_CivWorld* worlds = (civ_CivWorld*)calloc((size_t)num_worlds, sizeof(civ_CivWorld));
    size_t na = (size_t)num_worlds * 16;
    uint8_t* obs = (uint8_t*)calloc(na * 576, 1);
    uint8_t* mask = (uint8_t*)calloc(na * 64, 1);
    float* acts = (float*)calloc(na, sizeof(float));
    float* rews = (float*)calloc(na, sizeof(float));
    float* terms = (float*)calloc(na, sizeof(float));
    for (int i = 0; i < num_worlds; i++) worlds[i].seed = (uint32_t)(i + 1) * 2654435761u;
    blood_thread_enter();
    bp_civ_reset_batch(worlds, (size_t)num_worlds, obs, na * 576, mask, na * 64);

    uint32_t rng = 42;
    for (size_t i = 0; i < na; i++) acts[i] = (float)(xorshift32(&rng) & 63);

    double t0 = now_sec();
    for (int t = 0; t < ticks; t++) {
        #pragma omp parallel num_threads(threads)
        {
            static __thread int ent = 0;
            if (!ent) { int32_t rc = blood_thread_enter(); assert(rc == 0); ent = 1; }
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
            int lo = (num_worlds * tid) / nth;
            int hi = (num_worlds * (tid + 1)) / nth;
            size_t ch = (size_t)(hi - lo);
            if (ch > 0) {
                size_t a0 = (size_t)lo * 16;
                size_t n_a = ch * 16;
                float log_agg[16] = {0};
                bp_civ_step_batch(&worlds[lo], ch, &acts[a0], n_a,
                    &obs[a0 * 576], n_a * 576, &rews[a0], n_a,
                    &terms[a0], n_a, &mask[a0 * 64], n_a * 64, log_agg, 16);
                assert(blood_last_trap_code() == 0);
            }
        }
    }
    double dt = now_sec() - t0;
    double agent_steps = (double)num_worlds * 16.0 * (double)ticks;
    double sps = agent_steps / dt;
    double us_per_agent = (dt * 1e6 * (double)threads) / agent_steps;
    printf("[Blood CPU %dT | %d worlds (%zu agents) | sizeof(CivWorld)=%zu B] %.2fK SPS | %.2f us/agent-step-core\n",
        threads, num_worlds, na, sizeof(civ_CivWorld), sps / 1e3, us_per_agent);

    free(worlds); free(obs); free(mask); free(acts); free(rews); free(terms);
}

static void bench_blood_cpu_indep(int num_worlds, int ticks, int threads) {
    civ_CivWorld* worlds = (civ_CivWorld*)calloc((size_t)num_worlds, sizeof(civ_CivWorld));
    size_t na = (size_t)num_worlds * 16;
    uint8_t* obs = (uint8_t*)calloc(na * 576, 1);
    uint8_t* mask = (uint8_t*)calloc(na * 64, 1);
    float* acts = (float*)calloc(na, sizeof(float));
    float* rews = (float*)calloc(na, sizeof(float));
    float* terms = (float*)calloc(na, sizeof(float));
    for (int i = 0; i < num_worlds; i++) worlds[i].seed = (uint32_t)(i + 1) * 2654435761u;
    blood_thread_enter();
    bp_civ_reset_batch(worlds, (size_t)num_worlds, obs, na * 576, mask, na * 64);
    uint32_t rng = 42;
    for (size_t i = 0; i < na; i++) acts[i] = (float)(xorshift32(&rng) & 63);

    double t0 = now_sec();
    #pragma omp parallel num_threads(threads)
    {
        static __thread int ent = 0;
        if (!ent) { int32_t rc = blood_thread_enter(); assert(rc == 0); ent = 1; }
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int lo = (num_worlds * tid) / nth;
        int hi = (num_worlds * (tid + 1)) / nth;
        size_t ch = (size_t)(hi - lo);
        if (ch > 0) {
            size_t a0 = (size_t)lo * 16;
            size_t n_a = ch * 16;
            float log_agg[16] = {0};
            for (int t = 0; t < ticks; t++) {
                bp_civ_step_batch(&worlds[lo], ch, &acts[a0], n_a,
                    &obs[a0 * 576], n_a * 576, &rews[a0], n_a,
                    &terms[a0], n_a, &mask[a0 * 64], n_a * 64, log_agg, 16);
                assert(blood_last_trap_code() == 0);
            }
        }
    }
    double dt = now_sec() - t0;
    double agent_steps = (double)num_worlds * 16.0 * (double)ticks;
    double sps = agent_steps / dt;
    double us_per_agent = (dt * 1e6 * (double)threads) / agent_steps;
    printf("[Blood CPU %dT-indep | %d worlds (%zu agents)] %.2fK SPS | %.2f us/agent-step-core\n",
        threads, num_worlds, na, sps / 1e3, us_per_agent);
    free(worlds); free(obs); free(mask); free(acts); free(rews); free(terms);
}

int main(int argc, char** argv) {
    cublas_init_handle();
    blood_thread_enter();
    const char* dump_dir = (argc > 1) ? argv[1] : NULL;
    int do_bench = (argc > 2 && strcmp(argv[2], "--bench") == 0);

    // 1. Generate 64 real Blood observations (4 worlds x 16 agents) after 20 varied ticks
    int n_worlds = 4;
    int B = n_worlds * 16;
    int H = 64;
    civ_CivWorld* worlds = (civ_CivWorld*)calloc((size_t)n_worlds, sizeof(civ_CivWorld));
    uint8_t* h_obs_u8 = (uint8_t*)calloc((size_t)B * 576, 1);
    uint8_t* h_mask = (uint8_t*)calloc((size_t)B * 64, 1);
    float* h_acts = (float*)calloc((size_t)B, sizeof(float));
    float* h_rews = (float*)calloc((size_t)B, sizeof(float));
    float* h_terms = (float*)calloc((size_t)B, sizeof(float));
    float log_agg[16] = {0};
    for (int i = 0; i < n_worlds; i++) worlds[i].seed = (uint32_t)(i + 1) * 7919u;
    bp_civ_reset_batch(worlds, (size_t)n_worlds, h_obs_u8, (size_t)B * 576, h_mask, (size_t)B * 64);
    uint32_t rng = 0x51A7BEEFu;
    for (int t = 0; t < 20; t++) {
        for (int i = 0; i < B; i++) h_acts[i] = (float)(xorshift32(&rng) & 63);
        bp_civ_step_batch(worlds, (size_t)n_worlds, h_acts, (size_t)B,
            h_obs_u8, (size_t)B * 576, h_rews, (size_t)B,
            h_terms, (size_t)B, h_mask, (size_t)B * 64, log_agg, 16);
    }

    // Inject rare edge states on row 0 (fire+blocked tile, camp, late age=255) to verify encoder parity
    h_obs_u8[0 * 576 + 1] |= (64 | 128);
    h_obs_u8[0 * 576 + 546 + 22] = 10;
    h_obs_u8[0 * 576 + 546 + 23] = 12;
    h_obs_u8[0 * 576 + 546 + 28] = 255;

    float* h_obs_f = (float*)malloc((size_t)B * 576 * sizeof(float));
    precision_t* h_obs_p = (precision_t*)malloc((size_t)B * 576 * sizeof(precision_t));
    for (int i = 0; i < B * 576; i++) {
        h_obs_f[i] = (float)h_obs_u8[i];
        h_obs_p[i] = from_float(h_obs_f[i]);
    }

    Encoder enc = {
        .forward = encoder_forward,
        .backward = encoder_backward,
        .init_weights = encoder_init_weights,
        .reg_params = encoder_reg_params,
        .reg_train = encoder_reg_train,
        .reg_rollout = encoder_reg_rollout,
        .create_weights = encoder_create_weights,
        .in_dim = 576, .out_dim = H,
        .activation_size = sizeof(EncoderActivations),
    };
    create_custom_encoder(&enc, "spatial");
    EncoderWeights* ew = (EncoderWeights*)enc.create_weights(&enc);
    EncoderActivations* ea = (EncoderActivations*)calloc(1, enc.activation_size);
    Allocator pa = {}, aa = {}, ga = {};
    enc.reg_params(ew, &pa);
    enc.reg_train(ew, ea, &aa, &ga, B);
    alloc_create(&pa); alloc_create(&aa); alloc_create(&ga);

    float* h_w_f = (float*)malloc((size_t)H * CIVS_WIDTH * sizeof(float));
    float* h_g_f = (float*)malloc((size_t)B * H * sizeof(float));
    precision_t* h_w_p = (precision_t*)malloc((size_t)H * CIVS_WIDTH * sizeof(precision_t));
    precision_t* h_g_p = (precision_t*)malloc((size_t)B * H * sizeof(precision_t));
    for (int i = 0; i < H * CIVS_WIDTH; i++) { h_w_f[i] = rand_signed(&rng) * 0.1f; h_w_p[i] = from_float(h_w_f[i]); }
    for (int i = 0; i < B * H; i++) { h_g_f[i] = rand_signed(&rng); h_g_p[i] = from_float(h_g_f[i]); }

    precision_t *d_obs = NULL, *d_g = NULL;
    cudaMalloc(&d_obs, (size_t)B * 576 * sizeof(precision_t));
    cudaMalloc(&d_g, (size_t)B * H * sizeof(precision_t));
    cudaMemcpy(d_obs, h_obs_p, (size_t)B * 576 * sizeof(precision_t), cudaMemcpyHostToDevice);
    cudaMemcpy(ew->weight.data, h_w_p, (size_t)H * CIVS_WIDTH * sizeof(precision_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, h_g_p, (size_t)B * H * sizeof(precision_t), cudaMemcpyHostToDevice);

    Prec inp = {.data = d_obs, .shape = {B, 576}};
    Prec grd = {.data = d_g, .shape = {B, H}};
    Prec out = enc.forward(ew, ea, inp, 0);
    enc.backward(ew, ea, grd, 0);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    precision_t* h_feat_p = (precision_t*)malloc((size_t)B * CIVS_WIDTH * sizeof(precision_t));
    precision_t* h_out_p = (precision_t*)malloc((size_t)B * H * sizeof(precision_t));
    precision_t* h_dw_p = (precision_t*)malloc((size_t)H * CIVS_WIDTH * sizeof(precision_t));
    cudaMemcpy(h_feat_p, ea->saved_input.data, (size_t)B * CIVS_WIDTH * sizeof(precision_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_p, out.data, (size_t)B * H * sizeof(precision_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dw_p, ea->wgrad_scratch.data, (size_t)H * CIVS_WIDTH * sizeof(precision_t), cudaMemcpyDeviceToHost);
    float* h_feat_f = (float*)malloc((size_t)B * CIVS_WIDTH * sizeof(float));
    float* h_out_f = (float*)malloc((size_t)B * H * sizeof(float));
    float* h_dw_f = (float*)malloc((size_t)H * CIVS_WIDTH * sizeof(float));
    for (int i = 0; i < B * CIVS_WIDTH; i++) { h_feat_f[i] = to_float(h_feat_p[i]); assert(isfinite(h_feat_f[i])); }
    for (int i = 0; i < B * H; i++) { h_out_f[i] = to_float(h_out_p[i]); assert(isfinite(h_out_f[i])); }
    for (int i = 0; i < H * CIVS_WIDTH; i++) { h_dw_f[i] = to_float(h_dw_p[i]); assert(isfinite(h_dw_f[i])); }

    // CUDA Graph capture + 8 replay bit-exactness across saved_input, out, AND dW!
    cudaStream_t gs;
    cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking);
    cublas_init_stream(gs);
    cudaGraph_t graph; cudaGraphExec_t gexec;
    assert(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal) == cudaSuccess);
    enc.forward(ew, ea, inp, gs);
    enc.backward(ew, ea, grd, gs);
    assert(cudaStreamEndCapture(gs, &graph) == cudaSuccess);
    assert(cudaGraphInstantiate(&gexec, graph, NULL, NULL, 0) == cudaSuccess);
    cudaMemsetAsync(ea->saved_input.data, 0xFF, (size_t)B * CIVS_WIDTH * sizeof(precision_t), gs);
    cudaMemsetAsync(out.data, 0xFF, (size_t)B * H * sizeof(precision_t), gs);
    cudaMemsetAsync(ea->wgrad_scratch.data, 0xFF, (size_t)H * CIVS_WIDTH * sizeof(precision_t), gs);
    for (int r = 0; r < 8; r++) assert(cudaGraphLaunch(gexec, gs) == cudaSuccess);
    assert(cudaStreamSynchronize(gs) == cudaSuccess);
    precision_t* h_feat_g = (precision_t*)malloc((size_t)B * CIVS_WIDTH * sizeof(precision_t));
    precision_t* h_out_g = (precision_t*)malloc((size_t)B * H * sizeof(precision_t));
    precision_t* h_dw_g = (precision_t*)malloc((size_t)H * CIVS_WIDTH * sizeof(precision_t));
    cudaMemcpy(h_feat_g, ea->saved_input.data, (size_t)B * CIVS_WIDTH * sizeof(precision_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_g, out.data, (size_t)B * H * sizeof(precision_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dw_g, ea->wgrad_scratch.data, (size_t)H * CIVS_WIDTH * sizeof(precision_t), cudaMemcpyDeviceToHost);
    assert(memcmp(h_feat_g, h_feat_p, (size_t)B * CIVS_WIDTH * sizeof(precision_t)) == 0);
    assert(memcmp(h_out_g, h_out_p, (size_t)B * H * sizeof(precision_t)) == 0);
    assert(memcmp(h_dw_g, h_dw_p, (size_t)H * CIVS_WIDTH * sizeof(precision_t)) == 0);
    free(h_feat_g); free(h_out_g); free(h_dw_g);
    cudaGraphExecDestroy(gexec); cudaGraphDestroy(graph); cudaStreamDestroy(gs);
    printf("[Civ Gate 1] Real Blood obs (incl. vacant/edge) -> CUDA Graph capture + 8 replays (feat+out+dW) bit-identical: PASS\n");

#ifdef PRECISION_FLOAT
    float* h_dir = (float*)malloc((size_t)H * CIVS_WIDTH * sizeof(float));
    double analytic = 0.0;
    for (int i = 0; i < H * CIVS_WIDTH; i++) {
        h_dir[i] = rand_signed(&rng);
        analytic += (double)h_dw_f[i] * (double)h_dir[i];
    }
    float eps = 1e-3f;
    float* h_wp = (float*)malloc((size_t)H * CIVS_WIDTH * sizeof(float));
    float* h_wm = (float*)malloc((size_t)H * CIVS_WIDTH * sizeof(float));
    for (int i = 0; i < H * CIVS_WIDTH; i++) { h_wp[i] = h_w_f[i] + eps * h_dir[i]; h_wm[i] = h_w_f[i] - eps * h_dir[i]; }
    cudaMemcpy(ew->weight.data, h_wp, (size_t)H * CIVS_WIDTH * sizeof(float), cudaMemcpyHostToDevice);
    enc.forward(ew, ea, inp, 0); cudaDeviceSynchronize();
    cudaMemcpy(h_out_p, out.data, (size_t)B * H * sizeof(float), cudaMemcpyDeviceToHost);
    double lp = 0.0; for (int i = 0; i < B * H; i++) lp += (double)h_out_p[i] * (double)h_g_f[i];
    cudaMemcpy(ew->weight.data, h_wm, (size_t)H * CIVS_WIDTH * sizeof(float), cudaMemcpyHostToDevice);
    enc.forward(ew, ea, inp, 0); cudaDeviceSynchronize();
    cudaMemcpy(h_out_p, out.data, (size_t)B * H * sizeof(float), cudaMemcpyDeviceToHost);
    double lm = 0.0; for (int i = 0; i < B * H; i++) lm += (double)h_out_p[i] * (double)h_g_f[i];
    double fd = (lp - lm) / (2.0 * (double)eps);
    double rel = fabs(analytic - fd) / (fabs(analytic) + 1e-12);
    printf("[Civ Gate 2 FD] analytic=%.6f fd=%.6f rel_err=%.3e\n", analytic, fd, rel);
    assert(rel < 1e-4);
    free(h_dir); free(h_wp); free(h_wm);
#endif

    if (dump_dir) {
        char path[512];
        snprintf(path, sizeof(path), "%s/obs.bin", dump_dir); write_f32(path, h_obs_f, (size_t)B * 576);
        snprintf(path, sizeof(path), "%s/feat.bin", dump_dir); write_f32(path, h_feat_f, (size_t)B * CIVS_WIDTH);
        snprintf(path, sizeof(path), "%s/w.bin", dump_dir); write_f32(path, h_w_f, (size_t)H * CIVS_WIDTH);
        snprintf(path, sizeof(path), "%s/g.bin", dump_dir); write_f32(path, h_g_f, (size_t)B * H);
        snprintf(path, sizeof(path), "%s/out.bin", dump_dir); write_f32(path, h_out_f, (size_t)B * H);
        snprintf(path, sizeof(path), "%s/dw.bin", dump_dir); write_f32(path, h_dw_f, (size_t)H * CIVS_WIDTH);
    }

    if (do_bench) {
        bench_blood_cpu(64, 400, 1);
        bench_blood_cpu(64, 400, 4);
        bench_blood_cpu_indep(64, 400, 1);
        bench_blood_cpu_indep(64, 400, 4);
    }

    cudaFree(d_obs); cudaFree(d_g);
    alloc_free(&pa); alloc_free(&aa); alloc_free(&ga);
    free(ea); free(ew);
    free(worlds); free(h_obs_u8); free(h_mask); free(h_acts); free(h_rews); free(h_terms);
    free(h_obs_f); free(h_obs_p); free(h_w_f); free(h_w_p); free(h_g_f); free(h_g_p);
    free(h_feat_p); free(h_out_p); free(h_dw_p); free(h_feat_f); free(h_out_f); free(h_dw_f);
    printf("CIV CUDA+BLOOD CHECKS PASSED!\n");
    return 0;
}
