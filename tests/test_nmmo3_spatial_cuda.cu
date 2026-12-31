// Standalone verification + benchmark harness for NMMO3 Spatial MLP encoder.
// Tests:
//   1. Exact feature extraction parity vs independent CPU reference (edge cases,
//      tie-breaking, col-14 coverage, clamping, random legal obs).
//   2. Forward + dW backward dump for PyTorch autograd parity check.
//   3. Double-precision central finite-difference directional derivative check.
//   4. Registered VRAM & CUDA-event microbenchmark: Spatial MLP vs Stock CNN.

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <assert.h>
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
__device__ __forceinline__ void block_reduce_sum(float* smem, float* out, int tid, int nt, int nc) {
    __syncthreads();
    for (int s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) for (int c = 0; c < nc; c++) smem[c * nt + tid] += smem[c * nt + tid + s];
        __syncthreads();
    }
    if (tid == 0) for (int c = 0; c < nc; c++) out[c] = smem[c * nt];
}
__global__ void cast(precision_t* dst, float* src, int n) { int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx < n) dst[idx] = from_float(src[idx]); }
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

#define PUFFER_NMMO3 1
#define NUM_ATNS 1
#define ACT_SIZES {26}
#include "src/algo.cu"

static int cpu_clamp(int v, int hi) {
    return v < 0 ? 0 : (v > hi ? hi : v);
}

static int cpu_valid_item(int id) {
    return id >= 1 && id <= 84 && (id % 17) != 0;
}

static void cpu_extract_ref(const float* row, float* out) {
    memset(out, 0, N3S_WIDTH * sizeof(float));
    int nearest[N3S_RADAR_N];
    int records[N3S_ENT_MAX];
    for (int i = 0; i < N3S_RADAR_N; i++) nearest[i] = N3S_EMPTY;
    for (int i = 0; i < N3S_ENT_MAX; i++) records[i] = N3S_EMPTY;
    int cnt_enemies = 0, cnt_items = 0;

    for (int i = 0; i < N3S_CELLS; i++) {
        const float* cell = row + i * N3_NFEAT;
        int season = cpu_clamp((int)cell[0], 3);
        int terr = cpu_clamp((int)cell[1], 3);
        int itype = cpu_clamp((int)cell[2], 16);
        int itier = cpu_clamp((int)cell[3], 4);
        int etype = cpu_clamp((int)cell[4], 2);
        int eelem = cpu_clamp((int)cell[5], 4);
        int dlvl = cpu_clamp((int)cell[6], 4);
        int hpb = cpu_clamp((int)cell[7], 4);
        int anim = cpu_clamp((int)cell[8], 6);
        int dir = cpu_clamp((int)cell[9], 3);

        float* t = out + i * 8;
        t[0] = (float)terr / 3.0f;
        t[1] = (float)season / 3.0f;
        t[2] = (float)itype / 16.0f;
        t[3] = itype > 0 ? (float)(itier + 1) * 0.2f : 0.0f;
        t[4] = etype == 2 ? 1.0f : (etype == 1 && i != N3S_CENTER ? -1.0f : 0.0f);
        t[5] = etype > 0 ? (float)(dlvl + 1) * 0.2f : 0.0f;
        t[6] = etype > 0 ? (float)(hpb + 1) * 0.2f : 0.0f;
        t[7] = etype > 0 ? (float)(1 + eelem + 5 * dir + 20 * anim) / 140.0f : 0.0f;

        int dx = (i % N3_MAP_W) - 7;
        int dy = (i / N3_MAP_W) - 5;
        int adx = dx < 0 ? -dx : dx;
        int ady = dy < 0 ? -dy : dy;
        int dist = adx + ady;
        int reg = (1 + ((dy > 0) - (dy < 0))) * 3 + 1 + ((dx > 0) - (dx < 0));
        int key = (dist << 16) | (adx << 12) | i;

        int cats[5];
        int nc = 0;
        if (terr == 3) cats[nc++] = 0;
        if (itype >= 12) cats[nc++] = 1;
        else if (itype == 11) cats[nc++] = 2;
        else if (itype >= 1 && itype <= 3) cats[nc++] = 3;
        else if (itype == 4 || itype == 5) cats[nc++] = 4;
        else if (itype == 6) cats[nc++] = 5;
        else if (itype >= 7 && itype <= 10) cats[nc++] = 6;
        if (itype > 0 && itier >= 2) cats[nc++] = 7;
        if (itype > 0) cnt_items++;
        if (etype == 2) {
            cnt_enemies++;
            cats[nc++] = (dlvl <= 1) ? 8 : 9;
            if (hpb <= 1) cats[nc++] = 10;
        } else if (etype == 1 && i != N3S_CENTER) {
            cats[nc++] = 11;
        }
        for (int k = 0; k < nc; k++) {
            int idx = cats[k] * 9 + reg;
            if (key < nearest[idx]) nearest[idx] = key;
        }
        if (etype > 0 && i != N3S_CENTER) {
            int val = key;
            for (int j = 0; j < N3S_ENT_MAX; j++) {
                if (val < records[j]) {
                    int tmp = records[j];
                    records[j] = val;
                    val = tmp;
                    if (val == N3S_EMPTY) break;
                }
            }
        }
    }

    for (int i = 0; i < N3S_RADAR_N; i++) {
        int k = nearest[i];
        int c = (k == N3S_EMPTY) ? N3S_CENTER : (k & 255);
        float* r = out + N3S_RADAR_OFF + 3 * i;
        r[0] = (k != N3S_EMPTY) ? 1.0f : 0.0f;
        r[1] = (float)((c % N3_MAP_W) - 7) / 7.0f;
        r[2] = (float)((c / N3_MAP_W) - 5) / 5.0f;
    }

    for (int e = 0; e < N3S_ENT_MAX; e++) {
        int k = records[e];
        if (k == N3S_EMPTY) continue;
        int c = k & 255;
        const float* cell = row + c * N3_NFEAT;
        int etype = cpu_clamp((int)cell[4], 2);
        int eelem = cpu_clamp((int)cell[5], 4);
        int dlvl = cpu_clamp((int)cell[6], 4);
        int hpb = cpu_clamp((int)cell[7], 4);
        int anim = cpu_clamp((int)cell[8], 6);
        int dir = cpu_clamp((int)cell[9], 3);
        int dx = (c % N3_MAP_W) - 7;
        int dy = (c / N3_MAP_W) - 5;
        int adx = dx < 0 ? -dx : dx;
        int ady = dy < 0 ? -dy : dy;
        int dist = adx + ady;
        float* r = out + N3S_ENT_OFF + 24 * e;
        r[0] = 1.0f;
        r[1] = etype == 2 ? 1.0f : 0.0f;
        r[2] = etype == 1 ? 1.0f : 0.0f;
        r[3 + eelem] = 1.0f;
        r[8] = (float)dx / 7.0f;
        r[9] = (float)dy / 5.0f;
        r[10] = (float)adx / 7.0f;
        r[11] = (float)ady / 5.0f;
        r[12] = (float)dist / 12.0f;
        r[13] = dist == 1 ? 1.0f : 0.0f;
        r[14] = (adx <= 1 && ady <= 1 && dist > 0) ? 1.0f : 0.0f;
        r[15] = dist <= 3 ? 1.0f : 0.0f;
        r[16 + dlvl] = 1.0f;
        r[21] = (float)hpb / 4.0f;
        r[22] = (float)anim / 6.0f;
        r[23] = (float)dir / 3.0f;
    }

    const float* p = row + N3_MAP_SIZE;
    float* tl = out + N3S_TAIL_OFF;
    float cl = p[1], pl = p[7], ml = cl < pl ? cl : pl;
    tl[0] = cl / 40.0f;
    tl[1] = pl / 40.0f;
    tl[2] = ml / 40.0f;
    tl[3] = (cl - pl) / 40.0f;
    tl[4] = p[5] / 99.0f;
    tl[5] = p[11] / 99.0f;
    int inc = (int)p[12];
    tl[6] = (float)cpu_clamp(inc, 5) / 5.0f;
    tl[7] = inc > 1 ? 1.0f : 0.0f;
    tl[8] = p[45] / 127.0f;
    tl[9] = p[46] / 127.0f;
    tl[10] = (float)cpu_clamp((int)row[N3S_CENTER * N3_NFEAT + 0], 3) / 3.0f;
    tl[11] = (float)cpu_clamp((int)row[N3S_CENTER * N3_NFEAT + 1], 3) / 3.0f;
    tl[12 + cpu_clamp((int)p[2], 4)] = 1.0f;
    tl[17 + cpu_clamp((int)p[3], 3)] = 1.0f;
    tl[21 + cpu_clamp((int)p[4], 6)] = 1.0f;
    tl[28 + cpu_clamp((int)p[8], 4)] = 1.0f;
    tl[33 + cpu_clamp((int)p[9], 5)] = 1.0f;
    tl[39] = p[10] / 11.0f;
    tl[40] = p[44];
    int free_slots = 0, has_sw = 0, has_bw = 0, has_tl = 0, has_hb = 0;
    for (int j = 0; j < 12; j++) {
        int id = (int)p[18 + j];
        if (id <= 0) free_slots++;
        else if (cpu_valid_item(id)) {
            int it = id % 17;
            if (it == 4) has_sw = 1;
            else if (it == 5) has_bw = 1;
            else if (it == 6) has_tl = 1;
            else if (it == 11) has_hb = 1;
        }
    }
    tl[41] = (float)free_slots / 12.0f;
    tl[42] = (float)has_sw;
    tl[43] = (float)has_bw;
    tl[44] = (float)has_tl;
    tl[45] = (float)has_hb;
    tl[46] = p[43];
    tl[47] = p[42] / 10.0f;
    for (int j = 0; j < 5; j++) {
        int id = (int)p[13 + j];
        if (cpu_valid_item(id)) {
            int tr = (id / 17) + 1;
            int it = id % 17;
            float* eq = tl + 48 + 4 * j;
            eq[0] = 1.0f;
            eq[1] = (float)tr * 0.2f;
            eq[2] = (float)it / 16.0f;
            eq[3] = it == 5 ? 1.0f : (it == 6 ? -1.0f : 0.0f);
        }
    }
    for (int j = 0; j < 12; j++) {
        int id = (int)p[18 + j];
        int is_eq = (int)p[30 + j];
        if (cpu_valid_item(id)) {
            int tr = (id / 17) + 1;
            int it = id % 17;
            float* inv = tl + 68 + 10 * j;
            inv[0] = 1.0f;
            inv[1] = is_eq != 0 ? 1.0f : 0.0f;
            inv[2] = (float)tr * 0.2f;
            inv[3] = (it >= 1 && it <= 3) ? 1.0f : 0.0f;
            inv[4] = it == 4 ? 1.0f : 0.0f;
            inv[5] = it == 5 ? 1.0f : 0.0f;
            inv[6] = it == 6 ? 1.0f : 0.0f;
            inv[7] = (it >= 7 && it <= 10) ? 1.0f : 0.0f;
            inv[8] = it == 11 ? 1.0f : 0.0f;
            inv[9] = (float)it / 16.0f;
        }
    }
    for (int k = 0; k < 10; k++) {
        int rv = (int)row[N3_MAP_SIZE + N3_PLAYER + k];
        tl[188 + 2 * k] = rv == 1 ? 1.0f : 0.0f;
        tl[188 + 2 * k + 1] = rv == 2 ? 1.0f : 0.0f;
    }
    tl[208] = p[0] / 2.0f;
    tl[209] = p[6] / 99.0f;
    float ce = (float)cnt_enemies / 16.0f;
    float ci = (float)cnt_items / 16.0f;
    tl[210] = ce > 1.0f ? 1.0f : ce;
    tl[211] = ci > 1.0f ? 1.0f : ci;
}

static uint32_t xorshift32(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static float rand_signed(uint32_t* s) {
    return ((float)(xorshift32(s) & 0xFFFF) / 32768.0f) - 1.0f;
}

static void fill_test_batch(float* obs_f, int B) {
    uint32_t rng = 0x1337BEEFu;
    int obs_size = N3_MAP_SIZE + N3_PLAYER + N3_REWARD;
    memset(obs_f, 0, (size_t)B * obs_size * sizeof(float));

    // Sample 0: all zeros
    // Sample 1: col-14 specific entity + high-tier item (tests col-14 blind spot fix!)
    {
        float* row = obs_f + 1 * obs_size;
        int col14_cell = 5 * 15 + 14; // dx=+7, dy=0
        row[col14_cell * 10 + 1] = 2;  // stone
        row[col14_cell * 10 + 2] = 6;  // tool
        row[col14_cell * 10 + 3] = 4;  // T5
        row[col14_cell * 10 + 4] = 2;  // enemy
        row[col14_cell * 10 + 5] = 3;  // earth
        row[col14_cell * 10 + 6] = 2;  // dlvl
        row[col14_cell * 10 + 7] = 1;  // low hp
        row[col14_cell * 10 + 8] = 4;  // anim
        row[col14_cell * 10 + 9] = 2;  // dir
    }
    // Sample 2: dense 165-entity tie stress + malformed IDs & negative/clamp edge cases
    if (B > 2) {
        float* row = obs_f + 2 * obs_size;
        for (int i = 0; i < N3S_CELLS; i++) {
            row[i * 10 + 0] = (float)(i % 4);
            row[i * 10 + 1] = (float)(i % 4);
            row[i * 10 + 2] = (float)((i % 16) + 1);
            row[i * 10 + 3] = (float)(i % 5);
            row[i * 10 + 4] = (float)((i % 2) + 1);
            row[i * 10 + 5] = (float)(i % 5);
            row[i * 10 + 6] = (float)(i % 5);
            row[i * 10 + 7] = (float)(i % 5);
            row[i * 10 + 8] = (float)(i % 7);
            row[i * 10 + 9] = (float)(i % 4);
        }
        float* p = row + N3_MAP_SIZE;
        p[1] = 40; p[2] = 9; p[3] = -2; p[4] = 9; p[5] = 99; p[6] = 99;
        p[7] = 35; p[8] = 9; p[9] = 9; p[11] = 99; p[12] = 5;
        p[45] = 127; p[46] = 127;
        int edge_eq[5] = {0, 17, 68, 84, 85};
        for (int j = 0; j < 5; j++) p[13 + j] = (float)edge_eq[j];
        int edge_inv[12] = {0, 1, 16, 17, 18, 34, 51, 68, 84, 85, 102, 255};
        for (int j = 0; j < 12; j++) {
            p[18 + j] = (float)edge_inv[j];
            p[30 + j] = (float)(j % 2);
        }
        for (int k = 0; k < 10; k++) row[N3_MAP_SIZE + N3_PLAYER + k] = (float)(k % 3);
    }
    // Samples 3..B-1: diverse random legal observations
    for (int b = 3; b < B; b++) {
        float* row = obs_f + (size_t)b * obs_size;
        for (int i = 0; i < N3S_CELLS; i++) {
            row[i * 10 + 0] = (float)(xorshift32(&rng) % 4);
            row[i * 10 + 1] = (float)(xorshift32(&rng) % 4);
            if ((xorshift32(&rng) % 10) == 0) {
                row[i * 10 + 2] = (float)((xorshift32(&rng) % 16) + 1);
                row[i * 10 + 3] = (float)(xorshift32(&rng) % 5);
            }
            if ((xorshift32(&rng) % 12) == 0) {
                row[i * 10 + 4] = (float)((xorshift32(&rng) % 2) + 1);
                row[i * 10 + 5] = (float)(xorshift32(&rng) % 5);
                row[i * 10 + 6] = (float)(xorshift32(&rng) % 5);
                row[i * 10 + 7] = (float)(xorshift32(&rng) % 5);
                row[i * 10 + 8] = (float)(xorshift32(&rng) % 7);
                row[i * 10 + 9] = (float)(xorshift32(&rng) % 4);
            }
        }
        float* p = row + N3_MAP_SIZE;
        p[0] = 1;
        p[1] = (float)(xorshift32(&rng) % 41);
        p[2] = (float)(xorshift32(&rng) % 5);
        p[3] = (float)(xorshift32(&rng) % 4);
        p[4] = (float)(xorshift32(&rng) % 7);
        p[5] = (float)(xorshift32(&rng) % 100);
        p[6] = 99;
        p[7] = (float)(xorshift32(&rng) % 41);
        p[8] = (float)(xorshift32(&rng) % 5);
        p[9] = (float)(xorshift32(&rng) % 6);
        p[10] = (float)(xorshift32(&rng) % 12);
        p[11] = (float)(xorshift32(&rng) % 100);
        p[12] = (float)(xorshift32(&rng) % 11);
        for (int j = 0; j < 5; j++) {
            p[13 + j] = (xorshift32(&rng) % 2) ? (float)((xorshift32(&rng) % 84) + 1) : 0.0f;
        }
        for (int j = 0; j < 12; j++) {
            p[18 + j] = (xorshift32(&rng) % 2) ? (float)((xorshift32(&rng) % 84) + 1) : 0.0f;
            p[30 + j] = (p[18 + j] > 0 && (xorshift32(&rng) % 3) == 0) ? 1.0f : 0.0f;
        }
        p[42] = (float)(xorshift32(&rng) % 10);
        p[43] = (float)(xorshift32(&rng) % 2);
        p[44] = (float)(xorshift32(&rng) % 2);
        p[45] = (float)(xorshift32(&rng) % 128);
        p[46] = (float)(xorshift32(&rng) % 128);
        for (int k = 0; k < 10; k++) {
            row[N3_MAP_SIZE + N3_PLAYER + k] = (float)(xorshift32(&rng) % 3);
        }
    }
}

static void write_f32(const char* path, const float* data, size_t n) {
    FILE* f = fopen(path, "wb");
    assert(f != NULL);
    size_t written = fwrite(data, sizeof(float), n, f);
    assert(written == n);
    fclose(f);
}

static size_t measure_reg_train_bytes(const char* enc_name, int B, int hidden) {
    int obs_size = N3_MAP_SIZE + N3_PLAYER + N3_REWARD;
    Encoder enc = {
        .forward = encoder_forward,
        .backward = encoder_backward,
        .init_weights = encoder_init_weights,
        .reg_params = encoder_reg_params,
        .reg_train = encoder_reg_train,
        .reg_rollout = encoder_reg_rollout,
        .create_weights = encoder_create_weights,
        .in_dim = obs_size, .out_dim = hidden,
        .activation_size = sizeof(EncoderActivations),
    };
    create_custom_encoder(&enc, enc_name);
    void* w = enc.create_weights(&enc);
    void* acts = calloc(1, enc.activation_size);
    Allocator pa = {}, aa = {}, ga = {};
    enc.reg_params(w, &pa);
    enc.reg_train(w, acts, &aa, &ga, B);
    size_t act_bytes = aa.total_bytes;
    alloc_free(&pa);
    alloc_free(&aa);
    alloc_free(&ga);
    free(acts);
    free(w);
    return act_bytes;
}

static float bench_encoder(const char* enc_name, int B, int hidden, int do_bwd, int iters) {
    int obs_size = N3_MAP_SIZE + N3_PLAYER + N3_REWARD;
    Encoder enc = {
        .forward = encoder_forward,
        .backward = encoder_backward,
        .init_weights = encoder_init_weights,
        .reg_params = encoder_reg_params,
        .reg_train = encoder_reg_train,
        .reg_rollout = encoder_reg_rollout,
        .create_weights = encoder_create_weights,
        .in_dim = obs_size, .out_dim = hidden,
        .activation_size = sizeof(EncoderActivations),
    };
    create_custom_encoder(&enc, enc_name);
    void* w = enc.create_weights(&enc);
    void* acts = calloc(1, enc.activation_size);
    Allocator pa = {}, aa = {}, ga = {};
    enc.reg_params(w, &pa);
    if (do_bwd) enc.reg_train(w, acts, &aa, &ga, B);
    else enc.reg_rollout(w, acts, &aa, B);
    alloc_create(&pa);
    alloc_create(&aa);
    if (do_bwd) alloc_create(&ga);

    cudaStream_t stream = 0;
    ulong seed = 42;
    enc.init_weights(w, &seed, stream);

    // Non-zero realistic obs + gradients so entity insertion & atomics execute!
    float* h_obs_tmp = (float*)malloc((size_t)B * obs_size * sizeof(float));
    precision_t* h_obs_p = (precision_t*)malloc((size_t)B * obs_size * sizeof(precision_t));
    fill_test_batch(h_obs_tmp, B);
    for (size_t i = 0; i < (size_t)B * obs_size; i++) h_obs_p[i] = from_float(h_obs_tmp[i]);
    precision_t* d_obs = NULL;
    precision_t* d_grad = NULL;
    cudaMalloc(&d_obs, (size_t)B * obs_size * sizeof(precision_t));
    cudaMemcpy(d_obs, h_obs_p, (size_t)B * obs_size * sizeof(precision_t), cudaMemcpyHostToDevice);
    free(h_obs_tmp); free(h_obs_p);
    if (do_bwd) {
        precision_t* h_g = (precision_t*)malloc((size_t)B * hidden * sizeof(precision_t));
        uint32_t grng = 0xCAFEBABEu;
        for (size_t i = 0; i < (size_t)B * hidden; i++) h_g[i] = from_float(rand_signed(&grng));
        cudaMalloc(&d_grad, (size_t)B * hidden * sizeof(precision_t));
        cudaMemcpy(d_grad, h_g, (size_t)B * hidden * sizeof(precision_t), cudaMemcpyHostToDevice);
        free(h_g);
    }
    Prec inp = {.data = d_obs, .shape = {B, obs_size}};
    Prec grd = {.data = d_grad, .shape = {B, hidden}};

    // Warmup
    for (int i = 0; i < 3; i++) {
        enc.forward(w, acts, inp, stream);
        if (do_bwd) enc.backward(w, acts, grd, stream);
    }
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; i++) {
        enc.forward(w, acts, inp, stream);
        if (do_bwd) enc.backward(w, acts, grd, stream);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_obs);
    if (d_grad) cudaFree(d_grad);
    alloc_free(&pa);
    alloc_free(&aa);
    if (do_bwd) alloc_free(&ga);
    free(acts);
    free(w);
    return ms / iters;
}

int main(int argc, char** argv) {
    cublas_init_handle();
    const char* dump_dir = (argc > 1) ? argv[1] : NULL;
    int do_bench = (argc > 2 && strcmp(argv[2], "--bench") == 0);
    int obs_size = N3_MAP_SIZE + N3_PLAYER + N3_REWARD;
    int B = 64;
    int H = 64;

    float* h_obs_f = (float*)malloc((size_t)B * obs_size * sizeof(float));
    fill_test_batch(h_obs_f, B);

    // 1. Setup Spatial MLP encoder via real PufferLib vtable
    Encoder enc = {
        .forward = encoder_forward,
        .backward = encoder_backward,
        .init_weights = encoder_init_weights,
        .reg_params = encoder_reg_params,
        .reg_train = encoder_reg_train,
        .reg_rollout = encoder_reg_rollout,
        .create_weights = encoder_create_weights,
        .in_dim = obs_size, .out_dim = H,
        .activation_size = sizeof(EncoderActivations),
    };
    create_custom_encoder(&enc, "spatial");
    EncoderWeights* ew = (EncoderWeights*)enc.create_weights(&enc);
    EncoderActivations* ea = (EncoderActivations*)calloc(1, enc.activation_size);
    Allocator pa = {}, aa = {}, ga = {};
    enc.reg_params(ew, &pa);
    enc.reg_train(ew, ea, &aa, &ga, B);
    alloc_create(&pa);
    alloc_create(&aa);
    alloc_create(&ga);

    // Signed random weights & upstream grad
    uint32_t rng = 0xDEADBEEFu;
    float* h_w_f = (float*)malloc((size_t)H * N3S_WIDTH * sizeof(float));
    float* h_g_f = (float*)malloc((size_t)B * H * sizeof(float));
    for (int i = 0; i < H * N3S_WIDTH; i++) h_w_f[i] = rand_signed(&rng) * 0.1f;
    for (int i = 0; i < B * H; i++) h_g_f[i] = rand_signed(&rng);

    precision_t* h_obs_p = (precision_t*)malloc((size_t)B * obs_size * sizeof(precision_t));
    precision_t* h_w_p = (precision_t*)malloc((size_t)H * N3S_WIDTH * sizeof(precision_t));
    precision_t* h_g_p = (precision_t*)malloc((size_t)B * H * sizeof(precision_t));
    for (int i = 0; i < B * obs_size; i++) h_obs_p[i] = from_float(h_obs_f[i]);
    for (int i = 0; i < H * N3S_WIDTH; i++) h_w_p[i] = from_float(h_w_f[i]);
    for (int i = 0; i < B * H; i++) h_g_p[i] = from_float(h_g_f[i]);

    precision_t *d_obs = NULL, *d_g = NULL;
    cudaMalloc(&d_obs, (size_t)B * obs_size * sizeof(precision_t));
    cudaMalloc(&d_g, (size_t)B * H * sizeof(precision_t));
    cudaMemcpy(d_obs, h_obs_p, (size_t)B * obs_size * sizeof(precision_t), cudaMemcpyHostToDevice);
    cudaMemcpy(ew->weight.data, h_w_p, (size_t)H * N3S_WIDTH * sizeof(precision_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, h_g_p, (size_t)B * H * sizeof(precision_t), cudaMemcpyHostToDevice);

    cudaStream_t stream = 0;
    Prec inp = {.data = d_obs, .shape = {B, obs_size}};
    Prec grd = {.data = d_g, .shape = {B, H}};
    Prec out = enc.forward(ew, ea, inp, stream);
    enc.backward(ew, ea, grd, stream);
    cudaStreamSynchronize(stream);
    assert(cudaGetLastError() == cudaSuccess);

    // Gate 1: Compare extracted features against independent CPU reference
    precision_t* h_feat_p = (precision_t*)malloc((size_t)B * N3S_WIDTH * sizeof(precision_t));
    cudaMemcpy(h_feat_p, ea->saved_input.data, (size_t)B * N3S_WIDTH * sizeof(precision_t), cudaMemcpyDeviceToHost);
    float* h_feat_f = (float*)malloc((size_t)B * N3S_WIDTH * sizeof(float));
    float* h_ref_f = (float*)malloc(N3S_WIDTH * sizeof(float));
    float max_feat_diff = 0.0f;
    int col14_ok = 0;
    for (int b = 0; b < B; b++) {
        cpu_extract_ref(h_obs_f + (size_t)b * obs_size, h_ref_f);
        for (int j = 0; j < N3S_WIDTH; j++) {
            float gv = to_float(h_feat_p[(size_t)b * N3S_WIDTH + j]);
            float rv = to_float(from_float(h_ref_f[j]));
            assert(isfinite(gv) && isfinite(rv));
            h_feat_f[(size_t)b * N3S_WIDTH + j] = gv;
            float d = fabsf(gv - rv);
            if (d > max_feat_diff) max_feat_diff = d;
        }
        if (b == 1) {
            // Verify col-14 enemy, T5 tool, radar (cat 5 tool, cat 7 high-tier, cat 9 strong enemy, reg 5 east) and entity 0!
            int col14_cell = 5 * 15 + 14;
            float tile_enemy = h_feat_f[b * N3S_WIDTH + col14_cell * 8 + 4];
            float tile_tool = h_feat_f[b * N3S_WIDTH + col14_cell * 8 + 2];
            float rad_tool = h_feat_f[b * N3S_WIDTH + N3S_RADAR_OFF + 3 * (5 * 9 + 5) + 0];
            float rad_t5 = h_feat_f[b * N3S_WIDTH + N3S_RADAR_OFF + 3 * (7 * 9 + 5) + 0];
            float rad_en = h_feat_f[b * N3S_WIDTH + N3S_RADAR_OFF + 3 * (9 * 9 + 5) + 0];
            float ent0_present = h_feat_f[b * N3S_WIDTH + N3S_ENT_OFF + 0];
            float ent0_dx = h_feat_f[b * N3S_WIDTH + N3S_ENT_OFF + 8];
            col14_ok = (tile_enemy == 1.0f && fabsf(tile_tool - 6.0f / 16.0f) < 1e-2f
                && rad_tool == 1.0f && rad_t5 == 1.0f && rad_en == 1.0f
                && ent0_present == 1.0f && fabsf(ent0_dx - 1.0f) < 1e-5f);
        }
    }
    printf("[Gate 1] Feature extract max_abs_diff = %.3e | col14_captured = %d\n", max_feat_diff, col14_ok);
    assert(max_feat_diff == 0.0f);
    assert(col14_ok == 1);

    // CUDA Graph capture + replay determinism check (poison buffer before replay)
    cudaStream_t gstream;
    cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking);
    cublas_init_stream(gstream);
    cudaGraph_t graph;
    cudaGraphExec_t gexec;
    assert(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal) == cudaSuccess);
    enc.forward(ew, ea, inp, gstream);
    enc.backward(ew, ea, grd, gstream);
    assert(cudaStreamEndCapture(gstream, &graph) == cudaSuccess);
    assert(cudaGraphInstantiate(&gexec, graph, NULL, NULL, 0) == cudaSuccess);
    cudaMemsetAsync(ea->saved_input.data, 0xFF, (size_t)B * N3S_WIDTH * sizeof(precision_t), gstream);
    for (int rep = 0; rep < 8; rep++) {
        assert(cudaGraphLaunch(gexec, gstream) == cudaSuccess);
    }
    assert(cudaStreamSynchronize(gstream) == cudaSuccess);
    precision_t* h_feat_g = (precision_t*)malloc((size_t)B * N3S_WIDTH * sizeof(precision_t));
    cudaMemcpy(h_feat_g, ea->saved_input.data, (size_t)B * N3S_WIDTH * sizeof(precision_t), cudaMemcpyDeviceToHost);
    assert(memcmp(h_feat_g, h_feat_p, (size_t)B * N3S_WIDTH * sizeof(precision_t)) == 0);
    free(h_feat_g);
    cudaGraphExecDestroy(gexec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(gstream);
    printf("[Gate 1b] CUDA Graph capture + 8 replays bit-identical: PASS\n");

    // Copy forward out & dW back
    precision_t* h_out_p = (precision_t*)malloc((size_t)B * H * sizeof(precision_t));
    precision_t* h_dw_p = (precision_t*)malloc((size_t)H * N3S_WIDTH * sizeof(precision_t));
    cudaMemcpy(h_out_p, out.data, (size_t)B * H * sizeof(precision_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dw_p, ea->wgrad_scratch.data, (size_t)H * N3S_WIDTH * sizeof(precision_t), cudaMemcpyDeviceToHost);
    float* h_out_f = (float*)malloc((size_t)B * H * sizeof(float));
    float* h_dw_f = (float*)malloc((size_t)H * N3S_WIDTH * sizeof(float));
    for (int i = 0; i < B * H; i++) h_out_f[i] = to_float(h_out_p[i]);
    for (int i = 0; i < H * N3S_WIDTH; i++) h_dw_f[i] = to_float(h_dw_p[i]);

#ifdef PRECISION_FLOAT
    // Gate 2 (in-C): Double-precision central finite-difference directional derivative
    float* h_dir = (float*)malloc((size_t)H * N3S_WIDTH * sizeof(float));
    double analytic_dd = 0.0;
    for (int i = 0; i < H * N3S_WIDTH; i++) {
        h_dir[i] = rand_signed(&rng);
        analytic_dd += (double)h_dw_f[i] * (double)h_dir[i];
    }
    float eps = 1e-3f;
    float* h_wp = (float*)malloc((size_t)H * N3S_WIDTH * sizeof(float));
    float* h_wm = (float*)malloc((size_t)H * N3S_WIDTH * sizeof(float));
    for (int i = 0; i < H * N3S_WIDTH; i++) {
        h_wp[i] = h_w_f[i] + eps * h_dir[i];
        h_wm[i] = h_w_f[i] - eps * h_dir[i];
    }
    cudaMemcpy(ew->weight.data, h_wp, (size_t)H * N3S_WIDTH * sizeof(float), cudaMemcpyHostToDevice);
    enc.forward(ew, ea, inp, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_out_p, out.data, (size_t)B * H * sizeof(float), cudaMemcpyDeviceToHost);
    double loss_p = 0.0;
    for (int i = 0; i < B * H; i++) loss_p += (double)to_float(h_out_p[i]) * (double)h_g_f[i];

    cudaMemcpy(ew->weight.data, h_wm, (size_t)H * N3S_WIDTH * sizeof(float), cudaMemcpyHostToDevice);
    enc.forward(ew, ea, inp, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_out_p, out.data, (size_t)B * H * sizeof(float), cudaMemcpyDeviceToHost);
    double loss_m = 0.0;
    for (int i = 0; i < B * H; i++) loss_m += (double)to_float(h_out_p[i]) * (double)h_g_f[i];

    double fd_dd = (loss_p - loss_m) / (2.0 * (double)eps);
    double fd_rel = fabs(analytic_dd - fd_dd) / (fabs(analytic_dd) + 1e-12);
    printf("[Gate 2 FD] analytic=%.6f fd=%.6f rel_err=%.3e\n", analytic_dd, fd_dd, fd_rel);
    assert(fd_rel < 1e-4);
    free(h_dir); free(h_wp); free(h_wm);
#endif

    if (dump_dir) {
        char path[512];
        snprintf(path, sizeof(path), "%s/obs.bin", dump_dir); write_f32(path, h_obs_f, (size_t)B * obs_size);
        snprintf(path, sizeof(path), "%s/feat.bin", dump_dir); write_f32(path, h_feat_f, (size_t)B * N3S_WIDTH);
        snprintf(path, sizeof(path), "%s/w.bin", dump_dir); write_f32(path, h_w_f, (size_t)H * N3S_WIDTH);
        snprintf(path, sizeof(path), "%s/g.bin", dump_dir); write_f32(path, h_g_f, (size_t)B * H);
        snprintf(path, sizeof(path), "%s/out.bin", dump_dir); write_f32(path, h_out_f, (size_t)B * H);
        snprintf(path, sizeof(path), "%s/dw.bin", dump_dir); write_f32(path, h_dw_f, (size_t)H * N3S_WIDTH);
        printf("[Dump] Wrote parity tensors to %s\n", dump_dir);
    }

    if (do_bench) {
        size_t cnn_bytes = measure_reg_train_bytes("cnn", 32768, 512);
        size_t sp_bytes = measure_reg_train_bytes("spatial", 32768, 512);
        printf("[VRAM B=32768 H=512] CNN=%.2f MB | Spatial=%.2f MB | Ratio=%.2fx\n",
            cnn_bytes / 1e6, sp_bytes / 1e6, (double)cnn_bytes / (double)sp_bytes);

        int b_roll = 1024, b_train = 4096;
        float cnn_r = bench_encoder("cnn", b_roll, 512, 0, 20);
        float sp_r = bench_encoder("spatial", b_roll, 512, 0, 20);
        float cnn_t = bench_encoder("cnn", b_train, 512, 1, 10);
        float sp_t = bench_encoder("spatial", b_train, 512, 1, 10);
        printf("[Bench Rollout B=%d H=512] CNN=%.3f ms | Spatial=%.3f ms | Speedup=%.2fx\n",
            b_roll, cnn_r, sp_r, cnn_r / sp_r);
        printf("[Bench Train   B=%d H=512] CNN=%.3f ms | Spatial=%.3f ms | Speedup=%.2fx\n",
            b_train, cnn_t, sp_t, cnn_t / sp_t);
    }

    cudaFree(d_obs); cudaFree(d_g);
    alloc_free(&pa); alloc_free(&aa); alloc_free(&ga);
    free(ea); free(ew);
    free(h_obs_f); free(h_w_f); free(h_g_f);
    free(h_obs_p); free(h_w_p); free(h_g_p);
    free(h_feat_p); free(h_feat_f); free(h_ref_f);
    free(h_out_p); free(h_dw_p); free(h_out_f); free(h_dw_f);
    printf("ALL CHECKS PASSED!\n");
    return 0;
}
