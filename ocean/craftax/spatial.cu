// Included after craftax.cu. One CTA per packed observation.
#include "spatial.h"

namespace cx_spatial {
constexpr int empty = 0x7fffffff;

__global__ void extract(precision_t* __restrict__ features, const precision_t* __restrict__ obs) {
    __shared__ int nearest[180], records[14], lane[cells];
    __shared__ __align__(16) precision_t s_out[width];
    int i = threadIdx.x;
    auto* out = features + (int64_t)blockIdx.x * width;
    obs += (int64_t)blockIdx.x * OBS_SIZE;
    for (int j = i; j < 180; j += blockDim.x) nearest[j] = empty;
    if (i < 14) records[i] = empty;
    if (i < INVENTORY_OBS_SIZE) s_out[tail+i] = obs[cells*8+i];
    if (i < 9) s_out[tail+INVENTORY_OBS_SIZE+i] = from_float(0.f);
    bool is_floor6 = fabsf(to_float(obs[cells*8 + 48]) - 0.6f) < 0.05f;
    __syncthreads();

    if (i < cells) {
        const auto* tile = obs + i*8;
        float vf = to_float(tile[2]);
        bool visible = isfinite(vf) && vf != 0.f;
        int raw_b = visible ? (int)to_float(tile[0]) : 0;
        int b = (unsigned)raw_b < 37 ? raw_b : 0;
        int raw_item = visible ? (int)to_float(tile[1]) - 1 : 0;
        int item = (unsigned)raw_item < 5 ? raw_item : 0;
        int x = i%11 - 5, y = i/11 - 4;
        int region = (1 + sign(y))*3 + 1 + sign(x);
        int key = ((abs(x)+abs(y)) << 16) | (abs(x) << 12);
        int bc = visible ? block_category(b) : -1;
        int ic = visible ? item_category(item) : -1;
        if (bc >= 0) atomicMin(&nearest[bc*9+region], key | i);
        if (ic >= 0) atomicMin(&nearest[ic*9+region], key | i);

        bool blocked = visible && solid_on_floor(b, is_floor6);
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            int type = (int)to_float(tile[3+c]) - 1;
            if (!visible || (unsigned)type >= 8) continue;
            if (c < 3) blocked = true;
            // Atomic insertion: keep the smaller key, pass the larger to
            // the next slot. Final order is distance, |x|, subtype, cell.
            int value = key | (type << 8) | i;
            for (int j = first_slot(c); j < first_slot(c+1); ++j) {
                int old = atomicMin(&records[j], value);
                if (old == empty) break;
                value = max(value, old);
            }
        }
        lane[i] = !visible ? 0 : blocked ? -1 : 1;
        auto* t = s_out + i*12;
        t[0] = from_float(float(visible));
        t[1] = from_float(float(visible && (blocked || b == BLOCK_WATER || b == BLOCK_LAVA)));
        t[2] = from_float(float(blocked));
        unsigned bits = ((unsigned)b & 63u) | (((unsigned)item & 7u) << 6);
        #pragma unroll
        for (int k = 0; k < 9; ++k) t[3+k] = from_float(float((bits >> k) & 1u));
    }
    __syncthreads();

    for (int j = i; j < 180; j += blockDim.x) {
        int cell = nearest[j] == empty ? cells/2 : nearest[j] & 255;
        auto* r = s_out + radar + 3*j;
        r[0] = from_float(float(nearest[j] != empty));
        r[1] = from_float((cell%11 - 5) / 5.f);
        r[2] = from_float((cell/11 - 4) / 4.f);
    }
    // Overlap entity formatting (warp 2, 14 lanes) with radar pass's second iteration (warps 0-1).
    if (i >= 64 && i < 78) {
        int e = i - 64;
        int key = records[e], cell = key & 255;
        int x = cell%11 - 5, y = cell/11 - 4, d = abs(x)+abs(y);
        auto* r = s_out + entities + 16*e;
        if (key == empty) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) r[k] = from_float(0.f);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) r[k] = from_float(float(k == ((key >> 8) & 7)));
            r[8] = from_float(x / 5.f);
            r[9] = from_float(y / 4.f);
            r[10] = from_float(abs(x) / 5.f);
            r[11] = from_float(abs(y) / 4.f);
            r[12] = from_float(float(y == 0));
            r[13] = from_float(float(x == 0));
            r[14] = from_float(float(d == 4 || d == 5));
            int clear = (x == 0 || y == 0);
            if (clear) {
                int step = sign(x) + 11*sign(y);
                for (int k = 1; k < d; ++k) clear = min(clear, lane[cells/2 + k*step]);
            }
            r[15] = from_float(float(clear));
        }
    }
    __syncthreads();

    // Coalesced 16-byte global flush (width=2048 -> 256 uint4s in BF16, 512 uint4s in FP32).
    constexpr int vec_elems = (int)(sizeof(uint4) / sizeof(precision_t));
    constexpr int vec_count = width / vec_elems;
    const uint4* src4 = (const uint4*)s_out;
    uint4* dst4 = (uint4*)out;
    for (int j = i; j < vec_count; j += blockDim.x) dst4[j] = src4[j];
}

static Prec forward(void* w, void* acts, Prec input, cudaStream_t stream) {
    auto* a = (EncoderActivations*)acts;
    auto* ew = (EncoderWeights*)w;
    extract<<<input.shape[0], 128, 0, stream>>>(a->saved_input.data, input.data);
    puf_mm(&a->saved_input, &ew->weight, &a->out, stream);
    return a->out;
}

static void train(void* w, void* acts, Allocator* alloc, Allocator* grads, int batch) {
    encoder_reg_train(w, acts, alloc, grads, batch);
    auto* a = (EncoderActivations*)acts;
    a->saved_input = {.shape = {batch, width}};
    alloc_register(alloc, &a->saved_input);
}

static void rollout(void* w, void* acts, Allocator* alloc, int batch) {
    encoder_reg_rollout(w, acts, alloc, batch);
    auto* a = (EncoderActivations*)acts;
    a->saved_input = {.shape = {batch, width}};
    alloc_register(alloc, &a->saved_input);
}

static void* weights(void* self) {
    auto* ew = (EncoderWeights*)encoder_create_weights(self);
    ew->in_dim = width;
    return ew;
}
} // namespace cx_spatial

#include "spatial_swiglu.cu"
#include "spatial_mixer.cu"

static void select_craftax_encoder_by_name(Encoder* enc, const char* name) {
    if (!name || !strcmp(name, "rescnn")) return create_craftax_encoder(enc);
    if (!strcmp(name, "spatial_swiglu")) return cx_swiglu::configure(enc);
    if (!strcmp(name, "spatial_mixer")) return cx_mixer::configure(enc);
    if (strcmp(name, "spatial_mlp")) {
        fprintf(stderr, "Invalid craftax encoder '%s' (expected rescnn, spatial_mlp, spatial_swiglu or spatial_mixer)\n", name);
        exit(1);
    }
    fprintf(stderr, "craftax: using spatial_mlp (obs=%d features=%d hidden=%d)\n",
        enc->in_dim, cx_spatial::width, enc->out_dim);
    // Keep the standard linear trainer, including its dW-only backward.
    enc->forward = cx_spatial::forward;
    enc->reg_train = cx_spatial::train;
    enc->reg_rollout = cx_spatial::rollout;
    enc->create_weights = cx_spatial::weights;
}

static void select_craftax_encoder(Encoder* enc, Ini* ini) {
    const char* name = ini ? puf_ini_get_str(ini, "policy", "craftax_encoder") : "rescnn";
    select_craftax_encoder_by_name(enc, name);
}
