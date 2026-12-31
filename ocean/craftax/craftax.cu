// Craftax CUDA encoder: one-hot-by-category bag-of-embeddings -> 2-layer 3x3
// residual CNN -> concat with 51 scalars -> projection.
// Packed obs is 9x11 cells x 8 integer channels (block, item, visible, 5 mobs)
// plus a 51-float inventory/status tail. Included by src/ocean.cu.

static constexpr int CX_OBS_ROWS = 9, CX_OBS_COLS = 11;
static constexpr int CX_NUM_CELLS = CX_OBS_ROWS * CX_OBS_COLS;   // 99
static constexpr int CX_CHANNELS = 8;                            // block,item,vis,5 mobs
static constexpr int CX_MAP_FLOATS = CX_NUM_CELLS * CX_CHANNELS; // 792
static constexpr int CX_NUM_SCALARS = INVENTORY_OBS_SIZE;        // inventory/status + discovered potion IDs
static constexpr int CX_EMB_DIM = 16;
static constexpr int CX_VOCAB_TOTAL = 154;                       // sum of per-channel vocabs
static constexpr int CX_EMBED_N = CX_VOCAB_TOTAL * CX_EMB_DIM;   // 2464
static constexpr int CX_C1_OC = 32;
static constexpr int CX_C2_OC = 32;
static constexpr int CX_C1_COL_W = 9 * CX_EMB_DIM;               // 144
static constexpr int CX_C2_COL_W = 9 * CX_C1_OC;                 // 288
static constexpr int CX_MAP_EMB = CX_NUM_CELLS * CX_EMB_DIM;     // 1584
static constexpr int CX_MAP_FEAT = CX_NUM_CELLS * CX_C2_OC;      // 3168
static constexpr int CX_CONCAT = CX_MAP_FEAT + CX_NUM_SCALARS;   // 3255
static constexpr int CX_CHUNK = 2048;
static_assert(CX_MAP_FLOATS + CX_NUM_SCALARS == OBS_SIZE,
    "craftax encoder expects packed 9x11x8 + INVENTORY_OBS_SIZE observations");
// Per-channel base offset into the shared embedding table (vocab caps:
// block<64, item+1<8, visible<2, mob+1<16).
__constant__ int CX_OFFSETS[CX_CHANNELS] = {0, 64, 72, 74, 90, 106, 122, 138};
// 2^24 fixed-point: integer atomics are associative (nmmo3 embed scatter).
#define CX_FXP 16777216.0f

__global__ void craftax_fxp_to_precision_kernel(
        precision_t* __restrict__ dst, const long long* __restrict__ src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float((float)((double)src[idx] * (1.0 / (double)CX_FXP)));
    }
}

__global__ void craftax_embed_bag_kernel(
        precision_t* __restrict__ emb, const precision_t* __restrict__ obs,
        const precision_t* __restrict__ embed_w, int B, int obs_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * CX_NUM_CELLS * CX_EMB_DIM) return;
    int d = idx % CX_EMB_DIM;
    int cell = (idx / CX_EMB_DIM) % CX_NUM_CELLS;
    int b = idx / (CX_NUM_CELLS * CX_EMB_DIM);
    const precision_t* ids = obs + (int64_t)b * obs_size + cell * CX_CHANNELS;
    float sum = 0.0f;
    #pragma unroll
    for (int ch = 0; ch < CX_CHANNELS; ch++) {
        int row = CX_OFFSETS[ch] + (int)to_float(ids[ch]);
        sum += to_float(embed_w[row * CX_EMB_DIM + d]);
    }
    emb[(int64_t)b * CX_MAP_EMB + cell * CX_EMB_DIM + d] = from_float(sum);
}

__global__ void craftax_copy_scalars_kernel(
        precision_t* __restrict__ concat, const precision_t* __restrict__ obs,
        int B, int obs_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * CX_NUM_SCALARS) return;
    int j = idx % CX_NUM_SCALARS;
    int b = idx / CX_NUM_SCALARS;
    concat[(int64_t)b * CX_CONCAT + CX_MAP_FEAT + j] =
        obs[(int64_t)b * obs_size + CX_MAP_FLOATS + j];
}

// 144 threads = 9 groups of 16 channels; stages one sample in smem to avoid
// 64-bit div/mod on every element.
__global__ void craftax_im2col1_kernel(
        precision_t* __restrict__ col1, const precision_t* __restrict__ emb,
        int cb) {
    __shared__ precision_t s_x[CX_NUM_CELLS * CX_EMB_DIM];
    int b = blockIdx.x;
    if (b >= cb) {
        return;
    }
    int tid = threadIdx.x;
    const precision_t* src = emb + (int64_t)b * CX_MAP_EMB;
    for (int i = tid; i < CX_MAP_EMB; i += 144) {
        s_x[i] = src[i];
    }
    __syncthreads();
    int ch = tid & 15;
    int k = tid >> 4;
    int dr = (k / 3) - 1;
    int dc = (k % 3) - 1;
    precision_t* dst = col1 + (int64_t)b * CX_NUM_CELLS * CX_C1_COL_W
        + k * CX_EMB_DIM + ch;
    for (int oh = 0; oh < CX_OBS_ROWS; oh++) {
        int ih = oh + dr;
        bool rok = ih >= 0 && ih < CX_OBS_ROWS;
        for (int ow = 0; ow < CX_OBS_COLS; ow++) {
            int iw = ow + dc;
            dst[(oh * CX_OBS_COLS + ow) * CX_C1_COL_W] =
                (rok && iw >= 0 && iw < CX_OBS_COLS)
                ? s_x[(ih * CX_OBS_COLS + iw) * CX_EMB_DIM + ch]
                : from_float(0.0f);
        }
    }
}

// 288 threads = 9 warps x 32 channels. When apply_relu != 0, applies ReLU
// in-place to conv1_out while populating col2 in the same shared-mem pass.
__global__ void craftax_im2col2_kernel(
        precision_t* __restrict__ col2, precision_t* __restrict__ x,
        int cb, int apply_relu) {
    __shared__ precision_t s_x[CX_NUM_CELLS * CX_C1_OC];
    int b = blockIdx.x;
    if (b >= cb) {
        return;
    }
    int tid = threadIdx.x;
    precision_t* src = x + (int64_t)b * CX_MAP_FEAT;
    for (int i = tid; i < CX_MAP_FEAT; i += 288) {
        precision_t v = src[i];
        if (apply_relu) {
            float fv = to_float(v);
            v = from_float(fv > 0.0f ? fv : 0.0f);
            src[i] = v;
        }
        s_x[i] = v;
    }
    __syncthreads();
    int ch = tid & 31;
    int k = tid >> 5;
    int dr = (k / 3) - 1;
    int dc = (k % 3) - 1;
    precision_t* dst = col2 + (int64_t)b * CX_NUM_CELLS * CX_C2_COL_W
        + k * CX_C1_OC + ch;
    for (int oh = 0; oh < CX_OBS_ROWS; oh++) {
        int ih = oh + dr;
        bool rok = ih >= 0 && ih < CX_OBS_ROWS;
        for (int ow = 0; ow < CX_OBS_COLS; ow++) {
            int iw = ow + dc;
            dst[(oh * CX_OBS_COLS + ow) * CX_C2_COL_W] =
                (rok && iw >= 0 && iw < CX_OBS_COLS)
                ? s_x[(ih * CX_OBS_COLS + iw) * CX_C1_OC + ch]
                : from_float(0.0f);
        }
    }
}

__global__ void craftax_res_relu_to_concat_kernel(
        precision_t* __restrict__ concat, const precision_t* __restrict__ mm2,
        const precision_t* __restrict__ conv1_chunk, int cb) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)cb * CX_MAP_FEAT;
    if (idx >= total) return;
    int c = (int)(idx % CX_MAP_FEAT);
    int i = (int)(idx / CX_MAP_FEAT);
    float v = to_float(mm2[idx]) + to_float(conv1_chunk[idx]);
    concat[(int64_t)i * CX_CONCAT + c] = from_float(fmaxf(0.0f, v));
}

__global__ void craftax_extract_relu_grad_kernel(
        precision_t* __restrict__ grad_mm2, const precision_t* __restrict__ grad_concat,
        const precision_t* __restrict__ concat, int cb) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)cb * CX_MAP_FEAT;
    if (idx >= total) return;
    int c = (int)(idx % CX_MAP_FEAT);
    int i = (int)(idx / CX_MAP_FEAT);
    int64_t off = (int64_t)i * CX_CONCAT + c;
    grad_mm2[idx] = to_float(concat[off]) > 0.0f ? grad_concat[off] : from_float(0.0f);
}

__global__ void craftax_add_prec_to_f32_kernel(
        float* __restrict__ dst, const precision_t* __restrict__ src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] += to_float(src[idx]);
    }
}

__global__ void craftax_f32_to_prec_kernel(
        precision_t* __restrict__ dst, const float* __restrict__ src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float(src[idx]);
    }
}

__global__ void craftax_col2im_3x3_res_relu_bwd_kernel(
        precision_t* __restrict__ grad_mm1,
        const precision_t* __restrict__ grad_col2,
        const precision_t* __restrict__ grad_mm2,
        const precision_t* __restrict__ conv1_chunk, int cb) {
    int b = blockIdx.x;
    if (b >= cb) {
        return;
    }
    int tid = threadIdx.x;
    int ch = tid & 31;
    int grp = tid >> 5;
    const precision_t* gc2 = grad_col2 + (int64_t)b * CX_NUM_CELLS * CX_C2_COL_W;
    const precision_t* gm2 = grad_mm2 + (int64_t)b * CX_MAP_FEAT;
    const precision_t* c1 = conv1_chunk + (int64_t)b * CX_MAP_FEAT;
    precision_t* gm1 = grad_mm1 + (int64_t)b * CX_MAP_FEAT;
    for (int cell = grp; cell < CX_NUM_CELLS; cell += 4) {
        int off = cell * CX_C2_OC + ch;
        if (to_float(c1[off]) <= 0.0f) {
            gm1[off] = from_float(0.0f);
            continue;
        }
        int ih = cell / CX_OBS_COLS;
        int iw = cell % CX_OBS_COLS;
        float sum = to_float(gm2[off]);
        #pragma unroll
        for (int dr = -1; dr <= 1; dr++) {
            int oh = ih - dr;
            if (oh < 0 || oh >= CX_OBS_ROWS) {
                continue;
            }
            #pragma unroll
            for (int dc = -1; dc <= 1; dc++) {
                int ow = iw - dc;
                if (ow < 0 || ow >= CX_OBS_COLS) {
                    continue;
                }
                int k = (dr + 1) * 3 + (dc + 1);
                sum += to_float(
                    gc2[((oh * CX_OBS_COLS + ow) * 9 + k) * CX_C2_OC + ch]);
            }
        }
        gm1[off] = from_float(sum);
    }
}

__global__ void craftax_col2im_3x3_kernel(
        precision_t* __restrict__ grad_emb,
        const precision_t* __restrict__ grad_col1, int cb) {
    int b = blockIdx.x;
    if (b >= cb) {
        return;
    }
    int tid = threadIdx.x;
    int ch = tid & 15;
    int grp = tid >> 4;
    const precision_t* gc1 = grad_col1 + (int64_t)b * CX_NUM_CELLS * CX_C1_COL_W;
    precision_t* ge = grad_emb + (int64_t)b * CX_MAP_EMB;
    for (int cell = grp; cell < CX_NUM_CELLS; cell += 8) {
        int ih = cell / CX_OBS_COLS;
        int iw = cell % CX_OBS_COLS;
        float sum = 0.0f;
        #pragma unroll
        for (int dr = -1; dr <= 1; dr++) {
            int oh = ih - dr;
            if (oh < 0 || oh >= CX_OBS_ROWS) {
                continue;
            }
            #pragma unroll
            for (int dc = -1; dc <= 1; dc++) {
                int ow = iw - dc;
                if (ow < 0 || ow >= CX_OBS_COLS) {
                    continue;
                }
                int k = (dr + 1) * 3 + (dc + 1);
                sum += to_float(
                    gc1[((oh * CX_OBS_COLS + ow) * 9 + k) * CX_EMB_DIM + ch]);
            }
        }
        ge[cell * CX_EMB_DIM + ch] = from_float(sum);
    }
}

// Per-block int64 histogram over the 154x16 table, then one global integer
// atomic per table entry. Integer add is associative so scatter order does
// not change bits.
__global__ void craftax_embed_bag_backward_kernel(
        long long* __restrict__ embed_wgrad_i,
        const precision_t* __restrict__ grad_emb,
        const precision_t* __restrict__ obs, int B, int obs_size) {
    __shared__ long long acc[CX_EMBED_N];
    for (int i = threadIdx.x; i < CX_EMBED_N; i += blockDim.x) {
        acc[i] = 0;
    }
    __syncthreads();
    int total = B * CX_NUM_CELLS * CX_EMB_DIM;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
            idx += blockDim.x * gridDim.x) {
        int d = idx % CX_EMB_DIM;
        int cell = (idx / CX_EMB_DIM) % CX_NUM_CELLS;
        int b = idx / (CX_NUM_CELLS * CX_EMB_DIM);
        const precision_t* ids = obs + (int64_t)b * obs_size + cell * CX_CHANNELS;
        long long g = __float2ll_rn(to_float(grad_emb[
            (int64_t)b * CX_MAP_EMB + cell * CX_EMB_DIM + d]) * CX_FXP);
        #pragma unroll
        for (int ch = 0; ch < CX_CHANNELS; ch++) {
            int row = CX_OFFSETS[ch] + (int)to_float(ids[ch]);
            atomicAdd((unsigned long long*)&acc[row * CX_EMB_DIM + d],
                (unsigned long long)g);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < CX_EMBED_N; i += blockDim.x) {
        if (acc[i] != 0) {
            atomicAdd((unsigned long long*)&embed_wgrad_i[i],
                (unsigned long long)acc[i]);
        }
    }
}

struct CraftaxEncoderWeights {
    Prec embed_w, conv1_w, conv2_w, proj_w;
    int obs_size, hidden;
};

struct CraftaxEncoderActivations {
    Prec emb, conv1_out, concat, out;
    Prec col1, col2, mm1, mm2;
    Prec saved_obs, grad_concat;
    Prec embed_wgrad, conv1_wgrad, conv2_wgrad, proj_wgrad;
    Long embed_wgrad_i;
    Float conv1_wgrad_f32, conv2_wgrad_f32;
    int chunk;
};

static Prec craftax_encoder_forward(
        void* w, void* activations, Prec input, cudaStream_t stream) {
    CraftaxEncoderWeights* ew = (CraftaxEncoderWeights*)w;
    CraftaxEncoderActivations* a = (CraftaxEncoderActivations*)activations;
    int B = input.shape[0];
    int chunk = a->chunk > 0 ? a->chunk : CX_CHUNK;
    if (a->saved_obs.data) puf_copy(&a->saved_obs, &input, stream);

    craftax_embed_bag_kernel<<<grid_size(B * CX_NUM_CELLS * CX_EMB_DIM), BLOCK_SIZE, 0, stream>>>(
        a->emb.data, input.data, ew->embed_w.data, B, ew->obs_size);

    for (int b0 = 0; b0 < B; b0 += chunk) {
        int cb = B - b0 < chunk ? B - b0 : chunk;
        int rows = cb * CX_NUM_CELLS;
        precision_t* emb_c = a->emb.data + (int64_t)b0 * CX_MAP_EMB;
        precision_t* c1_c = a->conv1_out.data + (int64_t)b0 * CX_MAP_FEAT;
        precision_t* cat_c = a->concat.data + (int64_t)b0 * CX_CONCAT;

        craftax_im2col1_kernel<<<cb, 144, 0, stream>>>(a->col1.data, emb_c, cb);
        Prec col1_v = {.data = a->col1.data, .shape = {rows, CX_C1_COL_W}};
        Prec c1_v = {.data = c1_c, .shape = {rows, CX_C1_OC}};
        puf_mm(&col1_v, &ew->conv1_w, &c1_v, stream);

        craftax_im2col2_kernel<<<cb, 288, 0, stream>>>(
            a->col2.data, c1_c, cb, 1);
        Prec col2_v = {.data = a->col2.data, .shape = {rows, CX_C2_COL_W}};
        Prec mm2_v = {.data = a->mm2.data, .shape = {rows, CX_C2_OC}};
        puf_mm(&col2_v, &ew->conv2_w, &mm2_v, stream);

        craftax_res_relu_to_concat_kernel<<<grid_size((int64_t)cb * CX_MAP_FEAT), BLOCK_SIZE, 0, stream>>>(
            cat_c, a->mm2.data, c1_c, cb);
    }

    craftax_copy_scalars_kernel<<<grid_size(B * CX_NUM_SCALARS), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, input.data, B, ew->obs_size);

    puf_mm(&a->concat, &ew->proj_w, &a->out, stream);
    return a->out;
}

static void craftax_encoder_backward(
        void* w, void* activations, Prec grad, cudaStream_t stream) {
    CraftaxEncoderWeights* ew = (CraftaxEncoderWeights*)w;
    CraftaxEncoderActivations* a = (CraftaxEncoderActivations*)activations;
    int B = grad.shape[0];
    int chunk = a->chunk > 0 ? a->chunk : CX_CHUNK;

    puf_mm_tn(&grad, &a->concat, &a->proj_wgrad, stream);
    puf_mm_nn(&grad, &ew->proj_w, &a->grad_concat, stream);

    int c1_wn = CX_C1_OC * CX_C1_COL_W;
    int c2_wn = CX_C2_OC * CX_C2_COL_W;
    cudaMemsetAsync(a->conv1_wgrad_f32.data, 0, c1_wn * sizeof(float), stream);
    cudaMemsetAsync(a->conv2_wgrad_f32.data, 0, c2_wn * sizeof(float), stream);

    for (int b0 = 0; b0 < B; b0 += chunk) {
        int cb = B - b0 < chunk ? B - b0 : chunk;
        int rows = cb * CX_NUM_CELLS;
        precision_t* emb_c = a->emb.data + (int64_t)b0 * CX_MAP_EMB;
        precision_t* c1_c = a->conv1_out.data + (int64_t)b0 * CX_MAP_FEAT;
        const precision_t* cat_c = a->concat.data + (int64_t)b0 * CX_CONCAT;
        const precision_t* gcat_c = a->grad_concat.data + (int64_t)b0 * CX_CONCAT;

        craftax_extract_relu_grad_kernel<<<grid_size((int64_t)cb * CX_MAP_FEAT), BLOCK_SIZE, 0, stream>>>(
            a->mm2.data, gcat_c, cat_c, cb);
        craftax_im2col2_kernel<<<cb, 288, 0, stream>>>(
            a->col2.data, c1_c, cb, 0);

        Prec mm2_v = {.data = a->mm2.data, .shape = {rows, CX_C2_OC}};
        Prec col2_v = {.data = a->col2.data, .shape = {rows, CX_C2_COL_W}};
        puf_mm_tn(&mm2_v, &col2_v, &a->conv2_wgrad, stream);
        craftax_add_prec_to_f32_kernel<<<grid_size(c2_wn), BLOCK_SIZE, 0, stream>>>(
            a->conv2_wgrad_f32.data, a->conv2_wgrad.data, c2_wn);
        puf_mm_nn(&mm2_v, &ew->conv2_w, &col2_v, stream);

        craftax_col2im_3x3_res_relu_bwd_kernel<<<cb, 128, 0, stream>>>(
            a->mm1.data, a->col2.data, a->mm2.data, c1_c, cb);

        craftax_im2col1_kernel<<<cb, 144, 0, stream>>>(
            a->col1.data, emb_c, cb);
        Prec mm1_v = {.data = a->mm1.data, .shape = {rows, CX_C1_OC}};
        Prec col1_v = {.data = a->col1.data, .shape = {rows, CX_C1_COL_W}};
        puf_mm_tn(&mm1_v, &col1_v, &a->conv1_wgrad, stream);
        craftax_add_prec_to_f32_kernel<<<grid_size(c1_wn), BLOCK_SIZE, 0, stream>>>(
            a->conv1_wgrad_f32.data, a->conv1_wgrad.data, c1_wn);
        puf_mm_nn(&mm1_v, &ew->conv1_w, &col1_v, stream);

        craftax_col2im_3x3_kernel<<<cb, 128, 0, stream>>>(
            emb_c, a->col1.data, cb);
    }

    craftax_f32_to_prec_kernel<<<grid_size(c1_wn), BLOCK_SIZE, 0, stream>>>(
        a->conv1_wgrad.data, a->conv1_wgrad_f32.data, c1_wn);
    craftax_f32_to_prec_kernel<<<grid_size(c2_wn), BLOCK_SIZE, 0, stream>>>(
        a->conv2_wgrad.data, a->conv2_wgrad_f32.data, c2_wn);

    cudaMemsetAsync(a->embed_wgrad_i.data, 0, CX_EMBED_N * sizeof(long), stream);
    int blocks = (B * CX_NUM_CELLS * CX_EMB_DIM) / BLOCK_SIZE;
    if (blocks < 1) blocks = 1;
    if (blocks > 2048) blocks = 2048;
    craftax_embed_bag_backward_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        (long long*)a->embed_wgrad_i.data, a->emb.data, a->saved_obs.data,
        B, ew->obs_size);
    craftax_fxp_to_precision_kernel<<<grid_size(CX_EMBED_N), BLOCK_SIZE, 0, stream>>>(
        a->embed_wgrad.data, (long long*)a->embed_wgrad_i.data, CX_EMBED_N);
}

static void craftax_encoder_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    CraftaxEncoderWeights* ew = (CraftaxEncoderWeights*)w;
    puf_normal_init(&ew->embed_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->conv1_w, sqrtf(2.0f), (*seed)++, stream);
    puf_kaiming_init(&ew->conv2_w, sqrtf(2.0f), (*seed)++, stream);
    Prec pw = {.data = ew->proj_w.data, .shape = {ew->hidden, CX_CONCAT}};
    puf_kaiming_init(&pw, 1.0f, (*seed)++, stream);
}

static void craftax_encoder_reg_params(void* w, Allocator* alloc) {
    CraftaxEncoderWeights* ew = (CraftaxEncoderWeights*)w;
    ew->embed_w = {.shape = {CX_VOCAB_TOTAL, CX_EMB_DIM}};
    ew->conv1_w = {.shape = {CX_C1_OC, CX_C1_COL_W}};
    ew->conv2_w = {.shape = {CX_C2_OC, CX_C2_COL_W}};
    ew->proj_w  = {.shape = {ew->hidden, CX_CONCAT}};
    alloc_register(alloc, &ew->embed_w);
    alloc_register(alloc, &ew->conv1_w);
    alloc_register(alloc, &ew->conv2_w);
    alloc_register(alloc, &ew->proj_w);
}

static void craftax_encoder_reg_train(
        void* w, void* activations, Allocator* acts, Allocator* grads, int B_TT) {
    CraftaxEncoderWeights* ew = (CraftaxEncoderWeights*)w;
    CraftaxEncoderActivations* a = (CraftaxEncoderActivations*)activations;
    *a = {};
    int chunk = B_TT < CX_CHUNK ? B_TT : CX_CHUNK;
    a->chunk = chunk;
    a->emb             = {.shape = {B_TT, CX_MAP_EMB}};
    a->conv1_out       = {.shape = {B_TT, CX_MAP_FEAT}};
    a->concat          = {.shape = {B_TT, CX_CONCAT}};
    a->out             = {.shape = {B_TT, ew->hidden}};
    a->col1            = {.shape = {chunk * CX_NUM_CELLS, CX_C1_COL_W}};
    a->col2            = {.shape = {chunk * CX_NUM_CELLS, CX_C2_COL_W}};
    a->mm1             = {.shape = {chunk * CX_NUM_CELLS, CX_C1_OC}};
    a->mm2             = {.shape = {chunk * CX_NUM_CELLS, CX_C2_OC}};
    a->saved_obs       = {.shape = {B_TT, ew->obs_size}};
    a->grad_concat     = {.shape = {B_TT, CX_CONCAT}};
    a->embed_wgrad_i   = {.shape = {CX_VOCAB_TOTAL, CX_EMB_DIM}};
    a->conv1_wgrad_f32 = {.shape = {CX_C1_OC, CX_C1_COL_W}};
    a->conv2_wgrad_f32 = {.shape = {CX_C2_OC, CX_C2_COL_W}};
    alloc_register(acts, &a->emb);
    alloc_register(acts, &a->conv1_out);
    alloc_register(acts, &a->concat);
    alloc_register(acts, &a->out);
    alloc_register(acts, &a->col1);
    alloc_register(acts, &a->col2);
    alloc_register(acts, &a->mm1);
    alloc_register(acts, &a->mm2);
    alloc_register(acts, &a->saved_obs);
    alloc_register(acts, &a->grad_concat);
    alloc_register(acts, &a->embed_wgrad_i);
    alloc_register(acts, &a->conv1_wgrad_f32);
    alloc_register(acts, &a->conv2_wgrad_f32);

    a->embed_wgrad = {.shape = {CX_VOCAB_TOTAL, CX_EMB_DIM}};
    a->conv1_wgrad = {.shape = {CX_C1_OC, CX_C1_COL_W}};
    a->conv2_wgrad = {.shape = {CX_C2_OC, CX_C2_COL_W}};
    a->proj_wgrad  = {.shape = {ew->hidden, CX_CONCAT}};
    alloc_register(grads, &a->embed_wgrad);
    alloc_register(grads, &a->conv1_wgrad);
    alloc_register(grads, &a->conv2_wgrad);
    alloc_register(grads, &a->proj_wgrad);
}

static void craftax_encoder_reg_rollout(
        void* w, void* activations, Allocator* alloc, int B) {
    CraftaxEncoderWeights* ew = (CraftaxEncoderWeights*)w;
    CraftaxEncoderActivations* a = (CraftaxEncoderActivations*)activations;
    *a = {};
    int chunk = B < CX_CHUNK ? B : CX_CHUNK;
    a->chunk = chunk;
    a->emb       = {.shape = {B, CX_MAP_EMB}};
    a->conv1_out = {.shape = {B, CX_MAP_FEAT}};
    a->concat    = {.shape = {B, CX_CONCAT}};
    a->out       = {.shape = {B, ew->hidden}};
    a->col1      = {.shape = {chunk * CX_NUM_CELLS, CX_C1_COL_W}};
    a->col2      = {.shape = {chunk * CX_NUM_CELLS, CX_C2_COL_W}};
    a->mm1       = {.shape = {chunk * CX_NUM_CELLS, CX_C1_OC}};
    a->mm2       = {.shape = {chunk * CX_NUM_CELLS, CX_C2_OC}};
    alloc_register(alloc, &a->emb);
    alloc_register(alloc, &a->conv1_out);
    alloc_register(alloc, &a->concat);
    alloc_register(alloc, &a->out);
    alloc_register(alloc, &a->col1);
    alloc_register(alloc, &a->col2);
    alloc_register(alloc, &a->mm1);
    alloc_register(alloc, &a->mm2);
}

static void* craftax_encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    CraftaxEncoderWeights* ew =
        (CraftaxEncoderWeights*)calloc(1, sizeof(CraftaxEncoderWeights));
    ew->obs_size = e->in_dim;
    ew->hidden = e->out_dim;
    return ew;
}

static void create_craftax_encoder(Encoder* enc) {
    fprintf(stderr,
        "craftax: using 3x3 ResCNN encoder (obs=%d hidden=%d concat=%d)\n",
        enc->in_dim, enc->out_dim, CX_CONCAT);
    *enc = Encoder{
        .forward = craftax_encoder_forward,
        .backward = craftax_encoder_backward,
        .init_weights = craftax_encoder_init_weights,
        .reg_params = craftax_encoder_reg_params,
        .reg_train = craftax_encoder_reg_train,
        .reg_rollout = craftax_encoder_reg_rollout,
        .create_weights = craftax_encoder_create_weights,
        .in_dim = enc->in_dim, .out_dim = enc->out_dim,
        .activation_size = sizeof(CraftaxEncoderActivations),
    };
}

// train.rnd categorical input features (src/rnd.cu): 4-dim random embedding
// per cell (summed across the 8 discrete channels) + 51 scalar tail = 447 dims.
// Keeping each cell's slots separate preserves 1-cell rare entity spikes
// through RND whitening while keeping the vocab table (154x4 = 2.4 KB) in smem.
static constexpr int CX_RND_E = 4;
static constexpr int CX_RND_D = CX_NUM_CELLS * CX_RND_E + CX_NUM_SCALARS;
__constant__ int CX_ENDS[CX_CHANNELS] = {64, 72, 74, 90, 106, 122, 138, 154};
__device__ float cx_rnd_vocab[CX_VOCAB_TOTAL * CX_RND_E];

static unsigned cx_rnd_u32(unsigned* s) {
    unsigned x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static void craftax_rnd_init(void) {
    int vn = CX_VOCAB_TOTAL * CX_RND_E;
    float hv[CX_VOCAB_TOTAL * CX_RND_E];
    unsigned rng = 0x43524E44u;
    for (int i = 0; i < vn; i += 2) {
        float u1 = ((cx_rnd_u32(&rng) >> 8) + 1.0f) * (1.0f / 16777217.0f);
        float u2 = (cx_rnd_u32(&rng) >> 8) * (1.0f / 16777216.0f);
        float r = sqrtf(-2.0f * logf(u1));
        float a = 6.2831853f * u2;
        hv[i] = r * cosf(a);
        if (i + 1 < vn) {
            hv[i + 1] = r * sinf(a);
        }
    }
    cudaError_t status = cudaMemcpyToSymbol(cx_rnd_vocab, hv, sizeof(hv));
    if (status != cudaSuccess) {
        fprintf(stderr, "Craftax RND vocabulary: %s\n", cudaGetErrorString(status));
        exit(1);
    }
}

__global__ void craftax_rnd_features_kernel(
    float* __restrict__ x, const precision_t* __restrict__ obs,
    const int* __restrict__ kept_idx, int n) {
    __shared__ float s_voc[CX_VOCAB_TOTAL * CX_RND_E];
    int tid = threadIdx.x;
    for (int i = tid; i < CX_VOCAB_TOTAL * CX_RND_E; i += BLOCK_SIZE) {
        s_voc[i] = cx_rnd_vocab[i];
    }
    __syncthreads();
    int64_t tot_cell = (int64_t)n * CX_NUM_CELLS * CX_RND_E;
    for (int64_t idx = (int64_t)blockIdx.x * BLOCK_SIZE + tid; idx < tot_cell;
            idx += (int64_t)gridDim.x * BLOCK_SIZE) {
        int e = (int)(idx & (CX_RND_E - 1));
        int64_t sc = idx >> 2;
        int cell = (int)(sc % CX_NUM_CELLS);
        int out_b = (int)(sc / CX_NUM_CELLS);
        int src_b = kept_idx ? kept_idx[out_b] : out_b;
        const precision_t* ids = obs + (int64_t)src_b * OBS_SIZE
            + cell * CX_CHANNELS;
        float acc = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < CX_CHANNELS; ch++) {
            int r = CX_OFFSETS[ch] + (int)to_float(ids[ch]);
            int lo = CX_OFFSETS[ch];
            int hi = CX_ENDS[ch] - 1;
            r = r < lo ? lo : r > hi ? hi : r;
            acc += s_voc[r * CX_RND_E + e];
        }
        x[(int64_t)out_b * CX_RND_D + cell * CX_RND_E + e] = acc;
    }
    int64_t tot_scal = (int64_t)n * CX_NUM_SCALARS;
    for (int64_t idx = (int64_t)blockIdx.x * BLOCK_SIZE + tid; idx < tot_scal;
            idx += (int64_t)gridDim.x * BLOCK_SIZE) {
        int s = (int)(idx % CX_NUM_SCALARS);
        int out_b = (int)(idx / CX_NUM_SCALARS);
        int src_b = kept_idx ? kept_idx[out_b] : out_b;
        x[(int64_t)out_b * CX_RND_D + CX_NUM_CELLS * CX_RND_E + s] =
            to_float(obs[(int64_t)src_b * OBS_SIZE + CX_MAP_FLOATS + s]);
    }
}

static void craftax_rnd_features(
        float* x, const precision_t* obs, const int* kept_idx, int n,
        cudaStream_t stream) {
    if (n <= 0) {
        return;
    }
    int blocks = ((long)n * CX_NUM_CELLS * CX_RND_E + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > 2048) {
        blocks = 2048;
    }
    craftax_rnd_features_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        x, obs, kept_idx, n);
}
