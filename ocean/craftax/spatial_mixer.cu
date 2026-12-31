// One residual block on a channels-last grid. Only the input adapter (packed
// IDs, vocabulary offsets and scalar tail) depends on the observation schema.
namespace cx_mixer {
constexpr int MIX_H = 9, MIX_W = 11, MIX_C = 16;
constexpr int tiles = MIX_H * MIX_W, grid = tiles * MIX_C;
constexpr int width = grid + CX_NUM_SCALARS;
constexpr int words = (tiles + 31) / 32;
static_assert(tiles * CX_CHANNELS + CX_NUM_SCALARS == OBS_SIZE);

// Spatial matrices are [output position, input position, channel] for
// contiguous warp reads. These offsets also define the partial gradient layout.
constexpr int row = CX_VOCAB_TOTAL * MIX_C;
constexpr int br = row + MIX_W * MIX_W * MIX_C;
constexpr int col = br + MIX_W * MIX_C;
constexpr int bc = col + MIX_H * MIX_H * MIX_C;
constexpr int channel = bc + MIX_H * MIX_C;
constexpr int bias = channel + MIX_C * MIX_C;
constexpr int count = bias + MIX_C;
static_assert(MIX_C % 8 == 0, "Keep each registered tensor 16-byte aligned");

struct Weights {
    Prec embed, wr, br, wc, bc, wch, bch, proj;
};

struct Buffers {
    Prec features, out, obs, upstream;
    Float partial;
    Weights grad;
};

static void* create_weights(void* self) {
    auto* w = (Weights*)calloc(1, sizeof(Weights));
    w->embed = {.shape = {CX_VOCAB_TOTAL, MIX_C}};
    w->wr = {.shape = {MIX_W, MIX_W * MIX_C}};
    w->br = {.shape = {MIX_W * MIX_C}};
    w->wc = {.shape = {MIX_H, MIX_H * MIX_C}};
    w->bc = {.shape = {MIX_H * MIX_C}};
    w->wch = {.shape = {MIX_C, MIX_C}};
    w->bch = {.shape = {MIX_C}};
    w->proj = {.shape = {((Encoder*)self)->out_dim, width}};
    return w;
}

static void register_weights(void* ptr, Allocator* alloc) {
    auto& w = *(Weights*)ptr;
    for (Prec* t : {&w.embed, &w.wr, &w.br, &w.wc, &w.bc, &w.wch, &w.bch, &w.proj})
        alloc_register(alloc, t);
}

static void init(void* ptr, ulong* seed, cudaStream_t stream) {
    auto& w = *(Weights*)ptr;
    puf_normal_init(&w.embed, 1.f / sqrtf(CX_CHANNELS), (*seed)++, stream);
    // Each spatial output has only W or H inputs despite the packed layout.
    for (Prec* t : {&w.wr, &w.wc})
        puf_kaiming_init(t, sqrtf(6.f * MIX_C), (*seed)++, stream);
    puf_kaiming_init(&w.wch, sqrtf(1.5f), (*seed)++, stream);
    puf_kaiming_init(&w.proj, sqrtf(2.f), (*seed)++, stream);
    for (Prec* t : {&w.br, &w.bc, &w.bch})
        cudaMemsetAsync(t->data, 0, numel(t->shape) * sizeof(precision_t), stream);
}

static void rollout(void* ptr, void* acts, Allocator* alloc, int batch) {
    auto& a = *(Buffers*)acts;
    a.features = {.shape = {batch, width}};
    a.out = {.shape = {batch, ((Weights*)ptr)->proj.shape[0]}};
    alloc_register(alloc, &a.features);
    alloc_register(alloc, &a.out);
}

static void train(void* ptr, void* acts, Allocator* alloc, Allocator* grads, int batch) {
    rollout(ptr, acts, alloc, batch);
    auto& a = *(Buffers*)acts;
    a.obs = {.shape = {batch, OBS_SIZE}};
    a.upstream = {.shape = {batch, width}};
    a.partial = {.shape = {min(batch, 1024), count}};
    alloc_register(alloc, &a.obs);
    alloc_register(alloc, &a.upstream);
    alloc_register(alloc, &a.partial);
    a.grad = *(Weights*)ptr;
    register_weights(&a.grad, grads);
}

template<int N, int stride, bool transpose = false>
__device__ void spatial(float* dst, const float* src, const precision_t* w,
        const precision_t* b, const float* activation = nullptr) {
    for (int i = threadIdx.x; i < grid; i += blockDim.x) {
        int c = i % MIX_C, pos = i / stride % N;
        float sum = transpose ? 0.f : to_float(b[pos * MIX_C + c]);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            int k = transpose ? j * N + pos : pos * N + j;
            sum += src[i + (j - pos) * stride] * to_float(w[k * MIX_C + c]);
        }
        // Only gate a transpose when its input came from a ReLU.
        dst[i] = transpose ? (!activation || activation[i] > 0.f ? sum : 0.f) : fmaxf(sum, 0.f);
    }
    __syncthreads();
}

template<int N, int stride, int repeats, int step>
__device__ void spatial_grad(float* partial, const float* src, const float* dy) {
    // One owner per weight or bias, summed over the orthogonal axis.
    for (int i = threadIdx.x; i < (N + 1) * N * MIX_C; i += blockDim.x) {
        bool is_bias = i >= N * N * MIX_C;
        int out = is_bias ? i / MIX_C % N : i / MIX_C / N;
        int in = i / MIX_C % N, c = i % MIX_C;
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < repeats; ++j) {
            int base = j * step + c;
            sum += dy[base + out * stride] * (is_bias ? 1.f : src[base + in * stride]);
        }
        partial[i] += sum;
    }
}

template<bool backward>
__global__ void mix(Weights w, const precision_t* obs, precision_t* features,
        float* partials, int batch) {
    __shared__ float x[grid], r[grid], z[grid];
    __shared__ float dy[backward ? grid : 1], dz[backward ? grid : 1];
    __shared__ unsigned hits[backward ? CX_VOCAB_TOTAL * words : 1];
    int t = threadIdx.x;
    if constexpr (backward) {
        partials += blockIdx.x * count;
        for (int i = t; i < count; i += blockDim.x) partials[i] = 0.f;
    }
    for (int n = blockIdx.x; n < batch; n += gridDim.x) {
        auto* input = obs + (long)n * OBS_SIZE;
        auto* f = features + (long)n * width;
        // Recompute the two ReLU stages in backward instead of saving grids.
        for (int i = t; i < grid; i += blockDim.x) {
            float sum = 0.f;
            #pragma unroll
            for (int j = 0; j < CX_CHANNELS; ++j) {
                int id = CX_OFFSETS[j] + (int)to_float(input[i / MIX_C * CX_CHANNELS + j]);
                sum += to_float(w.embed.data[id * MIX_C + i % MIX_C]);
            }
            x[i] = sum;
            if constexpr (backward) dy[i] = to_float(f[i]);
        }
        __syncthreads();
        spatial<MIX_W, MIX_C>(r, x, w.wr.data, w.br.data);
        spatial<MIX_H, MIX_W * MIX_C>(z, r, w.wc.data, w.bc.data);
        if constexpr (!backward) {
            for (int i = t; i < grid; i += blockDim.x) {
                int c = i % MIX_C;
                float sum = to_float(w.bch.data[c]);
                #pragma unroll
                for (int j = 0; j < MIX_C; ++j)
                    sum += z[i - c + j] * to_float(w.wch.data[c * MIX_C + j]);
                f[i] = from_float(x[i] + sum);
            }
            for (int i = t; i < CX_NUM_SCALARS; i += blockDim.x)
                f[grid + i] = input[tiles * CX_CHANNELS + i];
        } else {
            for (int i = t; i < grid; i += blockDim.x) {
                int c = i % MIX_C;
                float sum = 0.f;
                #pragma unroll
                for (int j = 0; j < MIX_C; ++j)
                    sum += dy[i - c + j] * to_float(w.wch.data[j * MIX_C + c]);
                dz[i] = z[i] > 0.f ? sum : 0.f;
            }
            for (int i = t; i < MIX_C * (MIX_C + 1); i += blockDim.x) {
                bool is_bias = i >= MIX_C * MIX_C;
                int out = is_bias ? i % MIX_C : i / MIX_C;
                float sum = 0.f;
                #pragma unroll 4
                for (int j = 0; j < grid; j += MIX_C)
                    sum += dy[j + out] * (is_bias ? 1.f : z[j + i % MIX_C]);
                partials[channel + i] += sum;
            }
            __syncthreads();
            spatial_grad<MIX_H, MIX_W * MIX_C, MIX_W, MIX_C>(partials + col, r, dz);
            // Reuse z for dRow and r for dX once their last readers finish.
            spatial<MIX_H, MIX_W * MIX_C, true>(z, dz, w.wc.data, nullptr, r);
            spatial_grad<MIX_W, MIX_C, MIX_H, MIX_W * MIX_C>(partials + row, x, z);
            // x is a signed sum of embeddings. There is no input ReLU.
            spatial<MIX_W, MIX_C, true>(r, z, w.wr.data, nullptr);

            // Invert the tile IDs with one shared bit per occurrence. The
            // embedding sums then run in tile order without floating atomics.
            for (int i = t; i < CX_VOCAB_TOTAL * words; i += blockDim.x) hits[i] = 0;
            __syncthreads();
            for (int i = t; i < tiles * CX_CHANNELS; i += blockDim.x) {
                int id = CX_OFFSETS[i % CX_CHANNELS] + (int)to_float(input[i]);
                int tile = i / CX_CHANNELS;
                atomicOr(hits + id * words + tile / 32, 1u << (tile % 32));
            }
            __syncthreads();
            for (int i = t; i < row; i += blockDim.x) {
                float sum = 0.f;
                for (int j = 0; j < words; ++j) {
                    unsigned mask = hits[i / MIX_C * words + j];
                    while (mask) {
                        int k = (32 * j + __ffs(mask) - 1) * MIX_C + i % MIX_C;
                        sum += dy[k] + r[k];
                        mask &= mask - 1;
                    }
                }
                partials[i] += sum;
            }
            __syncthreads();
        }
    }
}

// Register order is identical to the contiguous, aligned partial layout.
__global__ void reduce(precision_t* grad, const float* partial, int blocks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float sum = 0.f;
    for (int j = 0; j < blocks; ++j) sum += partial[j * count + i];
    grad[i] = from_float(sum);
}

static Prec forward(void* ptr, void* acts, Prec input, cudaStream_t stream) {
    auto& w = *(Weights*)ptr;
    auto& a = *(Buffers*)acts;
    int batch = input.shape[0];
    if (a.obs.data) puf_copy(&a.obs, &input, stream);
    mix<false><<<batch, 256, 0, stream>>>(w, input.data, a.features.data, nullptr, batch);
    puf_mm(&a.features, &w.proj, &a.out, stream);
    return a.out;
}

static void backward(void* ptr, void* acts, Prec grad, cudaStream_t stream) {
    auto& w = *(Weights*)ptr;
    auto& a = *(Buffers*)acts;
    int blocks = a.partial.shape[0];
    puf_mm_tn(&grad, &a.features, &a.grad.proj, stream);
    puf_mm_nn(&grad, &w.proj, &a.upstream, stream);
    mix<true><<<blocks, 256, 0, stream>>>(w, a.obs.data, a.upstream.data, a.partial.data, grad.shape[0]);
    reduce<<<grid_size(count), BLOCK_SIZE, 0, stream>>>(a.grad.embed.data, a.partial.data, blocks);
}

static void configure(Encoder* enc) {
    fprintf(stderr, "craftax: using spatial_mixer (%dx%dx%d features=%d hidden=%d)\n",
        MIX_H, MIX_W, MIX_C, width, enc->out_dim);
    enc->forward = forward;
    enc->backward = backward;
    enc->init_weights = init;
    enc->reg_params = register_weights;
    enc->reg_train = train;
    enc->reg_rollout = rollout;
    enc->create_weights = create_weights;
    enc->activation_size = sizeof(Buffers);
}
} // namespace cx_mixer
