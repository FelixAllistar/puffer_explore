namespace cx_swiglu {
constexpr int inner = 256;

struct Matrices {
    Prec projection, gate_up, output;
};

struct Buffers {
    Prec features, residual, normalized, gate_up, mixed;
    Float inv_rms;
    Matrices gradients;
};

static void* create_weights(void* self) {
    auto* weights = (Matrices*)calloc(1, sizeof(Matrices));
    int hidden = ((Encoder*)self)->out_dim;
    weights->projection = {.shape = {hidden, cx_spatial::width}};
    weights->gate_up = {.shape = {2 * inner, hidden}};
    weights->output = {.shape = {hidden, inner}};
    return weights;
}

static void register_matrices(void* ptr, Allocator* alloc) {
    auto& weights = *(Matrices*)ptr;
    alloc_register(alloc, &weights.projection);
    alloc_register(alloc, &weights.gate_up);
    alloc_register(alloc, &weights.output);
}

static void init_weights(void* ptr, ulong* seed, cudaStream_t stream) {
    auto& weights = *(Matrices*)ptr;
    puf_kaiming_init(&weights.projection, sqrtf(2.f), (*seed)++, stream);
    puf_kaiming_init(&weights.gate_up, sqrtf(6.f), *seed ^ (1UL << 63), stream);
    cudaMemsetAsync(weights.output.data, 0, numel(weights.output.shape) * sizeof(precision_t), stream);
}

static void rollout(void* ptr, void* acts, Allocator* alloc, int batch) {
    auto& buf = *(Buffers*)acts;
    long hidden = ((Matrices*)ptr)->projection.shape[0];
    buf.features = {.shape = {batch, cx_spatial::width}};
    buf.residual = {.shape = {batch, hidden}};
    buf.normalized = {.shape = {batch, hidden}};
    buf.inv_rms = {.shape = {batch}};
    buf.gate_up = {.shape = {batch, 2 * inner}};
    buf.mixed = {.shape = {batch, inner}};
    alloc_register(alloc, &buf.features);
    alloc_register(alloc, &buf.residual);
    alloc_register(alloc, &buf.normalized);
    alloc_register(alloc, &buf.inv_rms);
    alloc_register(alloc, &buf.gate_up);
    alloc_register(alloc, &buf.mixed);
}

static void train(void* ptr, void* acts, Allocator* alloc, Allocator* grads, int batch) {
    rollout(ptr, acts, alloc, batch);
    auto& buf = *(Buffers*)acts;
    buf.gradients = *(Matrices*)ptr;
    register_matrices(&buf.gradients, grads);
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_xor_sync(0xffffffff, value, offset);
    return value;
}

template<bool backward>
__global__ void rms(precision_t* residual, precision_t* normalized, float* inv_rms,
        const precision_t* upstream, int batch, int hidden) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= batch) return;
    int start = row * hidden + threadIdx.x % 32;
    int end = (row + 1) * hidden;
    float sum = 0.f;
    for (int idx = start; idx < end; idx += 32) {
        float value = to_float(residual[idx]);
        sum += value * (backward ? to_float(normalized[idx]) : value);
    }
    float mean = warp_sum(sum) / hidden;
    if constexpr (backward) {
        float scale = inv_rms[row];
        for (int idx = start; idx < end; idx += 32) {
            float branch = to_float(residual[idx]) - to_float(normalized[idx]) * mean;
            residual[idx] = from_float(to_float(upstream[idx]) + scale * branch);
        }
    } else {
        float scale = rsqrtf(mean + 1e-6f);
        if (threadIdx.x % 32 == 0) inv_rms[row] = scale;
        for (int idx = start; idx < end; idx += 32)
            normalized[idx] = from_float(to_float(residual[idx]) * scale);
    }
}

template<bool backward>
__global__ void swiglu(precision_t* packed, precision_t* mixed) {
    int idx = blockIdx.x * inner + threadIdx.x;
    int gate_idx = blockIdx.x * (2 * inner) + threadIdx.x;
    float gate = to_float(packed[gate_idx]);
    float up = to_float(packed[gate_idx + inner]);
    float prob = sigmoid(gate);
    float silu = gate * prob;
    if constexpr (backward) {
        float grad = to_float(mixed[idx]);
        packed[gate_idx] = from_float(grad * up * (prob + silu * (1.f - prob)));
        packed[gate_idx + inner] = from_float(grad * silu);
    } else {
        mixed[idx] = from_float(silu * up);
    }
}

static Prec forward_features(Matrices& weights, Buffers& buf, cudaStream_t stream) {
    int batch = buf.residual.shape[0], hidden = buf.residual.shape[1];
    puf_mm(&buf.features, &weights.projection, &buf.residual, stream);
    rms<false><<<grid_size(batch * 32), BLOCK_SIZE, 0, stream>>>(
        buf.residual.data, buf.normalized.data, buf.inv_rms.data, nullptr, batch, hidden);
    puf_mm(&buf.normalized, &weights.gate_up, &buf.gate_up, stream);
    swiglu<false><<<batch, inner, 0, stream>>>(buf.gate_up.data, buf.mixed.data);
    puf_mm(&buf.mixed, &weights.output, &buf.residual, stream, 1.f, 1.f);
    return buf.residual;
}

static Prec forward(void* ptr, void* acts, Prec input, cudaStream_t stream) {
    auto& buf = *(Buffers*)acts;
    cx_spatial::extract<<<input.shape[0], 128, 0, stream>>>(buf.features.data, input.data);
    return forward_features(*(Matrices*)ptr, buf, stream);
}

static void backward_features(Matrices& weights, Buffers& buf, Prec grad,
        Prec* grad_features, cudaStream_t stream) {
    int batch = buf.residual.shape[0], hidden = buf.residual.shape[1];
    puf_mm_tn(&grad, &buf.mixed, &buf.gradients.output, stream);
    puf_mm_nn(&grad, &weights.output, &buf.mixed, stream);
    swiglu<true><<<batch, inner, 0, stream>>>(buf.gate_up.data, buf.mixed.data);
    puf_mm_tn_async_after(&buf.gate_up, &buf.normalized, &buf.gradients.gate_up, stream);
    puf_mm_nn(&buf.gate_up, &weights.gate_up, &buf.residual, stream);
    rms<true><<<grid_size(batch * 32), BLOCK_SIZE, 0, stream>>>(
        buf.residual.data, buf.normalized.data, buf.inv_rms.data, grad.data, batch, hidden);
    puf_mm_tn(&buf.residual, &buf.features, &buf.gradients.projection, stream);
    if (grad_features) puf_mm_nn(&buf.residual, &weights.projection, grad_features, stream);
}

static void backward(void* ptr, void* acts, Prec grad, cudaStream_t stream) {
    backward_features(*(Matrices*)ptr, *(Buffers*)acts, grad, nullptr, stream);
}

static void configure(Encoder* enc) {
    fprintf(stderr, "craftax: using spatial_swiglu (obs=%d features=%d hidden=%d inner=%d)\n",
        enc->in_dim, cx_spatial::width, enc->out_dim, inner);
    enc->forward = forward;
    enc->backward = backward;
    enc->init_weights = init_weights;
    enc->reg_params = register_matrices;
    enc->reg_train = train;
    enc->reg_rollout = rollout;
    enc->create_weights = create_weights;
    enc->activation_size = sizeof(Buffers);
}
}
