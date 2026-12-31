// Random Network Distillation (Burda et al. 2018, arXiv 1810.12894)
// Core PufferLib 5.0 implementation supporting:
//   train.rnd_arch = 0 : Legacy ELU MLP target (D->H->F) and predictor (D->H->H->F)
//   train.rnd_arch = 1 : PufferNet Fast RND (fused Bias+RMSNorm+SiLU, residual predictor)
//   train.rnd_arch = 2 : PufferNet RND-MinGRU (fused Bias+RMSNorm+SiLU + MinGRU temporal
//                        novelty in both frozen target and trained predictor + residual MLP)
//   train.rnd_arch = 3 : One-step action-conditioned BYOL with an EMA encoder
// Plus a second linear intrinsic value head V_int(s) on the policy trunk.
// Compact predictor batches eagerly. Both Adam clocks advance on device.

enum {
    RND_ARCH_ELU = 0,
    RND_ARCH_PUFFERNET = 1,
    RND_ARCH_MINGRU = 2,
    RND_ARCH_BYOL = 3,
    BYOL_ACTION_DIM = 32,
};

enum {
    RND_L_COUNT, RND_L_ERR, RND_L_REWARD, RND_L_STATES, RND_L_STATE_ERR,
    RND_L_VCOUNT, RND_L_VLOSS, RND_L_MAX_ERR, RND_L_MAX_RET, RND_L_GNORM,
    RND_L_GSTEPS, RND_L_GCLIPPED, RND_L_SLOTS
};

#define RND_GBLOCKS 256
#define RND_RED 256
#define RND_ADV_THREADS 64
#define RND_SLICES 16
#define RND_STATE_MAGIC_V1 0x524E4431u
#define RND_STATE_MAGIC 0x524E4432u

struct RndChunk {
    int offset, count;
};

struct Rnd {
    int arch;
    int episodic, normalize, log_calls;
    unsigned sample_step;
    int *step, *vh_step;
    float *correction, *vh_part;
    RndChunk* chunk;
    int chunks;
    bool have_stats;
    ncclComm_t comm;
    cudaStream_t stream;
    int D, H, F, T, R, rows, rows_cap, trunk;
    float* d_scale;
    float lr, gamma, lambda, keep, vf_coef, grad_clip, reward_clip;
    float *gpart, *gscale;
    long ntarget, nparams;
    float *params, *grads, *adam_m, *adam_v;
    float* target;
    // BYOL uses target as the FP32 encoder EMA and dX as [trunk | action].
    long oEmb;
    float *dX, *ratio;
    float trunk_coef;
    long oV1, oc1, oVg, oV2, oc2;
    long oU1, od1, oUg, oU2, od2, oU3, od3;
    float *X, *ones, *T1, *Tout, *P1, *P2, *Pout, *err, *dPout, *dP2, *dP1;
    // RMSNorm backward caches
    float *P1_u, *P1_r, *P2_u, *P2_r;
    // MinGRU temporal novelty buffers (arch == 2)
    float *P_comb, *P_mg, *P_scanh, *dP_comb, *dP_mg;
    float *target_h, *pred_h;             // (rows_cap, H) persistent per-agent carry
    float *target_h_start, *pred_h_start; // (rows_cap, H) epoch start in shuffled order
    float *th_in, *ph_in, *th_out, *ph_out, *term_tmp;
    int *h_kept, *kept_idx;
    float *err_all, *valid_all, *state_err_all, *ret_all;
    precision_t* rewards_int;
    float* filt;
    double *norm, *batch, *log_acc;
    double *obs_mean, *obs_var, *obs_count, *obs_sum, *obs_sq;
    float *wmean, *winv, *shift, *part_s, *part_q;
    float *vh_params, *vh_grads, *vh_m, *vh_v;
    long mb_elems;
    precision_t *v_pred, *v_ret, *v_adv, *zero_dones;
    float* v_g;
};

struct RndStateHeaderV1 {
    unsigned magic;
    int D, H, F, rows_cap, trunk, log_calls, h_step, h_vh_step;
    long nparams;
};

struct RndStateHeader {
    unsigned magic;
    int arch, D, H, F, rows_cap, trunk, log_calls, h_step, h_vh_step;
    unsigned sample_step;
    long ntarget, nparams;
};

static unsigned rnd_u32(unsigned* state) {
    unsigned x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void rnd_fill_uniform(
        float* dst, long off, long count, long fan_in, float k, unsigned* rng) {
    float bound = k / sqrtf((float)fan_in);
    float scale = 2.0f * bound / 16777216.0f;
    for (long j = 0; j < count; j++) {
        dst[off + j] = (float)(rnd_u32(rng) >> 8) * scale - bound;
    }
}

static bool rnd_kept_host(float keep, unsigned step, long idx) {
    if (keep >= 1.0f) {
        return true;
    }
    unsigned x = (unsigned)step * 0x9E3779B1u ^ ((unsigned)idx + 0x7F4A7C15u)
        ^ (unsigned)(idx >> 32) * 0x85EBCA6Bu;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return (x >> 8) * (1.0f / 16777216.0f) < keep;
}

__device__ __forceinline__ float rnd_elu(float z) {
    return z > 0.0f ? z : expm1f(z);
}

__device__ __forceinline__ float rnd_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float rnd_warp_sum(float v) {
    for (int o = 16; o; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    return v;
}

__device__ __forceinline__ void rnd_tree(double* sh, int K, int tid) {
    __syncthreads();
    for (int s = RND_RED / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (int k = 0; k < K; k++) {
                sh[k * RND_RED + tid] += sh[k * RND_RED + tid + s];
            }
        }
        __syncthreads();
    }
}

__global__ void rnd_bias_act(float* y, const float* b, long n, int c, int act) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float z = y[i] + b[i % c];
    y[i] = act ? rnd_elu(z) : z;
}

__global__ void rnd_elu_back(float* dz, const float* y, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float v = y[i];
    if (v <= 0.0f) {
        dz[i] *= v + 1.0f;
    }
}

// Fused Bias + RMSNorm + SiLU (1 warp per row; zero shared memory, arbitrary H >= 1).
// When u_out / r_out are NULL (frozen target), skips saving backward caches.
__global__ void rnd_rmsnorm_silu_fwd(
    float* y, const float* b, float* u_out, float* r_out, const float* skip, int n, int H) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (row >= n) {
        return;
    }
    long base = (long)row * H;
    float sq = 0.0f;
    for (int j = lane; j < H; j += 32) {
        float z = y[base + j] + b[j];
        sq += z * z;
    }
    sq = rnd_warp_sum(sq);
    float inv_rms = rsqrtf(sq / (float)H + 1e-5f);
    if (r_out && lane == 0) {
        r_out[row] = inv_rms;
    }
    for (int j = lane; j < H; j += 32) {
        float u = (y[base + j] + b[j]) * inv_rms;
        if (u_out) {
            u_out[base + j] = u;
        }
        float a = u * rnd_sigmoid(u);
        y[base + j] = skip ? skip[base + j] + a : a;
    }
}

// Fused backward for Bias + RMSNorm + SiLU (exact radial projection).
__global__ void rnd_rmsnorm_silu_bwd(
    const float* da, const float* u_in, const float* r_in, float* dz,
    int n, int H) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (row >= n) {
        return;
    }
    long base = (long)row * H;
    float dot = 0.0f;
    for (int j = lane; j < H; j += 32) {
        float u = u_in[base + j];
        float s = rnd_sigmoid(u);
        float dsilu = s * (1.0f + u * (1.0f - s));
        dot += (da[base + j] * dsilu) * u;
    }
    dot = rnd_warp_sum(dot) / (float)H;
    float inv_rms = r_in[row];
    for (int j = lane; j < H; j += 32) {
        float u = u_in[base + j];
        float s = rnd_sigmoid(u);
        float dsilu = s * (1.0f + u * (1.0f - s));
        float g = da[base + j] * dsilu;
        dz[base + j] = inv_rms * (g - u * dot);
    }
}

// Gather/scatter per-agent MinGRU carry across rollout permutation.
__global__ void rnd_gather_h(
    float* dst, const float* src, const int* idx, int rows, int H, int stride) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long total = (long)rows * H;
    if (i >= total) {
        return;
    }
    int r = (int)(i / H);
    int h = (int)(i % H);
    int src_r = idx[r * stride] / stride;
    dst[i] = src[(long)src_r * H + h];
}

__global__ void rnd_scatter_h(
    float* dst, const float* src, const int* perm, int row_off, int rows,
    int H) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long total = (long)rows * H;
    if (i >= total) {
        return;
    }
    int r = (int)(i / H);
    int h = (int)(i % H);
    int agent = perm[row_off + r];
    dst[(long)agent * H + h] = src[i];
}

__global__ void rnd_gather_terms(float* dst, const precision_t* terms, const int* idx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = to_float(terms[idx ? idx[i] : i]);
    }
}

// PufferNet MinGRU temporal scan in fp32 (matches algo.cu mingru_scan_forward).
// Resets h_t = 0 before step t when terms[b * T + t] != 0.
__global__ void rnd_mingru_fwd(
    const float* comb, const float* x_in, const float* h_in,
    const float* terms, float* out, float* scanh, float* h_out,
    int B, int T, int H) {
    long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (idx >= (long)B * H) {
        return;
    }
    int b = (int)(idx / H);
    int h = (int)(idx % H);
    float h_t = h_in[idx];
    long base_bt = (long)b * T;
    for (int t = 0; t < T; t++) {
        if (terms[base_bt + t] > 0.5f) {
            h_t = 0.0f;
        }
        long off = (base_bt + t) * H + h;
        if (scanh) {
            scanh[off] = h_t;
        }
        long cbase = (base_bt + t) * (3L * H) + h;
        float hidden_val = comb[cbase];
        float gate_val = comb[cbase + H];
        float proj_val = comb[cbase + 2L * H];
        float x_val = x_in[off];

        float z = rnd_sigmoid(gate_val);
        float h_tilde = (hidden_val >= 0.0f) ? hidden_val + 0.5f : rnd_sigmoid(hidden_val);
        h_t = (1.0f - z) * h_t + z * h_tilde;
        float s = rnd_sigmoid(proj_val);
        out[off] = s * h_t + (1.0f - s) * x_val;
    }
    if (h_out) {
        h_out[idx] = h_t;
    }
}

// Exact reverse scan for rnd_mingru_fwd (matches algo.cu mingru_scan_backward).
__global__ void rnd_mingru_bwd(
    const float* comb, const float* x_in, const float* scanh,
    const float* terms, const float* grad_out,
    float* d_comb, float* grad_x, int B, int T, int H) {
    long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (idx >= (long)B * H) {
        return;
    }
    int b = (int)(idx / H);
    int h = (int)(idx % H);
    long base_bt = (long)b * T;
    float dh = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        long off = (base_bt + t) * H + h;
        long cbase = (base_bt + t) * (3L * H) + h;
        float h_prev = scanh[off];
        float hidden_val = comb[cbase];
        float gate_val = comb[cbase + H];
        float proj_val = comb[cbase + 2L * H];
        float x_val = x_in[off];
        float go = grad_out[off];

        float z = rnd_sigmoid(gate_val);
        float h_tilde = (hidden_val >= 0.0f) ? hidden_val + 0.5f : rnd_sigmoid(hidden_val);
        float h_t = (1.0f - z) * h_prev + z * h_tilde;
        float s = rnd_sigmoid(proj_val);

        float dh_from_out = go * s;
        float d_proj = go * (h_t - x_val) * s * (1.0f - s);
        grad_x[off] = go * (1.0f - s);

        float dh_total = dh + dh_from_out;
        float d_h_prev = dh_total * (1.0f - z);
        float d_h_tilde = dh_total * z;
        float d_z = dh_total * (h_tilde - h_prev);

        float d_gate = d_z * z * (1.0f - z);
        float d_hidden = (hidden_val >= 0.0f)
            ? d_h_tilde
            : d_h_tilde * h_tilde * (1.0f - h_tilde);

        d_comb[cbase] = d_hidden;
        d_comb[cbase + H] = d_gate;
        d_comb[cbase + 2L * H] = d_proj;

        dh = (terms[base_bt + t] > 0.5f) ? 0.0f : d_h_prev;
    }
}

__global__ void rnd_set_shift(
        float* shift, const float* x, const double* mean, const double* count,
        int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        shift[d] = *count > 0 ? (float)mean[d] : x[d];
    }
}

__global__ void rnd_obs_partial(
        const float* x, const float* shift, float* part_s, float* part_q,
        int n, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    if (d >= D) {
        return;
    }
    int lo = (int)((long)n * y / RND_SLICES);
    int hi = (int)((long)n * (y + 1) / RND_SLICES);
    float k = shift[d], s = 0.0f, q = 0.0f;
    for (int i = lo; i < hi; i++) {
        float v = x[(long)i * D + d] - k;
        s += v;
        q += v * v;
    }
    part_s[(long)y * D + d] = s;
    part_q[(long)y * D + d] = q;
}

__global__ void rnd_obs_reduce(
        const float* part_s, const float* part_q, double* sum, double* sq,
    int D, int n) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) {
        return;
    }
    double s = 0.0, q = 0.0;
    for (int y = 0; y < RND_SLICES; y++) {
        s += part_s[(long)y * D + d];
        q += part_q[(long)y * D + d];
    }
    sum[d] += s;
    sq[d] += q;
    if (d == 0) {
        sq[D] += n;
    }
}

__global__ void rnd_obs_merge(
        double* mean, double* var, const double* count, double* sum,
        double* sq, const float* shift, float* wmean, float* winv,
    int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) {
        return;
    }
    double n = sq[D];
    double ms = sum[d] / n;
    double vb = fmax(sq[d] / n - ms * ms, 0.0);
    double m = shift[d] + ms;
    double c = *count, tot = c + n, delta = m - mean[d];
    mean[d] += delta * n / tot;
    var[d] = (var[d] * c + vb * n + delta * delta * c * n / tot) / tot;
    sum[d] = 0.0;
    sq[d] = 0.0;
    wmean[d] = (float)mean[d];
    winv[d] = (float)(1.0 / sqrt(fmax(var[d], 1e-8)));
}

__global__ void rnd_count_add(double* count, double* n) {
    *count += *n;
    *n = 0;
}

__global__ void rnd_whiten(
        float* x, const float* wmean, const float* winv, long n, int D) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int d = (int)(i % D);
    x[i] = fminf(fmaxf((x[i] - wmean[d]) * winv[d], -5.0f), 5.0f);
}

__global__ void rnd_state_err(
        const float* pout, const float* tout, float* err, int n, int F) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (w >= n) {
        return;
    }
    float sq = 0.0f;
    for (int j = lane; j < F; j += 32) {
        float d = pout[(long)w * F + j] - tout[(long)w * F + j];
        sq += d * d;
    }
    sq = rnd_warp_sum(sq);
    if (lane == 0) {
        err[w] = sq / F;
    }
}

__global__ void rnd_credit(
        const precision_t* terminals, const float* err, float* err_all,
        float* valid_all, float* state_err_all, long gbase, int n, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float v = (i % T < T - 1 && to_float(terminals[i]) >= -0.5f
        && to_float(terminals[i + 1]) <= 0.5f)
        ? 1.0f : 0.0f;
    state_err_all[gbase + i] = err[i];
    valid_all[gbase + i] = v;
    err_all[gbase + i] = v > 0.0f ? err[i + 1] : 0.0f;
}

__global__ void rnd_grad(
        const float* pout, const float* tout, float* dpout, long n,
        float factor) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) {
        dpout[i] = factor * (pout[i] - tout[i]);
    }
}

__global__ void rnd_filter(
        const float* err_all, float* filt, float* ret_all, int rows, int T,
        float gamma, const int* perm) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    // The continuing filter is indexed by agent. Returns stay in training order.
    int agent = perm[r];
    float f = filt[agent];
    for (int t = 0; t < T; t++) {
        f = f * gamma + err_all[(long)r * T + t];
        ret_all[(long)r * T + t] = f;
    }
    filt[agent] = f;
}

__global__ void rnd_norm_local(const float* ret_all, long n, double* batch) {
    __shared__ double sh[2 * RND_RED];
    int tid = threadIdx.x;
    double s = 0, q = 0;
    for (long i = tid; i < n; i += RND_RED) {
        double v = ret_all[i];
        s += v;
        q += v * v;
    }
    sh[tid] = s;
    sh[RND_RED + tid] = q;
    rnd_tree(sh, 2, tid);
    if (tid == 0) {
        batch[0] = sh[0];
        batch[1] = sh[RND_RED];
        batch[2] = n;
    }
}

__global__ void rnd_norm_merge(const double* batch, double* norm) {
    double n = batch[2], m = batch[0] / n;
    double vb = fmax(batch[1] / n - m * m, 0.0);
    double c = norm[0], tot = c + n, delta = m - norm[1];
    norm[1] += delta * n / tot;
    norm[2] = (norm[2] * c + vb * n + delta * delta * c * n / tot) / tot;
    norm[0] = tot;
}

__global__ void rnd_reward(
        precision_t* rewards_int, const float* err_all, const float* valid_all,
        const double* norm, long n, const float* scale, int normalize, float clip) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n || valid_all[i] <= 0.0f) {
        return;
    }
    float r = *scale * err_all[i];
    if (normalize) {
        r = (float)(r / sqrt(fmax(norm[2], 1e-8)));
    }
    if (clip > 0.0f) {
        r = fminf(r, clip);
    }
    rewards_int[i + 1] = from_float(r);
}

__global__ void rnd_max_log(
        const float* err_all, const float* ret_all, long n, int normalize,
        double* log_acc) {
    __shared__ float sh[2 * RND_RED];
    int tid = threadIdx.x;
    float a = 0.0f, b = 0.0f;
    for (long i = tid; i < n; i += RND_RED) {
        a = fmaxf(a, err_all[i]);
        if (normalize) {
            b = fmaxf(b, ret_all[i]);
        }
    }
    sh[tid] = a;
    sh[RND_RED + tid] = b;
    __syncthreads();
    for (int s = RND_RED / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh[tid] = fmaxf(sh[tid], sh[tid + s]);
            sh[RND_RED + tid] = fmaxf(sh[RND_RED + tid], sh[RND_RED + tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        log_acc[RND_L_MAX_ERR] = fmax(log_acc[RND_L_MAX_ERR], (double)sh[0]);
        log_acc[RND_L_MAX_RET] = fmax(
            log_acc[RND_L_MAX_RET], (double)sh[RND_RED]);
    }
}

__global__ void rnd_epoch_log(
        const float* err_all, const float* valid_all,
        const float* state_err_all, const precision_t* rewards_int, long n,
        double* log_acc) {
    __shared__ double sh[4 * RND_RED];
    int tid = threadIdx.x;
    double a[4] = {0.0, 0.0, 0.0, 0.0};
    for (long i = tid; i < n; i += RND_RED) {
        a[0] += valid_all[i];
        a[1] += err_all[i];
        a[2] += to_float(rewards_int[i]);
        a[3] += state_err_all[i];
    }
    for (int k = 0; k < 4; k++) {
        sh[k * RND_RED + tid] = a[k];
    }
    rnd_tree(sh, 4, tid);
    if (tid == 0) {
        log_acc[RND_L_COUNT] += sh[0];
        log_acc[RND_L_ERR] += sh[RND_RED];
        log_acc[RND_L_REWARD] += sh[2 * RND_RED];
        log_acc[RND_L_STATE_ERR] += sh[3 * RND_RED];
        log_acc[RND_L_STATES] += n;
    }
}

__global__ void rnd_vh_forward(
        const precision_t* h, const float* p, precision_t* v, int n, int H) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (w >= n) {
        return;
    }
    float s = 0.0f;
    for (int j = lane; j < H; j += 32) {
        s += to_float(h[(long)w * H + j]) * p[j];
    }
    s = rnd_warp_sum(s);
    if (lane == 0) {
        v[w] = from_float(s + p[H]);
    }
}

__global__ void rnd_vh_loss(
        const precision_t* vp, const precision_t* ret,
        const precision_t* adv_int, precision_t* adv, float* g, int n,
        int real, float vf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float wgt = i < real ? 1.0f / real : 0.0f;
    g[i] = wgt * vf * (to_float(vp[i]) - to_float(ret[i]));
    adv[i] = from_float(to_float(adv[i]) + to_float(adv_int[i]));
}

__global__ void rnd_vh_reduce(
        const float* g, const precision_t* vp, const precision_t* ret, int n,
        int real, float* bgrad, double* log_acc) {
    __shared__ double sh[2 * RND_RED];
    int tid = threadIdx.x;
    double s = 0.0, l = 0.0;
    for (int i = tid; i < n; i += RND_RED) {
        s += g[i];
        if (i < real) {
            double d = to_float(vp[i]) - to_float(ret[i]);
            l += 0.5 * d * d;
        }
    }
    sh[tid] = s;
    sh[RND_RED + tid] = l;
    rnd_tree(sh, 2, tid);
    if (tid == 0) {
        *bgrad = (float)sh[0];
        log_acc[RND_L_VLOSS] += sh[RND_RED] / fmax((double)real, 1.0);
        log_acc[RND_L_VCOUNT] += 1.0;
    }
}

#define RND_VH_SLICES 128

__global__ void rnd_vh_partial(const float* g, const precision_t* h,
    float* part, int n, int H) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (j >= H) {
        return;
    }
    float s = 0.f;
    for (int i = y; i < n; i += RND_VH_SLICES) {
        s += g[i] * to_float(h[(long)i * H + j]);
    }
    part[y * H + j] = s;
}

__global__ void rnd_vh_wgrad(const float* part, float* wgrad, int H) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) {
        return;
    }
    float s = 0.f;
    for (int y = 0; y < RND_VH_SLICES; y++) {
        s += part[y * H + j];
    }
    wgrad[j] = s;
}

__global__ void rnd_step_inc(int* step, float* correction) {
    double t = ++*step;
    correction[0] = 1.0 / (1.0 - pow(0.9, t));
    correction[1] = 1.0 / sqrt(1.0 - pow(0.999, t));
}

__global__ void rnd_gnorm_partial(const float* g, long n, float* part) {
    __shared__ double sh[RND_RED];
    int tid = threadIdx.x;
    double q = 0.0;
    for (long i = (long)blockIdx.x * RND_RED + tid; i < n;
            i += (long)RND_GBLOCKS * RND_RED) {
        q += (double)g[i] * g[i];
    }
    sh[tid] = q;
    rnd_tree(sh, 1, tid);
    if (tid == 0) {
        part[blockIdx.x] = (float)sh[0];
    }
}

__global__ void rnd_gnorm_scale(
        const float* part, float clip, float* scale, double* log_acc) {
    __shared__ double sh[RND_RED];
    int tid = threadIdx.x;
    sh[tid] = tid < RND_GBLOCKS ? part[tid] : 0.0;
    rnd_tree(sh, 1, tid);
    if (tid == 0) {
        double norm = sqrt(sh[0]);
        *scale = norm > clip ? (float)(clip / norm) : 1.0f;
        log_acc[RND_L_GNORM] += norm;
        log_acc[RND_L_GSTEPS] += 1.0;
        log_acc[RND_L_GCLIPPED] += norm > clip;
    }
}

__global__ void rnd_adam(
        float* p, const float* g, float* m, float* v, long n, float lr,
        const float* correction, const float* gscale) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float gi = gscale ? g[i] * *gscale : g[i];
    float mi = m[i] = 0.9f * m[i] + 0.1f * gi;
    float vi = v[i] = 0.999f * v[i] + 0.001f * gi * gi;
    p[i] -= lr * (mi * correction[0]) / (sqrtf(vi) * correction[1] + 1e-8f);
}

static unsigned rnd_grid(long n) {
    return (unsigned)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
}

static cublasComputeType_t rnd_compute = CUBLAS_COMPUTE_32F_FAST_TF32;

static void rnd_mm(
        cudaStream_t s, const float* A, const float* B, float* C,
        int M, int K, int N, float beta) {
    float alpha = 1.0f;
    puf_check_cublas(cublasGemmEx(cublas_handle(s), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
        B, CUDA_R_32F, N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N,
        rnd_compute, CUBLAS_GEMM_DEFAULT), "rnd_mm");
}

static void rnd_mm_tn(
        cudaStream_t s, const float* A, const float* B, float* C,
        int M, int K, int N, float beta) {
    float alpha = 1.0f;
    puf_check_cublas(cublasGemmEx(cublas_handle(s), CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, &alpha,
        B, CUDA_R_32F, N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N,
        rnd_compute, CUBLAS_GEMM_DEFAULT), "rnd_mm_tn");
}

static void rnd_mm_nt(
        cudaStream_t s, const float* A, const float* B, float* C,
        int M, int N, int K, float beta) {
    float alpha = 1.0f;
    puf_check_cublas(cublasGemmEx(cublas_handle(s), CUBLAS_OP_T, CUBLAS_OP_N, K, M, N, &alpha,
        B, CUDA_R_32F, N, A, CUDA_R_32F, N, &beta, C, CUDA_R_32F, K,
        rnd_compute, CUBLAS_GEMM_DEFAULT), "rnd_mm_nt");
}

static void rnd_bias_grad(
        Rnd* c, cudaStream_t s, const float* dy, float* db, int M, int N) {
    float alpha = 1.0f, beta = 0.0f;
    puf_check_cublas(cublasSgemv(cublas_handle(s), CUBLAS_OP_N, N, M, &alpha, dy, N, c->ones, 1,
        &beta, db, 1), "rnd_bias_grad");
}

static void* rnd_alloc_bytes(long bytes) {
    void* p = NULL;
    puf_check_alloc(cudaMalloc(&p, bytes), "RND allocation", bytes);
    puf_check_cuda(cudaMemset(p, 0, bytes), "RND initialization");
    return p;
}

static float* rnd_alloc(long n) {
    return (float*)rnd_alloc_bytes(n * (long)sizeof(float));
}

static void rnd_reset_carries(Rnd* c) {
    if (!c || c->arch != RND_ARCH_MINGRU) {
        return;
    }
    size_t bytes = (size_t)c->rows_cap * c->H * sizeof(float);
    puf_check_cuda(cudaMemset(c->target_h, 0, bytes), "rnd_reset_carries(target_h)");
    puf_check_cuda(cudaMemset(c->pred_h, 0, bytes), "rnd_reset_carries(pred_h)");
}

static void rnd_broadcast(Rnd* c) {
    if (!c->comm) {
        return;
    }
    puf_check_nccl(ncclBroadcast(c->target, c->target, c->ntarget,
        ncclFloat, 0, c->comm, c->stream), "rnd_broadcast(target)");
    puf_check_nccl(ncclBroadcast(c->params, c->params, c->nparams,
        ncclFloat, 0, c->comm, c->stream), "rnd_broadcast(params)");
}

static Rnd* rnd_create(Hypers* h, int obs_size, unsigned seed, long mb_elems,
    int rows, int rows_cap, int trunk, int learners, ncclComm_t comm,
    cudaStream_t stream, long ema_size = 0, int actions = 0,
    float trunk_coef = 0, float tau = 0.999f) {
    assert((h->world_size > 1) == (comm != NULL));
    bool byol = h->rnd && h->rnd_arch == RND_ARCH_BYOL;
    int inputs = byol ? trunk + BYOL_ACTION_DIM : (h->rnd ? custom_rnd_input_size(obs_size) : 0);
    if (byol) {
        assert(ema_size > 0 && actions > 0 && mb_elems % h->horizon == 0);
        assert(tau >= 0 && tau <= 1 && isfinite(trunk_coef) && trunk_coef >= 0);
    }
    if (comm) {
        // Check every learner before branching on RND. Matching chunks and
        // hash inputs give equal retained counts, even for empty chunks.
        double config[] = {learners, h->rnd, h->rnd_arch, inputs, h->rnd_hidden,
            h->rnd_features, rows, rows_cap, h->rnd_rows, h->horizon,
            h->rnd_keep, h->rnd_normalize, trunk, mb_elems, h->minibatch_size,
            h->replay_ratio, h->cudagraphs, h->async, h->total_timesteps,
            h->num_buffers, h->rnd_lr, h->rnd_grad_clip, h->rnd_gamma,
            h->gamma, h->rnd_scale, h->rnd_reward_clip, h->rnd_episodic,
            h->vf_coef, h->gae_lambda, (double)ema_size, actions, trunk_coef, tau};
        int count = sizeof(config) / sizeof(double);
        size_t bytes = h->world_size * sizeof(config);
        double* all = (double*)malloc(bytes);
        double* device = NULL;
        assert(all);
        puf_check_alloc(cudaMalloc(&device, bytes), "RND rank config", bytes);
        double* local = device + h->rank * count;
        puf_check_cuda(cudaMemcpyAsync(local, config, sizeof(config), cudaMemcpyHostToDevice,
            stream), "upload RND config");
        ncclResult_t result = ncclAllGather(local, device, count, ncclDouble, comm, stream);
        puf_check_nccl(result, "RND collective");
        puf_check_cuda(cudaMemcpyAsync(all, device, bytes, cudaMemcpyDeviceToHost, stream),
            "read RND configs");
        puf_check_cuda(cudaStreamSynchronize(stream), "RND rank config");
        for (int i = 0; i < h->world_size; i++) {
            if (memcmp(config, all + i * count, sizeof(config))) {
                fprintf(stderr, "train.rnd: mismatched rank %d config\n", i);
                exit(1);
            }
        }
        free(all);
        cudaFree(device);
    }
    if (!h->rnd) {
        assert(h->rnd_episodic && "train.rnd_episodic = 0 needs train.rnd");
        return NULL;
    }
    assert(h->rnd == 1 && rows > 0 && trunk > 0);
    assert(h->rnd_arch >= RND_ARCH_ELU && h->rnd_arch <= RND_ARCH_BYOL);
    assert(isfinite(h->rnd_scale) && h->rnd_scale > 0);
    assert(isfinite(h->rnd_lr) && h->rnd_lr > 0);
    assert(h->rnd_gamma >= 0 && h->rnd_gamma <= 1);
    assert(isfinite(h->rnd_grad_clip) && h->rnd_grad_clip >= 0);
    assert(isfinite(h->rnd_reward_clip) && h->rnd_reward_clip >= 0);
    assert(h->rnd_keep > 0 && h->rnd_keep <= 1);
    assert(h->rnd_hidden > 0 && h->rnd_features > 0 && h->rnd_rows > 0 && h->horizon > 1);
    assert(rows <= rows_cap);

    Rnd* c = (Rnd*)calloc(1, sizeof(Rnd));
    assert(c);
    c->arch = h->rnd_arch;
    c->episodic = h->rnd_episodic;
    c->normalize = h->rnd_normalize;
    c->D = inputs;
    c->comm = comm;
    c->stream = stream;
    c->H = h->rnd_hidden;
    c->F = h->rnd_features;
    c->T = h->horizon;
    c->R = h->rnd_rows < rows ? h->rnd_rows : rows;
    c->rows = rows;
    c->rows_cap = rows_cap;
    c->trunk = trunk;
    c->mb_elems = mb_elems;
    c->d_scale = rnd_alloc(1);
    puf_check_cuda(cudaMemcpy(c->d_scale, &h->rnd_scale, sizeof(float),
        cudaMemcpyHostToDevice), "init RND scale");
    c->lr = h->rnd_lr;
    c->gamma = h->rnd_gamma > 0 ? h->rnd_gamma : h->gamma;
    c->grad_clip = h->rnd_grad_clip;
    c->reward_clip = h->rnd_reward_clip;
    c->lambda = h->gae_lambda;
    c->keep = h->rnd_keep;
    c->vf_coef = h->vf_coef;

    if (byol) {
        c->F = trunk;
        c->R = mb_elems / c->T;
        c->keep = 1.0f;
        c->trunk_coef = trunk_coef;
        if (trunk_coef > 0) {
            c->ratio = rnd_alloc(2);
        }
    }
    int D = c->D, H = c->H, F = c->F;
    long N = (long)c->R * c->T, NR = (long)rows_cap * c->T;
    assert(NR <= INT_MAX && N <= UINT_MAX / 32 && mb_elems <= UINT_MAX / 32);
    unsigned rng = seed ? seed : 1u;

    if (byol) {
        c->ntarget = ema_size;
        c->target = rnd_alloc(ema_size);
        c->dX = rnd_alloc(N * D);
    } else {
        // Target network layout (frozen random).
        long t = 0;
        c->oV1 = t; t += (long)D * H;
        c->oc1 = t; t += H;
        if (c->arch == RND_ARCH_MINGRU) {
            c->oVg = t; t += (long)H * (3L * H);
        }
        c->oV2 = t; t += (long)H * F;
        c->oc2 = t; t += F;
        c->ntarget = t;
        float* th = (float*)calloc((size_t)t, sizeof(float));
        assert(th);
        rnd_fill_uniform(th, c->oV1, (long)D * H, D, sqrtf(3.0f), &rng);
        if (c->arch == RND_ARCH_MINGRU) {
            rnd_fill_uniform(th, c->oVg, (long)H * (3L * H), H, 1.0f, &rng);
        }
        rnd_fill_uniform(th, c->oV2, (long)H * F, H, sqrtf(3.0f), &rng);
        c->target = rnd_alloc(t);
        puf_check_cuda(cudaMemcpy(c->target, th, (size_t)t * sizeof(float),
            cudaMemcpyHostToDevice), "init target");
        free(th);
    }

    // Predictor network layout (trained with Adam).
    long o = 0;
    c->oU1 = o; o += (long)D * H;
    c->od1 = o; o += H;
    if (c->arch == RND_ARCH_MINGRU) {
        c->oUg = o; o += (long)H * (3L * H);
    }
    if (byol) {
        c->oEmb = o; o += (long)actions * BYOL_ACTION_DIM;
    } else {
        c->oU2 = o; o += (long)H * H;
        c->od2 = o; o += H;
    }
    c->oU3 = o; o += (long)H * F;
    c->od3 = o; o += F;
    c->nparams = o;
    float* host = (float*)calloc((size_t)o, sizeof(float));
    assert(host);
    rnd_fill_uniform(host, c->oU1, (long)D * H, D, 1.0f, &rng);
    if (c->arch == RND_ARCH_MINGRU) {
        rnd_fill_uniform(host, c->oUg, (long)H * (3L * H), H, 1.0f, &rng);
    }
    if (byol) {
        rnd_fill_uniform(host, c->oEmb, (long)actions * BYOL_ACTION_DIM,
            BYOL_ACTION_DIM, 1.0f, &rng);
    } else {
        rnd_fill_uniform(host, c->oU2, (long)H * H, H, 1.0f, &rng);
    }
    rnd_fill_uniform(host, c->oU3, (long)H * F, H, 1.0f, &rng);
    c->params = rnd_alloc(o);
    c->grads = rnd_alloc(o);
    c->adam_m = rnd_alloc(o);
    c->adam_v = rnd_alloc(o);
    puf_check_cuda(cudaMemcpy(c->params, host, (size_t)o * sizeof(float),
        cudaMemcpyHostToDevice), "init params");
    free(host);

    c->gpart = rnd_alloc(RND_GBLOCKS);
    c->gscale = rnd_alloc(1);
    c->X = rnd_alloc(N * D);
    c->ones = rnd_alloc(N);
    float* ones = (float*)malloc((size_t)N * sizeof(float));
    assert(ones);
    for (long i = 0; i < N; i++) {
        ones[i] = 1.0f;
    }
    puf_check_cuda(cudaMemcpy(c->ones, ones, (size_t)N * sizeof(float),
        cudaMemcpyHostToDevice), "init ones");
    free(ones);

    c->chunks = (rows - 1) / c->R + 1;
    long indices = c->keep < 1.0f ? NR : 0;
    size_t bytes = indices * sizeof(int) + c->chunks * sizeof(RndChunk);
    puf_check_alloc(cudaHostAlloc(&c->h_kept, bytes, cudaHostAllocDefault), "RND indices", bytes);
    c->chunk = (RndChunk*)(c->h_kept + indices);
    if (indices) {
        c->kept_idx = (int*)rnd_alloc_bytes(indices * sizeof(int));
    }
    c->step = (int*)rnd_alloc_bytes(3 * sizeof(int));
    c->vh_step = c->step + 1;
    c->correction = rnd_alloc(2);
    c->vh_part = rnd_alloc((long)trunk * RND_VH_SLICES);
    if (!byol) {
        c->T1 = rnd_alloc(N * H);
        c->Tout = rnd_alloc(N * F);
        c->err = rnd_alloc(N);
    }
    c->P1 = rnd_alloc(N * H);
    c->P2 = rnd_alloc(N * H);
    c->Pout = rnd_alloc(N * F);
    c->dPout = rnd_alloc(N * F);
    c->dP2 = rnd_alloc(N * H);
    c->dP1 = rnd_alloc(N * H);
    if (!byol && c->arch >= RND_ARCH_PUFFERNET) {
        c->P1_u = rnd_alloc(N * H);
        c->P1_r = rnd_alloc(N);
        c->P2_u = rnd_alloc(N * H);
        c->P2_r = rnd_alloc(N);
    }
    if (c->arch == RND_ARCH_MINGRU) {
        c->P_comb = rnd_alloc(N * 3L * H);
        c->P_mg = rnd_alloc(N * H);
        c->P_scanh = rnd_alloc(N * H);
        c->dP_comb = rnd_alloc(N * 3L * H);
        c->dP_mg = rnd_alloc(N * H);
        c->target_h = rnd_alloc((long)rows_cap * H);
        c->pred_h = rnd_alloc((long)rows_cap * H);
        c->target_h_start = rnd_alloc((long)rows_cap * H);
        c->pred_h_start = rnd_alloc((long)rows_cap * H);
        c->th_in = rnd_alloc((long)c->R * H);
        c->ph_in = rnd_alloc((long)c->R * H);
        c->th_out = rnd_alloc((long)c->R * H);
        c->ph_out = rnd_alloc((long)c->R * H);
        c->term_tmp = rnd_alloc(N);
    }
    c->obs_mean = (double*)rnd_alloc_bytes(D * (long)sizeof(double));
    c->obs_var = (double*)rnd_alloc_bytes(D * (long)sizeof(double));
    c->obs_sum = (double*)rnd_alloc_bytes((2 * D + 1) * sizeof(double));
    c->obs_sq = c->obs_sum + D;
    c->obs_count = (double*)rnd_alloc_bytes((long)sizeof(double));
    c->wmean = rnd_alloc(D);
    c->winv = rnd_alloc(D);
    c->shift = rnd_alloc(D);
    c->part_s = rnd_alloc((long)RND_SLICES * D);
    c->part_q = rnd_alloc((long)RND_SLICES * D);
    float* ones_d = (float*)malloc((size_t)D * sizeof(float));
    assert(ones_d);
    for (int i = 0; i < D; i++) {
        ones_d[i] = 1.0f;
    }
    puf_check_cuda(cudaMemcpy(c->winv, ones_d, (size_t)D * sizeof(float),
        cudaMemcpyHostToDevice), "init winv");
    free(ones_d);

    c->err_all = rnd_alloc(NR);
    c->valid_all = rnd_alloc(NR);
    if (!byol) {
        c->state_err_all = rnd_alloc(NR);
    }
    c->ret_all = rnd_alloc(NR);
    c->rewards_int = (precision_t*)rnd_alloc_bytes(NR * (long)sizeof(precision_t));
    c->filt = rnd_alloc(rows_cap);
    c->batch = (double*)rnd_alloc_bytes(3 * sizeof(double));
    c->norm = (double*)rnd_alloc_bytes(3 * (long)sizeof(double));
    c->log_acc = (double*)rnd_alloc_bytes(RND_L_SLOTS * (long)sizeof(double));

    c->vh_params = rnd_alloc(trunk + 1);
    c->vh_grads = rnd_alloc(trunk + 1);
    c->vh_m = rnd_alloc(trunk + 1);
    c->vh_v = rnd_alloc(trunk + 1);
    c->v_pred = (precision_t*)rnd_alloc_bytes(mb_elems * (long)sizeof(precision_t));
    c->v_ret = (precision_t*)rnd_alloc_bytes(mb_elems * (long)sizeof(precision_t));
    c->v_adv = (precision_t*)rnd_alloc_bytes(mb_elems * (long)sizeof(precision_t));
    c->zero_dones = (precision_t*)rnd_alloc_bytes(mb_elems * (long)sizeof(precision_t));
    c->v_g = rnd_alloc(mb_elems);
    puf_check_cuda(cudaStreamSynchronize(0), "init RND");
    rnd_broadcast(c);

    const char* aname = byol ? "byol" : c->arch == RND_ARCH_ELU ? "elu"
        : (c->arch == RND_ARCH_PUFFERNET ? "puffernet" : "puffernet-mingru");
    fprintf(stderr,
        "[rnd] arch=%s %d inputs -> %d -> %d target (%ld params), predictor %ld params; "
        "%d rows x %d per Adam step (lr %g, keep %g, clip %g), "
        "scale %g, norm %d, rclip %g; vh trunk %d, gamma %g, episodic %d\n",
        aname, D, H, F, c->ntarget, o, c->R, c->T, c->lr, c->keep, c->grad_clip,
        h->rnd_scale, c->normalize, c->reward_clip, trunk, c->gamma, c->episodic);
    return c;
}

static void rnd_destroy(Rnd* c) {
    if (!c) {
        return;
    }
    puf_check_cuda(cudaFreeHost(c->h_kept), "free RND indices");
    void* buffers[] = {
        c->d_scale, c->target, c->params, c->grads, c->adam_m, c->adam_v, c->gpart, c->gscale, c->X,
        c->ones, c->kept_idx, c->step, c->correction, c->vh_part, c->T1, c->Tout, c->P1,
        c->P2, c->Pout, c->err, c->dPout, c->dP2, c->dP1, c->P1_u, c->P1_r, c->P2_u,
        c->P2_r, c->P_comb, c->P_mg, c->P_scanh, c->dP_comb, c->dP_mg, c->target_h,
        c->pred_h, c->target_h_start, c->pred_h_start, c->th_in, c->ph_in, c->th_out,
        c->ph_out, c->term_tmp, c->obs_mean, c->obs_var, c->obs_sum, c->obs_count,
        c->wmean, c->winv, c->shift, c->part_s, c->part_q, c->err_all, c->valid_all,
        c->state_err_all, c->ret_all, c->rewards_int, c->filt, c->batch, c->norm,
        c->log_acc, c->vh_params, c->vh_grads, c->vh_m, c->vh_v, c->v_pred, c->v_ret,
        c->v_adv, c->zero_dones, c->v_g, c->dX, c->ratio,
    };
    for (int i = 0; i < sizeof(buffers) / sizeof(buffers[0]); i++) {
        if (buffers[i]) {
            puf_check_cuda(cudaFree(buffers[i]), "free RND buffer");
        }
    }
    free(c);
}

static void rnd_update(Rnd* c, int* step, float* p, const float* g,
    float* m, float* v, long n, const float* scale, cudaStream_t s) {
    rnd_step_inc<<<1, 1, 0, s>>>(step, c->correction);
    rnd_adam<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(
        p, g, m, v, n, c->lr, c->correction, scale);
}

static void rnd_inputs(
        Rnd* c, const precision_t* obs, const int* kept_idx, int n,
        cudaStream_t s) {
    custom_rnd_features(c->X, obs, kept_idx, n, s);
    rnd_whiten<<<rnd_grid((long)n * c->D), BLOCK_SIZE, 0, s>>>(
        c->X, c->wmean, c->winv, (long)n * c->D, c->D);
}

// ELU is the legacy path. The residual branch adds its input in the activation kernel.
static void rnd_hidden(Rnd* c, float* y, const float* bias, float* u, float* r,
    const float* skip, int n, cudaStream_t s) {
    int H = c->H;
    if (c->arch == RND_ARCH_ELU) {
        rnd_bias_act<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(y, bias, (long)n * H, H, 1);
    } else {
        rnd_rmsnorm_silu_fwd<<<rnd_grid((long)n * 32), BLOCK_SIZE, 0, s>>>(
            y, bias, u, r, skip, n, H);
    }
}

static void rnd_forward(Rnd* c, int n, const float* th, const float* ph,
    const float* terms, int train, cudaStream_t s) {
    float* P = c->params;
    float* V = c->target;
    int D = c->D, H = c->H, F = c->F, rows = n / c->T;
    rnd_mm(s, c->X, V + c->oV1, c->T1, n, D, H, 0.0f);
    rnd_hidden(c, c->T1, V + c->oc1, NULL, NULL, NULL, n, s);
    if (c->arch == RND_ARCH_MINGRU) {
        // The frozen target needs no backward cache. Reuse the predictor projection.
        rnd_mm(s, c->T1, V + c->oVg, c->P_comb, n, H, 3 * H, 0.0f);
        rnd_mingru_fwd<<<rnd_grid((long)rows * H), BLOCK_SIZE, 0, s>>>(
            c->P_comb, c->T1, th, terms, c->T1, NULL, train ? NULL : c->th_out, rows, c->T, H);
    }
    rnd_mm(s, c->T1, V + c->oV2, c->Tout, n, H, F, 0.0f);
    rnd_bias_act<<<rnd_grid((long)n * F), BLOCK_SIZE, 0, s>>>(
        c->Tout, V + c->oc2, (long)n * F, F, 0);

    rnd_mm(s, c->X, P + c->oU1, c->P1, n, D, H, 0.0f);
    rnd_hidden(c, c->P1, P + c->od1, train ? c->P1_u : NULL, train ? c->P1_r : NULL, NULL, n, s);
    float* mid = c->P1;
    if (c->arch == RND_ARCH_MINGRU) {
        rnd_mm(s, c->P1, P + c->oUg, c->P_comb, n, H, 3 * H, 0.0f);
        rnd_mingru_fwd<<<rnd_grid((long)rows * H), BLOCK_SIZE, 0, s>>>(
            c->P_comb, c->P1, ph, terms, c->P_mg, train ? c->P_scanh : NULL,
            train ? NULL : c->ph_out, rows, c->T, H);
        mid = c->P_mg;
    }
    rnd_mm(s, mid, P + c->oU2, c->P2, n, H, H, 0.0f);
    rnd_hidden(c, c->P2, P + c->od2, train ? c->P2_u : NULL, train ? c->P2_r : NULL, mid, n, s);
    rnd_mm(s, c->P2, P + c->oU3, c->Pout, n, H, F, 0.0f);
    rnd_bias_act<<<rnd_grid((long)n * F), BLOCK_SIZE, 0, s>>>(
        c->Pout, P + c->od3, (long)n * F, F, 0);
}

static void rnd_backward(Rnd* c, int k, const float* terms, cudaStream_t s) {
    float* P = c->params;
    float* G = c->grads;
    int D = c->D, H = c->H, F = c->F;
    int legacy = c->arch == RND_ARCH_ELU;
    float* mid = c->P_mg ? c->P_mg : c->P1;
    float* dmid = c->dP_mg ? c->dP_mg : c->dP1;
    rnd_grad<<<rnd_grid((long)k * F), BLOCK_SIZE, 0, s>>>(
        c->Pout, c->Tout, c->dPout, (long)k * F, 2.0f / ((float)k * F));
    rnd_bias_grad(c, s, c->dPout, G + c->od3, k, F);
    rnd_mm_tn(s, c->P2, c->dPout, G + c->oU3, k, H, F, 0.0f);
    // Write the skip gradient directly, then accumulate the residual branch.
    rnd_mm_nt(s, c->dPout, P + c->oU3, legacy ? c->dP2 : dmid, k, F, H, 0.0f);
    if (legacy) {
        rnd_elu_back<<<rnd_grid((long)k * H), BLOCK_SIZE, 0, s>>>(c->dP2, c->P2, (long)k * H);
    } else {
        rnd_rmsnorm_silu_bwd<<<rnd_grid((long)k * 32), BLOCK_SIZE, 0, s>>>(
            dmid, c->P2_u, c->P2_r, c->dP2, k, H);
    }
    rnd_bias_grad(c, s, c->dP2, G + c->od2, k, H);
    rnd_mm_tn(s, mid, c->dP2, G + c->oU2, k, H, H, 0.0f);
    rnd_mm_nt(s, c->dP2, P + c->oU2, dmid, k, H, H, legacy ? 0.0f : 1.0f);
    if (c->arch == RND_ARCH_MINGRU) {
        int rows = k / c->T;
        rnd_mingru_bwd<<<rnd_grid((long)rows * H), BLOCK_SIZE, 0, s>>>(
            c->P_comb, c->P1, c->P_scanh, terms, dmid,
            c->dP_comb, c->dP1, rows, c->T, H);
        rnd_mm_tn(s, c->P1, c->dP_comb, G + c->oUg, k, H, 3 * H, 0.0f);
        rnd_mm_nt(s, c->dP_comb, P + c->oUg, c->dP1, k, 3 * H, H, 1.0f);
    }
    if (legacy) {
        rnd_elu_back<<<rnd_grid((long)k * H), BLOCK_SIZE, 0, s>>>(c->dP1, c->P1, (long)k * H);
    } else {
        rnd_rmsnorm_silu_bwd<<<rnd_grid((long)k * 32), BLOCK_SIZE, 0, s>>>(
            c->dP1, c->P1_u, c->P1_r, c->dP1, k, H);
    }
    rnd_bias_grad(c, s, c->dP1, G + c->od1, k, H);
    rnd_mm_tn(s, c->X, c->dP1, G + c->oU1, k, D, H, 0.0f);
}

static void rnd_rewards(Rnd* c, int rows, const int* perm, cudaStream_t s) {
    int n = rows * c->T;
    if (c->normalize) {
        rnd_filter<<<rnd_grid(rows), BLOCK_SIZE, 0, s>>>(
            c->err_all, c->filt, c->ret_all, rows, c->T, c->gamma, perm);
        rnd_norm_local<<<1, RND_RED, 0, s>>>(c->ret_all, n, c->batch);
        if (c->comm) {
            ncclResult_t result = ncclAllReduce(c->batch, c->batch, 3,
                ncclDouble, ncclSum, c->comm, s);
            puf_check_nccl(result, "RND collective");
        }
        rnd_norm_merge<<<1, 1, 0, s>>>(c->batch, c->norm);
    }
    rnd_reward<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(c->rewards_int, c->err_all,
        c->valid_all, c->norm, n, c->d_scale, c->normalize, c->reward_clip);
}

static void rnd_optimize(Rnd* c, cudaStream_t s) {
    if (c->comm) {
        ncclResult_t result = ncclAllReduce(c->grads, c->grads, c->nparams,
            ncclFloat, ncclAvg, c->comm, s);
        puf_check_nccl(result, "RND collective");
    }
    const float* scale = NULL;
    if (c->grad_clip > 0) {
        rnd_gnorm_partial<<<RND_GBLOCKS, RND_RED, 0, s>>>(
            c->grads, c->nparams, c->gpart);
        rnd_gnorm_scale<<<1, RND_RED, 0, s>>>(
            c->gpart, c->grad_clip, c->gscale, c->log_acc);
        scale = c->gscale;
    }
    rnd_update(c, c->step, c->params, c->grads, c->adam_m, c->adam_v,
        c->nparams, scale, s);
}

static void rnd_log_epoch(Rnd* c, int n, cudaStream_t s) {
    rnd_epoch_log<<<1, RND_RED, 0, s>>>(
        c->err_all, c->valid_all, c->arch == RND_ARCH_BYOL ? c->err_all : c->state_err_all,
        c->rewards_int, n, c->log_acc);
    rnd_max_log<<<1, RND_RED, 0, s>>>(
        c->err_all, c->ret_all, n, c->normalize, c->log_acc);
    puf_check_cuda(cudaGetLastError(), "RND epoch");
}

// Each discrete head owns disjoint rows. Continuous dimensions use a linear projection.
__global__ void byol_input(float* x, const precision_t* trunk, const float* actions,
        const int* sizes, int heads, const float* emb, float* grad, int n, int D) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    int width = grad ? BYOL_ACTION_DIM : D;
    if (i >= (long)n * width) {
        return;
    }
    long row = i / width;
    int col = i % width;
    int F = D - BYOL_ACTION_DIM;
    if (!grad && col < F) {
        x[i] = to_float(trunk[row * F + col]);
        return;
    }
    int lane = grad ? col : col - F;
    float sum = 0.0f;
    long offset = 0;
    for (int j = 0; j < heads; j++) {
        float a = actions[row * heads + j];
        int count = sizes[j];
        int id = count == 1 ? 0 : (int)a;
        if (id >= 0 && id < count) {
            long k = (offset + id) * BYOL_ACTION_DIM + lane;
            float scale = count == 1 ? a : 1.0f;
            if (grad) {
                atomicAdd(grad + k, scale * x[row * D + F + lane]);
            } else {
                sum += scale * emb[k];
            }
        }
        offset += count;
    }
    if (!grad) {
        x[i] = sum;
    }
}

__global__ void byol_silu(float* pre, const float* bias, float* post,
        float* grad, long n, int H) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) {
        float x = pre[i] + bias[i % H];
        float s = 1.0f / (1.0f + expf(-x));
        if (grad) {
            grad[i] = post[i] * s * (1.0f + x * (1.0f - s));
        } else {
            post[i] = x * s;
        }
    }
}

// Mean over real minibatch rows, including zeros at masked transitions, like PPO.
// Incoming reset flags mark t-1 -> t. Exclude both sides of each reset.
__global__ void byol_loss(float* z, const float* bias, const precision_t* target,
        const precision_t* done, float* err, float* valid, float* dz,
        int n, int real, int T, int F) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (i >= n) {
        return;
    }
    bool ok = i < real && i % T != T - 1
        && to_float(done[i]) >= -0.5f && to_float(done[i]) <= 0.5f
        && to_float(done[i + 1]) <= 0.5f;
    long base = (long)i * F;
    float xx = 0, yy = 0;
    for (int j = lane; j < F; j += 32) {
        float x = z[base + j] + bias[j];
        z[base + j] = x;
        if (ok) {
            float y = to_float(target[base + F + j]);
            xx += x * x;
            yy += y * y;
        } else if (dz) {
            dz[base + j] = 0;
        }
    }
    float loss = 0;
    if (ok) {
        float len = sqrtf(rnd_warp_sum(xx));
        float sx = 1.0f / fmaxf(len, 1e-6f);
        float sy = 1.0f / fmaxf(sqrtf(rnd_warp_sum(yy)), 1e-6f);
        float dot = 0;
        for (int j = lane; j < F; j += 32) {
            float u = z[base + j] * sx;
            float d = u - to_float(target[base + F + j]) * sy;
            dot += u * d;
            loss += d * d;
        }
        if (dz) {
            dot = len >= 1e-6f ? rnd_warp_sum(dot) : 0.0f;
            for (int j = lane; j < F; j += 32) {
                float u = z[base + j] * sx;
                float d = u - to_float(target[base + F + j]) * sy;
                dz[base + j] = (2.0f * sx / real) * (d - u * dot);
            }
        } else {
            loss = rnd_warp_sum(loss);
        }
    }
    if (!dz && !lane) {
        err[i] = loss;
        valid[i] = ok;
    }
}

// Score an entire rollout before any update. Replay recomputes the supervised
// gradient against the current EMA without writing the saved errors or rewards.
static void byol_predict(Rnd* c, const precision_t* trunk, const precision_t* target,
        const float* actions, const int* sizes, int heads, const precision_t* done,
        int real, int off, bool train, cudaStream_t s) {
    int n = c->mb_elems, D = c->D, H = c->H, F = c->F;
    long nh = (long)n * H;
    float* p = c->params;
    float* g = c->grads;
    byol_input<<<rnd_grid((long)n * D), BLOCK_SIZE, 0, s>>>(
        c->X, trunk, actions, sizes, heads, p + c->oEmb, NULL, n, D);
    rnd_mm(s, c->X, p + c->oU1, c->P1, n, D, H, 0);
    byol_silu<<<rnd_grid(nh), BLOCK_SIZE, 0, s>>>(c->P1, p + c->od1, c->P2, NULL, nh, H);
    rnd_mm(s, c->P2, p + c->oU3, c->Pout, n, H, F, 0);
    byol_loss<<<rnd_grid((long)n * 32), BLOCK_SIZE, 0, s>>>(
        c->Pout, p + c->od3, target, done, c->err_all + off, c->valid_all + off,
        train ? c->dPout : NULL, n, real, c->T, F);
    if (!train) {
        return;
    }
    rnd_bias_grad(c, s, c->dPout, g + c->od3, n, F);
    rnd_mm_tn(s, c->P2, c->dPout, g + c->oU3, n, H, F, 0);
    rnd_mm_nt(s, c->dPout, p + c->oU3, c->dP2, n, F, H, 0);
    byol_silu<<<rnd_grid(nh), BLOCK_SIZE, 0, s>>>(
        c->P1, p + c->od1, c->dP2, c->dP1, nh, H);
    rnd_bias_grad(c, s, c->dP1, g + c->od1, n, H);
    rnd_mm_tn(s, c->X, c->dP1, g + c->oU1, n, D, H, 0);
    rnd_mm_nt(s, c->dP1, p + c->oU1, c->dX, n, H, D, 0);
    cudaMemsetAsync(g + c->oEmb, 0, (c->oU3 - c->oEmb) * sizeof(float), s);
    byol_input<<<rnd_grid((long)n * BYOL_ACTION_DIM), BLOCK_SIZE, 0, s>>>(
        c->dX, NULL, actions, sizes, heads, NULL, g + c->oEmb, n, D);
}

static void rnd_train_epoch(Rnd* c, RolloutBuf* r, int rows, const int* perm, cudaStream_t s) {
    assert(r->observations.shape[1] == c->T);
    assert(rows == c->rows && r->observations.shape[0] == c->rows_cap);
    const precision_t* obs = r->observations.data;
    int obs_size = r->observations.shape[2];
    int D = c->D, H = c->H;
    int n = rows * c->T, size = c->R * c->T;

    // Sample whole trajectories for MinGRU. Empty chunks advance only the hash clock.
    int stride = c->arch == RND_ARCH_MINGRU ? c->T : 1;
    int kept = 0;
    for (int j = 0; j < c->chunks; j++) {
        int base = j * size, count = min(size, n - base);
        int offset = kept;
        if (c->kept_idx) {
            for (int i = base; i < base + count; i += stride) {
                if (rnd_kept_host(c->keep, c->sample_step, i / stride)) {
                    for (int t = 0; t < stride; t++) {
                        c->h_kept[kept++] = i + t;
                    }
                }
            }
            count = kept - offset;
        }
        c->chunk[j] = {offset, count};
        c->sample_step++;
    }
    if (kept) {
        puf_check_cuda(cudaMemcpyAsync(c->kept_idx, c->h_kept, kept * sizeof(int),
            cudaMemcpyHostToDevice, s), "RND indices");
    }
    puf_check_cuda(cudaMemsetAsync(c->rewards_int, 0,
        (long)c->rows_cap * c->T * sizeof(precision_t), s), "RND rewards");

    // Update running observation whitening statistics.
    dim3 grid(rnd_grid(D), RND_SLICES);
    for (int j = 0; j < c->chunks; j++) {
        int base = j * size, count = min(size, n - base);
        custom_rnd_features(c->X, obs + (long)base * obs_size, NULL, count, s);
        if (j == 0) {
            rnd_set_shift<<<rnd_grid(D), BLOCK_SIZE, 0, s>>>(
                c->shift, c->X, c->obs_mean, c->obs_count, D);
            if (c->comm && !c->have_stats) {
                ncclResult_t result = ncclBroadcast(c->shift, c->shift, D,
                    ncclFloat, 0, c->comm, s);
                puf_check_nccl(result, "RND collective");
            }
            c->have_stats = true;
        }
        rnd_obs_partial<<<grid, BLOCK_SIZE, 0, s>>>(
            c->X, c->shift, c->part_s, c->part_q, count, D);
        rnd_obs_reduce<<<rnd_grid(D), BLOCK_SIZE, 0, s>>>(
            c->part_s, c->part_q, c->obs_sum, c->obs_sq, D, count);
    }
    if (c->comm) {
        ncclResult_t result = ncclAllReduce(c->obs_sum, c->obs_sum,
            2 * D + 1, ncclDouble, ncclSum, c->comm, s);
        puf_check_nccl(result, "RND collective");
    }
    rnd_obs_merge<<<rnd_grid(D), BLOCK_SIZE, 0, s>>>(c->obs_mean, c->obs_var,
        c->obs_count, c->obs_sum, c->obs_sq, c->shift, c->wmean, c->winv, D);
    rnd_count_add<<<1, 1, 0, s>>>(c->obs_count, c->obs_sq + D);

    // Snapshot epoch-start recurrent carries in rollout row order before advancing.
    if (c->arch == RND_ARCH_MINGRU) {
        rnd_gather_h<<<rnd_grid((long)rows * H), BLOCK_SIZE, 0, s>>>(
            c->target_h_start, c->target_h, perm, rows, H, 1);
        rnd_gather_h<<<rnd_grid((long)rows * H), BLOCK_SIZE, 0, s>>>(
            c->pred_h_start, c->pred_h, perm, rows, H, 1);
    }

    // Score all transitions to compute intrinsic rewards.
    for (int r0 = 0; r0 < rows; r0 += c->R) {
        int rc = rows - r0 < c->R ? rows - r0 : c->R;
        long base = (long)r0 * c->T;
        int cn = rc * c->T;
        rnd_inputs(c, r->observations.data + base * obs_size, NULL, cn, s);
        if (c->arch == RND_ARCH_MINGRU) {
            rnd_gather_terms<<<rnd_grid(cn), BLOCK_SIZE, 0, s>>>(
                c->term_tmp, r->terminals.data + base, NULL, cn);
            rnd_forward(c, cn, c->target_h_start + (long)r0 * H,
                c->pred_h_start + (long)r0 * H, c->term_tmp, 0, s);
            rnd_scatter_h<<<rnd_grid((long)rc * H), BLOCK_SIZE, 0, s>>>(
                c->target_h, c->th_out, perm, r0, rc, H);
            rnd_scatter_h<<<rnd_grid((long)rc * H), BLOCK_SIZE, 0, s>>>(
                c->pred_h, c->ph_out, perm, r0, rc, H);
        } else {
            rnd_forward(c, cn, NULL, NULL, NULL, 0, s);
        }
        rnd_state_err<<<rnd_grid((long)cn * 32), BLOCK_SIZE, 0, s>>>(
            c->Pout, c->Tout, c->err, cn, c->F);
        rnd_credit<<<rnd_grid(cn), BLOCK_SIZE, 0, s>>>(
            r->terminals.data + base, c->err, c->err_all, c->valid_all,
            c->state_err_all, base, cn, c->T);
    }

    rnd_rewards(c, rows, perm, s);

    // Train predictor on retained chunks.
    for (int j = 0; j < c->chunks; j++) {
        RndChunk chunk = c->chunk[j];
        int k = chunk.count;
        if (!k) {
            continue;
        }
        const int* kptr = c->keep < 1.0f ? c->kept_idx + chunk.offset : NULL;
        const precision_t* input = kptr ? obs : obs + (long)j * size * obs_size;
        rnd_inputs(c, input, kptr, k, s);
        const float* th = NULL;
        const float* ph = NULL;
        if (c->arch == RND_ARCH_MINGRU) {
            int kr = k / c->T;
            long off = (long)j * c->R * H;
            if (kptr) {
                rnd_gather_h<<<rnd_grid((long)kr * H), BLOCK_SIZE, 0, s>>>(
                    c->th_in, c->target_h_start, kptr, kr, H, c->T);
                rnd_gather_h<<<rnd_grid((long)kr * H), BLOCK_SIZE, 0, s>>>(
                    c->ph_in, c->pred_h_start, kptr, kr, H, c->T);
            }
            th = kptr ? c->th_in : c->target_h_start + off;
            ph = kptr ? c->ph_in : c->pred_h_start + off;
            rnd_gather_terms<<<rnd_grid(k), BLOCK_SIZE, 0, s>>>(
                c->term_tmp, r->terminals.data + (kptr ? 0 : j * size), kptr, k);
        }
        rnd_forward(c, k, th, ph, c->term_tmp, 1, s);
        rnd_backward(c, k, c->term_tmp, s);
        rnd_optimize(c, s);
    }
    rnd_log_epoch(c, n, s);
}

__global__ void rnd_filter_trunc_dones(
        precision_t* dst, const precision_t* terminals, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float t = to_float(terminals[i]);
        // Non-episodic RND ignores ordinary 1.0f episode terminals, but preserves
        // artificial rewind truncation boundaries (2.0f) so intrinsic return never leaks across rewinds.
        dst[i] = t > 1.5f ? from_float(2.0f) : from_float(0.0f);
    }
}

static void rnd_value_advantage(
        Rnd* c, const precision_t* h, const precision_t* terminals,
        const precision_t* imp, precision_t* advantages, int dest_off, int Nmb,
        int Tmb, int pad, float rho_clip, float c_clip, cudaStream_t s) {
    int n = Nmb * Tmb, real = (Nmb - pad) * Tmb;
    assert(n <= c->mb_elems && Tmb == c->T && dest_off + Nmb <= c->rows_cap
        && h != NULL && "train.rnd: unexpected minibatch");
    rnd_vh_forward<<<rnd_grid((long)n * 32), BLOCK_SIZE, 0, s>>>(
        h, c->vh_params, c->v_pred, n, c->trunk);
    const precision_t* dones = terminals;
    if (!c->episodic) {
        rnd_filter_trunc_dones<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(c->zero_dones, terminals, n);
        dones = c->zero_dones;
    }
    int adv_grid = (Nmb + RND_ADV_THREADS - 1) / RND_ADV_THREADS;
    puff_advantage<<<adv_grid, RND_ADV_THREADS, 0, s>>>(
        c->v_pred, c->rewards_int + (long)dest_off * Tmb, dones, imp, c->v_adv,
        c->v_ret, c->gamma, c->lambda, rho_clip, c_clip, Nmb, Tmb);
    rnd_vh_loss<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(
        c->v_pred, c->v_ret, c->v_adv, advantages, c->v_g, n, real, c->vf_coef);
    rnd_vh_reduce<<<1, RND_RED, 0, s>>>(
        c->v_g, c->v_pred, c->v_ret, n, real, c->vh_grads + c->trunk, c->log_acc);
    dim3 grid(rnd_grid(c->trunk), RND_VH_SLICES);
    rnd_vh_partial<<<grid, BLOCK_SIZE, 0, s>>>(c->v_g, h, c->vh_part, real, c->trunk);
    rnd_vh_wgrad<<<rnd_grid(c->trunk), BLOCK_SIZE, 0, s>>>(
        c->vh_part, c->vh_grads, c->trunk);
}

static void rnd_log(Rnd* c, Dict* out, const char* prefix) {
    double h[RND_L_SLOTS], norm[3];
    puf_check_cuda(cudaMemcpy(h, c->log_acc, sizeof(h), cudaMemcpyDeviceToHost), "RND log");
    puf_check_cuda(cudaMemcpy(norm, c->norm, sizeof(norm), cudaMemcpyDeviceToHost), "RND norm");
    bool show = c->log_calls < 20 || c->log_calls % 100 == 0;
    c->log_calls++;
    if (show) {
        fprintf(stderr, "[rnd]%s%s", prefix[0] ? " " : "", prefix);
    }
    double per = h[RND_L_COUNT] > 0 ? 1.0 / h[RND_L_COUNT] : 0.0;
    const char* keys[9] = {
        "rnd/predictor_loss", "rnd/novelty", "rnd/intrinsic_reward",
        "rnd/value_loss", "rnd/max_error", "rnd/grad_norm",
        "rnd/grad_clipped", "rnd/normalizer", "rnd/max_return"
    };
    double vals[9] = {
        h[RND_L_STATES] > 0 ? h[RND_L_STATE_ERR] / h[RND_L_STATES] : 0.0,
        h[RND_L_ERR] * per,
        h[RND_L_REWARD] * per,
        h[RND_L_VCOUNT] > 0 ? h[RND_L_VLOSS] / h[RND_L_VCOUNT] : 0.0,
        h[RND_L_MAX_ERR],
        c->grad_clip > 0 && h[RND_L_GSTEPS] > 0
            ? h[RND_L_GNORM] / h[RND_L_GSTEPS] : 0.0,
        c->grad_clip > 0 && h[RND_L_GSTEPS] > 0
            ? h[RND_L_GCLIPPED] / h[RND_L_GSTEPS] : 0.0,
        sqrt(norm[2]),
        h[RND_L_MAX_RET]
    };
    int used[9] = {
        1, 1, 1, 1, 1,
        c->grad_clip > 0 && h[RND_L_GSTEPS] > 0,
        c->grad_clip > 0 && h[RND_L_GSTEPS] > 0,
        c->normalize != 0,
        c->normalize != 0
    };
    for (int i = 0; i < 9; i++) {
        if (!used[i]) {
            continue;
        }
        char key[160];
        snprintf(key, sizeof(key), "%s%s%s", prefix, prefix[0] ? "/" : "",
            keys[i]);
        dict_set(out, key, vals[i]);
        if (show) {
            fprintf(stderr, " %s=%.6g", keys[i] + 4, vals[i]);
        }
    }
    if (c->ratio) {
        float norms[2];
        puf_check_cuda(cudaMemcpy(norms, c->ratio, sizeof(norms), cudaMemcpyDeviceToHost),
            "BYOL gradient norms");
        puf_check_cuda(cudaMemset(c->ratio, 0, sizeof(norms)), "reset BYOL gradient norms");
        double ratio = sqrt(norms[0] / fmax(norms[1], 1e-30));
        char key[160];
        snprintf(key, sizeof(key), "%s%srnd/trunk_grad_ratio", prefix, prefix[0] ? "/" : "");
        dict_set(out, key, ratio);
        snprintf(key, sizeof(key), "%s%srnd/trunk_grad_ratio_scaled",
            prefix, prefix[0] ? "/" : "");
        dict_set(out, key, ratio * c->trunk_coef);
        if (show) {
            fprintf(stderr, " trunk_grad_ratio=%.6g scaled=%.6g", ratio, ratio * c->trunk_coef);
        }
    }
    if (show) {
        fprintf(stderr, "\n");
    }
    puf_check_cuda(cudaMemset(c->log_acc, 0, sizeof(h)), "clear RND log");
}

static void rnd_write_dev(FILE* fp, const void* dev, size_t nbytes) {
    if (!nbytes) {
        return;
    }
    void* host = malloc(nbytes);
    if (!host) {
        fprintf(stderr, "rnd_save: out of host memory (%zu bytes)\n", nbytes);
        exit(1);
    }
    puf_check_cuda(cudaMemcpy(host, dev, nbytes, cudaMemcpyDeviceToHost), "rnd_write_dev");
    if (fwrite(host, 1, nbytes, fp) != nbytes) {
        fprintf(stderr, "rnd_save: short write (%zu bytes)\n", nbytes);
        exit(1);
    }
    free(host);
}

static void rnd_read_dev(FILE* fp, void* dev, size_t nbytes) {
    if (!nbytes) {
        return;
    }
    void* host = malloc(nbytes);
    if (!host) {
        fprintf(stderr, "rnd_load: out of host memory (%zu bytes)\n", nbytes);
        exit(1);
    }
    if (fread(host, 1, nbytes, fp) != nbytes) {
        fprintf(stderr, "rnd_load: unexpected EOF (%zu bytes)\n", nbytes);
        exit(1);
    }
    puf_check_cuda(cudaMemcpy(dev, host, nbytes, cudaMemcpyHostToDevice), "rnd_read_dev");
    free(host);
}

static void rnd_save(Rnd* c, const char* path) {
    if (!c) {
        return;
    }
    puf_check_cuda(cudaDeviceSynchronize(), "rnd_save(sync)");
    char tmp[4224];
    int len = snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (len < 0 || len >= sizeof(tmp)) {
        fprintf(stderr, "rnd_save: path too long\n");
        exit(1);
    }
    FILE* fp = fopen(tmp, "wb");
    if (!fp) {
        fprintf(stderr, "rnd_save: cannot open output file %s\n", path);
        exit(1);
    }
    int steps[2];
    puf_check_cuda(cudaMemcpy(steps, c->step, sizeof(steps), cudaMemcpyDeviceToHost),
        "rnd_save(step)");
    RndStateHeader hdr = {
        RND_STATE_MAGIC, c->arch, c->D, c->H, c->F, c->rows_cap, c->trunk,
        c->log_calls, steps[0], steps[1], c->sample_step, c->ntarget, c->nparams
    };
    if (fwrite(&hdr, sizeof(hdr), 1, fp) != 1) {
        fprintf(stderr, "rnd_save: failed writing header to %s\n", path);
        exit(1);
    }
    rnd_write_dev(fp, c->params, (size_t)c->nparams * sizeof(float));
    rnd_write_dev(fp, c->adam_m, (size_t)c->nparams * sizeof(float));
    rnd_write_dev(fp, c->adam_v, (size_t)c->nparams * sizeof(float));
    rnd_write_dev(fp, c->vh_params, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_write_dev(fp, c->vh_m, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_write_dev(fp, c->vh_v, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_write_dev(fp, c->norm, 3 * sizeof(double));
    // Preserve both legacy slot positions with the same continuing filter.
    rnd_write_dev(fp, c->filt, c->rows_cap * sizeof(float));
    rnd_write_dev(fp, c->filt, c->rows_cap * sizeof(float));
    rnd_write_dev(fp, c->target, (size_t)c->ntarget * sizeof(float));
    rnd_write_dev(fp, c->obs_mean, (size_t)c->D * sizeof(double));
    rnd_write_dev(fp, c->obs_var, (size_t)c->D * sizeof(double));
    rnd_write_dev(fp, c->obs_count, sizeof(double));
    rnd_write_dev(fp, c->wmean, (size_t)c->D * sizeof(float));
    rnd_write_dev(fp, c->winv, (size_t)c->D * sizeof(float));
    if (c->arch == RND_ARCH_MINGRU) {
        rnd_write_dev(fp, c->target_h, (size_t)c->rows_cap * c->H * sizeof(float));
        rnd_write_dev(fp, c->pred_h, (size_t)c->rows_cap * c->H * sizeof(float));
    }
    if (fclose(fp) || rename(tmp, path)) {
        fprintf(stderr, "rnd_save: failed committing %s\n", path);
        exit(1);
    }
}

static void rnd_load(Rnd* c, const char* path) {
    if (!c) {
        return;
    }
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "base.resume: missing RND state file %s\n", path);
        exit(1);
    }
    unsigned magic = 0;
    if (fread(&magic, sizeof(magic), 1, fp) != 1 || fseek(fp, 0, SEEK_SET) != 0) {
        fprintf(stderr, "base.resume: invalid RND state file %s\n", path);
        exit(1);
    }
    int steps[2] = {0, 0};
    unsigned loaded_sample_step = 0;
    if (magic == RND_STATE_MAGIC_V1) {
        if (c->arch != RND_ARCH_ELU) {
            fprintf(stderr, "base.resume: RND1 file %s needs train.rnd_arch = 0\n", path);
            exit(1);
        }
        RndStateHeaderV1 hdr1 = {};
        if (fread(&hdr1, sizeof(hdr1), 1, fp) != 1
                || hdr1.D != c->D || hdr1.H != c->H || hdr1.F != c->F
                || hdr1.rows_cap != c->rows_cap || hdr1.trunk != c->trunk
                || hdr1.nparams != c->nparams) {
            fprintf(stderr, "base.resume: legacy RND1 shape mismatch in %s\n", path);
            exit(1);
        }
        c->log_calls = hdr1.log_calls;
        steps[0] = hdr1.h_step;
        steps[1] = hdr1.h_vh_step;
        loaded_sample_step = hdr1.h_step;
    } else if (magic == RND_STATE_MAGIC) {
        RndStateHeader hdr = {};
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1) {
            fprintf(stderr, "base.resume: truncated RND2 header in %s\n", path);
            exit(1);
        }
        if (hdr.arch != c->arch || hdr.D != c->D || hdr.H != c->H || hdr.F != c->F
                || hdr.rows_cap != c->rows_cap || hdr.trunk != c->trunk
                || hdr.ntarget != c->ntarget || hdr.nparams != c->nparams) {
            fprintf(stderr, "base.resume: RND state shape mismatch in %s\n", path);
            exit(1);
        }
        c->log_calls = hdr.log_calls;
        steps[0] = hdr.h_step;
        steps[1] = hdr.h_vh_step;
        loaded_sample_step = hdr.sample_step;
    } else {
        fprintf(stderr, "base.resume: invalid RND state header in %s\n", path);
        exit(1);
    }
    unsigned clocks[] = {(unsigned)steps[0], (unsigned)steps[1], loaded_sample_step};
    puf_check_cuda(cudaMemcpy(c->step, clocks, sizeof(clocks), cudaMemcpyHostToDevice),
        "rnd_load(step)");
    rnd_read_dev(fp, c->params, (size_t)c->nparams * sizeof(float));
    rnd_read_dev(fp, c->adam_m, (size_t)c->nparams * sizeof(float));
    rnd_read_dev(fp, c->adam_v, (size_t)c->nparams * sizeof(float));
    rnd_read_dev(fp, c->vh_params, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_read_dev(fp, c->vh_m, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_read_dev(fp, c->vh_v, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_read_dev(fp, c->norm, 3 * sizeof(double));
    rnd_read_dev(fp, c->filt, c->rows_cap * sizeof(float));
    if (fseek(fp, (long)(c->rows_cap * sizeof(float)), SEEK_CUR) != 0) {
        fprintf(stderr, "rnd_load: failed seeking past legacy filter slot in %s\n", path);
        exit(1);
    }
    rnd_read_dev(fp, c->target, (size_t)c->ntarget * sizeof(float));
    rnd_read_dev(fp, c->obs_mean, (size_t)c->D * sizeof(double));
    rnd_read_dev(fp, c->obs_var, (size_t)c->D * sizeof(double));
    rnd_read_dev(fp, c->obs_count, sizeof(double));
    rnd_read_dev(fp, c->wmean, (size_t)c->D * sizeof(float));
    rnd_read_dev(fp, c->winv, (size_t)c->D * sizeof(float));
    if (c->arch == RND_ARCH_MINGRU) {
        rnd_read_dev(fp, c->target_h, (size_t)c->rows_cap * c->H * sizeof(float));
        rnd_read_dev(fp, c->pred_h, (size_t)c->rows_cap * c->H * sizeof(float));
    }
    if (fgetc(fp) != EOF || ferror(fp)) {
        fprintf(stderr, "rnd_load: invalid end of RND state file %s\n", path);
        exit(1);
    }
    fclose(fp);
    puf_check_cuda(cudaDeviceSynchronize(), "rnd_load(sync)");
    rnd_broadcast(c);
    if (c->comm) {
        puf_check_nccl(ncclBroadcast(c->step, c->step, 3, ncclUint32, 0, c->comm, c->stream),
            "RND clocks");
        puf_check_cuda(cudaStreamSynchronize(c->stream), "RND resume");
        puf_check_cuda(cudaMemcpy(clocks, c->step, sizeof(clocks), cudaMemcpyDeviceToHost),
            "RND clocks");
    }
    c->sample_step = clocks[2];
    double count = 0.0;
    puf_check_cuda(cudaMemcpy(&count, c->obs_count, sizeof(count), cudaMemcpyDeviceToHost),
        "rnd_load(count)");
    c->have_stats = count > 0;
}
