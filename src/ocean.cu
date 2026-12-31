// Custom ocean env CUDA. Included by algo.cu.
// Per-env nets live under ocean/<env>/<env>.cu

// Normal(0, std). Used by custom ocean encoders for embeddings.
void puf_normal_init(Prec* dst, float std, ulong seed, cudaStream_t stream) {
    long n = numel(dst->shape);
    assert(n > 0);
    long rand_count = (n % 2 == 0) ? n : n + 1;
    float* buf;
    cudaMalloc(&buf, rand_count * sizeof(float));
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, seed);
    curandGenerateNormal(gen, buf, rand_count, 0.0f, std);
    curandDestroyGenerator(gen);
    cast<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(dst->data, buf, n);
    cudaFree(buf);
}

#ifdef PUFFER_NMMO3
#include "../ocean/nmmo3/nmmo3.cu"
#include "../ocean/nmmo3/spatial.cu"
#endif
#ifdef PUFFER_CIV
#include "../ocean/civ/civ.cu"
#endif
#ifdef PUFFER_MINIMAL
#include "../ocean/minimal/minimal.cu"
#endif
#ifdef PUFFER_ASTEROIDS
#include "../ocean/asteroids/asteroids.cu"
#endif
#ifdef PUFFER_NETHACK
#include "../ocean/nethack/nethack.cu"
#include "../ocean/nethack/nethack_policy.cu"
#endif
#ifdef PUFFER_CRAFTAX
#include "../ocean/craftax/craftax.cu"
#include "../ocean/craftax/spatial.cu"
#endif

// Override encoder vtable when this env has a custom net. No-op otherwise.
static void create_custom_encoder(Encoder* enc, const char* encoder_name) {
#ifdef PUFFER_NETHACK
    create_nethack_encoder(enc);
#elif defined(PUFFER_CRAFTAX)
    if (!encoder_name || strcmp(encoder_name, "default") == 0) {
        select_craftax_encoder_by_name(enc, "rescnn");
    } else {
        select_craftax_encoder_by_name(enc, encoder_name);
    }
#elif defined(PUFFER_NMMO3)
    if (encoder_name && strcmp(encoder_name, "spatial") == 0) {
        create_nmmo3_spatial_encoder(enc);
    } else if (encoder_name && strcmp(encoder_name, "cnn") == 0) {
        create_nmmo3_conv_encoder(enc);
    } else if (!encoder_name || strcmp(encoder_name, "default") == 0) {
#ifdef N3_ATTN
        create_nmmo3_attn_encoder(enc);
#else
        create_nmmo3_conv_encoder(enc);
#endif
    } else {
        fprintf(stderr, "Error: unknown nmmo3 policy.encoder '%s' (expected default, cnn, or spatial)\n", encoder_name);
        exit(1);
    }
#elif defined(PUFFER_CIV)
    if (!encoder_name || strcmp(encoder_name, "default") == 0
            || strcmp(encoder_name, "spatial") == 0) {
        create_civ_spatial_encoder(enc);
    } else {
        fprintf(stderr, "Error: unknown civ policy.encoder '%s' (expected default or spatial)\n", encoder_name);
        exit(1);
    }
#elif defined(PUFFER_MINIMAL)
#ifdef MINIMAL_ATTN
    create_entity_attn_encoder(enc);
#else
    create_minimal_encoder(enc);
#endif
#elif defined(PUFFER_ASTEROIDS)
    create_asteroids_encoder(enc);
#else
    (void)enc;
#endif
}

static void create_custom_decoder(Decoder* dec) {
#ifdef PUFFER_NETHACK
    create_nethack_decoder(dec);
#else
    (void)dec;
#endif
}

// train.rnd input features (src/rnd.cu): Craftax spatial categorical projection
// or raw observation floats for all other envs.
#ifdef PUFFER_CRAFTAX
static int custom_rnd_input_size(int obs_size) {
    (void)obs_size;
    craftax_rnd_init();
    return CX_RND_D;
}
static void custom_rnd_features(
        float* x, const precision_t* obs, const int* kept_idx, int n,
        cudaStream_t stream) {
    craftax_rnd_features(x, obs, kept_idx, n, stream);
}
#elif defined(PUFFER_NETHACK)
static int custom_rnd_input_size(int obs_size) {
    (void)obs_size;
    return NH_RND_SIZE;
}
static void custom_rnd_features(
        float* x, const precision_t* obs, const int* kept_idx, int n,
        cudaStream_t stream) {
    nh_rnd_features_kernel<<<n, BLOCK_SIZE, 0, stream>>>(x, obs, kept_idx);
}
#else
__global__ void rnd_raw_features_kernel(
        float* x, const precision_t* obs, const int* kept_idx, long n,
        int obs_size) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int row = kept_idx ? kept_idx[i / obs_size] : (int)(i / obs_size);
    x[i] = to_float(obs[(long)row * obs_size + (i % obs_size)]);
}
static int rnd_raw_obs_size = 0;
static int custom_rnd_input_size(int obs_size) {
    rnd_raw_obs_size = obs_size;
    return obs_size;
}
static void custom_rnd_features(
        float* x, const precision_t* obs, const int* kept_idx, int n,
        cudaStream_t stream) {
    long total = (long)n * rnd_raw_obs_size;
    if (total <= 0) {
        return;
    }
    rnd_raw_features_kernel<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(
        x, obs, kept_idx, total, rnd_raw_obs_size);
}
#endif
