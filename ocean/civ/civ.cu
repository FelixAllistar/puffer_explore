// Puffer Civilization (ocean/civ) Spatial MLP CUDA encoder.
// 576 packed u8 obs -> 1 CTA (256 threads) -> 2048 dense features -> puf_mm.
// Collision-free 16-dim base-4 identity signatures shared across visible
// individuals, immediate directional events, and self so the RNN links
// who acted on it directly with zero hardcoded memory cheat flags.

#define CIVS_OBS_SIZE 576
#define CIVS_TILES 169
#define CIVS_TILE_OFF 0
#define CIVS_IND_OFF 1352
#define CIVS_EV_OFF 1736
#define CIVS_SELF_OFF 1928
#define CIVS_WIDTH 2048

static_assert(CIVS_TILE_OFF == 0 && CIVS_IND_OFF == 1352
    && CIVS_EV_OFF == 1736 && CIVS_SELF_OFF == 1928
    && CIVS_SELF_OFF + 120 == CIVS_WIDTH, "civs feature layout mismatch");

__device__ int civs_byte(const precision_t* p, int idx) {
    int v = (int)to_float(p[idx]);
    return v < 0 ? 0 : (v > 255 ? 255 : v);
}

__device__ uint32_t civs_u32(const precision_t* p, int off) {
    uint32_t b0 = (uint32_t)civs_byte(p, off);
    uint32_t b1 = (uint32_t)civs_byte(p, off + 1);
    uint32_t b2 = (uint32_t)civs_byte(p, off + 2);
    uint32_t b3 = (uint32_t)civs_byte(p, off + 3);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// 16-dim collision-free base-4 signature in {-1, -1/3, +1/3, +1}; 0 if absent.
__device__ void civs_write_tok(precision_t* dst, uint32_t tok) {
    if (tok == 0u) {
        for (int k = 0; k < 16; k++) {
            dst[k] = from_float(0.0f);
        }
        return;
    }
    for (int k = 0; k < 16; k++) {
        uint32_t d = (tok >> (2 * k)) & 3u;
        dst[k] = from_float(-1.0f + (2.0f / 3.0f) * (float)d);
    }
}

__global__ void civs_extract_kernel(
        precision_t* __restrict__ features,
        const precision_t* __restrict__ obs, int obs_size) {
    __shared__ __align__(16) precision_t s_out[CIVS_WIDTH];
    int i = threadIdx.x;
    const precision_t* row = obs + (int64_t)blockIdx.x * obs_size;
    precision_t* out = features + (int64_t)blockIdx.x * CIVS_WIDTH;

    // P1 #12 fix: dead/vacant slot (self_tok == 0) emits an exact all-zero feature vector!
    uint32_t self_tok_hdr = civs_u32(row, 546);
    if (self_tok_hdr == 0u) {
        int vec_elems = (int)(sizeof(uint4) / sizeof(precision_t));
        int vec_count = CIVS_WIDTH / vec_elems;
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* dst4 = (uint4*)out;
        for (int j = i; j < vec_count; j += blockDim.x) {
            dst4[j] = z4;
        }
        return;
    }

    if (i < 120) {
        s_out[CIVS_SELF_OFF + i] = from_float(0.0f);
    }
    __syncthreads();

    // 1. Tiles: 169 x 8 = 1352 [0..1351]
    if (i < CIVS_TILES) {
        int b0 = civs_byte(row, 2 * i);
        int b1 = civs_byte(row, 2 * i + 1);
        precision_t* t = s_out + i * 8;
        t[0] = from_float((float)(b0 & 3) / 3.0f);
        t[1] = from_float((float)((b0 >> 2) & 7) / 7.0f);
        t[2] = from_float((float)((b0 >> 5) & 7) / 7.0f);
        t[3] = from_float((float)(b1 & 3) / 3.0f);
        t[4] = from_float((float)((b1 >> 2) & 3) / 3.0f);
        t[5] = from_float((b1 & 16) ? 1.0f : 0.0f);
        t[6] = from_float((b1 & 32) ? 1.0f : 0.0f);
        float fire = (b1 & 64) ? 0.5f : 0.0f;
        float blk = (b1 & 128) ? 0.25f : 0.0f;
        t[7] = from_float(fire + blk);
    }

    // 2. Visible individuals: 8 x 48 = 384 [1352..1735]
    if (i >= 176 && i < 184) {
        int e = i - 176;
        int off = 338 + 16 * e;
        precision_t* r = s_out + CIVS_IND_OFF + 48 * e;
        uint32_t tok = civs_u32(row, off);
        if (tok == 0u) {
            for (int k = 0; k < 48; k++) {
                r[k] = from_float(0.0f);
            }
        } else {
            civs_write_tok(r, tok);
            int dx = civs_byte(row, off + 4) - 6;
            int dy = civs_byte(row, off + 5) - 6;
            int adx = dx < 0 ? -dx : dx;
            int ady = dy < 0 ? -dy : dy;
            int manh = adx + ady;
            int cheb = adx > ady ? adx : ady;
            int app = civs_byte(row, off + 6);
            int nam = civs_byte(row, off + 7);
            int hp = civs_byte(row, off + 8);
            int weap = civs_byte(row, off + 9);
            int arm = civs_byte(row, off + 10);
            int car = civs_byte(row, off + 11);
            int anim = civs_byte(row, off + 12);
            int face = civs_byte(row, off + 13);
            int ff = civs_byte(row, off + 14);
            int stat = civs_byte(row, off + 15);
            int self_hp = civs_byte(row, 546 + 6);
            int self_fact = civs_byte(row, 546 + 13) & 15;

            for (int b = 0; b < 8; b++) {
                r[16 + b] = from_float(((app >> b) & 1) ? 1.0f : 0.0f);
                r[24 + b] = from_float(((nam >> b) & 1) ? 1.0f : 0.0f);
            }
            r[32] = from_float((float)dx / 6.0f);
            r[33] = from_float((float)dy / 6.0f);
            r[34] = from_float((float)manh / 12.0f);
            r[35] = from_float((float)cheb / 6.0f);
            r[36] = from_float(1.0f);
            r[37] = from_float((float)hp / 32.0f);
            r[38] = from_float((float)weap / 3.0f);
            r[39] = from_float((float)arm / 3.0f);
            r[40] = from_float((float)car / 4.0f);
            r[41] = from_float((float)anim / 7.0f);
            r[42] = from_float((float)face / 7.0f);
            r[43] = from_float((float)(ff & 15) / 4.0f);
            r[44] = from_float((float)stat / 255.0f);
            r[45] = from_float(cheb == 1 ? 1.0f : 0.0f);
            r[46] = from_float(((ff >> 4) & 15) == self_fact ? 1.0f : 0.0f);
            r[47] = from_float((float)(hp - self_hp) / 32.0f);
        }
    }

    // 3. Immediate events: 8 x 24 = 192 [1736..1927]
    if (i >= 184 && i < 192) {
        int e = i - 184;
        int off = 466 + 10 * e;
        precision_t* r = s_out + CIVS_EV_OFF + 24 * e;
        uint32_t tok = civs_u32(row, off);
        int kind = civs_byte(row, off + 4);
        if (tok == 0u || kind <= 0 || kind > 7) {
            for (int k = 0; k < 24; k++) {
                r[k] = from_float(0.0f);
            }
        } else {
            civs_write_tok(r, tok);
            for (int k = 0; k < 7; k++) {
                r[16 + k] = from_float((k + 1) == kind ? 1.0f : 0.0f);
            }
            float amt = (float)civs_byte(row, off + 5) / 16.0f;
            r[23] = from_float(amt > 1.0f ? 1.0f : amt);
        }
    }

    // 4. Self & calendar: 120 [1928..2047]
    if (i == 192) {
        precision_t* tl = s_out + CIVS_SELF_OFF;
        int sb = 546;
        uint32_t tok = civs_u32(row, sb);
        civs_write_tok(tl, tok);

        int x = civs_byte(row, sb + 4);
        int y = civs_byte(row, sb + 5);
        int hp = civs_byte(row, sb + 6);
        int food = civs_byte(row, sb + 7);
        int stam = civs_byte(row, sb + 8);
        int hclk = civs_byte(row, sb + 9);
        int weap = civs_byte(row, sb + 10);
        int arm = civs_byte(row, sb + 11);
        int foll = civs_byte(row, sb + 12);
        int fact = civs_byte(row, sb + 13);
        int timb = civs_byte(row, sb + 14);
        int flint = civs_byte(row, sb + 15);
        int fruit = civs_byte(row, sb + 16);
        int meat = civs_byte(row, sb + 17);
        int cd = civs_byte(row, sb + 18);
        int inj = civs_byte(row, sb + 19);
        int face = civs_byte(row, sb + 20) & 7;
        int stat = civs_byte(row, sb + 21);
        int cx = civs_byte(row, sb + 22);
        int cy = civs_byte(row, sb + 23);
        int nam = civs_byte(row, sb + 24);
        int sex = civs_byte(row, sb + 25) & 1;
        int season = civs_byte(row, sb + 26) & 3;
        int stick = civs_byte(row, sb + 27);
        int age = civs_byte(row, sb + 28);
        int app = civs_byte(row, sb + 29);

        int has_camp = (cx < 64 && cy < 64) ? 1 : 0;
        int cdx = 0, cdy = 0;
        if (has_camp) {
            cdx = cx - x;
            if (cdx > 31) cdx -= 64; else if (cdx < -32) cdx += 64;
            cdy = cy - y;
            if (cdy > 31) cdy -= 64; else if (cdy < -32) cdy += 64;
        }

        tl[16] = from_float((float)x / 63.0f);
        tl[17] = from_float((float)y / 63.0f);
        tl[18] = from_float((float)hp / 32.0f);
        tl[19] = from_float((float)food / 16.0f);
        tl[20] = from_float((float)stam / 16.0f);
        tl[21] = from_float((float)hclk / 16.0f);
        tl[22] = from_float((float)weap / 3.0f);
        tl[23] = from_float((float)arm / 3.0f);
        tl[24] = from_float((float)foll / 4.0f);
        tl[25] = from_float((float)(fact & 15) / 15.0f);
        tl[26] = from_float((float)timb / 8.0f);
        tl[27] = from_float((float)flint / 8.0f);
        tl[28] = from_float((float)fruit / 8.0f);
        tl[29] = from_float((float)meat / 8.0f);
        tl[30] = from_float((float)cd / 4.0f);
        tl[31] = from_float((float)inj / 8.0f);
        tl[32] = from_float((float)face / 7.0f);
        tl[33] = from_float((float)stat / 255.0f);
        tl[34] = from_float((float)has_camp);
        tl[35] = from_float((float)cdx / 32.0f);
        tl[36] = from_float((float)cdy / 32.0f);
        tl[37] = from_float((float)((nam >> 4) & 15) / 15.0f);
        tl[38] = from_float((float)(nam & 15) / 15.0f);
        tl[39] = from_float((float)sex);
        tl[40] = from_float((float)age / 255.0f);
        tl[41] = from_float((float)stick / 255.0f);

        tl[42 + season] = from_float(1.0f);
        tl[46 + face] = from_float(1.0f);
        for (int b = 0; b < 8; b++) {
            tl[54 + b] = from_float(((stat >> b) & 1) ? 1.0f : 0.0f);
            tl[62 + b] = from_float(((app >> b) & 1) ? 1.0f : 0.0f);
            tl[70 + b] = from_float(((nam >> b) & 1) ? 1.0f : 0.0f);
        }
        tl[78 + (weap > 3 ? 3 : weap)] = from_float(1.0f);
        tl[82 + (arm > 3 ? 3 : arm)] = from_float(1.0f);
        for (int b = 0; b < 4; b++) {
            tl[86 + b] = from_float(((fact >> b) & 1) ? 1.0f : 0.0f);
        }
        tl[90] = from_float((float)(fruit + meat) / 16.0f);
        tl[91] = from_float((float)(timb + flint) / 16.0f);
        tl[92] = from_float((float)(fruit + meat + timb + flint) / 16.0f);
        tl[93] = from_float(tok != 0u ? 1.0f : 0.0f);

        for (int k = 0; k < 8; k++) {
            int eoff = 466 + 10 * k;
            tl[94 + k] = from_float((float)civs_byte(row, eoff + 6) / 7.0f);
            tl[102 + k] = from_float((float)civs_byte(row, eoff + 9) / 7.0f);
            tl[110 + k] = from_float((float)civs_byte(row, eoff + 8) / 7.0f);
        }
        float phase = (float)stick * (6.28318530718f / 256.0f);
        tl[118] = from_float(sinf(phase));
        tl[119] = from_float(cosf(phase));
    }
    __syncthreads();

    int vec_elems = (int)(sizeof(uint4) / sizeof(precision_t));
    int vec_count = CIVS_WIDTH / vec_elems;
    const uint4* src4 = (const uint4*)s_out;
    uint4* dst4 = (uint4*)out;
    for (int j = i; j < vec_count; j += blockDim.x) {
        dst4[j] = src4[j];
    }
}

static Prec civs_forward(
        void* w, void* activations, Prec input, cudaStream_t stream) {
    assert(input.shape[1] == CIVS_OBS_SIZE
        && "civs_forward requires 576-byte Civ observation");
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    civs_extract_kernel<<<input.shape[0], 256, 0, stream>>>(
        a->saved_input.data, input.data, input.shape[1]);
    puf_mm(&a->saved_input, &ew->weight, &a->out, stream);
    return a->out;
}

static void civs_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    encoder_reg_train(w, activations, acts, grads, B_TT);
    EncoderActivations* a = (EncoderActivations*)activations;
    a->saved_input = {.shape = {B_TT, CIVS_WIDTH}};
    alloc_register(acts, &a->saved_input);
}

static void civs_reg_rollout(
        void* w, void* activations, Allocator* alloc, int B) {
    encoder_reg_rollout(w, activations, alloc, B);
    EncoderActivations* a = (EncoderActivations*)activations;
    a->saved_input = {.shape = {B, CIVS_WIDTH}};
    alloc_register(alloc, &a->saved_input);
}

static void* civs_create_weights(void* self) {
    EncoderWeights* ew = (EncoderWeights*)encoder_create_weights(self);
    ew->in_dim = CIVS_WIDTH;
    return ew;
}

static void create_civ_spatial_encoder(Encoder* enc) {
    enc->forward = civs_forward;
    enc->backward = encoder_backward;
    enc->init_weights = encoder_init_weights;
    enc->reg_params = encoder_reg_params;
    enc->reg_train = civs_reg_train;
    enc->reg_rollout = civs_reg_rollout;
    enc->create_weights = civs_create_weights;
    enc->activation_size = sizeof(EncoderActivations);
}
