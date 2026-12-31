// NetHack V7-Lean encoder, pointer decoder, and RND feature extractor.
// 32-class semantic 9x9 crop, CPU-summarized 18-class terrain radar, fused
// active-only 16->64 sum|max entity pools, O(1) indexed equipment panels,
// factorized glyph embeddings, and bit-deterministic backward reductions.

__global__ void nh_bias_relu_kernel(
    precision_t* __restrict__ data, const precision_t* __restrict__ bias, int total, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    data[idx] = from_float(fmaxf(0.0f, to_float(data[idx]) + to_float(bias[idx % dim])));
}

static void nh_linear(Prec* x, Prec* w, Prec* out, Prec bias, cudaStream_t stream) {
    puf_mm(x, w, out, stream);
    int n = numel(out->shape);
    int dim = out->shape[ndim(out->shape) - 1];
    nh_bias_relu_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(out->data, bias.data, n, dim);
}

static const int NH_MAPW = 79, NH_MAPH = 21;
static const int NH_MGRID = NH_MAPW * NH_MAPH;
static const int NH_GLYPH_VOCAB = 5977; // MAX_GLYPH + 1 (NetHack 3.6.6)
static const int NH_PAD_GLYPH = NH_GLYPH_VOCAB - 1;
static const int NH_EMBED_DIM = 32;
static const int NH_CROP = NETHACK_CROP;
static const int NH_CGRID = NETHACK_CROP_GRID;
static const int NH_LOCC_DIM = 8;
static const int NH_LOCC_CLASSES = 32;
static const int NH_LOC_IN = NH_CGRID * NH_LOCC_DIM; // 648
static const int NH_LOC_H1 = 256;
static const int NH_LOC_HID = 256;
// Terrain radar: 12 landmarks x 4 + 8 sectors x 4 bands x 18 classes = 624
static const int NH_TERR_CLASSES = NETHACK_TERR_CLASSES;
static const int NH_TERRF = NETHACK_TERR_LM * 4 + 8 * 4 * NH_TERR_CLASSES; // 624
static const int NH_TERR_H1 = 256;
static const int NH_GLB_HID = 128;
static const int NH_BL_RAW = 27;
static const int NH_BL_HUNGER = 21, NH_BL_CONDITION = 25;
static const int NH_BL_HP = 10, NH_BL_ENE = 14;
static const int NH_BL_DNUM = 23;
static const int NH_ACTIONS = 26;
static const int NH_OCLASSES = 18;
static const int NH_EXTRA_SHOP = 2 + NH_OCLASSES;
static const int NH_SPELL_SLOTS = 8;
static const int NH_EX_ROLEOH = 2 + NH_OCLASSES + 2 + 1 + 4 * NH_SPELL_SLOTS + 2;
static const int NH_EX_INTRINS = NH_EX_ROLEOH + 20;
static const int NH_F_HUNGER = 25;
static const int NH_F_COND = NH_F_HUNGER + 7;
static const int NH_F_PREV = NH_F_COND + 13;
static const int NH_F_INV = NH_F_PREV + NH_ACTIONS;
static const int NH_F_FRAC = NH_F_INV + NH_OCLASSES;
static const int NH_F_DNUM = NH_F_FRAC + 2;
static const int NH_F_ENGR = NH_F_DNUM + 8;
static const int NH_F_SHOP = NH_F_ENGR + 2;
static const int NH_F_SPELL = NH_F_SHOP + 2;
static const int NH_F_WEIGHT = NH_F_SPELL + 1;
static const int NH_F_ROLE = NH_F_WEIGHT + 2;
static const int NH_F_INTRINS = NH_F_ROLE + 20;
static const int NH_BL_FEAT = NH_F_INTRINS + 8; // 134
static const int NH_BL_HID = 64;
static const int NH_INV = NETHACK_INV_SLOTS; // 55
static const int NH_INV_HID = 16;
static const int NH_INV_FLAT = NH_INV * NH_INV_HID;
static const int NH_MSG_LEN = NETHACK_MSG_LEN; // 128
static const int NH_MSG_VOCAB = 1024;
static const int NH_MSG_LOG2V = 10;
static const int NH_MSG_HID = 128;
static const int NH_MSG_CONCAT_OFF = NH_LOC_HID + NH_GLB_HID + NH_BL_HID + NH_BL_FEAT; // 582
static const int NH_SPKEY = NH_INV_HID; // 16
static const int NH_SPIN = NH_EMBED_DIM + 4; // 36
static const int NH_MV = 64;
static const int NH_SPM = NH_MV;
#ifndef NH_ENT_PARTS
#define NH_ENT_PARTS 128 // fixed deterministic dW partial blocks (override via -DNH_ENT_PARTS=64|128|256)
#endif
static const int NH_SPELL_SLICE = 2 * NH_SPM + 4; // 132
static const int NH_SPELL_CONCAT_OFF = NH_MSG_CONCAT_OFF + NH_MSG_HID; // 710
static const int NH_IDE_ROLE = 16, NH_IDE_RACE = 8, NH_IDE_GEND = 8, NH_IDE_ALGN = 8;
static const int NH_IDE_DIM = NH_IDE_ROLE + NH_IDE_RACE + NH_IDE_GEND + NH_IDE_ALGN; // 40
static const int NH_IDE_CONCAT_OFF = NH_SPELL_CONCAT_OFF + NH_SPELL_SLICE; // 842
static const int NH_V3_MONF = NETHACK_V3_MONF;
static const int NH_BODY_OFF = NETHACK_GLYPH_BODY_OFF;
static const int NH_OBJ_LO = NETHACK_GLYPH_OBJ_LO;
static const int NH_ITBL = NH_GLYPH_VOCAB;
static const int NH_LABK = NETHACK_V3_K; // 16
static const int NH_LAB_IN = 48;
static const int NH_ST_RAW = 8;
static const int NH_SFEAT = 24;
static const int NH_PWORN_DIM = NH_INV_HID; // 16
static const int NH_PACC_DIM = 4 * (NH_INV_HID + NH_SFEAT); // 160
static const int NH_PASS_DIM = 40 + 40 + NH_PWORN_DIM + NH_PACC_DIM; // 256
static const int NH_MINV_DIM = 2 * NH_MV + NH_PASS_DIM; // 384
static const int NH_MINV_OFF = NH_IDE_CONCAT_OFF + NH_IDE_DIM; // 882
static const int NH_MLM_DIM = 2 * NH_MV + NH_INV_HID; // 144
static const int NH_MLM_OFF = NH_MINV_OFF + NH_MINV_DIM; // 1266
static const int NH_MLI_DIM = 2 * NH_MV + 2 * NH_INV_HID; // 160
static const int NH_MLI_OFF = NH_MLM_OFF + NH_MLM_DIM; // 1410
static const int NH_CONCAT_RAW = NH_MLI_OFF + NH_MLI_DIM; // 1570
static const int NH_CONCAT = ((NH_CONCAT_RAW + 15) / 16) * 16; // 1584 (16-aligned)

// Compact obs offsets sourced from netlib.h
static const int NH_OBS_SIZE = NETHACK_OBS_SIZE;
static const int NH_BL_OFF = NETHACK_OFF_BLSTATS;
static const int NH_INV_OFF = NETHACK_OFF_INV;
static const int NH_INVST_OFF = NETHACK_OFF_INVST;
static const int NH_INVTRUE_OFF = NETHACK_OFF_INVTRUE;
static const int NH_MSG_OFF = NETHACK_OFF_MSG;
static const int NH_TOKM_OFF = NETHACK_OFF_TOKM;
static const int NH_TOKI_OFF = NETHACK_OFF_TOKI;
static const int NH_CROP_OFF = NETHACK_OFF_CROP;
static const int NH_CROP_PEACE_OFF = NETHACK_OFF_CROP_PEACE;
static const int NH_TERR_LM_OFF = NETHACK_OFF_TERR_LM;
static const int NH_TERR_SEC8_OFF = NETHACK_OFF_TERR_SEC8;
static const int NH_TERR_SEC16_OFF = NETHACK_OFF_TERR_SEC16;
static const int NH_EQIDX_OFF = NETHACK_OFF_EQIDX;

#define NH_GM_QUAL static __device__ const
#include "glyph_map.h"
#undef NH_GM_QUAL

static __device__ const signed char nh_obj_armcat_dev[NH_NUM_OBJECTS] = {
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,2,2,2,2,2,2,2,2,2,
  2,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,6,6,5,5,5,
  5,5,5,5,5,5,5,5,5,1,1,1,1,1,1,1,3,3,3,3,
  4,4,4,4,4,4,4,4,4,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
};
static_assert(NH_GM_VOCAB == 5977, "glyph map vocab mismatch");
static const int NH_NKIND = NH_GM_NKIND;
static const int NH_NSUB = NH_GM_NSUB;

// 2^24 fixed-point accumulators for deterministic scatter and bias sums.
static const float NH_FXP = 16777216.0f;
__device__ __forceinline__ void nh_fxp_atomic_add(long long* addr, float v) {
    atomicAdd((unsigned long long*)addr,
        (unsigned long long)(long long)__float2ll_rn(v * NH_FXP));
}

__device__ __forceinline__ float nh_fxp_to_float(long long v) {
    return (float)((double)v * (1.0 / 16777216.0));
}

__global__ void nh_fxp_to_precision_kernel(
    precision_t* __restrict__ dst, const long long* __restrict__ src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = from_float(nh_fxp_to_float(src[idx]));
}

__constant__ float NH_BL_SCALE[NH_BL_RAW] = {
    1.f/79, 1.f/21,
    1.f/25, 1.f/125, 1.f/25, 1.f/25, 1.f/25, 1.f/25, 1.f/25,
    0.1f,
    1.f/200, 1.f/200, 1.f/50,
    0.1f,
    1.f/100, 1.f/100, 1.f/10, 1.f/10, 1.f/30,
    0.1f, 0.1f,
    0.f,
    1.f/4, 0.f, 1.f/50,
    0.f,
    1.f,
};
__constant__ int NH_BL_ISLOG[NH_BL_RAW] = {
    0,0,0,0,0,0,0,0,0, 1, 0,0,0, 1, 0,0,0,0,0, 1,1, 0, 0,0,0, 0, 0,
};

__device__ __forceinline__ int nh_bl_read_i32(const precision_t* p) {
    return (int)((unsigned int)(int)to_float(p[0])
               | ((unsigned int)(int)to_float(p[1]) << 8)
               | ((unsigned int)(int)to_float(p[2]) << 16)
               | ((unsigned int)(int)to_float(p[3]) << 24));
}

// Device LUTs initialized once at encoder creation (before graph capture).
static unsigned char* nh_locc_lut_dev = NULL; // glyph -> 32-class base id
static unsigned char* nh_haz_lut_dev = NULL;  // species -> hazard bits

static void nh_v7_luts_init(void) {
    if (!nh_locc_lut_dev) {
        unsigned char* loc = (unsigned char*)malloc(NH_GLYPH_VOCAB);
        for (int g = 0; g < NH_GLYPH_VOCAB; g++) loc[g] = nethack_locc_base(g);
        cudaMalloc(&nh_locc_lut_dev, NH_GLYPH_VOCAB);
        cudaMemcpy(nh_locc_lut_dev, loc, NH_GLYPH_VOCAB, cudaMemcpyHostToDevice);
        free(loc);
    }
    if (!nh_haz_lut_dev) {
        cudaMalloc(&nh_haz_lut_dev, NH_MONS_STATIC_N);
        cudaMemcpy(nh_haz_lut_dev, NH_MON_HAZ, NH_MONS_STATIC_N, cudaMemcpyHostToDevice);
    }
}

// 32-class semantic crop gather directly from packed 9x9 crop + peaceful bits.
// Center tile preserves its actual displayed underfoot glyph (no hero overwrite).
__global__ void nh_loc3_gather_kernel(precision_t* __restrict__ x,
    unsigned char* __restrict__ crop_cls, const precision_t* __restrict__ locc_w,
    const precision_t* __restrict__ obs, const unsigned char* __restrict__ lut, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_LOC_IN) return;
    int b = t / NH_LOC_IN, j = t % NH_LOC_IN;
    int p = j / NH_LOCC_DIM, d = j % NH_LOCC_DIM;
    const precision_t* row = obs + (int64_t)b * NH_OBS_SIZE;
    const precision_t* cs = row + NH_CROP_OFF + 2 * p;
    int g = (int)to_float(cs[0]) | ((int)to_float(cs[1]) << 8);
    g = max(0, min(g, NH_PAD_GLYPH));
    int cls = (int)lut[g];
    int pbyte = (int)to_float(row[NH_CROP_PEACE_OFF + (p >> 3)]);
    if ((pbyte >> (p & 7)) & 1) {
        if (cls == 24) cls = (g == NETHACK_PM_SHOPKEEPER) ? 27 : 26;
        else if (cls == 28) cls = 31;
    }
    if (d == 0) crop_cls[(int64_t)b * NH_CGRID + p] = (unsigned char)cls;
    x[t] = locc_w[cls * NH_LOCC_DIM + d];
}

__global__ void nh_loc3_scatter_kernel(long long* __restrict__ acc,
    const precision_t* __restrict__ dx, const unsigned char* __restrict__ crop_cls, int B) {
    __shared__ long long sums[NH_LOCC_CLASSES * NH_LOCC_DIM];
    int size = NH_LOCC_CLASSES * NH_LOCC_DIM;
    for (int i = threadIdx.x; i < size; i += blockDim.x) sums[i] = 0;
    __syncthreads();
    int total = B * NH_LOC_IN;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += gridDim.x * blockDim.x) {
        float v = to_float(dx[t]);
        if (v != 0.0f) {
            int cls = (int)crop_cls[t / NH_LOCC_DIM];
            nh_fxp_atomic_add(&sums[cls * NH_LOCC_DIM + (t % NH_LOCC_DIM)], v);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        if (sums[i]) atomicAdd((unsigned long long*)&acc[i], (unsigned long long)sums[i]);
    }
}

// Unpack CPU-summarized 12 landmarks + 8x4x18 sector counts into 624 floats.
__global__ void nh_terr_unpack_kernel(precision_t* __restrict__ tf,
    const precision_t* __restrict__ obs, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_TERRF) return;
    int b = t / NH_TERRF, j = t % NH_TERRF;
    const precision_t* row = obs + (int64_t)b * NH_OBS_SIZE;
    float v;
    if (j < NETHACK_TERR_LM * 4) {
        int lm = j >> 2, sub = j & 3;
        int b0 = (int)to_float(row[NH_TERR_LM_OFF + 2 * lm]);
        int b1 = (int)to_float(row[NH_TERR_LM_OFF + 2 * lm + 1]);
        int dx = b0 >= 128 ? b0 - 256 : b0;
        int dy = b1 >= 128 ? b1 - 256 : b1;
        if (dx == -128) {
            v = 0.0f;
        } else {
            int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
            int cheb = adx > ady ? adx : ady;
            v = sub == 0 ? 1.0f
              : sub == 1 ? (float)dx * (1.0f / 78.0f)
              : sub == 2 ? (float)dy * (1.0f / 20.0f)
                         : (float)(cheb < 30 ? cheb : 30) * (1.0f / 30.0f);
        }
    } else {
        int idx = j - NETHACK_TERR_LM * 4;
        int sb = idx / NH_TERR_CLASSES, tc = idx % NH_TERR_CLASSES;
        int sct = sb >> 2, band = sb & 3;
        int cnt;
        if (band < 3) {
            cnt = (int)to_float(row[NH_TERR_SEC8_OFF + (sct * 3 + band) * NH_TERR_CLASSES + tc]);
        } else {
            const precision_t* p = row + NH_TERR_SEC16_OFF + 2 * (sct * NH_TERR_CLASSES + tc);
            cnt = (int)to_float(p[0]) | ((int)to_float(p[1]) << 8);
        }
        v = log1pf((float)cnt) * (1.0f / logf(1660.0f));
    }
    tf[t] = from_float(v);
}

// Token builder: 48-dim = [e_eff(glyph) 32 | dx dy cheb rank | type flags | diff speed | haz4 | pad2].
__global__ void nh_lab_tok_kernel(precision_t* __restrict__ tok, float* __restrict__ gid,
    const precision_t* __restrict__ obs, const precision_t* __restrict__ e_eff,
    const unsigned char* __restrict__ haz, int list_off, int is_mon, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_LABK * NH_LAB_IN) return;
    int d = t % NH_LAB_IN;
    int bk = t / NH_LAB_IN;
    int k = bk % NH_LABK;
    const precision_t* e = obs + (int64_t)(bk / NH_LABK) * NH_OBS_SIZE + list_off + k * NH_V3_MONF;
    int row = (int)to_float(e[0]) | ((int)to_float(e[1]) << 8);
    int g = row <= 0 ? -1
          : is_mon ? row - 1
          : (row < 454 ? NH_OBJ_LO + row - 1 : NH_BODY_OFF + row - 454);
    if (d == 0) gid[bk] = (float)g;
    precision_t* o = tok + (int64_t)bk * NH_LAB_IN;
    if (d < NH_EMBED_DIM) {
        o[d] = g >= 0 ? e_eff[(int64_t)g * NH_EMBED_DIM + d] : from_float(0.0f);
        return;
    }
    if (d >= 46) { o[d] = from_float(0.0f); return; }
    int dx = (int)to_float(e[2]); if (dx >= 128) dx -= 256;
    int dy = (int)to_float(e[3]); if (dy >= 128) dy -= 256;
    int f4 = (int)to_float(e[4]), f5 = (int)to_float(e[5]), f6 = (int)to_float(e[6]);
    int cheb = abs(dx) > abs(dy) ? abs(dx) : abs(dy);
    float v = 0.0f;
    switch (d) {
    case 32: v = g >= 0 ? fmaxf(fminf((float)dx * (1.0f / 40.0f), 1.0f), -1.0f) : 0.0f; break;
    case 33: v = g >= 0 ? fmaxf(fminf((float)dy * (1.0f / 11.0f), 1.0f), -1.0f) : 0.0f; break;
    case 34: v = g >= 0 ? fminf((float)cheb, 15.0f) * (1.0f / 15.0f) : 0.0f; break;
    case 35: v = g >= 0 ? (float)k * (1.0f / 15.0f) : 0.0f; break;
    case 36: v = is_mon ? (g >= 0 && (f4 & 1) ? 1.0f : 0.0f)
                        : (g >= 0 && (f5 & 1) ? 1.0f : 0.0f); break;
    case 37: v = is_mon ? (g >= 0 && (f4 & 8) ? 1.0f : 0.0f)
                        : (g >= 0 && (f5 & 2) ? 1.0f : 0.0f); break;
    case 38: v = is_mon && g >= 0 && (f4 & 4) ? 1.0f : 0.0f; break;
    case 39: v = is_mon && g >= 0 && cheb <= 1 ? 1.0f : 0.0f; break;
    case 40: v = is_mon && g >= 0 ? fminf((float)f5 * 0.04f, 1.0f) : 0.0f; break;
    case 41: v = is_mon && g >= 0 ? fminf((float)f6 * (1.0f / 24.0f), 1.0f) : 0.0f; break;
    case 42: case 43: case 44: case 45: {
        int hb = is_mon && row > 0 && haz != NULL ? (int)haz[(row - 1) % 381] : 0;
        v = (hb & (1 << (d - 42))) ? 1.0f : 0.0f; break;
    }
    }
    o[d] = from_float(v);
}

__global__ void nh_lab_dE_scatter_kernel(long long* __restrict__ dE_i,
    const precision_t* __restrict__ dtok, const float* __restrict__ gid, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_LABK * NH_EMBED_DIM) return;
    int bk = t / NH_EMBED_DIM, d = t % NH_EMBED_DIM;
    int g = (int)gid[bk];
    if (g < 0) return;
    float v = to_float(dtok[(int64_t)bk * NH_LAB_IN + d]);
    if (v != 0.0f) nh_fxp_atomic_add(&dE_i[(int64_t)g * NH_EMBED_DIM + d], v);
}

// Residual factorized glyph embedding: E_eff = E_res + E_kind + E_sub.
__global__ void nh_eff_embed_kernel(precision_t* __restrict__ out,
    const precision_t* __restrict__ E, const precision_t* __restrict__ K,
    const precision_t* __restrict__ S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NH_GLYPH_VOCAB * NH_EMBED_DIM) return;
    int g = i / NH_EMBED_DIM, d = i % NH_EMBED_DIM;
    out[i] = from_float(to_float(E[i])
        + to_float(K[nh_glyph_kind[g] * NH_EMBED_DIM + d])
        + to_float(S[nh_glyph_sub[g] * NH_EMBED_DIM + d]));
}

__global__ void nh_ekind_grad_kernel(precision_t* __restrict__ dK,
    const precision_t* __restrict__ dE) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NH_NKIND * NH_EMBED_DIM) return;
    int r = i / NH_EMBED_DIM, d = i % NH_EMBED_DIM;
    float acc = 0.0f;
    for (int j = nh_kind_csr_off[r]; j < nh_kind_csr_off[r + 1]; j++)
        acc += to_float(dE[(int64_t)nh_kind_csr_glyph[j] * NH_EMBED_DIM + d]);
    dK[i] = from_float(acc);
}

__global__ void nh_esub_grad_kernel(precision_t* __restrict__ dS,
    const precision_t* __restrict__ dE) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NH_NSUB * NH_EMBED_DIM) return;
    int r = i / NH_EMBED_DIM, d = i % NH_EMBED_DIM;
    float acc = 0.0f;
    for (int j = nh_sub_csr_off[r]; j < nh_sub_csr_off[r + 1]; j++)
        acc += to_float(dE[(int64_t)nh_sub_csr_glyph[j] * NH_EMBED_DIM + d]);
    dS[i] = from_float(acc);
}

// Fused active-only 16->64 ReLU + scaled sum|max pool.
// One warp per sample, 2 channels per lane (d, d+32), 4 KiB weights in smem.
// Skips all padded slots via warp ballot; zero expanded (B, N, 64) VRAM.
__global__ void nh_ent_fwd_kernel(precision_t* __restrict__ concat,
    unsigned char* __restrict__ amax, const precision_t* __restrict__ keys,
    const float* __restrict__ vid, const precision_t* __restrict__ w,
    const precision_t* __restrict__ bias, float eps, int n, int padv, int off, int B) {
    __shared__ float sW[NH_INV_HID][NH_MV + 1];
    __shared__ float sB[NH_MV];
    for (int i = threadIdx.x; i < NH_INV_HID * NH_MV; i += blockDim.x) {
        int d = i / NH_INV_HID, j = i % NH_INV_HID;
        sW[j][d] = to_float(w[i]);
    }
    for (int i = threadIdx.x; i < NH_MV; i += blockDim.x) sB[i] = to_float(bias[i]);
    __syncthreads();

    int warps = blockDim.x >> 5;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.x * warps + warp;
    if (b >= B) return;

    int d0 = lane, d1 = lane + 32;
    float sm0 = 0.0f, sm1 = 0.0f;
    float mx0 = -1e30f, mx1 = -1e30f;
    int am0 = -1, am1 = -1;
    const float* vb = vid + (int64_t)b * n;

    for (int kb = 0; kb < n; kb += 32) {
        int kk = kb + lane;
        int act = (kk < n) && (padv >= 0 ? ((int)vb[kk] != padv) : (vb[kk] >= 0.0f));
        unsigned mask = __ballot_sync(0xffffffffu, act);
        while (mask) {
            int bit = __ffs(mask) - 1;
            mask &= mask - 1;
            int k = kb + bit;
            float kv = (lane < NH_INV_HID)
                ? to_float(keys[((int64_t)b * n + k) * NH_INV_HID + lane]) : 0.0f;
            float z0 = sB[d0], z1 = sB[d1];
            #pragma unroll
            for (int j = 0; j < NH_INV_HID; j++) {
                float kj = __shfl_sync(0xffffffffu, kv, j);
                z0 = fmaf(sW[j][d0], kj, z0);
                z1 = fmaf(sW[j][d1], kj, z1);
            }
            float v0 = z0 > 0.0f ? z0 : 0.0f;
            float v1 = z1 > 0.0f ? z1 : 0.0f;
            sm0 += v0; sm1 += v1;
            if (v0 > mx0) { mx0 = v0; am0 = k; }
            if (v1 > mx1) { mx1 = v1; am1 = k; }
        }
    }

    unsigned char* ab = amax + (int64_t)b * NH_MV;
    ab[d0] = am0 >= 0 ? (unsigned char)am0 : 255;
    ab[d1] = am1 >= 0 ? (unsigned char)am1 : 255;
    precision_t* dst = concat + (int64_t)b * NH_CONCAT + off;
    dst[d0] = from_float(sm0 * eps);
    dst[d1] = from_float(sm1 * eps);
    dst[NH_MV + d0] = from_float(am0 >= 0 ? mx0 : 0.0f);
    dst[NH_MV + d1] = from_float(am1 >= 0 ? mx1 : 0.0f);
}

// Fused active-only backward: recomputes 16->64 in exact forward order, writes dk
// for all slots (zero for inactive), and accumulates deterministic per-block FP32
// partials for dW and db with zero global atomics.
__global__ void nh_ent_bwd_kernel(precision_t* __restrict__ dk,
    float* __restrict__ part_dw, float* __restrict__ part_db,
    const precision_t* __restrict__ grad_concat, const unsigned char* __restrict__ amax,
    const precision_t* __restrict__ keys, const float* __restrict__ vid,
    const precision_t* __restrict__ w, const precision_t* __restrict__ bias,
    float eps, int n, int padv, int off, int B) {
    __shared__ float sW[NH_INV_HID][NH_MV + 1];
    __shared__ float sB[NH_MV];
    __shared__ float s_dk[4][NH_INV_HID];
    __shared__ float s_red[4][NH_MV];

    for (int i = threadIdx.x; i < NH_INV_HID * NH_MV; i += blockDim.x) {
        int d = i / NH_INV_HID, j = i % NH_INV_HID;
        sW[j][d] = to_float(w[i]);
    }
    for (int i = threadIdx.x; i < NH_MV; i += blockDim.x) sB[i] = to_float(bias[i]);
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d0 = lane, d1 = lane + 32;
    float dw0[NH_INV_HID], dw1[NH_INV_HID];
    #pragma unroll
    for (int j = 0; j < NH_INV_HID; j++) { dw0[j] = 0.0f; dw1[j] = 0.0f; }
    float db0 = 0.0f, db1 = 0.0f;

    int stride = gridDim.x * 4;
    for (int b = blockIdx.x * 4 + warp; b < B; b += stride) {
        const precision_t* gc = grad_concat + (int64_t)b * NH_CONCAT + off;
        float gs0 = to_float(gc[d0]), gs1 = to_float(gc[d1]);
        float gm0 = to_float(gc[NH_MV + d0]), gm1 = to_float(gc[NH_MV + d1]);
        const unsigned char* ab = amax + (int64_t)b * NH_MV;
        int am0 = ab[d0] == 255 ? -1 : (int)ab[d0];
        int am1 = ab[d1] == 255 ? -1 : (int)ab[d1];
        const float* vb = vid + (int64_t)b * n;

        for (int kb = 0; kb < n; kb += 32) {
            int rem = n - kb;
            int kk = kb + lane;
            int act = (kk < n) && (padv >= 0 ? ((int)vb[kk] != padv) : (vb[kk] >= 0.0f));
            unsigned amask = __ballot_sync(0xffffffffu, act);
            unsigned valid_bits = rem >= 32 ? 0xffffffffu : ((1u << rem) - 1u);
            unsigned imask = (~amask) & valid_bits;
            while (imask) {
                int bit = __ffs(imask) - 1;
                imask &= imask - 1;
                int k = kb + bit;
                if (lane < NH_INV_HID) dk[((int64_t)b * n + k) * NH_INV_HID + lane] = from_float(0.0f);
            }
            while (amask) {
                int bit = __ffs(amask) - 1;
                amask &= amask - 1;
                int k = kb + bit;
                float kv = (lane < NH_INV_HID)
                    ? to_float(keys[((int64_t)b * n + k) * NH_INV_HID + lane]) : 0.0f;
                float z0 = sB[d0], z1 = sB[d1];
                #pragma unroll
                for (int j = 0; j < NH_INV_HID; j++) {
                    float kj = __shfl_sync(0xffffffffu, kv, j);
                    z0 = fmaf(sW[j][d0], kj, z0);
                    z1 = fmaf(sW[j][d1], kj, z1);
                }
                float u0 = z0 > 0.0f ? (eps * gs0 + (am0 == k ? gm0 : 0.0f)) : 0.0f;
                float u1 = z1 > 0.0f ? (eps * gs1 + (am1 == k ? gm1 : 0.0f)) : 0.0f;
                db0 += u0; db1 += u1;
                #pragma unroll
                for (int j = 0; j < NH_INV_HID; j++) {
                    float kj = __shfl_sync(0xffffffffu, kv, j);
                    dw0[j] = fmaf(u0, kj, dw0[j]);
                    dw1[j] = fmaf(u1, kj, dw1[j]);
                    float p = fmaf(u0, sW[j][d0], u1 * sW[j][d1]);
                    p += __shfl_down_sync(0xffffffffu, p, 16);
                    p += __shfl_down_sync(0xffffffffu, p, 8);
                    p += __shfl_down_sync(0xffffffffu, p, 4);
                    p += __shfl_down_sync(0xffffffffu, p, 2);
                    p += __shfl_down_sync(0xffffffffu, p, 1);
                    if (lane == 0) s_dk[warp][j] = p;
                }
                __syncwarp();
                if (lane < NH_INV_HID)
                    dk[((int64_t)b * n + k) * NH_INV_HID + lane] = from_float(s_dk[warp][lane]);
                __syncwarp();
            }
        }
    }

    // Deterministic fixed-order warp reduction for partial db and dW.
    s_red[warp][d0] = db0;
    s_red[warp][d1] = db1;
    __syncthreads();
    if (warp == 0) {
        part_db[(int64_t)blockIdx.x * NH_MV + d0] = s_red[0][d0] + s_red[1][d0] + s_red[2][d0] + s_red[3][d0];
        part_db[(int64_t)blockIdx.x * NH_MV + d1] = s_red[0][d1] + s_red[1][d1] + s_red[2][d1] + s_red[3][d1];
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < NH_INV_HID; j++) {
        s_red[warp][d0] = dw0[j];
        s_red[warp][d1] = dw1[j];
        __syncthreads();
        if (warp == 0) {
            part_dw[((int64_t)blockIdx.x * NH_MV + d0) * NH_INV_HID + j] =
                s_red[0][d0] + s_red[1][d0] + s_red[2][d0] + s_red[3][d0];
            part_dw[((int64_t)blockIdx.x * NH_MV + d1) * NH_INV_HID + j] =
                s_red[0][d1] + s_red[1][d1] + s_red[2][d1] + s_red[3][d1];
        }
        __syncthreads();
    }
}

__global__ void nh_ent_dw_reduce_kernel(precision_t* __restrict__ dw,
    precision_t* __restrict__ db, const float* __restrict__ part_dw,
    const float* __restrict__ part_db, int parts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int nw = NH_MV * NH_INV_HID;
    if (i < nw) {
        float acc = 0.0f;
        for (int p = 0; p < parts; p++) acc += part_dw[(int64_t)p * nw + i];
        dw[i] = from_float(acc);
    } else if (i < nw + NH_MV) {
        int d = i - nw;
        float acc = 0.0f;
        for (int p = 0; p < parts; p++) acc += part_db[(int64_t)p * NH_MV + d];
        db[d] = from_float(acc);
    }
}

// Stream gates fwd/bwd: token-0 rep (both streams) + underfoot sum (items).
__global__ void nh_min_sgate_kernel(precision_t* __restrict__ concat,
    const precision_t* __restrict__ rp, const precision_t* __restrict__ tok,
    const float* __restrict__ gid, int underfoot, int off, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV_HID) return;
    int b = t / NH_INV_HID, d = t % NH_INV_HID;
    precision_t* dst = concat + (int64_t)b * NH_CONCAT + off;
    float g0 = gid[(int64_t)b * NH_LABK] >= 0.0f
        ? to_float(rp[((int64_t)b * NH_LABK) * NH_INV_HID + d]) : 0.0f;
    dst[d] = from_float(g0);
    if (underfoot) {
        float uf = 0.0f;
        for (int k = 0; k < NH_LABK; k++) {
            if (gid[(int64_t)b * NH_LABK + k] < 0.0f) continue;
            if (to_float(tok[((int64_t)b * NH_LABK + k) * NH_LAB_IN + 36]) > 0.5f)
                uf += to_float(rp[((int64_t)b * NH_LABK + k) * NH_INV_HID + d]);
        }
        dst[NH_INV_HID + d] = from_float(uf);
    }
}

__global__ void nh_min_sgate_bwd_kernel(precision_t* __restrict__ drp,
    const precision_t* __restrict__ grad_concat, const precision_t* __restrict__ tok,
    const float* __restrict__ gid, int underfoot, int off, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV_HID) return;
    int b = t / NH_INV_HID, d = t % NH_INV_HID;
    const precision_t* gc = grad_concat + (int64_t)b * NH_CONCAT + off;
    if (gid[(int64_t)b * NH_LABK] >= 0.0f) {
        precision_t* dr = drp + ((int64_t)b * NH_LABK) * NH_INV_HID + d;
        *dr = from_float(to_float(*dr) + to_float(gc[d]));
    }
    if (underfoot) {
        for (int k = 0; k < NH_LABK; k++) {
            if (gid[(int64_t)b * NH_LABK + k] < 0.0f) continue;
            if (to_float(tok[((int64_t)b * NH_LABK + k) * NH_LAB_IN + 36]) > 0.5f) {
                precision_t* dr = drp + ((int64_t)b * NH_LABK + k) * NH_INV_HID + d;
                *dr = from_float(to_float(*dr) + to_float(gc[NH_INV_HID + d]));
            }
        }
    }
}

// O(1) indexed equipment panels [wield40 | quiver40 | worn_mean16 | 4x acc40].
// eqidx[0..6] = [wield, quiver, amulet, ring0, ring1, eyewear, nworn] from CPU.
__global__ void nh_pass_kernel(precision_t* __restrict__ concat,
    const precision_t* __restrict__ inv_out, const precision_t* __restrict__ sfeat,
    const float* __restrict__ vid, const precision_t* __restrict__ obs, int passoff, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_PASS_DIM) return;
    int b = t / NH_PASS_DIM, d = t % NH_PASS_DIM;
    precision_t* dst = concat + (int64_t)b * NH_CONCAT + passoff + d;
    const precision_t* eq = obs + (int64_t)b * NH_OBS_SIZE + NH_EQIDX_OFF;
    if (d < 80) {
        int slot_idx = d < 40 ? 0 : 1;
        int e = d < 40 ? d : d - 40;
        int k = (int)to_float(eq[slot_idx]);
        if (k < 0 || k >= NH_INV || (int)vid[(int64_t)b * NH_INV + k] == NH_PAD_GLYPH) {
            *dst = from_float(0.0f); return;
        }
        *dst = e < NH_INV_HID
            ? inv_out[((int64_t)b * NH_INV + k) * NH_INV_HID + e]
            : sfeat[((int64_t)b * NH_INV + k) * NH_SFEAT + (e - NH_INV_HID)];
        return;
    }
    if (d < 80 + NH_PWORN_DIM) {
        int j = d - 80;
        int nworn = (int)to_float(eq[6]);
        if (nworn <= 0) { *dst = from_float(0.0f); return; }
        float wsum = 0.0f;
        for (int k = 0; k < NH_INV; k++) {
            if ((int)vid[(int64_t)b * NH_INV + k] == NH_PAD_GLYPH) continue;
            if (to_float(sfeat[((int64_t)b * NH_INV + k) * NH_SFEAT + 9]) > 0.5f)
                wsum += to_float(inv_out[((int64_t)b * NH_INV + k) * NH_INV_HID + j]);
        }
        *dst = from_float(wsum / (float)nworn);
        return;
    }
    int j3 = d - 80 - NH_PWORN_DIM;
    int a = j3 / (NH_INV_HID + NH_SFEAT), e = j3 % (NH_INV_HID + NH_SFEAT);
    int k = (int)to_float(eq[2 + a]);
    if (k < 0 || k >= NH_INV || (int)vid[(int64_t)b * NH_INV + k] == NH_PAD_GLYPH) {
        *dst = from_float(0.0f); return;
    }
    *dst = e < NH_INV_HID
        ? inv_out[((int64_t)b * NH_INV + k) * NH_INV_HID + e]
        : sfeat[((int64_t)b * NH_INV + k) * NH_SFEAT + (e - NH_INV_HID)];
}

// O(1) pass-through backward: zero slot loops.
__global__ void nh_passbwd_kernel(precision_t* __restrict__ inv_grad,
    const precision_t* __restrict__ grad_concat, const precision_t* __restrict__ sfeat,
    const float* __restrict__ vid, const precision_t* __restrict__ obs, int passoff, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV * NH_INV_HID) return;
    int d = t % NH_INV_HID;
    int k = (t / NH_INV_HID) % NH_INV;
    int b = t / (NH_INV * NH_INV_HID);
    if ((int)vid[(int64_t)b * NH_INV + k] == NH_PAD_GLYPH) return;
    const precision_t* gp = grad_concat + (int64_t)b * NH_CONCAT + passoff;
    const precision_t* eq = obs + (int64_t)b * NH_OBS_SIZE + NH_EQIDX_OFF;
    float add = 0.0f;
    if (k == (int)to_float(eq[0])) add += to_float(gp[d]);
    if (k == (int)to_float(eq[1])) add += to_float(gp[40 + d]);
    int nworn = (int)to_float(eq[6]);
    if (nworn > 0 && to_float(sfeat[((int64_t)b * NH_INV + k) * NH_SFEAT + 9]) > 0.5f)
        add += to_float(gp[80 + d]) / (float)nworn;
    #pragma unroll
    for (int a = 0; a < 4; a++) {
        if (k == (int)to_float(eq[2 + a]))
            add += to_float(gp[80 + NH_PWORN_DIM + a * (NH_INV_HID + NH_SFEAT) + d]);
    }
    if (add != 0.0f) {
        precision_t* dr = inv_grad + t;
        *dr = from_float(to_float(*dr) + add);
    }
}

__global__ void nh_blstats_kernel(
    precision_t* __restrict__ out, const precision_t* __restrict__ obs, int B) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int b = tid / 32, lane = tid % 32;
    if (b >= B) return;
    const precision_t* src = obs + (int64_t)b * NH_OBS_SIZE + NH_BL_OFF;
    const precision_t* ex = src + 4 * NH_BL_RAW;
    precision_t* dst = out + (int64_t)b * NH_BL_FEAT;
    for (int j = lane; j < NH_BL_FEAT; j += 32) {
        float f;
        if (j < NH_F_HUNGER) {
            int i = j + (j >= 21) + (j >= 24);
            int v = nh_bl_read_i32(src + 4*i);
            f = NH_BL_ISLOG[i] ? log1pf(fmaxf((float)v, 0.0f)) * NH_BL_SCALE[i]
                               : (float)v * NH_BL_SCALE[i];
        } else if (j < NH_F_COND) {
            int v = nh_bl_read_i32(src + 4*NH_BL_HUNGER);
            f = (j - NH_F_HUNGER == max(0, min(v, 6))) ? 1.0f : 0.0f;
        } else if (j < NH_F_PREV) {
            unsigned int cond = (unsigned int)nh_bl_read_i32(src + 4*NH_BL_CONDITION);
            f = (float)((cond >> (j - NH_F_COND)) & 1u);
        } else if (j < NH_F_INV) {
            f = (j - NH_F_PREV == nh_bl_read_i32(ex + 4)) ? 1.0f : 0.0f;
        } else if (j < NH_F_FRAC) {
            f = (float)nh_bl_read_i32(ex + 4*(2 + j - NH_F_INV)) * 0.125f;
        } else if (j < NH_F_DNUM) {
            int base = (j == NH_F_FRAC) ? NH_BL_HP : NH_BL_ENE;
            int cur = nh_bl_read_i32(src + 4*base);
            int mx = nh_bl_read_i32(src + 4*(base + 1));
            f = fminf(fmaxf((float)cur / (float)(mx > 1 ? mx : 1), 0.0f), 1.0f);
        } else if (j < NH_F_ENGR) {
            int v = nh_bl_read_i32(src + 4*NH_BL_DNUM);
            f = (j - NH_F_DNUM == max(0, min(v, 7))) ? 1.0f : 0.0f;
        } else if (j < NH_F_SHOP) {
            int v = nh_bl_read_i32(ex);
            f = (j == NH_F_ENGR) ? (v >= 1 ? 1.0f : 0.0f) : (v >= 2 ? 1.0f : 0.0f);
        } else if (j < NH_F_SPELL) {
            int v = nh_bl_read_i32(ex + 4*(NH_EXTRA_SHOP + (j - NH_F_SHOP)));
            f = (j == NH_F_SHOP) ? (float)v : (float)v * 0.01f;
        } else if (j < NH_F_WEIGHT) {
            int v = nh_bl_read_i32(ex + 4*(NH_EXTRA_SHOP + 2));
            f = (float)v * 0.125f;
        } else if (j < NH_F_ROLE) {
            int v = nh_bl_read_i32(ex + 4*(NH_EXTRA_SHOP + 2 + 1 + 4 * NH_SPELL_SLOTS
                                           + (j - NH_F_WEIGHT)));
            if (j == NH_F_WEIGHT) {
                float d = (float)v * 0.01f - 1.0f;
                f = d / (1.0f + fabsf(d));
            } else {
                f = (float)v * 0.001f;
            }
        } else if (j < NH_F_INTRINS) {
            f = 0.0f;
        } else {
            f = (float)((nh_bl_read_i32(ex + 4*NH_EX_INTRINS) >> (j - NH_F_INTRINS)) & 1);
        }
        dst[j] = from_float(fminf(fmaxf(f, -1.0f), 1.0f));
    }
}

__device__ __forceinline__ int nh_msg_lc(int c) {
    return (c >= 'A' && c <= 'Z') ? c + 32 : c;
}

__device__ __forceinline__ int nh_msg_hash(int c0, int c1, int c2) {
    unsigned key = ((unsigned)c0 << 16) | ((unsigned)c1 << 8) | (unsigned)c2;
    return (int)((key * 2654435761u) >> (32 - NH_MSG_LOG2V));
}

__global__ void nh_msg_ids_kernel(
    float* __restrict__ ids, const precision_t* __restrict__ obs, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * NH_MSG_LEN) return;
    int b = i / NH_MSG_LEN, t = i % NH_MSG_LEN;
    if (t > NH_MSG_LEN - 3) { ids[i] = -1.0f; return; }
    const precision_t* m = obs + (int64_t)b * NH_OBS_SIZE + NH_MSG_OFF;
    int c0 = (int)to_float(m[t]), c1 = (int)to_float(m[t + 1]), c2 = (int)to_float(m[t + 2]);
    if (c0 == 0 || c1 == 0 || c2 == 0) { ids[i] = -1.0f; return; }
    ids[i] = (float)nh_msg_hash(nh_msg_lc(c0), nh_msg_lc(c1), nh_msg_lc(c2));
}

__global__ void nh_msg_pool_kernel(
    precision_t* __restrict__ out, const precision_t* __restrict__ msg_w,
    const float* __restrict__ ids, int B) {
    int b = blockIdx.x;
    if (b >= B) return;
    int d = threadIdx.x;
    const float* mi = ids + (int64_t)b * NH_MSG_LEN;
    int count = 0; float acc = 0.0f;
    for (int t = 0; t < NH_MSG_LEN; t++) {
        int id = (int)mi[t];
        if (id < 0) break;
        count++;
        acc += to_float(msg_w[(int64_t)id * NH_MSG_HID + d]);
    }
    out[(int64_t)b * NH_MSG_HID + d] = from_float(acc * rsqrtf((float)count + 1.0f));
}

__global__ void nh_msg_bwd_kernel(
    long long* __restrict__ dmsg_acc, const precision_t* __restrict__ grad_concat,
    const float* __restrict__ ids, int B) {
    int b = blockIdx.x;
    if (b >= B) return;
    int d = threadIdx.x;
    const float* mi = ids + (int64_t)b * NH_MSG_LEN;
    int count = 0;
    for (int t = 0; t < NH_MSG_LEN; t++) {
        if ((int)mi[t] < 0) break;
        count++;
    }
    float g = to_float(grad_concat[(int64_t)b * NH_CONCAT + NH_MSG_CONCAT_OFF + d])
              * rsqrtf((float)count + 1.0f);
    if (g == 0.0f) return;
    for (int t = 0; t < count; t++)
        nh_fxp_atomic_add(&dmsg_acc[(int64_t)(int)mi[t] * NH_MSG_HID + d], g);
}

__global__ void nh_spkey_kernel(precision_t* __restrict__ keys,
    precision_t* __restrict__ sp_in, float* __restrict__ sp_idx,
    const precision_t* __restrict__ spk_w, const precision_t* __restrict__ e_eff,
    const precision_t* __restrict__ obs, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_SPELL_SLOTS * NH_SPKEY) return;
    int r = t % NH_SPKEY;
    int bs = t / NH_SPKEY;
    int b = bs / NH_SPELL_SLOTS, s = bs % NH_SPELL_SLOTS;
    const precision_t* src = obs + (int64_t)b * NH_OBS_SIZE + NH_BL_OFF
                           + 4 * (NH_BL_RAW + NH_EXTRA_SHOP + 2 + 1 + 4 * s);
    int id = (int)to_float(src[0]) | ((int)to_float(src[1]) << 8);
    int g = id > 0 ? min(id + 1906, NH_GLYPH_VOCAB - 1) : -1;
    float in[NH_SPIN];
    for (int d = 0; d < NH_EMBED_DIM; d++)
        in[d] = g >= 0 ? to_float(e_eff[(int64_t)g * NH_EMBED_DIM + d]) : 0.0f;
    int lev = (int)to_float(src[4]) | ((int)to_float(src[5]) << 8);
    int fail = (int)to_float(src[8]) | ((int)to_float(src[9]) << 8);
    int know = (int)to_float(src[12]) | ((int)to_float(src[13]) << 8)
             | ((int)to_float(src[14]) << 16);
    in[NH_EMBED_DIM + 0] = id > 0 ? 1.0f : 0.0f;
    in[NH_EMBED_DIM + 1] = fminf((float)lev * 0.142857f, 1.0f);
    in[NH_EMBED_DIM + 2] = fminf((float)fail * 0.01f, 1.0f);
    in[NH_EMBED_DIM + 3] = fminf((float)know * 0.00005f, 1.0f);
    if (r == 0) {
        sp_idx[(int64_t)bs] = (float)g;
        precision_t* inb = sp_in + (int64_t)bs * NH_SPIN;
        for (int c = 0; c < NH_SPIN; c++) inb[c] = from_float(in[c]);
    }
    float acc = 0.0f;
    for (int c = 0; c < NH_SPIN; c++)
        acc += to_float(spk_w[r * NH_SPIN + c]) * in[c];
    keys[(int64_t)bs * NH_SPKEY + r] = from_float(fmaxf(acc, 0.0f));
}

__global__ void nh_sp_doorstep_kernel(precision_t* __restrict__ concat,
    const precision_t* __restrict__ obs, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * 4) return;
    int b = t / 4, j = t % 4;
    const precision_t* ex = obs + (int64_t)b * NH_OBS_SIZE + NH_BL_OFF + NH_BL_RAW * 4;
    int mf = 100, ml = 0, n = 0, mr = 20000;
    for (int s = 0; s < NH_SPELL_SLOTS; s++) {
        const precision_t* q = ex + 4 * (NH_EXTRA_SHOP + 2 + 1 + 4 * s);
        int sid = nh_bl_read_i32(q);
        if (sid <= 0) continue;
        n++;
        int lv = nh_bl_read_i32(q + 4), fl = nh_bl_read_i32(q + 8), kn = nh_bl_read_i32(q + 12);
        if (fl < mf) mf = fl;
        if (lv > ml) ml = lv;
        if (kn < mr) mr = kn;
    }
    float v = j == 0 ? (float)mf * 0.01f
            : j == 1 ? (float)ml * (1.0f / 7.0f)
            : j == 2 ? (float)(n > 8 ? 8 : n) * 0.125f
                     : (float)mr * 0.00005f;
    concat[(int64_t)b * NH_CONCAT + NH_SPELL_CONCAT_OFF + 2 * NH_SPM + j] =
        from_float(fminf(fmaxf(v, 0.0f), 1.0f));
}

__global__ void nh_sp2_dk_kernel(precision_t* __restrict__ dkeys,
    const precision_t* __restrict__ ptr_dkeys, const precision_t* __restrict__ keys, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_SPELL_SLOTS * NH_SPKEY) return;
    float v = to_float(dkeys[t]) + (ptr_dkeys ? to_float(ptr_dkeys[t]) : 0.0f);
    if (to_float(keys[t]) <= 0.0f) v = 0.0f;
    dkeys[t] = from_float(v);
}

__global__ void nh_spkey_dE_kernel(long long* __restrict__ dE_i,
    const precision_t* __restrict__ dkeys, const precision_t* __restrict__ spk_w,
    const float* __restrict__ sp_idx, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_SPELL_SLOTS * NH_EMBED_DIM) return;
    int bs = t / NH_EMBED_DIM, d = t % NH_EMBED_DIM;
    int g = (int)sp_idx[bs];
    if (g < 0) return;
    float acc = 0.0f;
    for (int r = 0; r < NH_SPKEY; r++)
        acc += to_float(spk_w[r * NH_SPIN + d]) * to_float(dkeys[(int64_t)bs * NH_SPKEY + r]);
    if (acc != 0.0f) nh_fxp_atomic_add(&dE_i[(int64_t)g * NH_EMBED_DIM + d], acc);
}

// Writes loc, glb, bl_out, bl_feats, msg, AND explicitly zeros trailing alignment pad.
__global__ void nh_concat_kernel(
    precision_t* __restrict__ out, const precision_t* __restrict__ loc,
    const precision_t* __restrict__ glb,
    const precision_t* __restrict__ bl_out, const precision_t* __restrict__ bl_feats,
    const precision_t* __restrict__ msg, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH_CONCAT) return;
    int b = idx / NH_CONCAT, c = idx % NH_CONCAT;
    if (c < NH_LOC_HID) {
        out[idx] = loc[(long)b * NH_LOC_HID + c];
    } else if (c < NH_LOC_HID + NH_GLB_HID) {
        out[idx] = glb[(long)b * NH_GLB_HID + c - NH_LOC_HID];
    } else if (c < NH_MSG_CONCAT_OFF - NH_BL_FEAT) {
        out[idx] = bl_out[(long)b * NH_BL_HID + c - NH_LOC_HID - NH_GLB_HID];
    } else if (c < NH_MSG_CONCAT_OFF) {
        out[idx] = bl_feats[(long)(b + 1) * NH_BL_FEAT + c - NH_MSG_CONCAT_OFF];
    } else if (c < NH_SPELL_CONCAT_OFF) {
        out[idx] = msg[(long)b * NH_MSG_HID + c - NH_MSG_CONCAT_OFF];
    } else if (c >= NH_CONCAT_RAW) {
        out[idx] = from_float(0.0f);
    }
}

__global__ void nh_slice_kernel(
    precision_t* __restrict__ dst, const precision_t* __restrict__ src,
    int B, int stride, int offset, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * n) return;
    dst[idx] = src[(idx / n) * stride + offset + idx % n];
}

// Inventory key preparation
__global__ void nh_inv_decode_kernel(
    float* __restrict__ idx, const precision_t* __restrict__ obs, int B, int off) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV) return;
    int b = t / NH_INV, s = t % NH_INV;
    const precision_t* src = obs + (int64_t)b * NH_OBS_SIZE + off + 2 * s;
    int g = (int)to_float(src[0]) | ((int)to_float(src[1]) << 8);
    idx[t] = (float)max(0, min(g, NH_GLYPH_VOCAB - 1));
}

__global__ void nh_inv_table_kernel(precision_t* __restrict__ T,
    const precision_t* __restrict__ E, const precision_t* __restrict__ w1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NH_GLYPH_VOCAB * NH_INV_HID) return;
    int g = i / NH_INV_HID, k = i % NH_INV_HID;
    float acc = 0.0f;
    for (int d = 0; d < NH_EMBED_DIM; d++)
        acc += to_float(E[g * NH_EMBED_DIM + d]) * to_float(w1[k * NH_EMBED_DIM + d]);
    T[i] = from_float(acc);
}

__global__ void nh_inv_sfeat_kernel(precision_t* __restrict__ out,
    const precision_t* __restrict__ obs, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV) return;
    int b = t / NH_INV, s = t % NH_INV;
    const precision_t* src = obs + (int64_t)b * NH_OBS_SIZE + NH_INVST_OFF + s * NH_ST_RAW;
    int st[NH_ST_RAW];
    for (int j = 0; j < NH_ST_RAW; j++) {
        int v = (int)to_float(src[j]);
        st[j] = v >= 128 ? v - 256 : v;
    }
    precision_t* f = out + (int64_t)t * NH_SFEAT;
    for (int c = 0; c < 4; c++) f[c] = from_float(st[0] == c ? 1.0f : 0.0f);
    int spe_known = st[1] != -128;
    f[4] = from_float((float)spe_known);
    f[5] = from_float(spe_known ? fmaxf(fminf((float)st[1], 7.0f), -7.0f) * (1.0f / 7.0f) : 0.0f);
    f[6] = from_float(fminf(fmaxf((float)st[2], 0.0f), 30.0f) * (1.0f / 30.0f));
    f[7] = from_float((float)st[3] * (1.0f / 3.0f));
    f[8] = from_float((float)st[4] * (1.0f / 3.0f));
    for (int c = 0; c < 7; c++) f[9 + c] = from_float((float)((st[5] >> c) & 1));
    f[16] = from_float((float)st[6]);
    const precision_t* gsrc = obs + (int64_t)b * NH_OBS_SIZE + NH_INV_OFF + 2 * s;
    int g = (int)to_float(gsrc[0]) + ((int)to_float(gsrc[1]) << 8);
    int ot = g - NH_GLYPH_OBJ_OFF;
    int cat = (ot >= 0 && ot < NH_NUM_OBJECTS) ? nh_obj_armcat_dev[ot] : -1;
    for (int c = 0; c < 7; c++) f[17 + c] = from_float(cat == c ? 1.0f : 0.0f);
}

__global__ void nh_inv_gather_kernel(precision_t* __restrict__ out,
    const precision_t* __restrict__ T, const precision_t* __restrict__ b1,
    const precision_t* __restrict__ ws, const precision_t* __restrict__ sfeat,
    const float* __restrict__ idx, const precision_t* __restrict__ Tt,
    const float* __restrict__ idxt, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV_FLAT) return;
    int b = t / NH_INV_FLAT, r = t % NH_INV_FLAT;
    int s = r / NH_INV_HID, k = r % NH_INV_HID;
    int g = (int)idx[b * NH_INV + s];
    float v = to_float(T[g * NH_INV_HID + k]) + to_float(b1[k]);
    int gt = (int)idxt[b * NH_INV + s];
    if (gt != NH_GLYPH_VOCAB - 1) v += to_float(Tt[gt * NH_INV_HID + k]);
    const precision_t* f = sfeat + ((int64_t)b * NH_INV + s) * NH_SFEAT;
    for (int j = 0; j < NH_SFEAT; j++) v += to_float(ws[k * NH_SFEAT + j]) * to_float(f[j]);
    out[t] = from_float(v > 0.0f ? v : 0.0f);
}

__global__ void nh_dTinv_scatter_kernel(long long* __restrict__ dT,
    const precision_t* __restrict__ dflat, const float* __restrict__ idx, int64_t n, int skip_pad) {
    int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float v = to_float(dflat[t]);
    if (v == 0.0f) return;
    int g = (int)idx[t / NH_INV_HID];
    if (skip_pad && g == NH_GLYPH_VOCAB - 1) return;
    nh_fxp_atomic_add(&dT[(int64_t)g * NH_INV_HID + t % NH_INV_HID], v);
}

__global__ void nh_add_inplace_kernel(precision_t* __restrict__ dst,
    const precision_t* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = from_float(to_float(dst[i]) + to_float(src[i]));
}

__global__ void nh_relu_bias_bwd_kernel(
    precision_t* __restrict__ grad, const precision_t* __restrict__ out,
    long long* __restrict__ bias_acc, int64_t total, int dim) {
    extern __shared__ long long sdata[];
    for (int j = threadIdx.x; j < dim; j += blockDim.x) sdata[j] = 0;
    __syncthreads();
    int64_t i0 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (int64_t i = i0; i < total; i += stride) {
        float g = to_float(out[i]) > 0.0f ? to_float(grad[i]) : 0.0f;
        grad[i] = from_float(g);
        acc += g;
    }
    if (acc != 0.0f) nh_fxp_atomic_add(&sdata[(int)(i0 % dim)], acc);
    __syncthreads();
    for (int j = threadIdx.x; j < dim; j += blockDim.x)
        if (sdata[j] != 0) atomicAdd((unsigned long long*)&bias_acc[j], (unsigned long long)sdata[j]);
}

static inline int nh_colsum_grid(int64_t total, int dim) {
    int64_t g = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (g > 1024) g = 1024;
    while ((g * BLOCK_SIZE) % dim) g++;
    return (int)g;
}

__global__ void nh_bias_flush_kernel(
    const long long* __restrict__ acc,
    precision_t* __restrict__ d0, int n0, precision_t* __restrict__ d1, int n1,
    precision_t* __restrict__ d2, int n2, precision_t* __restrict__ d3, int n3,
    precision_t* __restrict__ d4, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n0 + n1 + n2 + n3 + n4) return;
    precision_t v = from_float(nh_fxp_to_float(acc[i]));
    if (i < n0) d0[i] = v;
    else if ((i -= n0) < n1) d1[i] = v;
    else if ((i -= n1) < n2) d2[i] = v;
    else if ((i -= n2) < n3) d3[i] = v;
    else d4[i - n3] = v;
}

__global__ void nh_idemb_kernel(precision_t* __restrict__ concat,
    float* __restrict__ idx_out, const precision_t* __restrict__ obs,
    const precision_t* __restrict__ role_w, const precision_t* __restrict__ race_w,
    const precision_t* __restrict__ gend_w, const precision_t* __restrict__ algn_w, int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const precision_t* bl = obs + (int64_t)b * NH_OBS_SIZE + NH_BL_OFF;
    const precision_t* ex = bl + 4 * NH_BL_RAW;
    int r = 0, rc = 0, g = 0;
    for (int i = 0; i < 13; i++) if (nh_bl_read_i32(ex + 4 * (NH_EX_ROLEOH + i))) r = i;
    for (int i = 0; i < 5; i++) if (nh_bl_read_i32(ex + 4 * (NH_EX_ROLEOH + 13 + i))) rc = i;
    for (int i = 0; i < 2; i++) if (nh_bl_read_i32(ex + 4 * (NH_EX_ROLEOH + 18 + i))) g = i;
    int al = 1 - nh_bl_read_i32(bl + 4 * 26);
    al = al < 0 ? 0 : al > 2 ? 2 : al;
    idx_out[b * 4 + 0] = (float)r;
    idx_out[b * 4 + 1] = (float)rc;
    idx_out[b * 4 + 2] = (float)g;
    idx_out[b * 4 + 3] = (float)al;
    precision_t* c = concat + (int64_t)b * NH_CONCAT + NH_IDE_CONCAT_OFF;
    for (int d = 0; d < NH_IDE_ROLE; d++) c[d] = role_w[r * NH_IDE_ROLE + d];
    c += NH_IDE_ROLE;
    for (int d = 0; d < NH_IDE_RACE; d++) c[d] = race_w[rc * NH_IDE_RACE + d];
    c += NH_IDE_RACE;
    for (int d = 0; d < NH_IDE_GEND; d++) c[d] = gend_w[g * NH_IDE_GEND + d];
    c += NH_IDE_GEND;
    for (int d = 0; d < NH_IDE_ALGN; d++) c[d] = algn_w[al * NH_IDE_ALGN + d];
}

__global__ void nh_idemb_grad_kernel(precision_t* __restrict__ role_g,
    precision_t* __restrict__ race_g, precision_t* __restrict__ gend_g,
    precision_t* __restrict__ algn_g, const precision_t* __restrict__ grad_concat,
    const float* __restrict__ idx, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_role = 13 * NH_IDE_ROLE, n_race = 5 * NH_IDE_RACE;
    const int n_gend = 2 * NH_IDE_GEND, n_algn = 3 * NH_IDE_ALGN;
    if (t >= n_role + n_race + n_gend + n_algn) return;
    int comp, wdt, off;
    precision_t* out;
    int u = t;
    if (u < n_role) { comp = 0; wdt = NH_IDE_ROLE; off = 0; out = role_g; }
    else if ((u -= n_role) < n_race) { comp = 1; wdt = NH_IDE_RACE; off = NH_IDE_ROLE; out = race_g; }
    else if ((u -= n_race) < n_gend) { comp = 2; wdt = NH_IDE_GEND; off = NH_IDE_ROLE + NH_IDE_RACE; out = gend_g; }
    else { u -= n_gend; comp = 3; wdt = NH_IDE_ALGN; off = NH_IDE_ROLE + NH_IDE_RACE + NH_IDE_GEND; out = algn_g; }
    int row = u / wdt, d = u % wdt;
    float acc = 0.0f;
    for (int b = 0; b < B; b++) {
        if ((int)idx[b * 4 + comp] != row) continue;
        acc += to_float(grad_concat[(int64_t)b * NH_CONCAT + NH_IDE_CONCAT_OFF + off + d]);
    }
    out[row * wdt + d] = from_float(acc);
}

// Encoder weights and activations (V7-Lean: 0 MiB expanded entity buffers)
struct NethackEncoderWeights {
    Prec embed_w, ekind_w, esub_w, loc_w, loc_b;
    Prec loc2_w, loc2_b;
    Prec terr1_w, terr1_b, terr2_w, terr2_b; // 624 -> 256 -> 128
    Prec locc_w; // (32, 8)
    Prec inv1_w, inv1_b, inv1s_w, invt_w;
    Prec bl_w, bl_b, proj_w, proj_b;
    Prec msg_w; // (1024, 128)
    Prec spk_w; // (16, 36)
    Prec spm1_w, spm1_b; // fused spell pool 16 -> 64
    Prec ide_role_w, ide_race_w, ide_gend_w, ide_algn_w;
    Prec mv1_w, mv1_b; // fused inv pool 16 -> 64
    Prec mr_w, mr_b;   // monster rep 48 -> 16
    Prec mm1_w, mm1_b; // fused monster pool 16 -> 64
    Prec ir_w, ir_b;   // item rep 48 -> 16
    Prec im1_w, im1_b; // fused item pool 16 -> 64
    int hidden;
};

struct NethackEncoderActivations {
    Prec saved_obs;
    Byte crop_cls; // (B, 81) resolved 32-class ids
    Prec e_eff;
    Prec x_local;
    Prec terr_tf, terr_h;
    Prec terr1_wgrad, terr1_bgrad, terr2_wgrad, terr2_bgrad;
    Long locc_acc;
    Prec locc_wgrad;
    Float inv_idx, invt_idx, spell_idx;
    Prec spk_in, spk_keys;
    Byte spvmax, mvmax, mvmaxm, mvmaxi; // (B, 64) compact argmax winners
    Float ent_part_dw, ent_part_db;    // deterministic FP32 partial workspace (0.27 MiB)
    Prec inv_sfeat, inv_T, invt_T, inv_out;
    Prec loc_h1, loc_out, glb_out;
    Prec bl_feats, bl_out;
    Float msg_ids;
    Prec msg_out;
    Prec concat, out;
    Prec dv, dh; // dv: (B, NH_INV*16), dh: (B, 256)
    Prec mrp, irp;
    Prec spm1_wgrad, spm1_bgrad;
    Prec mv1_wgrad, mv1_bgrad;
    Prec mr_wgrad, mr_bgrad, mm1_wgrad, mm1_bgrad;
    Prec ir_wgrad, ir_bgrad, im1_wgrad, im1_bgrad;
    Prec dTinv, dTtrue, dE_tmp;
    Long dTinv_i, dTtrue_i, dE_i, dmsg_acc, bias_acc, bias_scratch;
    Prec embed_wgrad, ekind_wgrad, esub_wgrad, loc_wgrad, loc_bgrad;
    Prec loc2_wgrad, loc2_bgrad;
    Prec inv1_wgrad, inv1_bgrad, inv1s_wgrad, invt_wgrad;
    Prec bl_wgrad, bl_bgrad, proj_wgrad, proj_bgrad;
    Prec msg_wgrad, spk_wgrad;
    Float ide_idx;
    Prec ide_role_wgrad, ide_race_wgrad, ide_gend_wgrad, ide_algn_wgrad;
    Prec lm_tok; Float lm_gid;
    Prec li_tok; Float li_gid;
};

static NethackEncoderWeights* nethack_encoder_create(int obs_size, int hidden) {
    nh_v7_luts_init();
    if (obs_size != NH_OBS_SIZE) {
        fprintf(stderr, "nethack encoder: obs size %d != expected %d "
            "(env obs layout out of sync with ocean/nethack/nethack.cu?)\n",
            obs_size, NH_OBS_SIZE);
        exit(1);
    }
    NethackEncoderWeights* ew = (NethackEncoderWeights*)calloc(1, sizeof(NethackEncoderWeights));
    ew->hidden = hidden;
    return ew;
}

static NethackEncoderActivations* nh_enc_last = NULL;
static Prec* nh_ptr_keygrad = NULL;
static Prec* nh_ptr_spkeygrad = NULL;

static void nh_launch_ent_fwd(NethackEncoderActivations* a, Prec keys, Float vid, Byte amax,
    Prec w, Prec b, float eps, int n, int padv, int off, int B, cudaStream_t stream) {
    int threads = B <= 256 ? 64 : 128;
    int warps = threads >> 5;
    int blocks = (B + warps - 1) / warps;
    nh_ent_fwd_kernel<<<blocks, threads, 0, stream>>>(
        a->concat.data, amax.data, keys.data, vid.data, w.data, b.data, eps, n, padv, off, B);
}

static void nh_launch_ent_bwd(NethackEncoderActivations* a, Prec grad_concat, Prec keys,
    Float vid, Byte amax, Prec w, Prec b, Prec dw, Prec db, float eps, int n, int padv,
    int off, int B, cudaStream_t stream) {
    nh_ent_bwd_kernel<<<NH_ENT_PARTS, 128, 0, stream>>>(
        a->dv.data, a->ent_part_dw.data, a->ent_part_db.data, grad_concat.data, amax.data,
        keys.data, vid.data, w.data, b.data, eps, n, padv, off, B);
    nh_ent_dw_reduce_kernel<<<grid_size(NH_MV * NH_INV_HID + NH_MV), BLOCK_SIZE, 0, stream>>>(
        dw.data, db.data, a->ent_part_dw.data, a->ent_part_db.data, NH_ENT_PARTS);
}

static Prec nethack_encoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    NethackEncoderActivations* a = (NethackEncoderActivations*)activations;
    int B = input.shape[0];
    a->saved_obs = input;

    nh_eff_embed_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        a->e_eff.data, ew->embed_w.data, ew->ekind_w.data, ew->esub_w.data);
    nh_loc3_gather_kernel<<<grid_size(B * NH_LOC_IN), BLOCK_SIZE, 0, stream>>>(
        a->x_local.data, a->crop_cls.data, ew->locc_w.data, input.data, nh_locc_lut_dev, B);
    nh_linear(&a->x_local, &ew->loc_w, &a->loc_h1, ew->loc_b, stream);
    nh_linear(&a->loc_h1, &ew->loc2_w, &a->loc_out, ew->loc2_b, stream);

    nh_terr_unpack_kernel<<<grid_size(B * NH_TERRF), BLOCK_SIZE, 0, stream>>>(
        a->terr_tf.data, input.data, B);
    nh_linear(&a->terr_tf, &ew->terr1_w, &a->terr_h, ew->terr1_b, stream);
    nh_linear(&a->terr_h, &ew->terr2_w, &a->glb_out, ew->terr2_b, stream);

    nh_inv_decode_kernel<<<grid_size(B * NH_INV), BLOCK_SIZE, 0, stream>>>(
        a->inv_idx.data, input.data, B, NH_INV_OFF);
    nh_inv_decode_kernel<<<grid_size(B * NH_INV), BLOCK_SIZE, 0, stream>>>(
        a->invt_idx.data, input.data, B, NH_INVTRUE_OFF);
    nh_inv_table_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->inv_T.data, a->e_eff.data, ew->inv1_w.data);
    nh_inv_table_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->invt_T.data, a->e_eff.data, ew->invt_w.data);
    nh_inv_sfeat_kernel<<<grid_size(B * NH_INV), BLOCK_SIZE, 0, stream>>>(
        a->inv_sfeat.data, input.data, B);
    nh_inv_gather_kernel<<<grid_size(B * NH_INV_FLAT), BLOCK_SIZE, 0, stream>>>(
        a->inv_out.data, a->inv_T.data, ew->inv1_b.data, ew->inv1s_w.data,
        a->inv_sfeat.data, a->inv_idx.data, a->invt_T.data, a->invt_idx.data, B);
    nh_launch_ent_fwd(a, a->inv_out, a->inv_idx, a->mvmax, ew->mv1_w, ew->mv1_b,
        0.2f, NH_INV, NH_PAD_GLYPH, NH_MINV_OFF, B, stream);
    nh_pass_kernel<<<grid_size(B * NH_PASS_DIM), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->inv_out.data, a->inv_sfeat.data, a->inv_idx.data,
        input.data, NH_MINV_OFF + 2 * NH_MV, B);

    nh_blstats_kernel<<<grid_size(B * 32), BLOCK_SIZE, 0, stream>>>(
        a->bl_feats.data, input.data, B);
    nh_linear(&a->bl_feats, &ew->bl_w, &a->bl_out, ew->bl_b, stream);

    nh_msg_ids_kernel<<<grid_size(B * NH_MSG_LEN), BLOCK_SIZE, 0, stream>>>(
        a->msg_ids.data, input.data, B);
    nh_msg_pool_kernel<<<B, NH_MSG_HID, 0, stream>>>(
        a->msg_out.data, ew->msg_w.data, a->msg_ids.data, B);

    nh_concat_kernel<<<grid_size(B * NH_CONCAT), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->loc_out.data, a->glb_out.data,
        a->bl_out.data, a->bl_feats.data, a->msg_out.data, B);

    nh_lab_tok_kernel<<<grid_size(B * NH_LABK * NH_LAB_IN), BLOCK_SIZE, 0, stream>>>(
        a->lm_tok.data, a->lm_gid.data, input.data, a->e_eff.data,
        nh_haz_lut_dev, NH_TOKM_OFF, 1, B);
    Prec mr_input = {.data = a->lm_tok.data, .shape = {B * NH_LABK, NH_LAB_IN}};
    Prec mr_keys = {.data = a->mrp.data, .shape = {B * NH_LABK, NH_INV_HID}};
    nh_linear(&mr_input, &ew->mr_w, &mr_keys, ew->mr_b, stream);
    nh_launch_ent_fwd(a, a->mrp, a->lm_gid, a->mvmaxm, ew->mm1_w, ew->mm1_b,
        0.25f, NH_LABK, -1, NH_MLM_OFF, B, stream);
    nh_min_sgate_kernel<<<grid_size(B * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->mrp.data, a->lm_tok.data, a->lm_gid.data,
        0, NH_MLM_OFF + 2 * NH_MV, B);

    nh_lab_tok_kernel<<<grid_size(B * NH_LABK * NH_LAB_IN), BLOCK_SIZE, 0, stream>>>(
        a->li_tok.data, a->li_gid.data, input.data, a->e_eff.data, NULL, NH_TOKI_OFF, 0, B);
    Prec ir_input = {.data = a->li_tok.data, .shape = {B * NH_LABK, NH_LAB_IN}};
    Prec ir_keys = {.data = a->irp.data, .shape = {B * NH_LABK, NH_INV_HID}};
    nh_linear(&ir_input, &ew->ir_w, &ir_keys, ew->ir_b, stream);
    nh_launch_ent_fwd(a, a->irp, a->li_gid, a->mvmaxi, ew->im1_w, ew->im1_b,
        0.25f, NH_LABK, -1, NH_MLI_OFF, B, stream);
    nh_min_sgate_kernel<<<grid_size(B * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->irp.data, a->li_tok.data, a->li_gid.data,
        1, NH_MLI_OFF + 2 * NH_MV, B);

    nh_spkey_kernel<<<grid_size(B * NH_SPELL_SLOTS * NH_SPKEY), BLOCK_SIZE, 0, stream>>>(
        a->spk_keys.data, a->spk_in.data, a->spell_idx.data,
        ew->spk_w.data, a->e_eff.data, input.data, B);
    nh_launch_ent_fwd(a, a->spk_keys, a->spell_idx, a->spvmax, ew->spm1_w, ew->spm1_b,
        0.25f, NH_SPELL_SLOTS, -1, NH_SPELL_CONCAT_OFF, B, stream);
    nh_sp_doorstep_kernel<<<grid_size(B * 4), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, input.data, B);

    nh_idemb_kernel<<<grid_size(B), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->ide_idx.data, input.data,
        ew->ide_role_w.data, ew->ide_race_w.data,
        ew->ide_gend_w.data, ew->ide_algn_w.data, B);
    nh_linear(&a->concat, &ew->proj_w, &a->out, ew->proj_b, stream);
    return a->out;
}

static void nethack_encoder_backward(void* w, void* activations, Prec grad, cudaStream_t stream) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    NethackEncoderActivations* a = (NethackEncoderActivations*)activations;
    int B = grad.shape[0], H = ew->hidden;

    long long* bacc = (long long*)a->bias_acc.data;
    int nbias = a->bias_acc.shape[0];
    cudaMemsetAsync(bacc, 0, nbias * sizeof(long long), stream);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * H, H), BLOCK_SIZE, H * sizeof(long long), stream>>>(
        grad.data, a->out.data, bacc, (int64_t)B * H, H);
    puf_mm_tn(&grad, &a->concat, &a->proj_wgrad, stream);

    Prec grad_concat = {.data = a->concat.data, .shape = {B, NH_CONCAT}};
    puf_mm_nn(&grad, &ew->proj_w, &grad_concat, stream);

    nh_idemb_grad_kernel<<<grid_size(13 * NH_IDE_ROLE + 5 * NH_IDE_RACE
        + 2 * NH_IDE_GEND + 3 * NH_IDE_ALGN), BLOCK_SIZE, 0, stream>>>(
        a->ide_role_wgrad.data, a->ide_race_wgrad.data, a->ide_gend_wgrad.data,
        a->ide_algn_wgrad.data, grad_concat.data, a->ide_idx.data, B);

    // Local 9x9 semantic crop backward
    nh_slice_kernel<<<grid_size(B * NH_LOC_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, B, NH_CONCAT, 0, NH_LOC_HID);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_LOC_HID, NH_LOC_HID), BLOCK_SIZE, NH_LOC_HID * sizeof(long long), stream>>>(
        a->dv.data, a->loc_out.data, bacc + H, (int64_t)B * NH_LOC_HID, NH_LOC_HID);
    Prec locg = {.data = a->dv.data, .shape = {B, NH_LOC_HID}};
    puf_mm_tn(&locg, &a->loc_h1, &a->loc2_wgrad, stream);
    Prec dh1 = {.data = a->dh.data, .shape = {B, NH_LOC_H1}};
    puf_mm_nn(&locg, &ew->loc2_w, &dh1, stream);
    long long* acc = (long long*)a->bias_scratch.data;
    cudaMemsetAsync(acc, 0, NH_LOC_H1 * sizeof(long long), stream);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_LOC_H1, NH_LOC_H1), BLOCK_SIZE, NH_LOC_H1 * sizeof(long long), stream>>>(
        dh1.data, a->loc_h1.data, acc, (int64_t)B * NH_LOC_H1, NH_LOC_H1);
    nh_fxp_to_precision_kernel<<<grid_size(NH_LOC_H1), BLOCK_SIZE, 0, stream>>>(
        a->loc_bgrad.data, acc, NH_LOC_H1);
    puf_mm_tn(&dh1, &a->x_local, &a->loc_wgrad, stream);
    Prec dx_local = {.data = a->x_local.data, .shape = {B, NH_LOC_IN}};
    puf_mm_nn(&dh1, &ew->loc_w, &dx_local, stream);
    cudaMemsetAsync(a->locc_acc.data, 0, NH_LOCC_CLASSES * NH_LOCC_DIM * sizeof(long long), stream);
    int lblocks = (grid_size(B * NH_LOC_IN) + 7) / 8;
    nh_loc3_scatter_kernel<<<lblocks, BLOCK_SIZE, 0, stream>>>(
        (long long*)a->locc_acc.data, dx_local.data, a->crop_cls.data, B);
    nh_fxp_to_precision_kernel<<<grid_size(NH_LOCC_CLASSES * NH_LOCC_DIM), BLOCK_SIZE, 0, stream>>>(
        a->locc_wgrad.data, (long long*)a->locc_acc.data, NH_LOCC_CLASSES * NH_LOCC_DIM);

    // Terrain radar MLP backward
    nh_slice_kernel<<<grid_size(B * NH_GLB_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, B, NH_CONCAT, NH_LOC_HID, NH_GLB_HID);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_GLB_HID, NH_GLB_HID), BLOCK_SIZE, NH_GLB_HID * sizeof(long long), stream>>>(
        a->dv.data, a->glb_out.data, bacc + H + NH_LOC_HID, (int64_t)B * NH_GLB_HID, NH_GLB_HID);
    Prec glbg = {.data = a->dv.data, .shape = {B, NH_GLB_HID}};
    puf_mm_tn(&glbg, &a->terr_h, &a->terr2_wgrad, stream);
    Prec tdh = {.data = a->dh.data, .shape = {B, NH_TERR_H1}};
    puf_mm_nn(&glbg, &ew->terr2_w, &tdh, stream);
    cudaMemsetAsync(acc, 0, NH_TERR_H1 * sizeof(long long), stream);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_TERR_H1, NH_TERR_H1), BLOCK_SIZE, NH_TERR_H1 * sizeof(long long), stream>>>(
        tdh.data, a->terr_h.data, acc, (int64_t)B * NH_TERR_H1, NH_TERR_H1);
    nh_fxp_to_precision_kernel<<<grid_size(NH_TERR_H1), BLOCK_SIZE, 0, stream>>>(
        a->terr1_bgrad.data, acc, NH_TERR_H1);
    puf_mm_tn(&tdh, &a->terr_tf, &a->terr1_wgrad, stream);

    // Inventory fused entity + O(1) pass-through + pointer keygrad backward
    nh_launch_ent_bwd(a, grad_concat, a->inv_out, a->inv_idx, a->mvmax,
        ew->mv1_w, ew->mv1_b, a->mv1_wgrad, a->mv1_bgrad,
        0.2f, NH_INV, NH_PAD_GLYPH, NH_MINV_OFF, B, stream);
    nh_passbwd_kernel<<<grid_size((int64_t)B * NH_INV * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, a->inv_sfeat.data, a->inv_idx.data,
        a->saved_obs.data, NH_MINV_OFF + 2 * NH_MV, B);
    if (nh_ptr_keygrad != NULL) {
        nh_add_inplace_kernel<<<grid_size(B * NH_INV_FLAT), BLOCK_SIZE, 0, stream>>>(
            a->dv.data, nh_ptr_keygrad->data, B * NH_INV_FLAT);
    }
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_INV_FLAT, NH_INV_HID), BLOCK_SIZE, NH_INV_HID * sizeof(long long), stream>>>(
        a->dv.data, a->inv_out.data, bacc + H + NH_LOC_HID + NH_GLB_HID + NH_BL_HID,
        (int64_t)B * NH_INV_FLAT, NH_INV_HID);
    Prec dsflat = {.data = a->dv.data, .shape = {B * NH_INV, NH_INV_HID}};
    Prec sfflat = {.data = a->inv_sfeat.data, .shape = {B * NH_INV, NH_SFEAT}};
    puf_mm_tn(&dsflat, &sfflat, &a->inv1s_wgrad, stream);
    cudaMemsetAsync(a->dTinv_i.data, 0, (size_t)NH_ITBL * NH_INV_HID * sizeof(long long), stream);
    nh_dTinv_scatter_kernel<<<grid_size((int64_t)B * NH_INV_FLAT), BLOCK_SIZE, 0, stream>>>(
        (long long*)a->dTinv_i.data, a->dv.data, a->inv_idx.data, (int64_t)B * NH_INV_FLAT, 0);
    nh_fxp_to_precision_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->dTinv.data, (long long*)a->dTinv_i.data, NH_ITBL * NH_INV_HID);
    puf_mm_tn(&a->dTinv, &a->e_eff, &a->inv1_wgrad, stream);
    cudaMemsetAsync(a->dTtrue_i.data, 0, (size_t)NH_ITBL * NH_INV_HID * sizeof(long long), stream);
    nh_dTinv_scatter_kernel<<<grid_size((int64_t)B * NH_INV_FLAT), BLOCK_SIZE, 0, stream>>>(
        (long long*)a->dTtrue_i.data, a->dv.data, a->invt_idx.data, (int64_t)B * NH_INV_FLAT, 1);
    nh_fxp_to_precision_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->dTtrue.data, (long long*)a->dTtrue_i.data, NH_ITBL * NH_INV_HID);
    puf_mm_tn(&a->dTtrue, &a->e_eff, &a->invt_wgrad, stream);

    // Blstats backward
    nh_slice_kernel<<<grid_size(B * NH_BL_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, B, NH_CONCAT, NH_LOC_HID + NH_GLB_HID, NH_BL_HID);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_BL_HID, NH_BL_HID), BLOCK_SIZE, NH_BL_HID * sizeof(long long), stream>>>(
        a->dv.data, a->bl_out.data, bacc + H + NH_LOC_HID + NH_GLB_HID,
        (int64_t)B * NH_BL_HID, NH_BL_HID);
    Prec blg = {.data = a->dv.data, .shape = {B, NH_BL_HID}};
    puf_mm_tn(&blg, &a->bl_feats, &a->bl_wgrad, stream);

    // Message trigram backward
    cudaMemsetAsync(a->dmsg_acc.data, 0, (size_t)NH_MSG_VOCAB * NH_MSG_HID * sizeof(long long), stream);
    nh_msg_bwd_kernel<<<B, NH_MSG_HID, 0, stream>>>(
        (long long*)a->dmsg_acc.data, grad_concat.data, a->msg_ids.data, B);
    nh_fxp_to_precision_kernel<<<grid_size(NH_MSG_VOCAB * NH_MSG_HID), BLOCK_SIZE, 0, stream>>>(
        a->msg_wgrad.data, (long long*)a->dmsg_acc.data, NH_MSG_VOCAB * NH_MSG_HID);

    // Shared glyph embedding gradients: inv + invtrue + spell + mon + item
    int dE_n = NH_GLYPH_VOCAB * NH_EMBED_DIM;
    puf_mm_nn(&a->dTinv, &ew->inv1_w, &a->embed_wgrad, stream);
    puf_mm_nn(&a->dTtrue, &ew->invt_w, &a->dE_tmp, stream);
    nh_add_inplace_kernel<<<grid_size(dE_n), BLOCK_SIZE, 0, stream>>>(
        a->embed_wgrad.data, a->dE_tmp.data, dE_n);

    // Spell fused entity + pointer keygrad backward
    cudaMemsetAsync(a->dE_i.data, 0, (size_t)NH_GLYPH_VOCAB * NH_EMBED_DIM * sizeof(long long), stream);
    nh_launch_ent_bwd(a, grad_concat, a->spk_keys, a->spell_idx, a->spvmax,
        ew->spm1_w, ew->spm1_b, a->spm1_wgrad, a->spm1_bgrad,
        0.25f, NH_SPELL_SLOTS, -1, NH_SPELL_CONCAT_OFF, B, stream);
    nh_sp2_dk_kernel<<<grid_size(B * NH_SPELL_SLOTS * NH_SPKEY), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, nh_ptr_spkeygrad != NULL ? nh_ptr_spkeygrad->data : NULL,
        a->spk_keys.data, B);
    nh_spkey_dE_kernel<<<grid_size(B * NH_SPELL_SLOTS * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        (long long*)a->dE_i.data, a->dv.data, ew->spk_w.data, a->spell_idx.data, B);
    Prec dk = {.data = a->dv.data, .shape = {B * NH_SPELL_SLOTS, NH_SPKEY}};
    Prec spell = {.data = a->spk_in.data, .shape = {B * NH_SPELL_SLOTS, NH_SPIN}};
    puf_mm_tn(&dk, &spell, &a->spk_wgrad, stream);
    nh_fxp_to_precision_kernel<<<grid_size(dE_n), BLOCK_SIZE, 0, stream>>>(
        a->dE_tmp.data, (long long*)a->dE_i.data, dE_n);
    nh_add_inplace_kernel<<<grid_size(dE_n), BLOCK_SIZE, 0, stream>>>(
        a->embed_wgrad.data, a->dE_tmp.data, dE_n);

    // Monster fused entity backward
    nh_launch_ent_bwd(a, grad_concat, a->mrp, a->lm_gid, a->mvmaxm,
        ew->mm1_w, ew->mm1_b, a->mm1_wgrad, a->mm1_bgrad,
        0.25f, NH_LABK, -1, NH_MLM_OFF, B, stream);
    nh_min_sgate_bwd_kernel<<<grid_size(B * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, a->lm_tok.data, a->lm_gid.data,
        0, NH_MLM_OFF + 2 * NH_MV, B);
    cudaMemsetAsync(acc, 0, NH_INV_HID * sizeof(long long), stream);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_LABK * NH_INV_HID, NH_INV_HID), BLOCK_SIZE, NH_INV_HID * sizeof(long long), stream>>>(
        a->dv.data, a->mrp.data, acc, (int64_t)B * NH_LABK * NH_INV_HID, NH_INV_HID);
    nh_fxp_to_precision_kernel<<<grid_size(NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->mr_bgrad.data, acc, NH_INV_HID);
    Prec mtok = {.data = a->lm_tok.data, .shape = {B * NH_LABK, NH_LAB_IN}};
    Prec dmr = {.data = a->dv.data, .shape = {B * NH_LABK, NH_INV_HID}};
    puf_mm_tn(&dmr, &mtok, &a->mr_wgrad, stream);
    puf_mm_nn(&dmr, &ew->mr_w, &mtok, stream);

    // Item fused entity backward
    nh_launch_ent_bwd(a, grad_concat, a->irp, a->li_gid, a->mvmaxi,
        ew->im1_w, ew->im1_b, a->im1_wgrad, a->im1_bgrad,
        0.25f, NH_LABK, -1, NH_MLI_OFF, B, stream);
    nh_min_sgate_bwd_kernel<<<grid_size(B * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, a->li_tok.data, a->li_gid.data,
        1, NH_MLI_OFF + 2 * NH_MV, B);
    cudaMemsetAsync(acc, 0, NH_INV_HID * sizeof(long long), stream);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_LABK * NH_INV_HID, NH_INV_HID), BLOCK_SIZE, NH_INV_HID * sizeof(long long), stream>>>(
        a->dv.data, a->irp.data, acc, (int64_t)B * NH_LABK * NH_INV_HID, NH_INV_HID);
    nh_fxp_to_precision_kernel<<<grid_size(NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->ir_bgrad.data, acc, NH_INV_HID);
    Prec itok = {.data = a->li_tok.data, .shape = {B * NH_LABK, NH_LAB_IN}};
    Prec dir = {.data = a->dv.data, .shape = {B * NH_LABK, NH_INV_HID}};
    puf_mm_tn(&dir, &itok, &a->ir_wgrad, stream);
    puf_mm_nn(&dir, &ew->ir_w, &itok, stream);

    cudaMemsetAsync(a->dE_i.data, 0, (size_t)NH_GLYPH_VOCAB * NH_EMBED_DIM * sizeof(long long), stream);
    nh_lab_dE_scatter_kernel<<<grid_size(B * NH_LABK * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        (long long*)a->dE_i.data, a->lm_tok.data, a->lm_gid.data, B);
    nh_lab_dE_scatter_kernel<<<grid_size(B * NH_LABK * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        (long long*)a->dE_i.data, a->li_tok.data, a->li_gid.data, B);
    nh_fxp_to_precision_kernel<<<grid_size(dE_n), BLOCK_SIZE, 0, stream>>>(
        a->dE_tmp.data, (long long*)a->dE_i.data, dE_n);
    nh_add_inplace_kernel<<<grid_size(dE_n), BLOCK_SIZE, 0, stream>>>(
        a->embed_wgrad.data, a->dE_tmp.data, dE_n);

    nh_ekind_grad_kernel<<<grid_size(NH_NKIND * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        a->ekind_wgrad.data, a->embed_wgrad.data);
    nh_esub_grad_kernel<<<grid_size(NH_NSUB * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        a->esub_wgrad.data, a->embed_wgrad.data);

    nh_bias_flush_kernel<<<grid_size(nbias), BLOCK_SIZE, 0, stream>>>(
        bacc, a->proj_bgrad.data, H, a->loc2_bgrad.data, NH_LOC_HID,
        a->terr2_bgrad.data, NH_GLB_HID, a->bl_bgrad.data, NH_BL_HID,
        a->inv1_bgrad.data, NH_INV_HID);
}

static void nethack_encoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    puf_normal_init(&ew->embed_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->ekind_w.data, 0, numel(ew->ekind_w.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->esub_w.data, 0, numel(ew->esub_w.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->loc_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->loc_b.data, 0, numel(ew->loc_b.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->loc2_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->loc2_b.data, 0, numel(ew->loc2_b.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->terr1_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->terr1_b.data, 0, numel(ew->terr1_b.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->terr2_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->terr2_b.data, 0, numel(ew->terr2_b.shape) * sizeof(precision_t), stream);
    puf_normal_init(&ew->locc_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->inv1_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->inv1_b.data, 0, numel(ew->inv1_b.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->inv1s_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->invt_w.data, 0, numel(ew->invt_w.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->bl_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->bl_b.data, 0, numel(ew->bl_b.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->proj_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->proj_b.data, 0, numel(ew->proj_b.shape) * sizeof(precision_t), stream);
    puf_normal_init(&ew->msg_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->spk_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->spm1_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->spm1_b.data, 0, numel(ew->spm1_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->ide_role_w.data, 0, numel(ew->ide_role_w.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->ide_race_w.data, 0, numel(ew->ide_race_w.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->ide_gend_w.data, 0, numel(ew->ide_gend_w.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->ide_algn_w.data, 0, numel(ew->ide_algn_w.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->mv1_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->mr_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->mm1_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->ir_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->im1_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->mv1_b.data, 0, numel(ew->mv1_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->mr_b.data, 0, numel(ew->mr_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->mm1_b.data, 0, numel(ew->mm1_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->ir_b.data, 0, numel(ew->ir_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->im1_b.data, 0, numel(ew->im1_b.shape) * sizeof(precision_t), stream);
}

// Param and grad registration orders must match pairwise (muon walks both flat).
static void nethack_encoder_reg_params(void* w, Allocator* alloc) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    ew->embed_w = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    ew->ekind_w = {.shape = {NH_NKIND, NH_EMBED_DIM}};
    ew->esub_w = {.shape = {NH_NSUB, NH_EMBED_DIM}};
    ew->loc_w = {.shape = {NH_LOC_H1, NH_LOC_IN}};
    ew->loc_b = {.shape = {NH_LOC_H1}};
    ew->loc2_w = {.shape = {NH_LOC_HID, NH_LOC_H1}};
    ew->loc2_b = {.shape = {NH_LOC_HID}};
    ew->terr1_w = {.shape = {NH_TERR_H1, NH_TERRF}};
    ew->terr1_b = {.shape = {NH_TERR_H1}};
    ew->terr2_w = {.shape = {NH_GLB_HID, NH_TERR_H1}};
    ew->terr2_b = {.shape = {NH_GLB_HID}};
    ew->locc_w = {.shape = {NH_LOCC_CLASSES, NH_LOCC_DIM}};
    ew->inv1_w = {.shape = {NH_INV_HID, NH_EMBED_DIM}};
    ew->inv1_b = {.shape = {NH_INV_HID}};
    ew->inv1s_w = {.shape = {NH_INV_HID, NH_SFEAT}};
    ew->invt_w = {.shape = {NH_INV_HID, NH_EMBED_DIM}};
    ew->bl_w = {.shape = {NH_BL_HID, NH_BL_FEAT}};
    ew->bl_b = {.shape = {NH_BL_HID}};
    ew->proj_w = {.shape = {ew->hidden, NH_CONCAT}};
    ew->proj_b = {.shape = {ew->hidden}};
    ew->msg_w = {.shape = {NH_MSG_VOCAB, NH_MSG_HID}};
    ew->spk_w = {.shape = {NH_SPKEY, NH_SPIN}};
    ew->spm1_w = {.shape = {NH_SPM, NH_SPKEY}};
    ew->spm1_b = {.shape = {NH_SPM}};
    ew->ide_role_w = {.shape = {13, NH_IDE_ROLE}};
    ew->ide_race_w = {.shape = {5, NH_IDE_RACE}};
    ew->ide_gend_w = {.shape = {2, NH_IDE_GEND}};
    ew->ide_algn_w = {.shape = {3, NH_IDE_ALGN}};
    ew->mv1_w = {.shape = {NH_MV, NH_INV_HID}}; ew->mv1_b = {.shape = {NH_MV}};
    ew->mr_w = {.shape = {NH_INV_HID, NH_LAB_IN}}; ew->mr_b = {.shape = {NH_INV_HID}};
    ew->mm1_w = {.shape = {NH_MV, NH_INV_HID}}; ew->mm1_b = {.shape = {NH_MV}};
    ew->ir_w = {.shape = {NH_INV_HID, NH_LAB_IN}}; ew->ir_b = {.shape = {NH_INV_HID}};
    ew->im1_w = {.shape = {NH_MV, NH_INV_HID}}; ew->im1_b = {.shape = {NH_MV}};
    alloc_register(alloc, &ew->embed_w);
    alloc_register(alloc, &ew->ekind_w);
    alloc_register(alloc, &ew->esub_w);
    alloc_register(alloc, &ew->loc_w);
    alloc_register(alloc, &ew->loc2_w);
    alloc_register(alloc, &ew->terr1_w);
    alloc_register(alloc, &ew->terr2_w);
    alloc_register(alloc, &ew->locc_w);
    alloc_register(alloc, &ew->inv1_w);
    alloc_register(alloc, &ew->invt_w);
    alloc_register(alloc, &ew->inv1s_w);
    alloc_register(alloc, &ew->bl_w);
    alloc_register(alloc, &ew->proj_w);
    alloc_register(alloc, &ew->msg_w);
    alloc_register(alloc, &ew->spk_w);
    alloc_register(alloc, &ew->ide_role_w);
    alloc_register(alloc, &ew->ide_race_w);
    alloc_register(alloc, &ew->ide_gend_w);
    alloc_register(alloc, &ew->ide_algn_w);
    alloc_register(alloc, &ew->mr_w);
    alloc_register(alloc, &ew->ir_w);
    alloc_register(alloc, &ew->spm1_w);
    alloc_register(alloc, &ew->mv1_w);
    alloc_register(alloc, &ew->mm1_w);
    alloc_register(alloc, &ew->im1_w);
    alloc_register(alloc, &ew->loc_b);
    alloc_register(alloc, &ew->loc2_b);
    alloc_register(alloc, &ew->terr1_b);
    alloc_register(alloc, &ew->terr2_b);
    alloc_register(alloc, &ew->inv1_b);
    alloc_register(alloc, &ew->bl_b);
    alloc_register(alloc, &ew->proj_b);
    alloc_register(alloc, &ew->mr_b);
    alloc_register(alloc, &ew->ir_b);
    alloc_register(alloc, &ew->spm1_b);
    alloc_register(alloc, &ew->mv1_b);
    alloc_register(alloc, &ew->mm1_b);
    alloc_register(alloc, &ew->im1_b);
}

static void nethack_encoder_reg_train(void* w, void* activations, Allocator* acts, Allocator* grads, int B_TT) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    NethackEncoderActivations* a = (NethackEncoderActivations*)activations;
    *a = {};

    a->crop_cls = {.shape = {B_TT, NH_CGRID}};
    a->e_eff = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    a->x_local = {.shape = {B_TT, NH_LOC_IN}};
    a->terr_tf = {.shape = {B_TT, NH_TERRF}};
    a->terr_h = {.shape = {B_TT, NH_TERR_H1}};
    a->locc_acc = {.shape = {NH_LOCC_CLASSES * NH_LOCC_DIM}};
    a->inv_idx = {.shape = {B_TT, NH_INV}};
    a->invt_idx = {.shape = {B_TT, NH_INV}};
    a->spell_idx = {.shape = {B_TT, NH_SPELL_SLOTS}};
    a->inv_sfeat = {.shape = {B_TT, NH_INV * NH_SFEAT}};
    a->inv_T = {.shape = {NH_ITBL, NH_INV_HID}};
    a->invt_T = {.shape = {NH_ITBL, NH_INV_HID}};
    a->inv_out = {.shape = {B_TT, NH_INV_FLAT}};
    a->loc_h1 = {.shape = {B_TT, NH_LOC_H1}};
    a->loc_out = {.shape = {B_TT, NH_LOC_HID}};
    a->glb_out = {.shape = {B_TT, NH_GLB_HID}};
    a->bl_feats = {.shape = {B_TT, NH_BL_FEAT}};
    a->bl_out = {.shape = {B_TT, NH_BL_HID}};
    a->msg_ids = {.shape = {B_TT, NH_MSG_LEN}};
    a->msg_out = {.shape = {B_TT, NH_MSG_HID}};
    a->spk_in = {.shape = {B_TT, NH_SPELL_SLOTS * NH_SPIN}};
    a->spk_keys = {.shape = {B_TT, NH_SPELL_SLOTS * NH_SPKEY}};
    a->spvmax = {.shape = {B_TT, NH_SPM}};
    a->mvmax = {.shape = {B_TT, NH_MV}};
    a->mvmaxm = {.shape = {B_TT, NH_MV}};
    a->mvmaxi = {.shape = {B_TT, NH_MV}};
    a->ent_part_dw = {.shape = {NH_ENT_PARTS, NH_MV * NH_INV_HID}};
    a->ent_part_db = {.shape = {NH_ENT_PARTS, NH_MV}};
    a->ide_idx = {.shape = {B_TT, 4}};
    a->lm_tok = {.shape = {B_TT, NH_LABK * NH_LAB_IN}};
    a->lm_gid = {.shape = {B_TT, NH_LABK}};
    a->li_tok = {.shape = {B_TT, NH_LABK * NH_LAB_IN}};
    a->li_gid = {.shape = {B_TT, NH_LABK}};
    a->mrp = {.shape = {B_TT, NH_LABK * NH_INV_HID}};
    a->irp = {.shape = {B_TT, NH_LABK * NH_INV_HID}};
    a->concat = {.shape = {B_TT, NH_CONCAT}};
    a->out = {.shape = {B_TT, ew->hidden}};
    a->dv = {.shape = {B_TT, NH_INV * NH_INV_HID}};
    a->dh = {.shape = {B_TT, max(NH_LOC_H1, NH_TERR_H1)}};
    a->bias_scratch = {.shape = {max(NH_LOC_H1, NH_TERR_H1)}};
    a->dTinv = {.shape = {NH_ITBL, NH_INV_HID}};
    a->dTinv_i = {.shape = {NH_ITBL, NH_INV_HID}};
    a->dTtrue = {.shape = {NH_ITBL, NH_INV_HID}};
    a->dTtrue_i = {.shape = {NH_ITBL, NH_INV_HID}};
    a->dE_tmp = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    a->dE_i = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    a->dmsg_acc = {.shape = {NH_MSG_VOCAB * NH_MSG_HID}};
    a->bias_acc = {.shape = {
        ew->hidden + NH_LOC_HID + NH_GLB_HID + NH_BL_HID + NH_INV_HID}};

    alloc_register(acts, &a->crop_cls);
    alloc_register(acts, &a->e_eff);
    alloc_register(acts, &a->x_local);
    alloc_register(acts, &a->terr_tf);     alloc_register(acts, &a->terr_h);
    alloc_register(acts, &a->locc_acc);
    alloc_register(acts, &a->inv_idx);     alloc_register(acts, &a->invt_idx);
    alloc_register(acts, &a->spell_idx);
    alloc_register(acts, &a->spk_in);      alloc_register(acts, &a->spk_keys);
    alloc_register(acts, &a->spvmax);      alloc_register(acts, &a->mvmax);
    alloc_register(acts, &a->mvmaxm);      alloc_register(acts, &a->mvmaxi);
    alloc_register(acts, &a->ent_part_dw); alloc_register(acts, &a->ent_part_db);
    alloc_register(acts, &a->ide_idx);
    alloc_register(acts, &a->inv_sfeat);
    alloc_register(acts, &a->inv_T);       alloc_register(acts, &a->invt_T);
    alloc_register(acts, &a->inv_out);
    alloc_register(acts, &a->loc_h1);      alloc_register(acts, &a->loc_out);
    alloc_register(acts, &a->glb_out);
    alloc_register(acts, &a->bl_feats);    alloc_register(acts, &a->bl_out);
    alloc_register(acts, &a->msg_ids);     alloc_register(acts, &a->msg_out);
    alloc_register(acts, &a->lm_tok);      alloc_register(acts, &a->lm_gid);
    alloc_register(acts, &a->li_tok);      alloc_register(acts, &a->li_gid);
    alloc_register(acts, &a->mrp);         alloc_register(acts, &a->irp);
    alloc_register(acts, &a->concat);      alloc_register(acts, &a->out);
    alloc_register(acts, &a->dv);          alloc_register(acts, &a->dh);
    alloc_register(acts, &a->dTinv);       alloc_register(acts, &a->dTinv_i);
    alloc_register(acts, &a->dTtrue);      alloc_register(acts, &a->dTtrue_i);
    alloc_register(acts, &a->dE_tmp);      alloc_register(acts, &a->dE_i);
    alloc_register(acts, &a->bias_scratch);
    alloc_register(acts, &a->dmsg_acc);    alloc_register(acts, &a->bias_acc);

    a->embed_wgrad = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    a->ekind_wgrad = {.shape = {NH_NKIND, NH_EMBED_DIM}};
    a->esub_wgrad = {.shape = {NH_NSUB, NH_EMBED_DIM}};
    a->loc_wgrad = {.shape = {NH_LOC_H1, NH_LOC_IN}};
    a->loc_bgrad = {.shape = {NH_LOC_H1}};
    a->loc2_wgrad = {.shape = {NH_LOC_HID, NH_LOC_H1}};
    a->loc2_bgrad = {.shape = {NH_LOC_HID}};
    a->terr1_wgrad = {.shape = {NH_TERR_H1, NH_TERRF}};
    a->terr1_bgrad = {.shape = {NH_TERR_H1}};
    a->terr2_wgrad = {.shape = {NH_GLB_HID, NH_TERR_H1}};
    a->terr2_bgrad = {.shape = {NH_GLB_HID}};
    a->locc_wgrad = {.shape = {NH_LOCC_CLASSES, NH_LOCC_DIM}};
    a->inv1_wgrad = {.shape = {NH_INV_HID, NH_EMBED_DIM}};
    a->inv1_bgrad = {.shape = {NH_INV_HID}};
    a->inv1s_wgrad = {.shape = {NH_INV_HID, NH_SFEAT}};
    a->invt_wgrad = {.shape = {NH_INV_HID, NH_EMBED_DIM}};
    a->bl_wgrad = {.shape = {NH_BL_HID, NH_BL_FEAT}};
    a->bl_bgrad = {.shape = {NH_BL_HID}};
    a->proj_wgrad = {.shape = {ew->hidden, NH_CONCAT}};
    a->proj_bgrad = {.shape = {ew->hidden}};
    a->msg_wgrad = {.shape = {NH_MSG_VOCAB, NH_MSG_HID}};
    a->spk_wgrad = {.shape = {NH_SPKEY, NH_SPIN}};
    a->spm1_wgrad = {.shape = {NH_SPM, NH_SPKEY}};
    a->spm1_bgrad = {.shape = {NH_SPM}};
    a->ide_role_wgrad = {.shape = {13, NH_IDE_ROLE}};
    a->ide_race_wgrad = {.shape = {5, NH_IDE_RACE}};
    a->ide_gend_wgrad = {.shape = {2, NH_IDE_GEND}};
    a->ide_algn_wgrad = {.shape = {3, NH_IDE_ALGN}};
    a->mv1_wgrad = {.shape = {NH_MV, NH_INV_HID}}; a->mv1_bgrad = {.shape = {NH_MV}};
    a->mr_wgrad = {.shape = {NH_INV_HID, NH_LAB_IN}}; a->mr_bgrad = {.shape = {NH_INV_HID}};
    a->mm1_wgrad = {.shape = {NH_MV, NH_INV_HID}}; a->mm1_bgrad = {.shape = {NH_MV}};
    a->ir_wgrad = {.shape = {NH_INV_HID, NH_LAB_IN}}; a->ir_bgrad = {.shape = {NH_INV_HID}};
    a->im1_wgrad = {.shape = {NH_MV, NH_INV_HID}}; a->im1_bgrad = {.shape = {NH_MV}};

    alloc_register(grads, &a->embed_wgrad);
    alloc_register(grads, &a->ekind_wgrad);
    alloc_register(grads, &a->esub_wgrad);
    alloc_register(grads, &a->loc_wgrad);
    alloc_register(grads, &a->loc2_wgrad);
    alloc_register(grads, &a->terr1_wgrad);
    alloc_register(grads, &a->terr2_wgrad);
    alloc_register(grads, &a->locc_wgrad);
    alloc_register(grads, &a->inv1_wgrad);
    alloc_register(grads, &a->invt_wgrad);
    alloc_register(grads, &a->inv1s_wgrad);
    alloc_register(grads, &a->bl_wgrad);
    alloc_register(grads, &a->proj_wgrad);
    alloc_register(grads, &a->msg_wgrad);
    alloc_register(grads, &a->spk_wgrad);
    alloc_register(grads, &a->ide_role_wgrad);
    alloc_register(grads, &a->ide_race_wgrad);
    alloc_register(grads, &a->ide_gend_wgrad);
    alloc_register(grads, &a->ide_algn_wgrad);
    alloc_register(grads, &a->mr_wgrad);
    alloc_register(grads, &a->ir_wgrad);
    alloc_register(grads, &a->spm1_wgrad);
    alloc_register(grads, &a->mv1_wgrad);
    alloc_register(grads, &a->mm1_wgrad);
    alloc_register(grads, &a->im1_wgrad);
    alloc_register(grads, &a->loc_bgrad);
    alloc_register(grads, &a->loc2_bgrad);
    alloc_register(grads, &a->terr1_bgrad);
    alloc_register(grads, &a->terr2_bgrad);
    alloc_register(grads, &a->inv1_bgrad);
    alloc_register(grads, &a->bl_bgrad);
    alloc_register(grads, &a->proj_bgrad);
    alloc_register(grads, &a->mr_bgrad);
    alloc_register(grads, &a->ir_bgrad);
    alloc_register(grads, &a->spm1_bgrad);
    alloc_register(grads, &a->mv1_bgrad);
    alloc_register(grads, &a->mm1_bgrad);
    alloc_register(grads, &a->im1_bgrad);
    nh_enc_last = a;
}

static void nethack_encoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    NethackEncoderActivations* a = (NethackEncoderActivations*)activations;
    *a = {};

    a->crop_cls = {.shape = {B, NH_CGRID}};
    a->e_eff = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    a->x_local = {.shape = {B, NH_LOC_IN}};
    a->terr_tf = {.shape = {B, NH_TERRF}};
    a->terr_h = {.shape = {B, NH_TERR_H1}};
    a->inv_idx = {.shape = {B, NH_INV}};
    a->invt_idx = {.shape = {B, NH_INV}};
    a->spell_idx = {.shape = {B, NH_SPELL_SLOTS}};
    a->inv_sfeat = {.shape = {B, NH_INV * NH_SFEAT}};
    a->inv_T = {.shape = {NH_ITBL, NH_INV_HID}};
    a->invt_T = {.shape = {NH_ITBL, NH_INV_HID}};
    a->inv_out = {.shape = {B, NH_INV_FLAT}};
    a->loc_h1 = {.shape = {B, NH_LOC_H1}};
    a->loc_out = {.shape = {B, NH_LOC_HID}};
    a->glb_out = {.shape = {B, NH_GLB_HID}};
    a->bl_feats = {.shape = {B, NH_BL_FEAT}};
    a->bl_out = {.shape = {B, NH_BL_HID}};
    a->msg_ids = {.shape = {B, NH_MSG_LEN}};
    a->msg_out = {.shape = {B, NH_MSG_HID}};
    a->spk_in = {.shape = {B, NH_SPELL_SLOTS * NH_SPIN}};
    a->spk_keys = {.shape = {B, NH_SPELL_SLOTS * NH_SPKEY}};
    a->spvmax = {.shape = {B, NH_SPM}};
    a->mvmax = {.shape = {B, NH_MV}};
    a->mvmaxm = {.shape = {B, NH_MV}};
    a->mvmaxi = {.shape = {B, NH_MV}};
    a->ide_idx = {.shape = {B, 4}};
    a->lm_tok = {.shape = {B, NH_LABK * NH_LAB_IN}};
    a->lm_gid = {.shape = {B, NH_LABK}};
    a->li_tok = {.shape = {B, NH_LABK * NH_LAB_IN}};
    a->li_gid = {.shape = {B, NH_LABK}};
    a->mrp = {.shape = {B, NH_LABK * NH_INV_HID}};
    a->irp = {.shape = {B, NH_LABK * NH_INV_HID}};
    a->concat = {.shape = {B, NH_CONCAT}};
    a->out = {.shape = {B, ew->hidden}};

    alloc_register(alloc, &a->crop_cls);
    alloc_register(alloc, &a->e_eff);
    alloc_register(alloc, &a->x_local);
    alloc_register(alloc, &a->terr_tf);   alloc_register(alloc, &a->terr_h);
    alloc_register(alloc, &a->inv_idx);   alloc_register(alloc, &a->invt_idx);
    alloc_register(alloc, &a->spell_idx); alloc_register(alloc, &a->ide_idx);
    alloc_register(alloc, &a->inv_sfeat);
    alloc_register(alloc, &a->inv_T);     alloc_register(alloc, &a->invt_T);
    alloc_register(alloc, &a->inv_out);
    alloc_register(alloc, &a->loc_h1);    alloc_register(alloc, &a->loc_out);
    alloc_register(alloc, &a->glb_out);
    alloc_register(alloc, &a->bl_feats);  alloc_register(alloc, &a->bl_out);
    alloc_register(alloc, &a->msg_ids);   alloc_register(alloc, &a->msg_out);
    alloc_register(alloc, &a->spk_in);    alloc_register(alloc, &a->spk_keys);
    alloc_register(alloc, &a->spvmax);    alloc_register(alloc, &a->mvmax);
    alloc_register(alloc, &a->mvmaxm);    alloc_register(alloc, &a->mvmaxi);
    alloc_register(alloc, &a->lm_tok);    alloc_register(alloc, &a->lm_gid);
    alloc_register(alloc, &a->li_tok);    alloc_register(alloc, &a->li_gid);
    alloc_register(alloc, &a->mrp);       alloc_register(alloc, &a->irp);
    alloc_register(alloc, &a->concat);    alloc_register(alloc, &a->out);
    nh_enc_last = a;
}

static void* nethack_encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    return nethack_encoder_create(e->in_dim, e->out_dim);
}

static void create_nethack_encoder(Encoder* enc) {
    *enc = Encoder{
        .forward = nethack_encoder_forward,
        .backward = nethack_encoder_backward,
        .init_weights = nethack_encoder_init_weights,
        .reg_params = nethack_encoder_reg_params,
        .reg_train = nethack_encoder_reg_train,
        .reg_rollout = nethack_encoder_reg_rollout,
        .create_weights = nethack_encoder_create_weights,
        .in_dim = enc->in_dim, .out_dim = enc->out_dim,
        .activation_size = sizeof(NethackEncoderActivations),
    };
}

// Pointer decoder (unchanged interface: 12 inventory slot heads + 1 spell head)
static const int NH_DIRS = 8;
static const int NH_DIRHEADS = 6;
static const int NH_HEADS = 12;
static const int NH_SLOT_OD = NH_HEADS * NH_INV; // 660
static const int NH_DEC_OD = NH_ACTIONS + NH_SLOT_OD + NH_DIRHEADS * NH_DIRS
                                + NH_SPELL_SLOTS; // 742
static const int NH_DEC_LIN = NH_ACTIONS + NH_DIRHEADS * NH_DIRS + 1;
static const int NH_DEC_PAD = (NH_DEC_LIN + 7) / 8 * 8;
static const int NH_QHEADS = NH_HEADS + 1;
static const int NH_QDIM = NH_QHEADS * NH_INV_HID;
static const int NH_SPELL_BASE = NH_ACTIONS + NH_SLOT_OD + NH_DIRHEADS * NH_DIRS;
static const int NH_TAU_PAD = 16;

struct NethackDecoderWeights {
    Prec weight_unused, logstd;
    int hidden_dim, output_dim;
    bool continuous;
    Prec lin_w, q_w, k_w, tau;
};

struct NethackDecoderActivations {
    NethackEncoderActivations* enc;
    Prec out, tmp, q;
    Prec saved_input, grad_input, grad_input2;
    Prec grad_out, dtmp, dq;
    Prec keygrad, kmat, qn, slot_logits, dkmat, spdk;
    Long tau_acc;
    Prec lin_wgrad, q_wgrad, k_wgrad, tau_grad;
};

__global__ void nh_dec_assemble_kernel(precision_t* __restrict__ out,
    const precision_t* __restrict__ tmp, const precision_t* __restrict__ slot_logits,
    const precision_t* __restrict__ q, const precision_t* __restrict__ spkeys, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int od1 = NH_DEC_OD + 1;
    if (idx >= B * od1) return;
    int b = idx / od1, c = idx % od1;
    float v;
    if (c < NH_ACTIONS) v = to_float(tmp[(int64_t)b * NH_DEC_PAD + c]);
    else if (c < NH_ACTIONS + NH_SLOT_OD)
        v = to_float(slot_logits[(int64_t)b * NH_SLOT_OD + (c - NH_ACTIONS)]);
    else if (c < NH_SPELL_BASE)
        v = to_float(tmp[(int64_t)b * NH_DEC_PAD + NH_ACTIONS + (c - NH_ACTIONS - NH_SLOT_OD)]);
    else if (c < NH_SPELL_BASE + NH_SPELL_SLOTS) {
        int s = c - NH_SPELL_BASE;
        const precision_t* qs = q + ((int64_t)b * NH_QHEADS + NH_HEADS) * NH_INV_HID;
        const precision_t* ks = spkeys + ((int64_t)b * NH_SPELL_SLOTS + s) * NH_SPKEY;
        float dot = 0.0f;
        for (int k = 0; k < NH_SPKEY; k++) dot += to_float(qs[k]) * to_float(ks[k]);
        v = dot * 0.25f;
    } else {
        v = to_float(tmp[(int64_t)b * NH_DEC_PAD + NH_DEC_LIN - 1]);
    }
    out[idx] = from_float(v);
}

__global__ void nh_ptr_rownorm_kernel(precision_t* __restrict__ n,
    const precision_t* __restrict__ rows, int total) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= total) return;
    float acc = 0.0f;
    for (int k = 0; k < NH_INV_HID; k++) {
        float v = to_float(rows[(int64_t)r * NH_INV_HID + k]);
        acc += v * v;
    }
    n[r] = from_float(sqrtf(acc) + 1e-6f);
}

__global__ void nh_ptr3_cos_kernel(precision_t* __restrict__ slot_logits,
    const precision_t* __restrict__ q, const precision_t* __restrict__ qn,
    const precision_t* __restrict__ kmat,
    const precision_t* __restrict__ tau, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH_SLOT_OD) return;
    int b = idx / NH_SLOT_OD, hi = idx % NH_SLOT_OD;
    int h = hi / NH_INV, i = hi % NH_INV;
    const precision_t* qb = q + ((int64_t)b * NH_QHEADS + h) * NH_INV_HID;
    const precision_t* ki = kmat + ((int64_t)b * NH_INV + i) * NH_INV_HID;
    float dot = 0.0f;
    for (int k = 0; k < NH_INV_HID; k++) dot += to_float(qb[k]) * to_float(ki[k]);
    slot_logits[idx] = from_float(expf(to_float(tau[h])) * dot /
        to_float(qn[(int64_t)b * NH_QHEADS + h]));
}

__global__ void nh_dec_dtmp_kernel(precision_t* __restrict__ dtmp,
    const precision_t* __restrict__ g, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH_DEC_PAD) return;
    int b = idx / NH_DEC_PAD, c = idx % NH_DEC_PAD;
    if (c >= NH_DEC_LIN) { dtmp[idx] = from_float(0.0f); return; }
    int src = c < NH_ACTIONS ? c
            : c < NH_DEC_LIN - 1 ? NH_ACTIONS + NH_SLOT_OD + (c - NH_ACTIONS)
            : NH_DEC_OD;
    dtmp[idx] = g[(int64_t)b * (NH_DEC_OD + 1) + src];
}

__global__ void nh_ptr3_dq_kernel(precision_t* __restrict__ dq,
    long long* __restrict__ tau_acc, const precision_t* __restrict__ g,
    const precision_t* __restrict__ out, const precision_t* __restrict__ q,
    const precision_t* __restrict__ qn, const precision_t* __restrict__ kmat,
    const precision_t* __restrict__ tau, int B) {
    int bh = blockIdx.x * blockDim.x + threadIdx.x;
    if (bh >= B * NH_HEADS) return;
    int b = bh / NH_HEADS, h = bh % NH_HEADS;
    int64_t qrow = (int64_t)b * NH_QHEADS + h;
    float tauv = expf(to_float(tau[h]));
    float qnv = to_float(qn[qrow]);
    float vhat[NH_INV_HID], dv[NH_INV_HID];
    for (int k = 0; k < NH_INV_HID; k++) {
        vhat[k] = to_float(q[qrow * NH_INV_HID + k]) / qnv;
        dv[k] = 0.0f;
    }
    float dtau = 0.0f;
    const int64_t gbase = (int64_t)b * (NH_DEC_OD + 1) + NH_ACTIONS + h * NH_INV;
    for (int i = 0; i < NH_INV; i++) {
        float gi = to_float(g[gbase + i]);
        if (gi == 0.0f) continue;
        float cosv = to_float(out[gbase + i]) / tauv;
        dtau += gi * cosv;
        const precision_t* ki = kmat + ((int64_t)b * NH_INV + i) * NH_INV_HID;
        for (int k = 0; k < NH_INV_HID; k++) dv[k] += tauv * gi * to_float(ki[k]);
    }
    float vdv = 0.0f;
    for (int k = 0; k < NH_INV_HID; k++) vdv += vhat[k] * dv[k];
    for (int k = 0; k < NH_INV_HID; k++)
        dq[qrow * NH_INV_HID + k] = from_float((dv[k] - vhat[k] * vdv) / qnv);
    if (dtau != 0.0f) nh_fxp_atomic_add(&tau_acc[h], dtau * tauv);
}

__global__ void nh_spq_bwd_kernel(precision_t* __restrict__ dq,
    precision_t* __restrict__ spdk, const precision_t* __restrict__ g,
    const precision_t* __restrict__ q, const precision_t* __restrict__ spkeys, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_SPKEY) return;
    int b = t / NH_SPKEY, k = t % NH_SPKEY;
    int64_t qrow = ((int64_t)b * NH_QHEADS + NH_HEADS) * NH_INV_HID;
    float qk = to_float(q[qrow + k]);
    float dqk = 0.0f;
    for (int s = 0; s < NH_SPELL_SLOTS; s++) {
        float gs = to_float(g[(int64_t)b * (NH_DEC_OD + 1) + NH_SPELL_BASE + s]);
        dqk += 0.25f * gs * to_float(spkeys[((int64_t)b * NH_SPELL_SLOTS + s) * NH_SPKEY + k]);
        spdk[((int64_t)b * NH_SPELL_SLOTS + s) * NH_SPKEY + k] = from_float(0.25f * gs * qk);
    }
    dq[qrow + k] = from_float(dqk);
}

__global__ void nh_ptr3_dkmat_kernel(precision_t* __restrict__ dkmat,
    const precision_t* __restrict__ g, const precision_t* __restrict__ q,
    const precision_t* __restrict__ qn, const precision_t* __restrict__ tau, int B) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)B * NH_INV_FLAT) return;
    int64_t bi = idx / NH_INV_HID;
    int64_t b = bi / NH_INV;
    int i = (int)(bi % NH_INV);
    int k = (int)(idx % NH_INV_HID);
    float acc = 0.0f;
    for (int h = 0; h < NH_HEADS; h++) {
        int64_t gi_idx = b * (NH_DEC_OD + 1) + NH_ACTIONS + h * NH_INV + i;
        float gi = to_float(g[gi_idx]);
        if (gi == 0.0f) continue;
        float tauv = expf(to_float(tau[h]));
        float vk = to_float(q[((int64_t)b * NH_QHEADS + h) * NH_INV_HID + k])
                 / to_float(qn[(int64_t)b * NH_QHEADS + h]);
        acc += tauv * gi * vk;
    }
    dkmat[idx] = from_float(acc);
}

static Prec nethack_decoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    NethackDecoderWeights* dw = (NethackDecoderWeights*)w;
    NethackDecoderActivations* a = (NethackDecoderActivations*)activations;
    int B = input.shape[0];
    NethackEncoderActivations* ea = a->enc;
    a->saved_input = input;
    puf_mm(&input, &dw->lin_w, &a->tmp, stream);
    puf_mm(&input, &dw->q_w, &a->q, stream);
    Prec sflat = {.data = ea->inv_out.data, .shape = {B * NH_INV, NH_INV_HID}};
    Prec kflat = {.data = a->kmat.data, .shape = {B * NH_INV, NH_INV_HID}};
    puf_mm(&sflat, &dw->k_w, &kflat, stream);
    nh_ptr_rownorm_kernel<<<grid_size(B * NH_QHEADS), BLOCK_SIZE, 0, stream>>>(
        a->qn.data, a->q.data, B * NH_QHEADS);
    nh_ptr3_cos_kernel<<<grid_size(B * NH_SLOT_OD), BLOCK_SIZE, 0, stream>>>(
        a->slot_logits.data, a->q.data, a->qn.data, a->kmat.data, dw->tau.data, B);
    nh_dec_assemble_kernel<<<grid_size(B * (NH_DEC_OD + 1)), BLOCK_SIZE, 0, stream>>>(
        a->out.data, a->tmp.data, a->slot_logits.data, a->q.data, ea->spk_keys.data, B);
    return a->out;
}

static Prec nethack_decoder_backward(void* w, void* activations,
    Float grad_logits, Float grad_logstd, Float grad_value, cudaStream_t stream) {
    NethackDecoderWeights* dw = (NethackDecoderWeights*)w;
    NethackDecoderActivations* a = (NethackDecoderActivations*)activations;
    int B = a->saved_input.shape[0];
    NethackEncoderActivations* ea = a->enc;
    assemble_decoder_grad<<<grid_size(B * (NH_DEC_OD + 1)), BLOCK_SIZE, 0, stream>>>(
        a->grad_out.data, grad_logits.data, grad_value.data, B, NH_DEC_OD, NH_DEC_OD + 1);
    nh_dec_dtmp_kernel<<<grid_size(B * NH_DEC_PAD), BLOCK_SIZE, 0, stream>>>(
        a->dtmp.data, a->grad_out.data, B);
    cudaMemsetAsync(a->tau_acc.data, 0, NH_TAU_PAD * sizeof(long long), stream);
    nh_ptr3_dq_kernel<<<grid_size(B * NH_HEADS), BLOCK_SIZE, 0, stream>>>(
        a->dq.data, (long long*)a->tau_acc.data, a->grad_out.data, a->out.data,
        a->q.data, a->qn.data, a->kmat.data, dw->tau.data, B);
    nh_fxp_to_precision_kernel<<<1, 32, 0, stream>>>(
        a->tau_grad.data, (long long*)a->tau_acc.data, NH_TAU_PAD);
    nh_spq_bwd_kernel<<<grid_size(B * NH_SPKEY), BLOCK_SIZE, 0, stream>>>(
        a->dq.data, a->spdk.data, a->grad_out.data, a->q.data, ea->spk_keys.data, B);
    nh_ptr3_dkmat_kernel<<<grid_size((int64_t)B * NH_INV_FLAT), BLOCK_SIZE, 0, stream>>>(
        a->dkmat.data, a->grad_out.data, a->q.data, a->qn.data, dw->tau.data, B);
    Prec dkflat = {.data = a->dkmat.data, .shape = {B * NH_INV, NH_INV_HID}};
    Prec sflat = {.data = ea->inv_out.data, .shape = {B * NH_INV, NH_INV_HID}};
    Prec kgflat = {.data = a->keygrad.data, .shape = {B * NH_INV, NH_INV_HID}};
    puf_mm_tn(&dkflat, &sflat, &a->k_wgrad, stream);
    puf_mm_nn(&dkflat, &dw->k_w, &kgflat, stream);
    puf_mm_tn(&a->dtmp, &a->saved_input, &a->lin_wgrad, stream);
    puf_mm_tn(&a->dq, &a->saved_input, &a->q_wgrad, stream);
    puf_mm_nn(&a->dtmp, &dw->lin_w, &a->grad_input, stream);
    puf_mm_nn(&a->dq, &dw->q_w, &a->grad_input2, stream);
    nh_add_inplace_kernel<<<grid_size(B * dw->hidden_dim), BLOCK_SIZE, 0, stream>>>(
        a->grad_input.data, a->grad_input2.data, B * dw->hidden_dim);
    return a->grad_input;
}

__global__ void nh_fill_kernel(precision_t* p, float v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = from_float(v);
}

static void nethack_decoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    NethackDecoderWeights* dw = (NethackDecoderWeights*)w;
    puf_kaiming_init(&dw->lin_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&dw->q_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&dw->k_w, 1.0f, (*seed)++, stream);
    nh_fill_kernel<<<1, 32, 0, stream>>>(dw->tau.data, logf(10.0f), NH_TAU_PAD);
}

static void nethack_decoder_reg_params(void* w, Allocator* alloc) {
    NethackDecoderWeights* dw = (NethackDecoderWeights*)w;
    dw->lin_w = {.shape = {NH_DEC_PAD, dw->hidden_dim}};
    dw->q_w = {.shape = {NH_QDIM, dw->hidden_dim}};
    dw->k_w = {.shape = {NH_INV_HID, NH_INV_HID}};
    dw->tau = {.shape = {NH_TAU_PAD}};
    alloc_register(alloc, &dw->lin_w);
    alloc_register(alloc, &dw->q_w);
    alloc_register(alloc, &dw->k_w);
    alloc_register(alloc, &dw->tau);
}

static void nethack_decoder_reg_train(void* w, void* activations, Allocator* acts, Allocator* grads, int B_TT) {
    NethackDecoderWeights* dw = (NethackDecoderWeights*)w;
    NethackDecoderActivations* a = (NethackDecoderActivations*)activations;
    *a = {};
    a->out = {.shape = {B_TT, NH_DEC_OD + 1}};
    a->tmp = {.shape = {B_TT, NH_DEC_PAD}};
    a->q = {.shape = {B_TT, NH_QDIM}};
    a->grad_input = {.shape = {B_TT, dw->hidden_dim}};
    a->grad_input2 = {.shape = {B_TT, dw->hidden_dim}};
    a->grad_out = {.shape = {B_TT, NH_DEC_OD + 1}};
    a->dtmp = {.shape = {B_TT, NH_DEC_PAD}};
    a->dq = {.shape = {B_TT, NH_QDIM}};
    a->keygrad = {.shape = {B_TT, NH_INV_FLAT}};
    a->kmat = {.shape = {B_TT, NH_INV_FLAT}};
    a->qn = {.shape = {B_TT, NH_QHEADS}};
    a->slot_logits = {.shape = {B_TT, NH_SLOT_OD}};
    a->dkmat = {.shape = {B_TT, NH_INV_FLAT}};
    a->spdk = {.shape = {B_TT, NH_SPELL_SLOTS * NH_SPKEY}};
    a->tau_acc = {.shape = {NH_TAU_PAD}};
    a->lin_wgrad = {.shape = {NH_DEC_PAD, dw->hidden_dim}};
    a->q_wgrad = {.shape = {NH_QDIM, dw->hidden_dim}};
    a->k_wgrad = {.shape = {NH_INV_HID, NH_INV_HID}};
    a->tau_grad = {.shape = {NH_TAU_PAD}};
    alloc_register(acts, &a->out);         alloc_register(acts, &a->tmp);
    alloc_register(acts, &a->q);
    alloc_register(acts, &a->grad_input);  alloc_register(acts, &a->grad_input2);
    alloc_register(acts, &a->grad_out);    alloc_register(acts, &a->dtmp);
    alloc_register(acts, &a->dq);          alloc_register(acts, &a->keygrad);
    alloc_register(acts, &a->kmat);
    alloc_register(acts, &a->qn);          alloc_register(acts, &a->slot_logits);
    alloc_register(acts, &a->dkmat);       alloc_register(acts, &a->tau_acc);
    alloc_register(acts, &a->spdk);
    alloc_register(grads, &a->lin_wgrad);  alloc_register(grads, &a->q_wgrad);
    alloc_register(grads, &a->k_wgrad);    alloc_register(grads, &a->tau_grad);
    a->enc = nh_enc_last;
    nh_ptr_keygrad = &a->keygrad;
    nh_ptr_spkeygrad = &a->spdk;
}

static void nethack_decoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    NethackDecoderActivations* a = (NethackDecoderActivations*)activations;
    a->enc = nh_enc_last;
    a->out = {.shape = {B, NH_DEC_OD + 1}};
    a->tmp = {.shape = {B, NH_DEC_PAD}};
    a->q = {.shape = {B, NH_QDIM}};
    a->kmat = {.shape = {B, NH_INV_FLAT}};
    a->qn = {.shape = {B, NH_QHEADS}};
    a->slot_logits = {.shape = {B, NH_SLOT_OD}};
    alloc_register(alloc, &a->out);
    alloc_register(alloc, &a->tmp);
    alloc_register(alloc, &a->q);
    alloc_register(alloc, &a->kmat);
    alloc_register(alloc, &a->qn);
    alloc_register(alloc, &a->slot_logits);
}

static_assert(offsetof(NethackDecoderWeights, logstd) == offsetof(DecoderWeights, logstd),
              "NethackDecoderWeights header must mirror DecoderWeights (logstd)");
static_assert(offsetof(NethackDecoderWeights, continuous) == offsetof(DecoderWeights, continuous),
              "NethackDecoderWeights header must mirror DecoderWeights (continuous)");

static void* nethack_decoder_create_weights(void* self) {
    Decoder* d = (Decoder*)self;
    if (d->output_dim != NH_DEC_OD) {
        fprintf(stderr, "nethack decoder: output_dim %d != expected %d\n",
                d->output_dim, NH_DEC_OD);
        exit(1);
    }
    NethackDecoderWeights* dw = (NethackDecoderWeights*)calloc(1, sizeof(NethackDecoderWeights));
    dw->hidden_dim = d->hidden_dim;
    dw->output_dim = d->output_dim;
    dw->continuous = false;
    return dw;
}

static void create_nethack_decoder(Decoder* dec) {
    *dec = Decoder{
        .forward = nethack_decoder_forward,
        .backward = nethack_decoder_backward,
        .init_weights = nethack_decoder_init_weights,
        .reg_params = nethack_decoder_reg_params,
        .reg_train = nethack_decoder_reg_train,
        .reg_rollout = nethack_decoder_reg_rollout,
        .create_weights = nethack_decoder_create_weights,
        .hidden_dim = dec->hidden_dim, .output_dim = dec->output_dim,
        .continuous = dec->continuous,
        .activation_size = (int)sizeof(NethackDecoderActivations),
    };
}

// Frozen 512-dim RND features read directly from compact 2496-byte obs
// (zero full-map scan, zero shared-memory atomics).
#define NH_RND_SIZE 512

__device__ inline unsigned char nh_rnd_u8(const precision_t* p, int idx) {
    return (unsigned char)to_float(p[idx]);
}

__device__ int nh_rnd_stat(const precision_t* bl, int index) {
    int o = 4 * index;
    return (int)(nh_rnd_u8(bl, o) | (nh_rnd_u8(bl, o + 1) << 8)
        | (nh_rnd_u8(bl, o + 2) << 16) | ((unsigned)nh_rnd_u8(bl, o + 3) << 24));
}

__global__ void nh_rnd_features_kernel(float* x, const precision_t* obs, const int* kept) {
    int row = blockIdx.x;
    int i = threadIdx.x;
    const precision_t* src = obs + (long)(kept ? kept[row] : row) * NH_OBS_SIZE;
    const precision_t* bl = src + NETHACK_OFF_BLSTATS;
    const precision_t* crp = src + NETHACK_OFF_CROP;
    float* out = x + (long)row * NH_RND_SIZE;

    // 324 local hashed crop features (objects collapsed to single token)
    for (int j = i; j < 4 * NH_CGRID; j += blockDim.x) {
        int p = j >> 2;
        int g = nh_rnd_u8(crp, 2 * p) | (nh_rnd_u8(crp, 2 * p + 1) << 8);
        if (g >= NETHACK_GLYPH_OBJ_LO && g < NETHACK_GLYPH_OBJ_HI) g = NETHACK_GLYPH_OBJ_LO;
        unsigned h = (4u * (unsigned)g + (unsigned)(j & 3)) ^ 0x9e3779b9u;
        h = (h ^ (h >> 16)) * 0x7feb352du;
        h = (h ^ (h >> 15)) * 0x846ca68bu;
        h ^= h >> 16;
        out[j] = (h >> 8) * (1.0f / 8388608.0f) - 1.0f;
    }

    // 96 absolute map bins + 17 global terrain counts (boulders merged into 14) + 5 item-dist bands
    out += 4 * NH_CGRID;
    float inv_log = 1.0f / logf(1660.0f);
    if (i < 96) {
        out[i] = log1pf((float)nh_rnd_u8(src, NETHACK_OFF_RND_BINS + i)) * inv_log;
    } else if (i < 96 + 17) {
        int tc = i - 96;
        int sum = 0;
        const precision_t* s8 = src + NETHACK_OFF_TERR_SEC8;
        const precision_t* s16 = src + NETHACK_OFF_TERR_SEC16;
        for (int s = 0; s < 8; s++) {
            for (int bd = 0; bd < 3; bd++) sum += nh_rnd_u8(s8, (s * 3 + bd) * NH_TERR_CLASSES + tc);
            int qo = 2 * (s * NH_TERR_CLASSES + tc);
            sum += nh_rnd_u8(s16, qo) | (nh_rnd_u8(s16, qo + 1) << 8);
            if (tc == 14) {
                for (int bd = 0; bd < 3; bd++) sum += nh_rnd_u8(s8, (s * 3 + bd) * NH_TERR_CLASSES + 17);
                int qbo = 2 * (s * NH_TERR_CLASSES + 17);
                sum += nh_rnd_u8(s16, qbo) | (nh_rnd_u8(s16, qbo + 1) << 8);
            }
        }
        out[i] = log1pf((float)sum) * inv_log;
    } else if (i < 118) {
        int k = i - 113;
        int qo = NETHACK_OFF_RND_IDIST + 2 * k;
        out[i] = log1pf((float)(nh_rnd_u8(src, qo) | (nh_rnd_u8(src, qo + 1) << 8))) * inv_log;
    }

    out += 118;
    if (i == 0) {
        int hp = nh_rnd_stat(bl, NLE_BL_HPMAX), pw = nh_rnd_stat(bl, NLE_BL_ENEMAX);
        out[0] = (float)nh_rnd_stat(bl, NLE_BL_HP) / max(1, hp);
        out[1] = (float)nh_rnd_stat(bl, NLE_BL_ENE) / max(1, pw);
        out[2] = nh_rnd_stat(bl, NLE_BL_AC) / 20.0f;
        out[3] = nh_rnd_stat(bl, NLE_BL_DEPTH) / 50.0f;
        out[4] = nh_rnd_stat(bl, NLE_BL_DLEVEL) / 50.0f;
        out[5] = nh_rnd_stat(bl, NLE_BL_XP) / 30.0f;
        out[6] = hp / 200.0f;
        out[7] = pw / 100.0f;
    }
    if (i < 7) out[8 + i] = nh_rnd_stat(bl, NLE_BL_HUNGER) == i;
    if (i < 13) out[15 + i] = (nh_rnd_stat(bl, NLE_BL_CONDITION) >> i) & 1;
    if (i < 8) out[28 + i] = nh_rnd_stat(bl, NLE_BL_DNUM) == i;
    if (i < NH_OCLASSES) out[36 + i] = nh_rnd_stat(src + NETHACK_OFF_EXTRA, 2 + i) / (float)NH_INV;
    if (i < 4) {
        const precision_t* m = src + NH_TOKM_OFF + i * NH_V3_MONF;
        float* mon = out + 54 + 4 * i;
        mon[0] = (signed char)nh_rnd_u8(m, 2) / 78.0f;
        mon[1] = (signed char)nh_rnd_u8(m, 3) / 20.0f;
        unsigned char mf = nh_rnd_u8(m, 4);
        mon[2] = (mf & 1) - ((mf >> 1) & 1);
        mon[3] = nh_rnd_u8(m, 5) / 50.0f;
    }
}
