// NMMO3 Spatial MLP CUDA encoder: 1 CTA per obs -> 2048 features -> puf_mm.
// Included by src/ocean.cu after ocean/nmmo3/nmmo3.cu.

#define N3S_CELLS 165
#define N3S_CENTER 82
#define N3S_RADAR_CATS 12
#define N3S_RADAR_N (N3S_RADAR_CATS * 9)
#define N3S_ENT_MAX 8
#define N3S_TILE_OFF 0
#define N3S_RADAR_OFF (N3S_CELLS * 8)
#define N3S_ENT_OFF (N3S_RADAR_OFF + N3S_RADAR_N * 3)
#define N3S_TAIL_OFF (N3S_ENT_OFF + N3S_ENT_MAX * 24)
#define N3S_WIDTH 2048
#define N3S_EMPTY 0x7fffffff

static_assert(N3S_TILE_OFF == 0 && N3S_RADAR_OFF == 1320
    && N3S_ENT_OFF == 1644 && N3S_TAIL_OFF == 1836
    && N3S_TAIL_OFF + 212 == N3S_WIDTH, "n3s feature layout mismatch");

__device__ int n3s_clamp(int v, int hi) {
    return v < 0 ? 0 : (v > hi ? hi : v);
}

__device__ int n3s_valid_item(int id) {
    return id >= 1 && id <= 84 && (id % 17) != 0;
}

__global__ void n3s_extract_kernel(
        precision_t* __restrict__ features,
        const precision_t* __restrict__ obs, int obs_size) {
    __shared__ int nearest[N3S_RADAR_N];
    __shared__ int records[N3S_ENT_MAX];
    __shared__ int counts[2];
    __shared__ __align__(16) precision_t s_out[N3S_WIDTH];

    int i = threadIdx.x;
    const precision_t* row = obs + (int64_t)blockIdx.x * obs_size;
    precision_t* out = features + (int64_t)blockIdx.x * N3S_WIDTH;

    if (i < N3S_RADAR_N) {
        nearest[i] = N3S_EMPTY;
    }
    if (i < N3S_ENT_MAX) {
        records[i] = N3S_EMPTY;
    }
    if (i < 2) {
        counts[i] = 0;
    }
    if (i < 212) {
        s_out[N3S_TAIL_OFF + i] = from_float(0.0f);
    }
    __syncthreads();

    if (i < N3S_CELLS) {
        const precision_t* cell = row + i * N3_NFEAT;
        int season = n3s_clamp((int)to_float(cell[0]), 3);
        int terr = n3s_clamp((int)to_float(cell[1]), 3);
        int itype = n3s_clamp((int)to_float(cell[2]), 16);
        int itier = n3s_clamp((int)to_float(cell[3]), 4);
        int etype = n3s_clamp((int)to_float(cell[4]), 2);
        int eelem = n3s_clamp((int)to_float(cell[5]), 4);
        int dlvl = n3s_clamp((int)to_float(cell[6]), 4);
        int hpb = n3s_clamp((int)to_float(cell[7]), 4);
        int anim = n3s_clamp((int)to_float(cell[8]), 6);
        int dir = n3s_clamp((int)to_float(cell[9]), 3);

        precision_t* t = s_out + i * 8;
        t[0] = from_float((float)terr / 3.0f);
        t[1] = from_float((float)season / 3.0f);
        t[2] = from_float((float)itype / 16.0f);
        t[3] = from_float(itype > 0 ? (float)(itier + 1) * 0.2f : 0.0f);
        t[4] = from_float(etype == 2 ? 1.0f : (etype == 1 && i != N3S_CENTER ? -1.0f : 0.0f));
        t[5] = from_float(etype > 0 ? (float)(dlvl + 1) * 0.2f : 0.0f);
        t[6] = from_float(etype > 0 ? (float)(hpb + 1) * 0.2f : 0.0f);
        t[7] = from_float(etype > 0 ? (float)(1 + eelem + 5 * dir + 20 * anim) / 140.0f : 0.0f);

        int dx = (i % N3_MAP_W) - 7;
        int dy = (i / N3_MAP_W) - 5;
        int adx = dx < 0 ? -dx : dx;
        int ady = dy < 0 ? -dy : dy;
        int dist = adx + ady;
        int reg = (1 + ((dy > 0) - (dy < 0))) * 3 + 1 + ((dx > 0) - (dx < 0));
        int key = (dist << 16) | (adx << 12) | i;

        if (terr == 3) {
            atomicMin(&nearest[0 * 9 + reg], key);
        }
        if (itype >= 12) {
            atomicMin(&nearest[1 * 9 + reg], key);
        } else if (itype == 11) {
            atomicMin(&nearest[2 * 9 + reg], key);
        } else if (itype >= 1 && itype <= 3) {
            atomicMin(&nearest[3 * 9 + reg], key);
        } else if (itype == 4 || itype == 5) {
            atomicMin(&nearest[4 * 9 + reg], key);
        } else if (itype == 6) {
            atomicMin(&nearest[5 * 9 + reg], key);
        } else if (itype >= 7 && itype <= 10) {
            atomicMin(&nearest[6 * 9 + reg], key);
        }
        if (itype > 0 && itier >= 2) {
            atomicMin(&nearest[7 * 9 + reg], key);
        }
        if (itype > 0) {
            atomicAdd(&counts[1], 1);
        }

        if (etype == 2) {
            atomicAdd(&counts[0], 1);
            atomicMin(&nearest[(dlvl <= 1 ? 8 : 9) * 9 + reg], key);
            if (hpb <= 1) {
                atomicMin(&nearest[10 * 9 + reg], key);
            }
        } else if (etype == 1 && i != N3S_CENTER) {
            atomicMin(&nearest[11 * 9 + reg], key);
        }

        if (etype > 0 && i != N3S_CENTER) {
            int val = key;
            for (int j = 0; j < N3S_ENT_MAX; j++) {
                int old = atomicMin(&records[j], val);
                if (old == N3S_EMPTY) {
                    break;
                }
                val = old > val ? old : val;
            }
        }
    }
    __syncthreads();

    if (i < N3S_RADAR_N) {
        int k = nearest[i];
        int c = k == N3S_EMPTY ? N3S_CENTER : (k & 255);
        precision_t* r = s_out + N3S_RADAR_OFF + 3 * i;
        r[0] = from_float(k != N3S_EMPTY ? 1.0f : 0.0f);
        r[1] = from_float((float)((c % N3_MAP_W) - 7) / 7.0f);
        r[2] = from_float((float)((c / N3_MAP_W) - 5) / 5.0f);
    }

    if (i >= 128 && i < 128 + N3S_ENT_MAX) {
        int e = i - 128;
        int k = records[e];
        precision_t* r = s_out + N3S_ENT_OFF + 24 * e;
        if (k == N3S_EMPTY) {
            for (int m = 0; m < 24; m++) {
                r[m] = from_float(0.0f);
            }
        } else {
            int c = k & 255;
            const precision_t* cell = row + c * N3_NFEAT;
            int etype = n3s_clamp((int)to_float(cell[4]), 2);
            int eelem = n3s_clamp((int)to_float(cell[5]), 4);
            int dlvl = n3s_clamp((int)to_float(cell[6]), 4);
            int hpb = n3s_clamp((int)to_float(cell[7]), 4);
            int anim = n3s_clamp((int)to_float(cell[8]), 6);
            int dir = n3s_clamp((int)to_float(cell[9]), 3);
            int dx = (c % N3_MAP_W) - 7;
            int dy = (c / N3_MAP_W) - 5;
            int adx = dx < 0 ? -dx : dx;
            int ady = dy < 0 ? -dy : dy;
            int dist = adx + ady;

            r[0] = from_float(1.0f);
            r[1] = from_float(etype == 2 ? 1.0f : 0.0f);
            r[2] = from_float(etype == 1 ? 1.0f : 0.0f);
            for (int m = 0; m < 5; m++) {
                r[3 + m] = from_float(m == eelem ? 1.0f : 0.0f);
            }
            r[8] = from_float((float)dx / 7.0f);
            r[9] = from_float((float)dy / 5.0f);
            r[10] = from_float((float)adx / 7.0f);
            r[11] = from_float((float)ady / 5.0f);
            r[12] = from_float((float)dist / 12.0f);
            r[13] = from_float(dist == 1 ? 1.0f : 0.0f);
            r[14] = from_float(adx <= 1 && ady <= 1 && dist > 0 ? 1.0f : 0.0f);
            r[15] = from_float(dist <= 3 ? 1.0f : 0.0f);
            for (int m = 0; m < 5; m++) {
                r[16 + m] = from_float(m == dlvl ? 1.0f : 0.0f);
            }
            r[21] = from_float((float)hpb / 4.0f);
            r[22] = from_float((float)anim / 6.0f);
            r[23] = from_float((float)dir / 3.0f);
        }
    }

    const precision_t* p = row + N3_MAP_SIZE;
    precision_t* tl = s_out + N3S_TAIL_OFF;
    if (i == 160) {
        float cl = to_float(p[1]);
        float pl = to_float(p[7]);
        float ml = cl < pl ? cl : pl;
        int elem = n3s_clamp((int)to_float(p[2]), 4);
        int dir = n3s_clamp((int)to_float(p[3]), 3);
        int anim = n3s_clamp((int)to_float(p[4]), 6);
        int mode = n3s_clamp((int)to_float(p[8]), 4);
        int mtier = n3s_clamp((int)to_float(p[9]), 5);
        int inc = (int)to_float(p[12]);

        tl[0] = from_float(cl / 40.0f);
        tl[1] = from_float(pl / 40.0f);
        tl[2] = from_float(ml / 40.0f);
        tl[3] = from_float((cl - pl) / 40.0f);
        tl[4] = from_float(to_float(p[5]) / 99.0f);
        tl[5] = from_float(to_float(p[11]) / 99.0f);
        tl[6] = from_float((float)n3s_clamp(inc, 5) / 5.0f);
        tl[7] = from_float(inc > 1 ? 1.0f : 0.0f);
        tl[8] = from_float(to_float(p[45]) / 127.0f);
        tl[9] = from_float(to_float(p[46]) / 127.0f);
        tl[10] = from_float((float)n3s_clamp((int)to_float(row[N3S_CENTER * N3_NFEAT + 0]), 3) / 3.0f);
        tl[11] = from_float((float)n3s_clamp((int)to_float(row[N3S_CENTER * N3_NFEAT + 1]), 3) / 3.0f);
        tl[12 + elem] = from_float(1.0f);
        tl[17 + dir] = from_float(1.0f);
        tl[21 + anim] = from_float(1.0f);
        tl[28 + mode] = from_float(1.0f);
        tl[33 + mtier] = from_float(1.0f);
        tl[39] = from_float(to_float(p[10]) / 11.0f);
        tl[40] = from_float(to_float(p[44]));

        int free_slots = 0;
        int has_sw = 0, has_bw = 0, has_tl = 0, has_hb = 0;
        for (int j = 0; j < 12; j++) {
            int id = (int)to_float(p[18 + j]);
            if (id <= 0) {
                free_slots++;
            } else if (n3s_valid_item(id)) {
                int it = id % 17;
                if (it == 4) {
                    has_sw = 1;
                } else if (it == 5) {
                    has_bw = 1;
                } else if (it == 6) {
                    has_tl = 1;
                } else if (it == 11) {
                    has_hb = 1;
                }
            }
        }
        tl[41] = from_float((float)free_slots / 12.0f);
        tl[42] = from_float((float)has_sw);
        tl[43] = from_float((float)has_bw);
        tl[44] = from_float((float)has_tl);
        tl[45] = from_float((float)has_hb);
        tl[46] = from_float(to_float(p[43]));
        tl[47] = from_float(to_float(p[42]) / 10.0f);

        tl[208] = from_float(to_float(p[0]) / 2.0f);
        tl[209] = from_float(to_float(p[6]) / 99.0f);
        float ce = (float)counts[0] / 16.0f;
        float ci = (float)counts[1] / 16.0f;
        tl[210] = from_float(ce > 1.0f ? 1.0f : ce);
        tl[211] = from_float(ci > 1.0f ? 1.0f : ci);
    }

    if (i >= 161 && i < 166) {
        int j = i - 161;
        int id = (int)to_float(p[13 + j]);
        precision_t* eq = tl + 48 + 4 * j;
        if (n3s_valid_item(id)) {
            int tr = (id / 17) + 1;
            int it = id % 17;
            eq[0] = from_float(1.0f);
            eq[1] = from_float((float)tr * 0.2f);
            eq[2] = from_float((float)it / 16.0f);
            eq[3] = from_float(it == 5 ? 1.0f : (it == 6 ? -1.0f : 0.0f));
        }
    }

    if (i >= 166 && i < 178) {
        int j = i - 166;
        int id = (int)to_float(p[18 + j]);
        int is_eq = (int)to_float(p[30 + j]);
        precision_t* inv = tl + 68 + 10 * j;
        if (n3s_valid_item(id)) {
            int tr = (id / 17) + 1;
            int it = id % 17;
            inv[0] = from_float(1.0f);
            inv[1] = from_float(is_eq != 0 ? 1.0f : 0.0f);
            inv[2] = from_float((float)tr * 0.2f);
            inv[3] = from_float(it >= 1 && it <= 3 ? 1.0f : 0.0f);
            inv[4] = from_float(it == 4 ? 1.0f : 0.0f);
            inv[5] = from_float(it == 5 ? 1.0f : 0.0f);
            inv[6] = from_float(it == 6 ? 1.0f : 0.0f);
            inv[7] = from_float(it >= 7 && it <= 10 ? 1.0f : 0.0f);
            inv[8] = from_float(it == 11 ? 1.0f : 0.0f);
            inv[9] = from_float((float)it / 16.0f);
        }
    }

    if (i >= 178 && i < 188) {
        int k = i - 178;
        int rv = (int)to_float(row[N3_MAP_SIZE + N3_PLAYER + k]);
        tl[188 + 2 * k] = from_float(rv == 1 ? 1.0f : 0.0f);
        tl[188 + 2 * k + 1] = from_float(rv == 2 ? 1.0f : 0.0f);
    }
    __syncthreads();

    int vec_elems = (int)(sizeof(uint4) / sizeof(precision_t));
    int vec_count = N3S_WIDTH / vec_elems;
    const uint4* src4 = (const uint4*)s_out;
    uint4* dst4 = (uint4*)out;
    for (int j = i; j < vec_count; j += blockDim.x) {
        dst4[j] = src4[j];
    }
}

static Prec n3s_forward(
        void* w, void* activations, Prec input, cudaStream_t stream) {
    assert(input.shape[1] == N3_MAP_SIZE + N3_PLAYER + N3_REWARD
        && "n3s_forward requires 1707-byte NMMO3 obs (x_window=7, y_window=5)");
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    n3s_extract_kernel<<<input.shape[0], 256, 0, stream>>>(
        a->saved_input.data, input.data, input.shape[1]);
    puf_mm(&a->saved_input, &ew->weight, &a->out, stream);
    return a->out;
}

static void n3s_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    encoder_reg_train(w, activations, acts, grads, B_TT);
    EncoderActivations* a = (EncoderActivations*)activations;
    a->saved_input = {.shape = {B_TT, N3S_WIDTH}};
    alloc_register(acts, &a->saved_input);
}

static void n3s_reg_rollout(
        void* w, void* activations, Allocator* alloc, int B) {
    encoder_reg_rollout(w, activations, alloc, B);
    EncoderActivations* a = (EncoderActivations*)activations;
    a->saved_input = {.shape = {B, N3S_WIDTH}};
    alloc_register(alloc, &a->saved_input);
}

static void* n3s_create_weights(void* self) {
    EncoderWeights* ew = (EncoderWeights*)encoder_create_weights(self);
    ew->in_dim = N3S_WIDTH;
    return ew;
}

static void create_nmmo3_spatial_encoder(Encoder* enc) {
    enc->forward = n3s_forward;
    enc->backward = encoder_backward;
    enc->init_weights = encoder_init_weights;
    enc->reg_params = encoder_reg_params;
    enc->reg_train = n3s_reg_train;
    enc->reg_rollout = n3s_reg_rollout;
    enc->create_weights = n3s_create_weights;
    enc->activation_size = sizeof(EncoderActivations);
}
