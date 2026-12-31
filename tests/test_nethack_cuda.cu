// Precision-aware test harness for NetHack V7-Lean CUDA encoder, decoder, and RND.
// Defaults to FP32 (PRECISION_FLOAT); compile with -DNH_TEST_BF16 on sm_80+ to test
// native BF16 forward, backward, and CUDA Graph replay with float32 Python I/O.
#ifndef NH_TEST_BF16
#define PRECISION_FLOAT
#endif
#include <string>
#include <cstdio>
#include "../src/pufferl.cu"

__global__ void nh_test_f32_to_prec(precision_t* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = from_float(src[i]);
}

__global__ void nh_test_prec_to_f32(float* dst, const precision_t* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = to_float(src[i]);
}

static void copy_f32_to_prec(precision_t* dst, const void* src_f32_dev, int n, cudaStream_t st = 0) {
    if (sizeof(precision_t) == sizeof(float)) {
        cudaMemcpyAsync(dst, src_f32_dev, (size_t)n * sizeof(float), cudaMemcpyDeviceToDevice, st);
    } else {
        nh_test_f32_to_prec<<<grid_size(n), BLOCK_SIZE, 0, st>>>(dst, (const float*)src_f32_dev, n);
    }
}

static void copy_prec_to_f32(void* dst_f32_dev, const precision_t* src, int n, cudaStream_t st = 0) {
    if (sizeof(precision_t) == sizeof(float)) {
        cudaMemcpyAsync(dst_f32_dev, src, (size_t)n * sizeof(float), cudaMemcpyDeviceToDevice, st);
    } else {
        nh_test_prec_to_f32<<<grid_size(n), BLOCK_SIZE, 0, st>>>((float*)dst_f32_dev, src, n);
    }
}

extern "C" {

static Encoder g_enc;
static NethackEncoderWeights* g_w = nullptr;
static NethackEncoderActivations* g_a = nullptr;
static Allocator g_pa = {}, g_aa = {}, g_ga = {};
static Decoder g_dec;
static NethackDecoderWeights* g_dw = nullptr;
static NethackDecoderActivations* g_da = nullptr;
static Allocator g_dpa = {}, g_daa = {}, g_dga = {};
static precision_t* g_obs_p = nullptr;
static precision_t* g_grad_p = nullptr;
static precision_t* g_hid_p = nullptr;
static int g_hidden = 32;

int nh_is_bf16()     { return USE_BF16 ? 1 : 0; }
int nh_obs_size()    { return NH_OBS_SIZE; }
int nh_bl_feat()     { return NH_BL_FEAT; }
int nh_glyph_vocab() { return NH_GLYPH_VOCAB; }
int nh_embed_dim()   { return NH_EMBED_DIM; }
int nh_concat()      { return NH_CONCAT; }
int nh_concat_raw()  { return NH_CONCAT_RAW; }
int nh_grid()        { return NH_MGRID; }
int nh_terrf()       { return NH_TERRF; }
int nh_msg_hid()     { return NH_MSG_HID; }
int nh_dec_od()      { return NH_DEC_OD; }
int nh_dec_pad()     { return NH_DEC_PAD; }
int nh_num_actions() { return NH_ACTIONS; }
int nh_heads()       { return NH_HEADS; }
int nh_inv_n()       { return NH_INV; }
int nh_labk()        { return NH_LABK; }
int nh_mv()          { return NH_MV; }
int nh_spell_slots() { return NH_SPELL_SLOTS; }
int nh_spm()         { return NH_SPM; }
int nh_rnd_size()    { return NH_RND_SIZE; }

void nh_init(int B, int hidden) {
    cublas_init_handle();
    g_hidden = hidden;
    g_enc = {};
    g_enc.in_dim = NH_OBS_SIZE;
    g_enc.out_dim = hidden;
    create_nethack_encoder(&g_enc);
    g_w = (NethackEncoderWeights*)g_enc.create_weights(&g_enc);
    g_pa = {};
    g_enc.reg_params(g_w, &g_pa);
    alloc_create(&g_pa);
    g_a = (NethackEncoderActivations*)calloc(1, sizeof(NethackEncoderActivations));
    g_aa = {}; g_ga = {};
    g_enc.reg_train(g_w, g_a, &g_aa, &g_ga, B);
    alloc_create(&g_aa);
    alloc_create(&g_ga);
    uint64_t seed = 1234;
    g_enc.init_weights(g_w, &seed, 0);

    g_dec = {};
    g_dec.hidden_dim = hidden;
    g_dec.output_dim = NH_DEC_OD;
    create_nethack_decoder(&g_dec);
    g_dw = (NethackDecoderWeights*)g_dec.create_weights(&g_dec);
    g_dpa = {};
    g_dec.reg_params(g_dw, &g_dpa);
    alloc_create(&g_dpa);
    g_da = (NethackDecoderActivations*)calloc(1, g_dec.activation_size);
    g_daa = {}; g_dga = {};
    g_dec.reg_train(g_dw, g_da, &g_daa, &g_dga, B);
    alloc_create(&g_daa);
    alloc_create(&g_dga);
    g_dec.init_weights(g_dw, &seed, 0);
    cudaMemset(g_da->keygrad.data, 0, (size_t)B * NH_INV_FLAT * sizeof(precision_t));
    cudaMemset(g_da->spdk.data, 0, (size_t)B * NH_SPELL_SLOTS * NH_SPKEY * sizeof(precision_t));

    if (g_obs_p) cudaFree(g_obs_p);
    if (g_grad_p) cudaFree(g_grad_p);
    if (g_hid_p) cudaFree(g_hid_p);
    cudaMalloc(&g_obs_p, (size_t)B * NH_OBS_SIZE * sizeof(precision_t));
    cudaMalloc(&g_grad_p, (size_t)B * hidden * sizeof(precision_t));
    cudaMalloc(&g_hid_p, (size_t)B * hidden * sizeof(precision_t));
    cudaDeviceSynchronize();
}

void nh_zero_dec_keygrads(int B) {
    cudaMemset(g_da->keygrad.data, 0, (size_t)B * NH_INV_FLAT * sizeof(precision_t));
    cudaMemset(g_da->spdk.data, 0, (size_t)B * NH_SPELL_SLOTS * NH_SPKEY * sizeof(precision_t));
    cudaDeviceSynchronize();
}

void nh_poison_concat(int B, float val) {
    nh_fill_kernel<<<grid_size(B * NH_CONCAT), BLOCK_SIZE>>>(g_a->concat.data, val, B * NH_CONCAT);
    cudaDeviceSynchronize();
}

void nh_get_invout(void* dst, int B) { copy_prec_to_f32(dst, g_a->inv_out.data, B * NH_INV_FLAT); cudaDeviceSynchronize(); }
void nh_get_sfeat(void* dst, int B) { copy_prec_to_f32(dst, g_a->inv_sfeat.data, B * NH_INV * NH_SFEAT); cudaDeviceSynchronize(); }
void nh_get_spk_keys(void* dst, int B) { copy_prec_to_f32(dst, g_a->spk_keys.data, B * NH_SPELL_SLOTS * NH_SPKEY); cudaDeviceSynchronize(); }
void nh_get_crop_cls(void* dst, int B) { cudaMemcpy(dst, g_a->crop_cls.data, (size_t)B * NH_CGRID, cudaMemcpyDeviceToHost); cudaDeviceSynchronize(); }
void nh_get_terr_tf(void* dst, int B) {
    float* tmp = nullptr; cudaMalloc(&tmp, (size_t)B * NH_TERRF * sizeof(float));
    copy_prec_to_f32(tmp, g_a->terr_tf.data, B * NH_TERRF);
    cudaMemcpy(dst, tmp, (size_t)B * NH_TERRF * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(tmp); cudaDeviceSynchronize();
}
void nh_get_locc_lut(void* dst) { cudaMemcpy(dst, nh_locc_lut_dev, NH_GLYPH_VOCAB, cudaMemcpyDeviceToHost); cudaDeviceSynchronize(); }
void nh_get_haz_lut(void* dst) { cudaMemcpy(dst, nh_haz_lut_dev, NH_MONS_STATIC_N, cudaMemcpyDeviceToHost); cudaDeviceSynchronize(); }
void nh_get_eeff(void* dst) { copy_prec_to_f32(dst, g_a->e_eff.data, NH_GLYPH_VOCAB * NH_EMBED_DIM); cudaDeviceSynchronize(); }
void nh_get_concat(void* dst, int B) { copy_prec_to_f32(dst, g_a->concat.data, B * NH_CONCAT); cudaDeviceSynchronize(); }

void nh_forward(void* out_f32, void* obs_f32, int B) {
    copy_f32_to_prec(g_obs_p, obs_f32, B * NH_OBS_SIZE);
    Prec in = {.data = g_obs_p, .shape = {B, NH_OBS_SIZE}};
    Prec r = g_enc.forward(g_w, g_a, in, 0);
    copy_prec_to_f32(out_f32, r.data, B * g_hidden);
    cudaDeviceSynchronize();
}

void nh_backward(void* grad_f32, int B) {
    copy_f32_to_prec(g_grad_p, grad_f32, B * g_hidden);
    Prec g = {.data = g_grad_p, .shape = {B, g_hidden}};
    g_enc.backward(g_w, g_a, g, 0);
    cudaDeviceSynchronize();
}

void nh_dec_forward(void* out_f32, void* obs_f32, int B) {
    copy_f32_to_prec(g_obs_p, obs_f32, B * NH_OBS_SIZE);
    Prec in = {.data = g_obs_p, .shape = {B, NH_OBS_SIZE}};
    Prec h = g_enc.forward(g_w, g_a, in, 0);
    Prec r = g_dec.forward(g_dw, g_da, h, 0);
    copy_prec_to_f32(out_f32, r.data, B * (NH_DEC_OD + 1));
    cudaDeviceSynchronize();
}

void nh_dec_backward(void* glogits, void* gvalue, void* dinput_f32, int B) {
    Float gl = {.data = (float*)glogits, .shape = {B, NH_DEC_OD}};
    Float gs = {};
    Float gv = {.data = (float*)gvalue, .shape = {B, 1}};
    Prec gi = g_dec.backward(g_dw, g_da, gl, gs, gv, 0);
    copy_prec_to_f32(dinput_f32, gi.data, B * g_hidden);
    cudaDeviceSynchronize();
}

void nh_dec_forward_hidden(void* out_f32, void* obs_f32, void* hidden_f32, int B) {
    copy_f32_to_prec(g_obs_p, obs_f32, B * NH_OBS_SIZE);
    copy_f32_to_prec(g_hid_p, hidden_f32, B * g_hidden);
    Prec in = {.data = g_obs_p, .shape = {B, NH_OBS_SIZE}};
    g_enc.forward(g_w, g_a, in, 0);
    Prec h = {.data = g_hid_p, .shape = {B, g_hidden}};
    Prec r = g_dec.forward(g_dw, g_da, h, 0);
    copy_prec_to_f32(out_f32, r.data, B * (NH_DEC_OD + 1));
    cudaDeviceSynchronize();
}

void nh_dec_keygrad(void* dst, int B) { copy_prec_to_f32(dst, g_da->keygrad.data, B * NH_INV_FLAT); cudaDeviceSynchronize(); }
void nh_dec_spkeygrad(void* dst, int B) { copy_prec_to_f32(dst, g_da->spdk.data, B * NH_SPELL_SLOTS * NH_SPKEY); cudaDeviceSynchronize(); }

void nh_rnd_features(void* x_out, void* obs_u8, int B) {
    nh_rnd_features_kernel<<<B, BLOCK_SIZE>>>((float*)x_out, (const unsigned char*)obs_u8, nullptr);
    cudaDeviceSynchronize();
}

// Capture & replay full encoder+decoder fwd+bwd in a CUDA Graph N times.
// Varies poison byte every replay (catches unwritten grad regions) and checks bit-exact
// match against BOTH eager execution and replay 0..N-1.
int nh_graph_replay_test(void* obs_f32_d, void* glogits_d, void* gvalue_d,
                         void* out_f32_d, void* unused_buf, int B, int n_replays) {
    (void)unused_buf;
    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) return -1;
    cublas_init_stream(st);

    copy_f32_to_prec(g_obs_p, obs_f32_d, B * NH_OBS_SIZE, st);
    Prec in = {.data = g_obs_p, .shape = {B, NH_OBS_SIZE}};
    Float gl = {.data = (float*)glogits_d, .shape = {B, NH_DEC_OD}};
    Float gs = {};
    Float gv = {.data = (float*)gvalue_d, .shape = {B, 1}};

    size_t out_bytes = (size_t)B * (NH_DEC_OD + 1) * sizeof(float);
    size_t ga_bytes = (size_t)g_ga.total_bytes;
    size_t dga_bytes = (size_t)g_dga.total_bytes;
    unsigned char* ref_out = (unsigned char*)malloc(out_bytes);
    unsigned char* cur_out = (unsigned char*)malloc(out_bytes);
    unsigned char* ref_ga  = (unsigned char*)malloc(ga_bytes);
    unsigned char* cur_ga  = (unsigned char*)malloc(ga_bytes);
    unsigned char* ref_dga = (unsigned char*)malloc(dga_bytes);
    unsigned char* cur_dga = (unsigned char*)malloc(dga_bytes);

    // Eager reference run (poisoned first with 0xA5)
    nh_fill_kernel<<<grid_size(B * NH_CONCAT), BLOCK_SIZE, 0, st>>>(g_a->concat.data, 77.25f, B * NH_CONCAT);
    cudaMemsetAsync(g_ga.mem, 0xA5, ga_bytes, st);
    cudaMemsetAsync(g_dga.mem, 0xA5, dga_bytes, st);
    Prec h = g_enc.forward(g_w, g_a, in, st);
    Prec r = g_dec.forward(g_dw, g_da, h, st);
    copy_prec_to_f32(out_f32_d, r.data, B * (NH_DEC_OD + 1), st);
    Prec gi = g_dec.backward(g_dw, g_da, gl, gs, gv, st);
    cudaMemcpyAsync(g_grad_p, gi.data, (size_t)B * g_hidden * sizeof(precision_t), cudaMemcpyDeviceToDevice, st);
    Prec eg = {.data = g_grad_p, .shape = {B, g_hidden}};
    g_enc.backward(g_w, g_a, eg, st);
    cudaStreamSynchronize(st);
    cudaMemcpy(ref_out, out_f32_d, out_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(ref_ga, g_ga.mem, ga_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(ref_dga, g_dga.mem, dga_bytes, cudaMemcpyDeviceToHost);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t err = cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) { cudaStreamDestroy(st); free(ref_out); free(cur_out); free(ref_ga); free(cur_ga); free(ref_dga); free(cur_dga); return -2; }

    h = g_enc.forward(g_w, g_a, in, st);
    r = g_dec.forward(g_dw, g_da, h, st);
    copy_prec_to_f32(out_f32_d, r.data, B * (NH_DEC_OD + 1), st);
    gi = g_dec.backward(g_dw, g_da, gl, gs, gv, st);
    cudaMemcpyAsync(g_grad_p, gi.data, (size_t)B * g_hidden * sizeof(precision_t), cudaMemcpyDeviceToDevice, st);
    g_enc.backward(g_w, g_a, eg, st);

    err = cudaStreamEndCapture(st, &graph);
    if (err != cudaSuccess || !graph) { cudaStreamDestroy(st); free(ref_out); free(cur_out); free(ref_ga); free(cur_ga); free(ref_dga); free(cur_dga); return -3; }
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if (err != cudaSuccess || !exec) { cudaGraphDestroy(graph); cudaStreamDestroy(st); free(ref_out); free(cur_out); free(ref_ga); free(cur_ga); free(ref_dga); free(cur_dga); return -4; }

    int rc = 0;
    for (int rep = 0; rep < n_replays; rep++) {
        // Vary poison byte every replay so any unwritten grad byte fails immediately!
        int poison = 0x33 ^ (rep * 19 + 7);
        nh_fill_kernel<<<grid_size(B * NH_CONCAT), BLOCK_SIZE, 0, st>>>(g_a->concat.data, 123.45f + rep, B * NH_CONCAT);
        cudaMemsetAsync(g_ga.mem, poison, ga_bytes, st);
        cudaMemsetAsync(g_dga.mem, poison, dga_bytes, st);
        err = cudaGraphLaunch(exec, st);
        if (err != cudaSuccess) { rc = -5; break; }
        err = cudaStreamSynchronize(st);
        if (err != cudaSuccess) { rc = -6; break; }
        cudaMemcpy(cur_out, out_f32_d, out_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(cur_ga, g_ga.mem, ga_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(cur_dga, g_dga.mem, dga_bytes, cudaMemcpyDeviceToHost);
        if (memcmp(ref_out, cur_out, out_bytes) != 0) { rc = 1; break; }
        if (memcmp(ref_ga, cur_ga, ga_bytes) != 0) { rc = 2; break; }
        if (memcmp(ref_dga, cur_dga, dga_bytes) != 0) { rc = 3; break; }
    }
    free(ref_out); free(cur_out); free(ref_ga); free(cur_ga); free(ref_dga); free(cur_dga);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
    return rc;
}

#define TENSOR_ACC(name, field) \
    void nh_get_##name(void* dst) { copy_prec_to_f32(dst, g_w->field.data, (int)numel(g_w->field.shape)); cudaDeviceSynchronize(); } \
    void nh_set_##name(void* src) { copy_f32_to_prec(g_w->field.data, src, (int)numel(g_w->field.shape)); cudaDeviceSynchronize(); } \
    int  nh_numel_##name()        { return (int)numel(g_w->field.shape); }

TENSOR_ACC(embed_w,    embed_w)
TENSOR_ACC(ekind_w,    ekind_w)
TENSOR_ACC(esub_w,     esub_w)
TENSOR_ACC(loc_w,      loc_w)
TENSOR_ACC(loc_b,      loc_b)
TENSOR_ACC(loc2_w,     loc2_w)
TENSOR_ACC(loc2_b,     loc2_b)
TENSOR_ACC(terr1_w,    terr1_w)
TENSOR_ACC(terr1_b,    terr1_b)
TENSOR_ACC(terr2_w,    terr2_w)
TENSOR_ACC(terr2_b,    terr2_b)
TENSOR_ACC(locc_w,     locc_w)
TENSOR_ACC(inv1_w,     inv1_w)
TENSOR_ACC(inv1_b,     inv1_b)
TENSOR_ACC(inv1s_w,    inv1s_w)
TENSOR_ACC(invt_w,     invt_w)
TENSOR_ACC(bl_w,       bl_w)
TENSOR_ACC(bl_b,       bl_b)
TENSOR_ACC(proj_w,     proj_w)
TENSOR_ACC(proj_b,     proj_b)
TENSOR_ACC(msg_w,      msg_w)
TENSOR_ACC(spk_w,      spk_w)
TENSOR_ACC(spm1_w,     spm1_w)
TENSOR_ACC(spm1_b,     spm1_b)
TENSOR_ACC(ide_role_w, ide_role_w)
TENSOR_ACC(ide_race_w, ide_race_w)
TENSOR_ACC(ide_gend_w, ide_gend_w)
TENSOR_ACC(ide_algn_w, ide_algn_w)
TENSOR_ACC(mv1_w,      mv1_w)
TENSOR_ACC(mv1_b,      mv1_b)
TENSOR_ACC(mr_w,       mr_w)
TENSOR_ACC(mr_b,       mr_b)
TENSOR_ACC(mm1_w,      mm1_w)
TENSOR_ACC(mm1_b,      mm1_b)
TENSOR_ACC(ir_w,       ir_w)
TENSOR_ACC(ir_b,       ir_b)
TENSOR_ACC(im1_w,      im1_w)
TENSOR_ACC(im1_b,      im1_b)

#define GRAD_ACC(name, field) \
    void nh_grad_##name(void* dst) { copy_prec_to_f32(dst, g_a->field.data, (int)numel(g_a->field.shape)); cudaDeviceSynchronize(); }

GRAD_ACC(embed_w,    embed_wgrad)
GRAD_ACC(ekind_w,    ekind_wgrad)
GRAD_ACC(esub_w,     esub_wgrad)
GRAD_ACC(loc_w,      loc_wgrad)
GRAD_ACC(loc_b,      loc_bgrad)
GRAD_ACC(loc2_w,     loc2_wgrad)
GRAD_ACC(loc2_b,     loc2_bgrad)
GRAD_ACC(terr1_w,    terr1_wgrad)
GRAD_ACC(terr1_b,    terr1_bgrad)
GRAD_ACC(terr2_w,    terr2_wgrad)
GRAD_ACC(terr2_b,    terr2_bgrad)
GRAD_ACC(locc_w,     locc_wgrad)
GRAD_ACC(inv1_w,     inv1_wgrad)
GRAD_ACC(inv1_b,     inv1_bgrad)
GRAD_ACC(inv1s_w,    inv1s_wgrad)
GRAD_ACC(invt_w,     invt_wgrad)
GRAD_ACC(bl_w,       bl_wgrad)
GRAD_ACC(bl_b,       bl_bgrad)
GRAD_ACC(proj_w,     proj_wgrad)
GRAD_ACC(proj_b,     proj_bgrad)
GRAD_ACC(msg_w,      msg_wgrad)
GRAD_ACC(spk_w,      spk_wgrad)
GRAD_ACC(spm1_w,     spm1_wgrad)
GRAD_ACC(spm1_b,     spm1_bgrad)
GRAD_ACC(ide_role_w, ide_role_wgrad)
GRAD_ACC(ide_race_w, ide_race_wgrad)
GRAD_ACC(ide_gend_w, ide_gend_wgrad)
GRAD_ACC(ide_algn_w, ide_algn_wgrad)
GRAD_ACC(mv1_w,      mv1_wgrad)
GRAD_ACC(mv1_b,      mv1_bgrad)
GRAD_ACC(mr_w,       mr_wgrad)
GRAD_ACC(mr_b,       mr_bgrad)
GRAD_ACC(mm1_w,      mm1_wgrad)
GRAD_ACC(mm1_b,      mm1_bgrad)
GRAD_ACC(ir_w,       ir_wgrad)
GRAD_ACC(ir_b,       ir_bgrad)
GRAD_ACC(im1_w,      im1_wgrad)
GRAD_ACC(im1_b,      im1_bgrad)

#define DEC_ACC(name, field) \
    void nh_get_##name(void* dst) { copy_prec_to_f32(dst, g_dw->field.data, (int)numel(g_dw->field.shape)); cudaDeviceSynchronize(); } \
    void nh_set_##name(void* src) { copy_f32_to_prec(g_dw->field.data, src, (int)numel(g_dw->field.shape)); cudaDeviceSynchronize(); } \
    int  nh_numel_##name()        { return (int)numel(g_dw->field.shape); }

DEC_ACC(dec_lin_w, lin_w)
DEC_ACC(dec_q_w,   q_w)
DEC_ACC(dec_k_w,   k_w)
DEC_ACC(dec_tau,   tau)

#define DEC_GRAD(name, field) \
    void nh_grad_##name(void* dst) { copy_prec_to_f32(dst, g_da->field.data, (int)numel(g_da->field.shape)); cudaDeviceSynchronize(); }

DEC_GRAD(dec_lin_w, lin_wgrad)
DEC_GRAD(dec_q_w,   q_wgrad)
DEC_GRAD(dec_k_w,   k_wgrad)
DEC_GRAD(dec_tau,   tau_grad)

}  // extern "C"
