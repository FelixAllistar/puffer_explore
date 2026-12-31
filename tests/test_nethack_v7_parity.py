#!/usr/bin/env python3
"""Exhaustive V7-Lean CUDA vs PyTorch FP64 + Finite-Diff + Edge-Case + CUDA Graph Replay verifier."""
import ctypes
import math
import os
import re
import sys
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_PATH = os.environ.get("NH_TEST_LIB", os.path.join(REPO, "tests", "nethack_test.so"))

# Exact constants from netlib.h / nethack.cu
NH_PAD_GLYPH = 5976
NH_GLYPH_VOCAB = 5977
NH_EMBED_DIM = 32
NH_CGRID = 81
NH_LOCC_CLASSES = 32
NH_LOCC_DIM = 8
NH_TERR_LM = 12
NH_TERR_CLASSES = 18
NH_TERRF = 624
NH_BL_RAW = 27
NH_ACTIONS = 26
NH_OCLASSES = 18
NH_SPELL_SLOTS = 8
NH_EXTRA_INTS = 2 + 18 + 2 + 1 + 4 * 8 + 2 + 13 + 5 + 2 + 1  # 78
NH_INV = 55
NH_INV_HID = 16
NH_SFEAT = 24
NH_ST_RAW = 8
NH_MSG_LEN = 128
NH_MSG_VOCAB = 1024
NH_MSG_LOG2V = 10
NH_MSG_HID = 128
NH_LABK = 16
NH_LAB_IN = 48
NH_MV = 64
NH_SPM = 64
NH_SPKEY = 16
NH_SPIN = 36
NH_HEADS = 12
NH_QHEADS = 13
NH_DIRS = 8
NH_DIRHEADS = 6
NH_DEC_OD = NH_ACTIONS + NH_HEADS * NH_INV + NH_DIRHEADS * NH_DIRS + NH_SPELL_SLOTS  # 742
NH_DEC_LIN = NH_ACTIONS + NH_DIRHEADS * NH_DIRS + 1  # 75
NH_DEC_PAD = ((NH_DEC_LIN + 7) // 8) * 8  # 80
NH_SPELL_BASE = NH_ACTIONS + NH_HEADS * NH_INV + NH_DIRHEADS * NH_DIRS
NH_PM_SHOPKEEPER = 267
NH_OBJ_LO = 1906
NH_BODY_OFF = 1144

# Offsets in 2496-byte obs
OFF_BLSTATS = 0
OFF_EXTRA = 108
OFF_INV = 420
OFF_INVST = 530
OFF_INVTRUE = 970
OFF_MSG = 1080
OFF_TOKM = 1208
OFF_TOKI = 1336
OFF_CROP = 1464
OFF_CROP_PEACE = 1626
OFF_TERR_LM = 1637
OFF_TERR_SEC8 = 1661
OFF_TERR_SEC16 = 2093
OFF_RND_BINS = 2381
OFF_RND_IDIST = 2477
OFF_EQIDX = 2487
OBS_SIZE = 2496

BL_SCALE = np.array([
    1/79, 1/21, 1/25, 1/125, 1/25, 1/25, 1/25, 1/25, 1/25, 0.1,
    1/200, 1/200, 1/50, 0.1, 1/100, 1/100, 1/10, 1/10, 1/30,
    0.1, 0.1, 0.0, 1/4, 0.0, 1/50, 0.0, 1.0
], dtype=np.float64)
BL_ISLOG = np.array([0,0,0,0,0,0,0,0,0, 1, 0,0,0, 1, 0,0,0,0,0, 1,1, 0, 0,0,0, 0, 0])

ENC_WEIGHTS = [
    ("embed_w", (NH_GLYPH_VOCAB, NH_EMBED_DIM)),
    ("ekind_w", (14, NH_EMBED_DIM)),
    ("esub_w",  (944, NH_EMBED_DIM)),
    ("loc_w",   (256, 648)),
    ("loc_b",   (256,)),
    ("loc2_w",  (256, 256)),
    ("loc2_b",  (256,)),
    ("terr1_w", (256, 624)),
    ("terr1_b", (256,)),
    ("terr2_w", (128, 256)),
    ("terr2_b", (128,)),
    ("locc_w",  (32, 8)),
    ("inv1_w",  (16, 32)),
    ("inv1_b",  (16,)),
    ("inv1s_w", (16, 24)),
    ("invt_w",  (16, 32)),
    ("bl_w",    (64, 134)),
    ("bl_b",    (64,)),
    ("proj_w",  None),  # (H, 1584)
    ("proj_b",  None),  # (H,)
    ("msg_w",   (1024, 128)),
    ("spk_w",   (16, 36)),
    ("spm1_w",  (64, 16)),
    ("spm1_b",  (64,)),
    ("ide_role_w", (13, 16)),
    ("ide_race_w", (5, 8)),
    ("ide_gend_w", (2, 8)),
    ("ide_algn_w", (3, 8)),
    ("mv1_w",   (64, 16)),
    ("mv1_b",   (64,)),
    ("mr_w",    (16, 48)),
    ("mr_b",    (16,)),
    ("mm1_w",   (64, 16)),
    ("mm1_b",   (64,)),
    ("ir_w",    (16, 48)),
    ("ir_b",    (16,)),
    ("im1_w",   (64, 16)),
    ("im1_b",   (64,)),
]

DEC_WEIGHTS = [
    ("dec_lin_w", None),  # (80, H)
    ("dec_q_w",   None),  # (208, H)
    ("dec_k_w",   (16, 16)),
    ("dec_tau",   (16,)),
]


def parse_c_array(path, name):
    txt = open(path).read()
    m = re.search(rf"{name}\[[^\]]*\]\s*=\s*\{{(.*?)\}};", txt, re.S)
    assert m, f"Could not find {name} in {path}"
    return np.array([int(x) for x in re.findall(r"-?\d+", m.group(1))], dtype=np.int64)


GLYPH_KIND = parse_c_array(os.path.join(REPO, "ocean/nethack/glyph_map.h"), "nh_glyph_kind")
GLYPH_SUB = parse_c_array(os.path.join(REPO, "ocean/nethack/glyph_map.h"), "nh_glyph_sub")
OBJ_ARMCAT = parse_c_array(os.path.join(REPO, "ocean/nethack/netlib.h"), "nh_obj_armcat")


def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    VP = ctypes.c_void_p
    lib.nh_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.nh_is_bf16.restype = ctypes.c_int
    lib.nh_zero_dec_keygrads.argtypes = [ctypes.c_int]
    lib.nh_poison_concat.argtypes = [ctypes.c_int, ctypes.c_float]
    lib.nh_forward.argtypes = [VP, VP, ctypes.c_int]
    lib.nh_backward.argtypes = [VP, ctypes.c_int]
    lib.nh_dec_forward.argtypes = [VP, VP, ctypes.c_int]
    lib.nh_dec_backward.argtypes = [VP, VP, VP, ctypes.c_int]
    lib.nh_get_concat.argtypes = [VP, ctypes.c_int]
    lib.nh_get_invout.argtypes = [VP, ctypes.c_int]
    lib.nh_get_spk_keys.argtypes = [VP, ctypes.c_int]
    lib.nh_get_locc_lut.argtypes = [VP]
    lib.nh_get_haz_lut.argtypes = [VP]
    lib.nh_dec_keygrad.argtypes = [VP, ctypes.c_int]
    lib.nh_dec_spkeygrad.argtypes = [VP, ctypes.c_int]
    lib.nh_graph_replay_test.argtypes = [VP, VP, VP, VP, VP, ctypes.c_int, ctypes.c_int]
    lib.nh_graph_replay_test.restype = ctypes.c_int
    for name, _ in ENC_WEIGHTS + DEC_WEIGHTS:
        getattr(lib, f"nh_get_{name}").argtypes = [VP]
        getattr(lib, f"nh_set_{name}").argtypes = [VP]
        getattr(lib, f"nh_grad_{name}").argtypes = [VP]
        getattr(lib, f"nh_numel_{name}").restype = ctypes.c_int
    return lib


def i32_le(arr, off):
    u = (arr[:, off].astype(np.uint32)
         | (arr[:, off + 1].astype(np.uint32) << 8)
         | (arr[:, off + 2].astype(np.uint32) << 16)
         | (arr[:, off + 3].astype(np.uint32) << 24))
    return u.astype(np.int32)


def fused_pool_ref(keys, active_mask, w, b, eps):
    """Exact PyTorch FP64 reference for nh_ent_fwd_kernel (active-only 16->64 ReLU sum|max)."""
    # keys: (B, N, 16), active_mask: (B, N) bool, w: (64, 16), b: (64,)
    z = torch.einsum("bni,di->bnd", keys, w) + b
    v = torch.relu(z)
    m = active_mask.unsqueeze(-1)
    v_sum = (v * m.to(v.dtype)).sum(dim=1) * eps
    v_masked = v.masked_fill(~m, -1e30)
    mx, _ = v_masked.max(dim=1)
    any_act = active_mask.any(dim=1, keepdim=True)
    v_max = torch.where(any_act, mx, torch.zeros_like(mx))
    return torch.cat([v_sum, v_max], dim=-1)


def torch_v7_forward(obs_u8, W, locc_lut, haz_lut):
    """Independent FP64 PyTorch reference of V7-Lean encoder + pointer decoder."""
    B = obs_u8.shape[0]
    dev = W["embed_w"].device
    obs_np = obs_u8  # (B, 2496) uint8

    # 1. Factorized glyph embeddings
    kind_t = torch.tensor(GLYPH_KIND, device=dev, dtype=torch.long)
    sub_t = torch.tensor(GLYPH_SUB, device=dev, dtype=torch.long)
    e_eff = W["embed_w"] + W["ekind_w"][kind_t] + W["esub_w"][sub_t]

    # 2. Local 9x9 32-class semantic crop
    crp = obs_np[:, OFF_CROP:OFF_CROP + 162].reshape(B, 81, 2)
    cg = np.clip(crp[:, :, 0].astype(np.int64) | (crp[:, :, 1].astype(np.int64) << 8), 0, NH_PAD_GLYPH)
    cls = locc_lut[cg].copy()
    cpc = obs_np[:, OFF_CROP_PEACE:OFF_CROP_PEACE + 11]
    for p in range(81):
        pb = (cpc[:, p >> 3] >> (p & 7)) & 1
        m24 = (pb == 1) & (cls[:, p] == 24)
        cls[m24 & (cg[:, p] == NH_PM_SHOPKEEPER), p] = 27
        cls[m24 & (cg[:, p] != NH_PM_SHOPKEEPER), p] = 26
        m28 = (pb == 1) & (cls[:, p] == 28)
        cls[m28, p] = 31
    x_local = W["locc_w"][torch.tensor(cls, device=dev, dtype=torch.long)].reshape(B, 648)
    loc_h1 = torch.relu(x_local @ W["loc_w"].T + W["loc_b"])
    loc_out = torch.relu(loc_h1 @ W["loc2_w"].T + W["loc2_b"])

    # 3. Terrain radar unpack (624 -> 256 -> 128)
    tf = np.zeros((B, NH_TERRF), dtype=np.float64)
    lmp = obs_np[:, OFF_TERR_LM:OFF_TERR_LM + 24].view(np.int8).reshape(B, 12, 2)
    for t in range(12):
        dx = lmp[:, t, 0].astype(np.int64)
        dy = lmp[:, t, 1].astype(np.int64)
        pres = dx != -128
        cheb = np.minimum(np.maximum(np.abs(dx), np.abs(dy)), 30)
        tf[:, 4*t + 0] = np.where(pres, 1.0, 0.0)
        tf[:, 4*t + 1] = np.where(pres, dx / 78.0, 0.0)
        tf[:, 4*t + 2] = np.where(pres, dy / 20.0, 0.0)
        tf[:, 4*t + 3] = np.where(pres, cheb / 30.0, 0.0)
    s8 = obs_np[:, OFF_TERR_SEC8:OFF_TERR_SEC8 + 432].reshape(B, 8, 3, 18)
    s16_raw = obs_np[:, OFF_TERR_SEC16:OFF_TERR_SEC16 + 288].reshape(B, 8, 18, 2)
    s16 = s16_raw[:, :, :, 0].astype(np.int64) | (s16_raw[:, :, :, 1].astype(np.int64) << 8)
    inv_log = 1.0 / math.log(1660.0)
    for sb in range(32):
        sct, bd = sb >> 2, sb & 3
        cnt = s8[:, sct, bd, :] if bd < 3 else s16[:, sct, :]
        tf[:, 48 + sb*18:48 + (sb+1)*18] = np.log1p(cnt.astype(np.float64)) * inv_log
    terr_tf = torch.tensor(tf, device=dev, dtype=torch.float64)
    terr_h = torch.relu(terr_tf @ W["terr1_w"].T + W["terr1_b"])
    glb_out = torch.relu(terr_h @ W["terr2_w"].T + W["terr2_b"])

    # 4. Blstats + extra (134 -> 64)
    blf = np.zeros((B, 134), dtype=np.float64)
    col = 0
    for i in range(27):
        if i in (21, 25):
            continue
        v = i32_le(obs_np, OFF_BLSTATS + 4*i).astype(np.float64)
        blf[:, col] = np.log1p(np.maximum(v, 0.0)) * BL_SCALE[i] if BL_ISLOG[i] else v * BL_SCALE[i]
        col += 1
    h = np.clip(i32_le(obs_np, OFF_BLSTATS + 4*21), 0, 6)
    for k in range(7):
        blf[:, 25 + k] = (h == k).astype(np.float64)
    cond = i32_le(obs_np, OFF_BLSTATS + 4*25).astype(np.uint32)
    for k in range(13):
        blf[:, 32 + k] = ((cond >> k) & 1).astype(np.float64)
    prev_a = i32_le(obs_np, OFF_EXTRA + 4)
    for k in range(26):
        blf[:, 45 + k] = (prev_a == k).astype(np.float64)
    for k in range(18):
        blf[:, 71 + k] = i32_le(obs_np, OFF_EXTRA + 4*(2 + k)) * 0.125
    hp = i32_le(obs_np, OFF_BLSTATS + 4*10).astype(np.float64)
    hpmax = np.maximum(i32_le(obs_np, OFF_BLSTATS + 4*11), 1).astype(np.float64)
    ene = i32_le(obs_np, OFF_BLSTATS + 4*14).astype(np.float64)
    enemax = np.maximum(i32_le(obs_np, OFF_BLSTATS + 4*15), 1).astype(np.float64)
    blf[:, 89] = np.clip(hp / hpmax, 0.0, 1.0)
    blf[:, 90] = np.clip(ene / enemax, 0.0, 1.0)
    dnum = np.clip(i32_le(obs_np, OFF_BLSTATS + 4*23), 0, 7)
    for k in range(8):
        blf[:, 91 + k] = (dnum == k).astype(np.float64)
    engr = i32_le(obs_np, OFF_EXTRA)
    blf[:, 99] = (engr >= 1).astype(np.float64)
    blf[:, 100] = (engr >= 2).astype(np.float64)
    blf[:, 101] = i32_le(obs_np, OFF_EXTRA + 4*20).astype(np.float64)
    blf[:, 102] = i32_le(obs_np, OFF_EXTRA + 4*21).astype(np.float64) * 0.01
    blf[:, 103] = i32_le(obs_np, OFF_EXTRA + 4*22).astype(np.float64) * 0.125
    wt = i32_le(obs_np, OFF_EXTRA + 4*(22 + 1 + 32)).astype(np.float64)
    wcap = i32_le(obs_np, OFF_EXTRA + 4*(22 + 1 + 32 + 1)).astype(np.float64)
    d = wt * 0.01 - 1.0
    blf[:, 104] = d / (1.0 + np.abs(d))
    blf[:, 105] = wcap * 0.001
    # 106..125 are 0 (role/race/gend replaced by id embeddings)
    intr = i32_le(obs_np, OFF_EXTRA + 4*(2 + 18 + 2 + 1 + 32 + 2 + 20)).astype(np.uint32)
    for k in range(8):
        blf[:, 126 + k] = ((intr >> k) & 1).astype(np.float64)
    blf = np.clip(blf, -1.0, 1.0)
    bl_feats = torch.tensor(blf, device=dev, dtype=torch.float64)
    bl_out = torch.relu(bl_feats @ W["bl_w"].T + W["bl_b"])

    # 5. Message trigram pool (128)
    msg_rows = []
    for b in range(B):
        m = obs_np[b, OFF_MSG:OFF_MSG + NH_MSG_LEN]
        ids = []
        for t in range(NH_MSG_LEN - 2):
            c0, c1, c2 = int(m[t]), int(m[t+1]), int(m[t+2])
            if c0 == 0 or c1 == 0 or c2 == 0:
                break
            c0 = c0 + 32 if 65 <= c0 <= 90 else c0
            c1 = c1 + 32 if 65 <= c1 <= 90 else c1
            c2 = c2 + 32 if 65 <= c2 <= 90 else c2
            key = (c0 << 16) | (c1 << 8) | c2
            hid = ((key * 2654435761) & 0xffffffff) >> (32 - NH_MSG_LOG2V)
            ids.append(hid)
        if ids:
            acc = W["msg_w"][torch.tensor(ids, device=dev, dtype=torch.long)].sum(dim=0)
        else:
            acc = torch.zeros(NH_MSG_HID, device=dev, dtype=torch.float64)
        msg_rows.append(acc / math.sqrt(len(ids) + 1.0))
    msg_out = torch.stack(msg_rows, dim=0)

    # 6. Spell branch: keys (B, 8, 16) + fused 16->64 sum|max + 4 doorstep
    sp_in_list = []
    sp_act = np.zeros((B, NH_SPELL_SLOTS), dtype=bool)
    sp_door = np.zeros((B, 4), dtype=np.float64)
    for b in range(B):
        mf, ml, n, mr = 100, 0, 0, 20000
        rows_b = []
        for s in range(NH_SPELL_SLOTS):
            off = OFF_EXTRA + 4 * (20 + 2 + 1 + 4 * s)
            sid = int(obs_np[b, off]) | (int(obs_np[b, off + 1]) << 8)
            lev = int(obs_np[b, off + 4]) | (int(obs_np[b, off + 5]) << 8)
            fl = int(obs_np[b, off + 8]) | (int(obs_np[b, off + 9]) << 8)
            kn = int(obs_np[b, off + 12]) | (int(obs_np[b, off + 13]) << 8) | (int(obs_np[b, off + 14]) << 16)
            g = min(sid + 1906, NH_GLYPH_VOCAB - 1) if sid > 0 else -1
            if g >= 0:
                sp_act[b, s] = True
                emb = e_eff[g]
            else:
                emb = torch.zeros(NH_EMBED_DIM, device=dev, dtype=torch.float64)
            sc = torch.tensor([
                1.0 if sid > 0 else 0.0,
                min(lev * 0.142857, 1.0),
                min(fl * 0.01, 1.0),
                min(kn * 0.00005, 1.0),
            ], device=dev, dtype=torch.float64)
            rows_b.append(torch.cat([emb, sc], dim=0))
            sid32 = int(i32_le(obs_np[b:b+1], off)[0])
            if sid32 > 0:
                n += 1
                lv32 = int(i32_le(obs_np[b:b+1], off + 4)[0])
                fl32 = int(i32_le(obs_np[b:b+1], off + 8)[0])
                kn32 = int(i32_le(obs_np[b:b+1], off + 12)[0])
                mf = min(mf, fl32); ml = max(ml, lv32); mr = min(mr, kn32)
        sp_in_list.append(torch.stack(rows_b, dim=0))
        sp_door[b, 0] = np.clip(mf * 0.01, 0.0, 1.0)
        sp_door[b, 1] = np.clip(ml / 7.0, 0.0, 1.0)
        sp_door[b, 2] = np.clip(min(n, 8) * 0.125, 0.0, 1.0)
        sp_door[b, 3] = np.clip(mr * 0.00005, 0.0, 1.0)
    sp_in = torch.stack(sp_in_list, dim=0)  # (B, 8, 36)
    spk_keys = torch.relu(torch.einsum("bsi,ri->bsr", sp_in, W["spk_w"]))
    sp_pool = fused_pool_ref(spk_keys, torch.tensor(sp_act, device=dev), W["spm1_w"], W["spm1_b"], 0.25)
    sp_slice = torch.cat([sp_pool, torch.tensor(sp_door, device=dev, dtype=torch.float64)], dim=-1)

    # 7. Identity embeddings (40)
    r_idx = np.zeros(B, dtype=np.int64)
    rc_idx = np.zeros(B, dtype=np.int64)
    g_idx = np.zeros(B, dtype=np.int64)
    role_off = OFF_EXTRA + 4 * (2 + 18 + 2 + 1 + 32 + 2)
    for i in range(13):
        r_idx = np.where(i32_le(obs_np, role_off + 4*i) != 0, i, r_idx)
    for i in range(5):
        rc_idx = np.where(i32_le(obs_np, role_off + 4*(13 + i)) != 0, i, rc_idx)
    for i in range(2):
        g_idx = np.where(i32_le(obs_np, role_off + 4*(18 + i)) != 0, i, g_idx)
    al_idx = np.clip(1 - i32_le(obs_np, OFF_BLSTATS + 4*26), 0, 2)
    ide_out = torch.cat([
        W["ide_role_w"][torch.tensor(r_idx, device=dev)],
        W["ide_race_w"][torch.tensor(rc_idx, device=dev)],
        W["ide_gend_w"][torch.tensor(g_idx, device=dev)],
        W["ide_algn_w"][torch.tensor(al_idx, device=dev)],
    ], dim=-1)

    # 8. Inventory branch: inv_out (B, 55, 16) + fused 16->64 pool + O(1) eqidx pass-throughs
    inv_raw = obs_np[:, OFF_INV:OFF_INV + 110].reshape(B, 55, 2)
    inv_g = np.clip(inv_raw[:, :, 0].astype(np.int64) | (inv_raw[:, :, 1].astype(np.int64) << 8), 0, NH_PAD_GLYPH)
    invt_raw = obs_np[:, OFF_INVTRUE:OFF_INVTRUE + 110].reshape(B, 55, 2)
    invt_g = np.clip(invt_raw[:, :, 0].astype(np.int64) | (invt_raw[:, :, 1].astype(np.int64) << 8), 0, NH_PAD_GLYPH)
    invst = obs_np[:, OFF_INVST:OFF_INVST + 440].view(np.int8).reshape(B, 55, 8)
    sf_np = np.zeros((B, 55, 24), dtype=np.float64)
    for c in range(4):
        sf_np[:, :, c] = (invst[:, :, 0] == c).astype(np.float64)
    spe_known = invst[:, :, 1] != -128
    sf_np[:, :, 4] = spe_known.astype(np.float64)
    sf_np[:, :, 5] = np.where(spe_known, np.clip(invst[:, :, 1], -7, 7) / 7.0, 0.0)
    sf_np[:, :, 6] = np.clip(invst[:, :, 2], 0, 30) / 30.0
    sf_np[:, :, 7] = invst[:, :, 3] / 3.0
    sf_np[:, :, 8] = invst[:, :, 4] / 3.0
    flg_u8 = invst[:, :, 5].view(np.uint8)
    for c in range(7):
        sf_np[:, :, 9 + c] = ((flg_u8 >> c) & 1).astype(np.float64)
    sf_np[:, :, 16] = invst[:, :, 6].astype(np.float64)
    ot = inv_g - NH_OBJ_LO
    valid_ot = (ot >= 0) & (ot < len(OBJ_ARMCAT))
    armcat = np.where(valid_ot, OBJ_ARMCAT[np.clip(ot, 0, len(OBJ_ARMCAT) - 1)], -1)
    for c in range(7):
        sf_np[:, :, 17 + c] = (armcat == c).astype(np.float64)
    sfeat = torch.tensor(sf_np, device=dev, dtype=torch.float64)

    T_inv = e_eff @ W["inv1_w"].T
    T_true = e_eff @ W["invt_w"].T
    inv_pre = T_inv[torch.tensor(inv_g, device=dev)] + W["inv1_b"] + sfeat @ W["inv1s_w"].T
    invt_mask = torch.tensor(invt_g != NH_PAD_GLYPH, device=dev).unsqueeze(-1)
    inv_pre = inv_pre + torch.where(invt_mask, T_true[torch.tensor(invt_g, device=dev)], torch.zeros_like(inv_pre))
    inv_out = torch.relu(inv_pre)
    inv_act = torch.tensor(inv_g != NH_PAD_GLYPH, device=dev)
    inv_pool = fused_pool_ref(inv_out, inv_act, W["mv1_w"], W["mv1_b"], 0.2)

    # O(1) eqidx pass-throughs (256 dims)
    eq = obs_np[:, OFF_EQIDX:OFF_EQIDX + 7]
    pass_rows = []
    for b in range(B):
        parts = []
        for idx_slot in (0, 1):
            k = int(eq[b, idx_slot])
            if 0 <= k < 55 and inv_g[b, k] != NH_PAD_GLYPH:
                parts.append(torch.cat([inv_out[b, k], sfeat[b, k]], dim=0))
            else:
                parts.append(torch.zeros(40, device=dev, dtype=torch.float64))
        nworn = int(eq[b, 6])
        if nworn > 0:
            wmask = (inv_g[b] != NH_PAD_GLYPH) & (sf_np[b, :, 9] > 0.5)
            if wmask.any():
                parts.append(inv_out[b, torch.tensor(wmask, device=dev)].sum(dim=0) / float(nworn))
            else:
                parts.append(torch.zeros(16, device=dev, dtype=torch.float64))
        else:
            parts.append(torch.zeros(16, device=dev, dtype=torch.float64))
        for a in range(4):
            k = int(eq[b, 2 + a])
            if 0 <= k < 55 and inv_g[b, k] != NH_PAD_GLYPH:
                parts.append(torch.cat([inv_out[b, k], sfeat[b, k]], dim=0))
            else:
                parts.append(torch.zeros(40, device=dev, dtype=torch.float64))
        pass_rows.append(torch.cat(parts, dim=0))
    inv_pass = torch.stack(pass_rows, dim=0)

    # 9. Monster and Item token streams
    def stream_ref(list_off, is_mon, rw, rb, w1, b1):
        raw = obs_np[:, list_off:list_off + 128].reshape(B, 16, 8)
        row = raw[:, :, 0].astype(np.int64) | (raw[:, :, 1].astype(np.int64) << 8)
        if is_mon:
            g = np.where(row <= 0, -1, row - 1)
        else:
            g = np.where(row <= 0, -1, np.where(row < 454, NH_OBJ_LO + row - 1, NH_BODY_OFF + row - 454))
        act = g >= 0
        dx = raw[:, :, 2].view(np.int8).astype(np.float64)
        dy = raw[:, :, 3].view(np.int8).astype(np.float64)
        f4 = raw[:, :, 4].astype(np.int64)
        f5 = raw[:, :, 5].astype(np.int64)
        f6 = raw[:, :, 6].astype(np.int64)
        cheb = np.maximum(np.abs(dx), np.abs(dy))
        sc = np.zeros((B, 16, 16), dtype=np.float64)
        sc[:, :, 0] = np.where(act, np.clip(dx / 40.0, -1.0, 1.0), 0.0)
        sc[:, :, 1] = np.where(act, np.clip(dy / 11.0, -1.0, 1.0), 0.0)
        sc[:, :, 2] = np.where(act, np.minimum(cheb, 15.0) / 15.0, 0.0)
        sc[:, :, 3] = np.where(act, np.arange(16)[None, :] / 15.0, 0.0)
        if is_mon:
            sc[:, :, 4] = np.where(act & ((f4 & 1) != 0), 1.0, 0.0)
            sc[:, :, 5] = np.where(act & ((f4 & 8) != 0), 1.0, 0.0)
            sc[:, :, 6] = np.where(act & ((f4 & 4) != 0), 1.0, 0.0)
            sc[:, :, 7] = np.where(act & (cheb <= 1), 1.0, 0.0)
            sc[:, :, 8] = np.where(act, np.minimum(f5 * 0.04, 1.0), 0.0)
            sc[:, :, 9] = np.where(act, np.minimum(f6 / 24.0, 1.0), 0.0)
            hb = np.where(act, haz_lut[(np.maximum(row - 1, 0)) % 381], 0)
            for hz in range(4):
                sc[:, :, 10 + hz] = ((hb >> hz) & 1).astype(np.float64)
        else:
            sc[:, :, 4] = np.where(act & ((f5 & 1) != 0), 1.0, 0.0)
            sc[:, :, 5] = np.where(act & ((f5 & 2) != 0), 1.0, 0.0)
        g_safe = torch.tensor(np.maximum(g, 0), device=dev, dtype=torch.long)
        emb = torch.where(torch.tensor(act, device=dev).unsqueeze(-1),
                          e_eff[g_safe], torch.zeros((B, 16, 32), device=dev, dtype=torch.float64))
        tok = torch.cat([emb, torch.tensor(sc, device=dev, dtype=torch.float64)], dim=-1)
        rep = torch.relu(torch.einsum("bki,oi->bko", tok, rw) + rb)
        pool = fused_pool_ref(rep, torch.tensor(act, device=dev), w1, b1, 0.25)
        g0 = torch.where(torch.tensor(act[:, 0], device=dev).unsqueeze(-1),
                         rep[:, 0, :], torch.zeros((B, 16), device=dev, dtype=torch.float64))
        if is_mon:
            return torch.cat([pool, g0], dim=-1)
        uf_mask = torch.tensor(act & (sc[:, :, 4] > 0.5), device=dev).unsqueeze(-1)
        uf = (rep * uf_mask.to(rep.dtype)).sum(dim=1)
        return torch.cat([pool, g0, uf], dim=-1)

    mon_slice = stream_ref(OFF_TOKM, True, W["mr_w"], W["mr_b"], W["mm1_w"], W["mm1_b"])
    item_slice = stream_ref(OFF_TOKI, False, W["ir_w"], W["ir_b"], W["im1_w"], W["im1_b"])

    # 10. Concat (1570 live + 14 zeros = 1584) + trunk proj
    pad14 = torch.zeros((B, 14), device=dev, dtype=torch.float64)
    concat = torch.cat([
        loc_out, glb_out, bl_out, bl_feats, msg_out, sp_slice,
        ide_out, inv_pool, inv_pass, mon_slice, item_slice, pad14
    ], dim=-1)
    assert concat.shape == (B, 1584)
    enc_out = torch.relu(concat @ W["proj_w"].T + W["proj_b"])

    # 11. Pointer decoder
    tmp = enc_out @ W["dec_lin_w"].T  # (B, 80)
    q = (enc_out @ W["dec_q_w"].T).reshape(B, NH_QHEADS, NH_INV_HID)
    kmat = torch.einsum("bni,oi->bno", inv_out, W["dec_k_w"])
    qn = torch.sqrt((q * q).sum(dim=-1) + 0.0) + 1e-6  # exact match: sqrt(sum(q^2)) + 1e-6
    q_inv = q[:, :NH_HEADS, :]
    qn_inv = qn[:, :NH_HEADS].unsqueeze(-1)
    tau = torch.exp(W["dec_tau"][:NH_HEADS])[None, :, None]
    slot_logits = tau * torch.einsum("bhd,bid->bhi", q_inv, kmat) / qn_inv  # (B, 12, 55)
    sp_logits = 0.25 * torch.einsum("bd,bsd->bs", q[:, NH_HEADS, :], spk_keys)  # (B, 8)
    dec_out = torch.cat([
        tmp[:, :NH_ACTIONS],
        slot_logits.reshape(B, NH_HEADS * NH_INV),
        tmp[:, NH_ACTIONS:NH_DEC_LIN - 1],
        sp_logits,
        tmp[:, NH_DEC_LIN - 1:NH_DEC_LIN],
    ], dim=-1)
    assert dec_out.shape == (B, NH_DEC_OD + 1)
    return enc_out, dec_out, concat, inv_out, spk_keys


def make_stress_obs(B, rng):
    """Build edge-case batch covering ALL Astra Gate 2 stress cases."""
    obs = np.zeros((B, OBS_SIZE), dtype=np.uint8)
    # Default all inv/invtrue to PAD, eqidx to 255, terr_lm dx to -128
    for s in range(NH_INV):
        obs[:, OFF_INV + 2*s] = NH_PAD_GLYPH & 0xff
        obs[:, OFF_INV + 2*s + 1] = NH_PAD_GLYPH >> 8
        obs[:, OFF_INVTRUE + 2*s] = NH_PAD_GLYPH & 0xff
        obs[:, OFF_INVTRUE + 2*s + 1] = NH_PAD_GLYPH >> 8
    obs[:, OFF_EQIDX:OFF_EQIDX + 6] = 255
    for t in range(12):
        obs[:, OFF_TERR_LM + 2*t] = 0x80  # -128 absent

    def set_i32(b, off, val):
        v = int(val) & 0xffffffff
        obs[b, off:off+4] = [v & 0xff, (v >> 8) & 0xff, (v >> 16) & 0xff, (v >> 24) & 0xff]

    def set_inv(b, s, g, gt=NH_PAD_GLYPH, buc=1, spe=-128, quan=1, flg=0):
        obs[b, OFF_INV + 2*s] = g & 0xff
        obs[b, OFF_INV + 2*s + 1] = g >> 8
        obs[b, OFF_INVTRUE + 2*s] = gt & 0xff
        obs[b, OFF_INVTRUE + 2*s + 1] = gt >> 8
        st = obs[b, OFF_INVST + 8*s:OFF_INVST + 8*(s+1)]
        st[0] = buc & 0xff
        st[1] = spe & 0xff
        st[2] = quan & 0xff
        st[3] = 1
        st[4] = 2
        st[5] = flg & 0xff
        st[6] = 1

    def set_spell(b, s, sid, lev=2, fail=15, know=5000):
        off = OFF_EXTRA + 4 * (20 + 2 + 1 + 4 * s)
        set_i32(b, off, sid)
        set_i32(b, off + 4, lev)
        set_i32(b, off + 8, fail)
        set_i32(b, off + 12, know)

    def set_mon(b, k, sp, dx, dy, flags=1, diff=5, speed=12):
        off = OFF_TOKM + 8 * k
        row = sp + 1
        obs[b, off] = row & 0xff; obs[b, off + 1] = row >> 8
        obs[b, off + 2] = dx & 0xff; obs[b, off + 3] = dy & 0xff
        obs[b, off + 4] = flags; obs[b, off + 5] = diff; obs[b, off + 6] = speed

    def set_item(b, k, row, dx, dy, flags=0):
        off = OFF_TOKI + 8 * k
        obs[b, off] = row & 0xff; obs[b, off + 1] = row >> 8
        obs[b, off + 2] = dx & 0xff; obs[b, off + 3] = dy & 0xff
        obs[b, off + 5] = flags

    for b in range(B):
        # Blstats & identity
        set_i32(b, OFF_BLSTATS + 0, rng.integers(0, 79))
        set_i32(b, OFF_BLSTATS + 4, rng.integers(0, 21))
        set_i32(b, OFF_BLSTATS + 40, rng.integers(5, 50))
        set_i32(b, OFF_BLSTATS + 44, rng.integers(50, 120))
        set_i32(b, OFF_BLSTATS + 56, rng.integers(0, 30))
        set_i32(b, OFF_BLSTATS + 60, rng.integers(10, 60))
        set_i32(b, OFF_BLSTATS + 84, rng.integers(0, 7))
        set_i32(b, OFF_BLSTATS + 92, rng.integers(0, 8))
        set_i32(b, OFF_BLSTATS + 100, rng.integers(0, 8192))
        set_i32(b, OFF_BLSTATS + 104, rng.integers(-1, 2))
        role_off = OFF_EXTRA + 4 * (2 + 18 + 2 + 1 + 32 + 2)
        set_i32(b, role_off + 4 * int(rng.integers(0, 13)), 1)
        set_i32(b, role_off + 4 * (13 + int(rng.integers(0, 5))), 1)
        set_i32(b, role_off + 4 * (18 + int(rng.integers(0, 2))), 1)
        set_i32(b, OFF_EXTRA + 4 * 77, int(rng.integers(0, 256)))

        # Crop: fill with varied glyphs including shopkeeper, detected, invis, boulder, pits, doors, stairs
        crop_pool = [2359, 2360, 2378, 2380, 2371, 2374, 2376, 2377, 2382, 2383,
                     2386, 2390, 2389, 2387, 2388, NH_PAD_GLYPH, 2391, 2393, 2411,
                     2413, 2401, 2353, 1916, 1150, 42, 423, NH_PM_SHOPKEEPER, 763+10, 762, 3000]
        for p in range(81):
            g = crop_pool[(b * 13 + p) % len(crop_pool)]
            obs[b, OFF_CROP + 2*p] = g & 0xff
            obs[b, OFF_CROP + 2*p + 1] = g >> 8
            if p % 3 == 0:
                obs[b, OFF_CROP_PEACE + (p >> 3)] |= (1 << (p & 7))

        # Terrain radar landmarks + sectors (including outer counts > 255 in u16!)
        for t in range(12):
            if (b + t) % 3 != 0:
                obs[b, OFF_TERR_LM + 2*t] = int(rng.integers(-40, 41)) & 0xff
                obs[b, OFF_TERR_LM + 2*t + 1] = int(rng.integers(-10, 11)) & 0xff
        obs[b, OFF_TERR_SEC8:OFF_TERR_SEC8 + 432] = rng.integers(0, 50, size=432, dtype=np.uint8)
        for idx in range(8 * 18):
            cnt = int(rng.integers(0, 400))  # exercises > 255 u16!
            obs[b, OFF_TERR_SEC16 + 2*idx] = cnt & 0xff
            obs[b, OFF_TERR_SEC16 + 2*idx + 1] = cnt >> 8

        # Edge-case dispatch by sample index b
        case = b % 8
        if case == 0:
            # All-PAD everything + empty message!
            pass
        elif case == 1:
            # Single active slot at boundary index 54 (crosses warp boundary 32!) + 1 mon + 1 item + 1 spell (know=0!)
            set_inv(b, 54, NH_OBJ_LO + 282, NH_OBJ_LO + 282, buc=2, spe=3, quan=2, flg=2)
            obs[b, OFF_EQIDX + 0] = 54
            set_mon(b, 0, 267, 1, -1, flags=2, diff=10, speed=12)
            set_item(b, 0, 283, 0, 0, flags=1)  # underfoot item!
            set_spell(b, 0, 310, lev=1, fail=0, know=0)  # retention=0 spell!
            msg = b"abc"
            obs[b, OFF_MSG:OFF_MSG + len(msg)] = list(msg)
        elif case == 2:
            # Noncontiguous active slots crossing 32 boundary + EXACT TIE-BREAKING duplicate slots!
            # Slots 3 and 35 are IDENTICAL -> exact equal positive preactivations!
            for s in (3, 35):
                set_inv(b, s, NH_OBJ_LO + 100, NH_PAD_GLYPH, buc=1, spe=0, quan=1, flg=1)
            set_inv(b, 31, NH_OBJ_LO + 180, NH_OBJ_LO + 180, buc=2, spe=1, quan=1, flg=1)  # amulet
            set_inv(b, 32, NH_OBJ_LO + 155, NH_PAD_GLYPH, buc=1, spe=2, quan=1, flg=1)  # ring0
            set_inv(b, 53, NH_OBJ_LO + 160, NH_OBJ_LO + 160, buc=0, spe=-2, quan=1, flg=1) # ring1
            set_inv(b, 0,  NH_OBJ_LO + 208, NH_OBJ_LO + 208, buc=1, spe=0, quan=1, flg=1)  # eyewear
            set_inv(b, 19, NH_OBJ_LO + 10,  NH_PAD_GLYPH, buc=1, spe=4, quan=1, flg=2|8)   # wield+quiver same slot!
            obs[b, OFF_EQIDX:OFF_EQIDX + 7] = [19, 19, 31, 32, 53, 0, 6]
            # Duplicate monsters at k=1 and k=4 for tie-breaking!
            set_mon(b, 1, 15, 2, 2, flags=5, diff=4, speed=12)
            set_mon(b, 4, 15, 2, 2, flags=5, diff=4, speed=12)
            # Duplicate items at k=2 and k=7 (both underfoot!)
            set_item(b, 2, 100, 0, 0, flags=1)
            set_item(b, 7, 100, 0, 0, flags=1)
            # Duplicate spells at s=2 and s=5
            set_spell(b, 2, 315, lev=3, fail=20, know=10000)
            set_spell(b, 5, 315, lev=3, fail=20, know=10000)
            msg = b"aaa aaa aaa repeat trigram repeat trigram!"
            obs[b, OFF_MSG:OFF_MSG + len(msg)] = list(msg)
        elif case == 3:
            # Full 55/55 inventory + 16/16 mon + 16/16 item + 8/8 spell + full 128B msg
            nworn = 0
            for s in range(55):
                flg = 1 if s % 7 == 0 else (2 if s == 1 else (8 if s == 2 else 0))
                if flg & 1:
                    nworn += 1
                set_inv(b, s, NH_OBJ_LO + (s * 7) % 450,
                        NH_OBJ_LO + (s * 7) % 450 if s % 2 == 0 else NH_PAD_GLYPH,
                        buc=s % 4, spe=(s % 15) - 7, quan=(s * 3) % 35, flg=flg)
            obs[b, OFF_EQIDX:OFF_EQIDX + 7] = [1, 2, 255, 255, 255, 255, nworn]
            for k in range(16):
                set_mon(b, k, (k * 19) % 381, k - 8, (k % 5) - 2, flags=1 + (k % 15), diff=k+1, speed=12)
                set_item(b, k, 1 + (k * 29) % 800, k - 8, (k % 5) - 2, flags=1 if k < 2 else 0)
            for s in range(8):
                set_spell(b, s, 300 + s, lev=1 + (s % 7), fail=s * 10, know=2000 * s)
            msg = (b"You hit the orc! The orc misses. " * 4)[:127]
            obs[b, OFF_MSG:OFF_MSG + len(msg)] = list(msg)
        else:
            # Random realistic sparse case
            n_inv = int(rng.integers(1, 15))
            slots = rng.choice(55, size=n_inv, replace=False)
            nworn = 0
            for idx_i, s in enumerate(slots):
                flg = 2 if idx_i == 0 else (1 if idx_i < 3 else 0)
                if flg & 1:
                    nworn += 1
                set_inv(b, int(s), NH_OBJ_LO + int(rng.integers(0, 440)),
                        NH_OBJ_LO + int(rng.integers(0, 440)) if idx_i % 2 == 0 else NH_PAD_GLYPH,
                        buc=int(rng.integers(0, 4)), spe=int(rng.integers(-5, 6)), quan=int(rng.integers(1, 10)), flg=flg)
            obs[b, OFF_EQIDX + 0] = int(slots[0])
            obs[b, OFF_EQIDX + 6] = nworn
            for k in range(int(rng.integers(1, 6))):
                set_mon(b, k, int(rng.integers(0, 381)), int(rng.integers(-20, 21)), int(rng.integers(-10, 11)), flags=1)
            for k in range(int(rng.integers(1, 6))):
                set_item(b, k, int(rng.integers(1, 600)), int(rng.integers(-20, 21)), int(rng.integers(-10, 11)), flags=1 if k == 0 else 0)
            for s in range(int(rng.integers(1, 4))):
                set_spell(b, s, 305 + s, lev=2, fail=25, know=8000)
            msg = b"Welcome to NetHack!"
            obs[b, OFF_MSG:OFF_MSG + len(msg)] = list(msg)
    return obs


def main():
    assert torch.cuda.is_available(), "CUDA required"
    lib = load_lib()
    assert lib.nh_obs_size() == OBS_SIZE
    assert lib.nh_concat() == 1584
    assert lib.nh_concat_raw() == 1570
    assert lib.nh_terrf() == NH_TERRF
    assert lib.nh_msg_hid() == NH_MSG_HID

    B, H = 16, 32
    lib.nh_init(B, H)

    locc_lut = np.zeros(NH_GLYPH_VOCAB, dtype=np.uint8)
    haz_lut = np.zeros(381, dtype=np.uint8)
    lib.nh_get_locc_lut(locc_lut.ctypes.data)
    lib.nh_get_haz_lut(haz_lut.ctypes.data)

    # Set non-zero random weights (including zero-init tables like ekind/esub/invt/ide!) so EVERY grad is exercised!
    rng = np.random.default_rng(20261230)
    torch.manual_seed(20261230)
    W_f32 = {}
    W_f64 = {}
    all_specs = []
    for name, shp in ENC_WEIGHTS + DEC_WEIGHTS:
        if name == "proj_w": shp = (H, 1584)
        elif name == "proj_b": shp = (H,)
        elif name == "dec_lin_w": shp = (NH_DEC_PAD, H)
        elif name == "dec_q_w": shp = (NH_QHEADS * NH_INV_HID, H)
        all_specs.append((name, shp))
        n_c = getattr(lib, f"nh_numel_{name}")()
        assert n_c == int(np.prod(shp)), f"{name}: C numel {n_c} != {np.prod(shp)}"
        scale = 0.25 if name != "dec_tau" else 0.5
        t = (torch.randn(shp, device="cuda", dtype=torch.float32) * scale).contiguous()
        if name == "dec_tau":
            t = torch.linspace(0.5, 2.0, 16, device="cuda", dtype=torch.float32)
        getattr(lib, f"nh_set_{name}")(t.data_ptr())
        W_f32[name] = t
        W_f64[name] = t.double().detach().clone().requires_grad_(True)

    obs_u8 = make_stress_obs(B, rng)
    obs_f32 = torch.tensor(obs_u8.astype(np.float32), device="cuda").contiguous()

    # 1. Poison concat before forward to verify alignment pad [1570:1584] is zeroed!
    lib.nh_poison_concat(B, 99.5)
    out_cuda = torch.empty((B, H), device="cuda", dtype=torch.float32)
    dec_cuda = torch.empty((B, NH_DEC_OD + 1), device="cuda", dtype=torch.float32)
    concat_cuda = torch.empty((B, 1584), device="cuda", dtype=torch.float32)
    inv_cuda = torch.empty((B, NH_INV, NH_INV_HID), device="cuda", dtype=torch.float32)
    spk_cuda = torch.empty((B, NH_SPELL_SLOTS, NH_SPKEY), device="cuda", dtype=torch.float32)

    lib.nh_dec_forward(dec_cuda.data_ptr(), obs_f32.data_ptr(), B)
    lib.nh_get_concat(concat_cuda.data_ptr(), B)
    lib.nh_get_invout(inv_cuda.data_ptr(), B)
    lib.nh_get_spk_keys(spk_cuda.data_ptr(), B)

    # Check alignment padding is strictly 0.0
    pad_max = concat_cuda[:, 1570:1584].abs().max().item()
    assert pad_max == 0.0, f"Alignment pad not zeroed! max={pad_max}"

    enc_ref, dec_ref, concat_ref, inv_ref, spk_ref = torch_v7_forward(obs_u8, W_f64, locc_lut, haz_lut)

    is_bf16 = bool(lib.nh_is_bf16())
    fwd_tol = 8e-2 if is_bf16 else 1e-4
    grad_abs_tol = 5e-2 if is_bf16 else 2e-3
    grad_rel_tol = 5e-2 if is_bf16 else 2e-3
    print(f"Running V7-Lean parity suite ({'BF16' if is_bf16 else 'FP32'}) via {LIB_PATH}")

    inv_err = (inv_cuda.double() - inv_ref).abs().max().item()
    spk_err = (spk_cuda.double() - spk_ref).abs().max().item()
    cat_err = (concat_cuda.double() - concat_ref).abs().max().item()
    dec_err = (dec_cuda.double() - dec_ref).abs().max().item()
    print(f"[Forward vs PyTorch FP64] inv_out={inv_err:.2e} spk_keys={spk_err:.2e} concat={cat_err:.2e} dec_out={dec_err:.2e}")
    assert inv_err < fwd_tol and spk_err < fwd_tol and cat_err < fwd_tol and dec_err < fwd_tol, "Forward parity failed!"

    # 2. Test 3 loss regimes: (a) combined enc+dec, (b) pointer-only, (c) pool-only (enc-only), (d) all-negative preacts
    for mode in ("combined", "pointer_only", "pool_only"):
        for v in W_f64.values():
            if v.grad is not None:
                v.grad.zero_()
        enc_ref, dec_ref, _, _, _ = torch_v7_forward(obs_u8, W_f64, locc_lut, haz_lut)

        glogits = torch.randn((B, NH_DEC_OD), device="cuda", dtype=torch.float32) * (0.0 if mode == "pool_only" else 0.3)
        gvalue = torch.randn((B, 1), device="cuda", dtype=torch.float32) * (0.0 if mode == "pool_only" else 0.3)
        genc_extra = torch.randn((B, H), device="cuda", dtype=torch.float32) * (0.0 if mode == "pointer_only" else 0.3)

        if mode == "pointer_only":
            # Only slot + spell pointer logits (zero linear verb/dir/value grads)
            glogits[:, :NH_ACTIONS] = 0.0
            glogits[:, NH_ACTIONS + NH_HEADS * NH_INV:NH_SPELL_BASE] = 0.0
            gvalue.zero_()

        loss = ((dec_ref[:, :NH_DEC_OD] * glogits.double()).sum()
                + (dec_ref[:, NH_DEC_OD:NH_DEC_OD + 1] * gvalue.double()).sum()
                + (enc_ref * genc_extra.double()).sum())
        loss.backward()

        # Run CUDA backward
        lib.nh_dec_forward(dec_cuda.data_ptr(), obs_f32.data_ptr(), B)
        if mode == "pool_only":
            lib.nh_zero_dec_keygrads(B)
            lib.nh_backward(genc_extra.data_ptr(), B)
        else:
            dinput = torch.empty((B, H), device="cuda", dtype=torch.float32)
            lib.nh_dec_backward(glogits.data_ptr(), gvalue.data_ptr(), dinput.data_ptr(), B)
            genc_tot = (dinput + genc_extra).contiguous()
            lib.nh_backward(genc_tot.data_ptr(), B)

        worst_name, worst_abs, worst_rel = "", 0.0, 0.0
        check_list = ENC_WEIGHTS if mode == "pool_only" else (ENC_WEIGHTS + DEC_WEIGHTS)
        for name, _ in check_list:
            shp = W_f64[name].shape
            gc = torch.empty(shp, device="cuda", dtype=torch.float32)
            getattr(lib, f"nh_grad_{name}")(gc.data_ptr())
            gr = W_f64[name].grad
            if gr is None:
                gr = torch.zeros_like(W_f64[name])
            diff = (gc.double() - gr).abs()
            ma = diff.max().item()
            denom = max(gr.abs().max().item(), 1e-6)
            mr = ma / denom
            if ma > worst_abs:
                worst_abs, worst_rel, worst_name = ma, mr, name
            assert (ma < grad_abs_tol and mr < grad_rel_tol) or ma < (5e-3 if is_bf16 else 2e-5), (
                f"Mode={mode} GRAD MISMATCH in {name}: max_abs={ma:.3e}, max_rel={mr:.3e}, ref_max={denom:.3e}"
            )
        print(f"[Backward {mode:12s} vs PyTorch FP64] ALL {len(check_list)} tensors PASS! worst={worst_name} abs={worst_abs:.2e} rel={worst_rel:.2e}")

    # 3. All-negative preactivation test on fused entity weights (mv1_b/mm1_b/im1_b/spm1_b = -100)
    saved_b = {}
    for bname in ("mv1_b", "mm1_b", "im1_b", "spm1_b"):
        saved_b[bname] = W_f32[bname].clone()
        neg = torch.full_like(W_f32[bname], -100.0)
        getattr(lib, f"nh_set_{bname}")(neg.data_ptr())
        W_f64[bname] = neg.double().detach().clone().requires_grad_(True)
    for v in W_f64.values():
        if v.grad is not None:
            v.grad.zero_()
    enc_ref, dec_ref, _, _, _ = torch_v7_forward(obs_u8, W_f64, locc_lut, haz_lut)
    glogits = torch.randn((B, NH_DEC_OD), device="cuda", dtype=torch.float32) * 0.2
    gvalue = torch.randn((B, 1), device="cuda", dtype=torch.float32) * 0.2
    ((dec_ref[:, :NH_DEC_OD] * glogits.double()).sum() + (dec_ref[:, -1:] * gvalue.double()).sum()).backward()
    lib.nh_dec_forward(dec_cuda.data_ptr(), obs_f32.data_ptr(), B)
    dinput = torch.empty((B, H), device="cuda", dtype=torch.float32)
    lib.nh_dec_backward(glogits.data_ptr(), gvalue.data_ptr(), dinput.data_ptr(), B)
    lib.nh_backward(dinput.data_ptr(), B)
    for nm in ("mv1_w", "mv1_b", "mm1_w", "mm1_b", "im1_w", "im1_b", "spm1_w", "spm1_b"):
        gc = torch.empty(W_f64[nm].shape, device="cuda", dtype=torch.float32)
        getattr(lib, f"nh_grad_{nm}")(gc.data_ptr())
        assert gc.abs().max().item() == 0.0, f"All-negative preact {nm} grad non-zero: {gc.abs().max().item()}"
    print("[All-Negative Preactivations] PASS (strictly 0.0 grads across all 4 fused entity pools!)")
    # Restore biases
    for bname, val in saved_b.items():
        getattr(lib, f"nh_set_{bname}")(val.data_ptr())
        W_f64[bname] = val.double().detach().clone().requires_grad_(True)

    # 4. Central Finite-Difference spot check on EVERY SINGLE ONE of the 42 tensors (FP32 only)!
    glogits = torch.randn((B, NH_DEC_OD), device="cuda", dtype=torch.float32) * 0.2
    gvalue = torch.randn((B, 1), device="cuda", dtype=torch.float32) * 0.2
    if not is_bf16:
        lib.nh_dec_forward(dec_cuda.data_ptr(), obs_f32.data_ptr(), B)
        dinput = torch.empty((B, H), device="cuda", dtype=torch.float32)
        lib.nh_dec_backward(glogits.data_ptr(), gvalue.data_ptr(), dinput.data_ptr(), B)
        lib.nh_backward(dinput.data_ptr(), B)

        eps_fd = 1e-3
        fd_worst = 0.0
        fd_checked = 0
        for name, shp in all_specs:
            gc = torch.empty(shp, device="cuda", dtype=torch.float32)
            getattr(lib, f"nh_grad_{name}")(gc.data_ptr())
            g_flat = gc.reshape(-1)
            w_orig = W_f32[name].clone()
            nz = torch.topk(g_flat.abs(), k=min(3, g_flat.numel())).indices.tolist()
            for idx in nz:
                if g_flat[idx].abs().item() < 1e-5:
                    continue
                wp = w_orig.clone(); wp.reshape(-1)[idx] += eps_fd
                getattr(lib, f"nh_set_{name}")(wp.data_ptr())
                lib.nh_dec_forward(dec_cuda.data_ptr(), obs_f32.data_ptr(), B)
                lp = ((dec_cuda[:, :NH_DEC_OD].double() * glogits.double()).sum()
                      + (dec_cuda[:, -1:].double() * gvalue.double()).sum()).item()
                wm = w_orig.clone(); wm.reshape(-1)[idx] -= eps_fd
                getattr(lib, f"nh_set_{name}")(wm.data_ptr())
                lib.nh_dec_forward(dec_cuda.data_ptr(), obs_f32.data_ptr(), B)
                lm = ((dec_cuda[:, :NH_DEC_OD].double() * glogits.double()).sum()
                      + (dec_cuda[:, -1:].double() * gvalue.double()).sum()).item()
                fd = (lp - lm) / (2.0 * eps_fd)
                an = g_flat[idx].item()
                err = abs(fd - an) / max(abs(fd), abs(an), 1e-3)
                fd_worst = max(fd_worst, err)
                fd_checked += 1
                assert err < 2e-2, f"FD mismatch on {name}[{idx}]: fd={fd:.6f} an={an:.6f} rel={err:.3e}"
            getattr(lib, f"nh_set_{name}")(w_orig.data_ptr())
        print(f"[Central Finite-Diff] PASS across all 42 tensors ({fd_checked} active coords checked, worst rel_err={fd_worst:.2e})")
    else:
        print("[Central Finite-Diff] skipped in BF16 mode (eps=1e-3 below BF16 ULP)")

    # 5. 8x CUDA Graph Replay Determinism (eager-vs-graph + varying poison every replay!)
    enc_grad_buf = torch.empty((B, H), device="cuda", dtype=torch.float32)
    rc = lib.nh_graph_replay_test(
        obs_f32.data_ptr(), glogits.data_ptr(), gvalue.data_ptr(),
        dec_cuda.data_ptr(), enc_grad_buf.data_ptr(), B, 8
    )
    assert rc == 0, f"CUDA Graph 8x replay determinism failed with rc={rc}!"
    print("[CUDA Graph 8x Replay Determinism] PASS (0-bit diff eager vs graph + varying poison across out + enc/dec grads!)")
    print("\nALL V7-LEAN PYTORCH FP64 / FINITE-DIFF / EDGE-CASE / CUDA-GRAPH GATES PASSED!")


if __name__ == "__main__":
    main()
