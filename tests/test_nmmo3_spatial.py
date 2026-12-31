#!/usr/bin/env python3
"""Independent PyTorch autograd parity test for NMMO3 Spatial MLP (FP32 + BF16)."""
import os
import sys
import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

N3_MAP_W = 15
N3_MAP_H = 11
N3_NFEAT = 10
N3_MAP_SIZE = N3_MAP_H * N3_MAP_W * N3_NFEAT
N3_PLAYER = 47
N3_REWARD = 10
OBS_SIZE = N3_MAP_SIZE + N3_PLAYER + N3_REWARD
WIDTH = 2048
B = 64
H = 64


def clamp(v, hi):
    return 0 if v < 0 else (hi if v > hi else v)


def valid_item(iid):
    return 1 <= iid <= 84 and (iid % 17) != 0


def py_extract_ref(obs_np: np.ndarray) -> np.ndarray:
    out = np.zeros((obs_np.shape[0], WIDTH), dtype=np.float32)
    for b in range(obs_np.shape[0]):
        row = obs_np[b]
        nearest = [0x7FFFFFFF] * (12 * 9)
        records = []
        cnt_enemies = 0
        cnt_items = 0
        for i in range(165):
            c = row[i * 10 : (i + 1) * 10]
            season = clamp(int(c[0]), 3)
            terr = clamp(int(c[1]), 3)
            itype = clamp(int(c[2]), 16)
            itier = clamp(int(c[3]), 4)
            etype = clamp(int(c[4]), 2)
            eelem = clamp(int(c[5]), 4)
            dlvl = clamp(int(c[6]), 4)
            hpb = clamp(int(c[7]), 4)
            anim = clamp(int(c[8]), 6)
            d = clamp(int(c[9]), 3)

            t = out[b, i * 8 : (i + 1) * 8]
            t[0] = terr / 3.0
            t[1] = season / 3.0
            t[2] = itype / 16.0
            t[3] = (itier + 1) * 0.2 if itype > 0 else 0.0
            t[4] = 1.0 if etype == 2 else (-1.0 if (etype == 1 and i != 82) else 0.0)
            t[5] = (dlvl + 1) * 0.2 if etype > 0 else 0.0
            t[6] = (hpb + 1) * 0.2 if etype > 0 else 0.0
            t[7] = (1 + eelem + 5 * d + 20 * anim) / 140.0 if etype > 0 else 0.0

            dx = (i % 15) - 7
            dy = (i // 15) - 5
            adx, ady = abs(dx), abs(dy)
            dist = adx + ady
            sx = (1 if dx > 0 else (-1 if dx < 0 else 0))
            sy = (1 if dy > 0 else (-1 if dy < 0 else 0))
            reg = (1 + sy) * 3 + (1 + sx)
            key = (dist << 16) | (adx << 12) | i

            cats = []
            if terr == 3:
                cats.append(0)
            if itype >= 12:
                cats.append(1)
            elif itype == 11:
                cats.append(2)
            elif 1 <= itype <= 3:
                cats.append(3)
            elif itype in (4, 5):
                cats.append(4)
            elif itype == 6:
                cats.append(5)
            elif 7 <= itype <= 10:
                cats.append(6)
            if itype > 0 and itier >= 2:
                cats.append(7)
            if itype > 0:
                cnt_items += 1
            if etype == 2:
                cnt_enemies += 1
                cats.append(8 if dlvl <= 1 else 9)
                if hpb <= 1:
                    cats.append(10)
            elif etype == 1 and i != 82:
                cats.append(11)
            for cat in cats:
                idx = cat * 9 + reg
                if key < nearest[idx]:
                    nearest[idx] = key
            if etype > 0 and i != 82:
                records.append(key)

        for i in range(108):
            k = nearest[i]
            cell = 82 if k == 0x7FFFFFFF else (k & 255)
            r = out[b, 1320 + 3 * i : 1320 + 3 * i + 3]
            r[0] = 1.0 if k != 0x7FFFFFFF else 0.0
            r[1] = ((cell % 15) - 7) / 7.0
            r[2] = ((cell // 15) - 5) / 5.0

        records.sort()
        for e, k in enumerate(records[:8]):
            cell = k & 255
            c = row[cell * 10 : (cell + 1) * 10]
            etype = clamp(int(c[4]), 2)
            eelem = clamp(int(c[5]), 4)
            dlvl = clamp(int(c[6]), 4)
            hpb = clamp(int(c[7]), 4)
            anim = clamp(int(c[8]), 6)
            d = clamp(int(c[9]), 3)
            dx, dy = (cell % 15) - 7, (cell // 15) - 5
            adx, ady = abs(dx), abs(dy)
            dist = adx + ady
            r = out[b, 1644 + 24 * e : 1644 + 24 * (e + 1)]
            r[0] = 1.0
            r[1] = 1.0 if etype == 2 else 0.0
            r[2] = 1.0 if etype == 1 else 0.0
            r[3 + eelem] = 1.0
            r[8], r[9] = dx / 7.0, dy / 5.0
            r[10], r[11] = adx / 7.0, ady / 5.0
            r[12] = dist / 12.0
            r[13] = 1.0 if dist == 1 else 0.0
            r[14] = 1.0 if (adx <= 1 and ady <= 1 and dist > 0) else 0.0
            r[15] = 1.0 if dist <= 3 else 0.0
            r[16 + dlvl] = 1.0
            r[21], r[22], r[23] = hpb / 4.0, anim / 6.0, d / 3.0

        p = row[N3_MAP_SIZE : N3_MAP_SIZE + N3_PLAYER]
        tl = out[b, 1836:]
        cl, pl = float(p[1]), float(p[7])
        tl[0], tl[1], tl[2], tl[3] = cl / 40.0, pl / 40.0, min(cl, pl) / 40.0, (cl - pl) / 40.0
        tl[4], tl[5] = p[5] / 99.0, p[11] / 99.0
        inc = int(p[12])
        tl[6], tl[7] = clamp(inc, 5) / 5.0, (1.0 if inc > 1 else 0.0)
        tl[8], tl[9] = p[45] / 127.0, p[46] / 127.0
        tl[10] = clamp(int(row[82 * 10 + 0]), 3) / 3.0
        tl[11] = clamp(int(row[82 * 10 + 1]), 3) / 3.0
        tl[12 + clamp(int(p[2]), 4)] = 1.0
        tl[17 + clamp(int(p[3]), 3)] = 1.0
        tl[21 + clamp(int(p[4]), 6)] = 1.0
        tl[28 + clamp(int(p[8]), 4)] = 1.0
        tl[33 + clamp(int(p[9]), 5)] = 1.0
        tl[39], tl[40] = p[10] / 11.0, p[44]
        free_slots = has_sw = has_bw = has_tl = has_hb = 0
        for j in range(12):
            iid = int(p[18 + j])
            if iid <= 0:
                free_slots += 1
            elif valid_item(iid):
                it = iid % 17
                if it == 4:
                    has_sw = 1
                elif it == 5:
                    has_bw = 1
                elif it == 6:
                    has_tl = 1
                elif it == 11:
                    has_hb = 1
        tl[41:48] = [free_slots / 12.0, has_sw, has_bw, has_tl, has_hb, p[43], p[42] / 10.0]
        for j in range(5):
            iid = int(p[13 + j])
            if valid_item(iid):
                tr = (iid // 17) + 1
                it = iid % 17
                tl[48 + 4 * j : 48 + 4 * (j + 1)] = [
                    1.0, tr * 0.2, it / 16.0, 1.0 if it == 5 else (-1.0 if it == 6 else 0.0)
                ]
        for j in range(12):
            iid = int(p[18 + j])
            is_eq = int(p[30 + j])
            if valid_item(iid):
                tr = (iid // 17) + 1
                it = iid % 17
                tl[68 + 10 * j : 68 + 10 * (j + 1)] = [
                    1.0, 1.0 if is_eq != 0 else 0.0, tr * 0.2,
                    1.0 if 1 <= it <= 3 else 0.0, 1.0 if it == 4 else 0.0,
                    1.0 if it == 5 else 0.0, 1.0 if it == 6 else 0.0,
                    1.0 if 7 <= it <= 10 else 0.0, 1.0 if it == 11 else 0.0,
                    it / 16.0,
                ]
        for k in range(10):
            rv = int(row[N3_MAP_SIZE + N3_PLAYER + k])
            tl[188 + 2 * k] = 1.0 if rv == 1 else 0.0
            tl[188 + 2 * k + 1] = 1.0 if rv == 2 else 0.0
        tl[208], tl[209] = p[0] / 2.0, p[6] / 99.0
        tl[210] = min(cnt_enemies / 16.0, 1.0)
        tl[211] = min(cnt_items / 16.0, 1.0)
    return out


def verify(dump_dir: str, mode: str):
    obs = np.fromfile(f"{dump_dir}/obs.bin", dtype=np.float32).reshape(B, OBS_SIZE)
    feat_cu = np.fromfile(f"{dump_dir}/feat.bin", dtype=np.float32).reshape(B, WIDTH)
    w_np = np.fromfile(f"{dump_dir}/w.bin", dtype=np.float32).reshape(H, WIDTH)
    g_np = np.fromfile(f"{dump_dir}/g.bin", dtype=np.float32).reshape(B, H)
    out_cu = np.fromfile(f"{dump_dir}/out.bin", dtype=np.float32).reshape(B, H)
    dw_cu = np.fromfile(f"{dump_dir}/dw.bin", dtype=np.float32).reshape(H, WIDTH)

    feat_ref = py_extract_ref(obs)
    if mode == "fp32":
        feat_diff = float(np.max(np.abs(feat_cu - feat_ref)))
        assert feat_diff == 0.0, f"FP32 feature mismatch: {feat_diff}"

        x = torch.tensor(feat_ref, dtype=torch.float32)
        w = torch.tensor(w_np, dtype=torch.float32, requires_grad=True)
        g = torch.tensor(g_np, dtype=torch.float32)
        y = x @ w.t()
        (y * g).sum().backward()

        out_rel = float(np.linalg.norm(out_cu - y.detach().numpy()) / np.linalg.norm(y.detach().numpy()))
        dw_rel = float(np.linalg.norm(dw_cu - w.grad.numpy()) / np.linalg.norm(w.grad.numpy()))
        print(f"[PyTorch FP32] feat_max_diff={feat_diff:.3e} | out_rel_l2={out_rel:.3e} | dw_rel_l2={dw_rel:.3e}")
        assert out_rel < 1e-5, f"FP32 forward rel err too high: {out_rel}"
        assert dw_rel < 1e-5, f"FP32 dW rel err too high: {dw_rel}"
    else:
        feat_q = torch.tensor(feat_ref, dtype=torch.bfloat16).float().numpy()
        feat_diff = float(np.max(np.abs(feat_cu - feat_q)))
        assert feat_diff == 0.0, f"BF16 quantized feature mismatch: {feat_diff}"

        # Compare against FP32 reference (normalized L2 < 1%) AND BF16-quantized PyTorch
        x_f = torch.tensor(feat_ref, dtype=torch.float32)
        w_f = torch.tensor(w_np, dtype=torch.float32, requires_grad=True)
        g_f = torch.tensor(g_np, dtype=torch.float32)
        y_f = x_f @ w_f.t()
        (y_f * g_f).sum().backward()

        out_rel_fp32 = float(np.linalg.norm(out_cu - y_f.detach().numpy()) / np.linalg.norm(y_f.detach().numpy()))
        dw_rel_fp32 = float(np.linalg.norm(dw_cu - w_f.grad.numpy()) / np.linalg.norm(w_f.grad.numpy()))
        # Compare against FP32 reference (< 1%) AND quantized BF16 inputs accumulated in FP32
        x_q = torch.tensor(feat_q, dtype=torch.float32)
        w_q = torch.tensor(w_np, dtype=torch.bfloat16).float().requires_grad_(True)
        g_q = torch.tensor(g_np, dtype=torch.bfloat16).float()
        y_q = (x_q @ w_q.t()).to(torch.bfloat16).float()
        dw_q = (g_q.t() @ x_q).to(torch.bfloat16).float()
        out_rel_q = float(np.linalg.norm(out_cu - y_q.detach().numpy()) / np.linalg.norm(y_q.detach().numpy()))
        dw_rel_q = float(np.linalg.norm(dw_cu - dw_q.detach().numpy()) / np.linalg.norm(dw_q.detach().numpy()))
        print(f"[PyTorch BF16] feat_q_diff={feat_diff:.3e} | vs_fp32: out={out_rel_fp32:.3e} dw={dw_rel_fp32:.3e} | vs_bf16_ref: out={out_rel_q:.3e} dw={dw_rel_q:.3e}")
        assert out_rel_fp32 < 1e-2 and dw_rel_fp32 < 1e-2
        assert out_rel_q < 5e-3 and dw_rel_q < 5e-3


if __name__ == "__main__":
    verify(sys.argv[1], sys.argv[2])
