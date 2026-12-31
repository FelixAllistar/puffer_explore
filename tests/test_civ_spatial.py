#!/usr/bin/env python3
"""Independent PyTorch autograd parity test for Puffer Civilization Spatial MLP (FP32 + BF16)."""
import math
import sys
import numpy as np
import torch

B = 64
H = 64
OBS_SIZE = 576
WIDTH = 2048


def byte_val(row, idx):
    v = int(row[idx])
    return 0 if v < 0 else (255 if v > 255 else v)


def u32_val(row, off):
    return (
        byte_val(row, off)
        | (byte_val(row, off + 1) << 8)
        | (byte_val(row, off + 2) << 16)
        | (byte_val(row, off + 3) << 24)
    )


def tok_sig(tok):
    if tok == 0:
        return np.zeros(16, dtype=np.float32)
    return np.array(
        [-1.0 + (2.0 / 3.0) * ((tok >> (2 * k)) & 3) for k in range(16)],
        dtype=np.float32,
    )


def py_civ_extract(obs_np: np.ndarray) -> np.ndarray:
    out = np.zeros((obs_np.shape[0], WIDTH), dtype=np.float32)
    for b in range(obs_np.shape[0]):
        row = obs_np[b]
        if u32_val(row, 546) == 0:
            continue
        for i in range(169):
            b0 = byte_val(row, 2 * i)
            b1 = byte_val(row, 2 * i + 1)
            t = out[b, i * 8 : (i + 1) * 8]
            t[0] = (b0 & 3) / 3.0
            t[1] = ((b0 >> 2) & 7) / 7.0
            t[2] = ((b0 >> 5) & 7) / 7.0
            t[3] = (b1 & 3) / 3.0
            t[4] = ((b1 >> 2) & 3) / 3.0
            t[5] = 1.0 if (b1 & 16) else 0.0
            t[6] = 1.0 if (b1 & 32) else 0.0
            t[7] = (0.5 if (b1 & 64) else 0.0) + (0.25 if (b1 & 128) else 0.0)

        self_hp = byte_val(row, 546 + 6)
        self_fact = byte_val(row, 546 + 13) & 15
        for e in range(8):
            off = 338 + 16 * e
            tok = u32_val(row, off)
            if tok == 0:
                continue
            r = out[b, 1352 + 48 * e : 1352 + 48 * (e + 1)]
            r[0:16] = tok_sig(tok)
            dx = byte_val(row, off + 4) - 6
            dy = byte_val(row, off + 5) - 6
            adx, ady = abs(dx), abs(dy)
            app = byte_val(row, off + 6)
            nam = byte_val(row, off + 7)
            hp = byte_val(row, off + 8)
            weap = byte_val(row, off + 9)
            arm = byte_val(row, off + 10)
            car = byte_val(row, off + 11)
            anim = byte_val(row, off + 12)
            face = byte_val(row, off + 13)
            ff = byte_val(row, off + 14)
            stat = byte_val(row, off + 15)
            for k in range(8):
                r[16 + k] = 1.0 if ((app >> k) & 1) else 0.0
                r[24 + k] = 1.0 if ((nam >> k) & 1) else 0.0
            r[32] = dx / 6.0
            r[33] = dy / 6.0
            r[34] = (adx + ady) / 12.0
            r[35] = max(adx, ady) / 6.0
            r[36] = 1.0
            r[37] = hp / 32.0
            r[38] = weap / 3.0
            r[39] = arm / 3.0
            r[40] = car / 4.0
            r[41] = anim / 7.0
            r[42] = face / 7.0
            r[43] = (ff & 15) / 4.0
            r[44] = stat / 255.0
            r[45] = 1.0 if max(adx, ady) == 1 else 0.0
            r[46] = 1.0 if ((ff >> 4) & 15) == self_fact else 0.0
            r[47] = (hp - self_hp) / 32.0

        for e in range(8):
            off = 466 + 10 * e
            tok = u32_val(row, off)
            kind = byte_val(row, off + 4)
            if tok == 0 or kind <= 0 or kind > 7:
                continue
            r = out[b, 1736 + 24 * e : 1736 + 24 * (e + 1)]
            r[0:16] = tok_sig(tok)
            r[16 + kind - 1] = 1.0
            r[23] = min(byte_val(row, off + 5) / 16.0, 1.0)

        sb = 546
        tl = out[b, 1928:]
        tok = u32_val(row, sb)
        tl[0:16] = tok_sig(tok)
        x, y = byte_val(row, sb + 4), byte_val(row, sb + 5)
        hp, food, stam, hclk = (byte_val(row, sb + 6 + k) for k in range(4))
        weap, arm, foll, fact = (byte_val(row, sb + 10 + k) for k in range(4))
        timb, flint, fruit, meat = (byte_val(row, sb + 14 + k) for k in range(4))
        cd, inj = byte_val(row, sb + 18), byte_val(row, sb + 19)
        face = byte_val(row, sb + 20) & 7
        stat = byte_val(row, sb + 21)
        cx, cy = byte_val(row, sb + 22), byte_val(row, sb + 23)
        nam = byte_val(row, sb + 24)
        sex = byte_val(row, sb + 25) & 1
        season = byte_val(row, sb + 26) & 3
        stick = byte_val(row, sb + 27)
        age = byte_val(row, sb + 28)
        app = byte_val(row, sb + 29)
        has_camp = 1 if (cx < 64 and cy < 64) else 0
        cdx = cdy = 0
        if has_camp:
            cdx = cx - x
            if cdx > 31: cdx -= 64
            elif cdx < -32: cdx += 64
            cdy = cy - y
            if cdy > 31: cdy -= 64
            elif cdy < -32: cdy += 64
        tl[16:42] = [
            x / 63.0, y / 63.0, hp / 32.0, food / 16.0, stam / 16.0, hclk / 16.0,
            weap / 3.0, arm / 3.0, foll / 4.0, (fact & 15) / 15.0,
            timb / 8.0, flint / 8.0, fruit / 8.0, meat / 8.0,
            cd / 4.0, inj / 8.0, face / 7.0, stat / 255.0,
            float(has_camp), cdx / 32.0, cdy / 32.0,
            ((nam >> 4) & 15) / 15.0, (nam & 15) / 15.0,
            float(sex), age / 255.0, stick / 255.0,
        ]
        tl[42 + season] = 1.0
        tl[46 + face] = 1.0
        for k in range(8):
            tl[54 + k] = 1.0 if ((stat >> k) & 1) else 0.0
            tl[62 + k] = 1.0 if ((app >> k) & 1) else 0.0
            tl[70 + k] = 1.0 if ((nam >> k) & 1) else 0.0
        tl[78 + min(weap, 3)] = 1.0
        tl[82 + min(arm, 3)] = 1.0
        for k in range(4):
            tl[86 + k] = 1.0 if ((fact >> k) & 1) else 0.0
        tl[90] = (fruit + meat) / 16.0
        tl[91] = (timb + flint) / 16.0
        tl[92] = (fruit + meat + timb + flint) / 16.0
        tl[93] = 1.0 if tok != 0 else 0.0
        for k in range(8):
            eoff = 466 + 10 * k
            tl[94 + k] = byte_val(row, eoff + 6) / 7.0
            tl[102 + k] = byte_val(row, eoff + 9) / 7.0
            tl[110 + k] = byte_val(row, eoff + 8) / 7.0
        phase = stick * (2.0 * math.pi / 256.0)
        tl[118] = math.sin(phase)
        tl[119] = math.cos(phase)
    return out


def verify(dump_dir: str, mode: str):
    obs = np.fromfile(f"{dump_dir}/obs.bin", dtype=np.float32).reshape(B, OBS_SIZE)
    feat_cu = np.fromfile(f"{dump_dir}/feat.bin", dtype=np.float32).reshape(B, WIDTH)
    w_np = np.fromfile(f"{dump_dir}/w.bin", dtype=np.float32).reshape(H, WIDTH)
    g_np = np.fromfile(f"{dump_dir}/g.bin", dtype=np.float32).reshape(B, H)
    out_cu = np.fromfile(f"{dump_dir}/out.bin", dtype=np.float32).reshape(B, H)
    dw_cu = np.fromfile(f"{dump_dir}/dw.bin", dtype=np.float32).reshape(H, WIDTH)

    feat_ref = py_civ_extract(obs)
    dead_rows = [b for b in range(B) if u32_val(obs[b], 546) == 0]
    assert len(dead_rows) >= 4, f"Expected vacant/dead rows in batch, got {len(dead_rows)}"
    assert float(np.max(np.abs(feat_cu[dead_rows]))) == 0.0, "Dead/vacant row produced non-zero features!"
    if mode == "fp32":
        feat_diff = float(np.max(np.abs(feat_cu - feat_ref)))
        assert feat_diff < 1e-6, f"FP32 civ feature mismatch: {feat_diff}"
        x = torch.tensor(feat_ref, dtype=torch.float32)
        w = torch.tensor(w_np, dtype=torch.float32, requires_grad=True)
        g = torch.tensor(g_np, dtype=torch.float32)
        y = x @ w.t()
        (y * g).sum().backward()
        out_rel = float(np.linalg.norm(out_cu - y.detach().numpy()) / np.linalg.norm(y.detach().numpy()))
        dw_rel = float(np.linalg.norm(dw_cu - w.grad.numpy()) / np.linalg.norm(w.grad.numpy()))
        print(f"[Civ PyTorch FP32] feat_max_diff={feat_diff:.3e} | out_rel_l2={out_rel:.3e} | dw_rel_l2={dw_rel:.3e}")
        assert out_rel < 1e-5 and dw_rel < 1e-5
    else:
        feat_q = torch.tensor(feat_ref, dtype=torch.bfloat16).float().numpy()
        feat_diff = float(np.max(np.abs(feat_cu - feat_q)))
        assert feat_diff < 1e-2, f"BF16 civ feature mismatch: {feat_diff}"
        x_f = torch.tensor(feat_ref, dtype=torch.float32)
        w_f = torch.tensor(w_np, dtype=torch.float32, requires_grad=True)
        g_f = torch.tensor(g_np, dtype=torch.float32)
        y_f = x_f @ w_f.t()
        (y_f * g_f).sum().backward()
        out_rel_fp32 = float(np.linalg.norm(out_cu - y_f.detach().numpy()) / np.linalg.norm(y_f.detach().numpy()))
        dw_rel_fp32 = float(np.linalg.norm(dw_cu - w_f.grad.numpy()) / np.linalg.norm(w_f.grad.numpy()))
        print(f"[Civ PyTorch BF16] feat_q_diff={feat_diff:.3e} | out_rel_vs_fp32={out_rel_fp32:.3e} | dw_rel_vs_fp32={dw_rel_fp32:.3e}")
        assert out_rel_fp32 < 1e-2 and dw_rel_fp32 < 1e-2


if __name__ == "__main__":
    verify(sys.argv[1], sys.argv[2])
