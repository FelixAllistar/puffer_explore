#!/usr/bin/env python3
"""Compute exact official BALROG (BAL_max), NetHack+ (BAL_min), and NeurIPS NetHackChallenge metrics
from nh_eval_autopsy episodes.csv using BartekCupial/nle-progress lookup tables."""
import csv
import math
import random
import statistics
import sys
from collections import defaultdict

# Official BartekCupial/nle-progress achievements.json tables (matches ocean/nethack/nethack.h)
DLVL = [
    0.0, 0.0, 0.01539227, 0.01753954, 0.02122138, 0.02648245,
    0.03542869, 0.04846098, 0.06958121, 0.09770935, 0.12558597,
    0.16126778, 0.20612855, 0.25660399, 0.29247245, 0.30881240,
    0.32490713, 0.34007884, 0.35264556, 0.36548811, 0.37895668,
    0.39293748, 0.40832256, 0.42583607, 0.44518141, 0.46637632,
    0.50676056, 0.55435720, 0.60156485, 0.64650494, 0.69131103,
    0.71010943, 0.71764565, 0.72321249, 0.72844059, 0.73277619,
    0.73685289, 0.74214589, 0.74713217, 0.75373134, 0.76103984,
    0.76740810, 0.77253385, 0.77716263, 0.78125679, 0.78589861,
    0.78902567, 0.79297189, 0.79674085, 0.80184675, 0.80679644,
]
XL = [
    0.0, 0.0, 0.01847840, 0.02081164, 0.02416014, 0.02910899,
    0.03688759, 0.05075837, 0.07453595, 0.11704996, 0.17909954,
    0.25480449, 0.33264942, 0.41442591, 0.49403949, 0.57788237,
    0.62612220, 0.65628176, 0.68102186, 0.70153285, 0.71744941,
    0.72869778, 0.73710049, 0.74434466, 0.75134497, 0.75855371,
    0.76421519, 0.77033768, 0.77598103, 0.77833453, 0.78045619,
]


def bal_pair(max_depth: int, max_xp: int, how_done: int):
    if how_done == 15:
        return 1.0, 1.0
    d = max(1, min(50, max_depth))
    x = max(1, min(30, max_xp))
    pd = DLVL[d]
    px = XL[x]
    return min(pd, px), max(pd, px)


def pct(vals, q):
    s = sorted(vals)
    if not s:
        return 0.0
    idx = min(len(s) - 1, max(0, int(math.floor(q * (len(s) - 1)))))
    return s[idx]


def best_of_k_mean(vals, k=30, trials=2000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    if n < k:
        return max(vals) if vals else 0.0
    return sum(max(rng.sample(vals, k)) for _ in range(trials)) / trials


def summarize(rows, label="ALL 13 ROLES"):
    n = len(rows)
    if n == 0:
        return
    bmins, bmaxs, scores, mast, depths, xps, acs = [], [], [], [], [], [], []
    d5 = d10 = d15 = mines = mt = soko = soko4 = 0
    for r in rows:
        d = int(r["max_depth"])
        x = int(r["max_xp"])
        how = int(r["how_done"])
        sp = int(r["special_seen"])
        sf = int(r["soko_floors"])
        bm, bx = bal_pair(d, x, how)
        bmins.append(bm * 100.0)
        bmaxs.append(bx * 100.0)
        scores.append(float(r["score"]))
        mast.append(float(r["mastery"]))
        depths.append(d)
        xps.append(x)
        acs.append(int(r["min_ac"]))
        if d >= 5: d5 += 1
        if d >= 10: d10 += 1
        if d >= 15: d15 += 1
        if sp & 8: mines += 1
        if sp & 64: mt += 1
        if sp & 4: soko += 1
        if sf >= 4: soko4 += 1

    print(f"=== {label} (N={n}, single-life fog-of-war Turn-1) ===")
    print(f"  BAL_min (%)  : mean={statistics.mean(bmins):6.2f}%  median={statistics.median(bmins):6.2f}%  p90={pct(bmins,0.90):6.2f}%  p95={pct(bmins,0.95):6.2f}%  max={max(bmins):6.2f}%  | best-of-30={best_of_k_mean(bmins,30):6.2f}%")
    print(f"  BAL_max (%)  : mean={statistics.mean(bmaxs):6.2f}%  median={statistics.median(bmaxs):6.2f}%  p90={pct(bmaxs,0.90):6.2f}%  p95={pct(bmaxs,0.95):6.2f}%  max={max(bmaxs):6.2f}%  | best-of-30={best_of_k_mean(bmaxs,30):6.2f}%")
    print(f"  Raw Score    : mean={statistics.mean(scores):7.1f}  median={statistics.median(scores):7.1f}  p90={pct(scores,0.90):7.1f}  p95={pct(scores,0.95):7.1f}  max={max(scores):7.0f}")
    print(f"  Mastery      : mean={statistics.mean(mast):6.2f}   median={statistics.median(mast):6.2f}   p90={pct(mast,0.90):6.2f}   p95={pct(mast,0.95):6.2f}   max={max(mast):6.2f}")
    print(f"  Depth / XL   : mean_D={statistics.mean(depths):.2f} (max {max(depths)}) | mean_XL={statistics.mean(xps):.2f} (max {max(xps)}) | mean_MinAC={statistics.mean(acs):+.2f}")
    print(f"  Milestones   : D5={100*d5/n:.1f}%  D10={100*d10/n:.1f}%  D15={100*d15/n:.1f}%  Mines={100*mines/n:.1f}%  Minetown={100*mt/n:.1f}%  Sokoban={100*soko/n:.1f}% (All4={100*soko4/n:.1f}%)")


def main():
    csv_path = sys.argv[1]
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    summarize(rows, "ALL 13 ROLES")
    by_role = defaultdict(list)
    for r in rows:
        by_role[r["role"]].append(r)
    print("\n=== PER-ROLE BAL_min / BAL_max / RAW SCORE ===")
    print(f"  {'Role':4s} {'N':>4s} | {'BAL_min%':>8s} {'p50':>6s} | {'BAL_max%':>8s} {'p50':>6s} | {'ScoreMean':>9s} {'ScoreMed':>8s} | {'MaxD':>5s} {'XL':>4s} {'Mast':>6s}")
    for role in sorted(by_role.keys()):
        rs = by_role[role]
        bms, bxs, scs, ds, xs, ms = [], [], [], [], [], []
        for r in rs:
            bm, bx = bal_pair(int(r["max_depth"]), int(r["max_xp"]), int(r["how_done"]))
            bms.append(bm * 100.0)
            bxs.append(bx * 100.0)
            scs.append(float(r["score"]))
            ds.append(int(r["max_depth"]))
            xs.append(int(r["max_xp"]))
            ms.append(float(r["mastery"]))
        print(f"  {role:4s} {len(rs):4d} | {statistics.mean(bms):7.2f}% {statistics.median(bms):5.2f}% | {statistics.mean(bxs):7.2f}% {statistics.median(bxs):5.2f}% | {statistics.mean(scs):9.1f} {statistics.median(scs):8.1f} | {statistics.mean(ds):5.1f} {statistics.mean(xs):4.1f} {statistics.mean(ms):6.2f}")


if __name__ == "__main__":
    main()
