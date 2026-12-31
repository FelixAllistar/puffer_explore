#!/usr/bin/env python3
"""Isolated Stage 6: 500k-step & Sparse (+1 on clear) Breakout benchmark (ent vs 1-knob uniform_kl).
Never modifies /workspace/puffer_explore — builds in /workspace/puffer_breakout_sparse.
"""
import configparser, glob, json, os, re, shutil, subprocess, sys, time

SRC_REPO = "/workspace/puffer_explore"
WORK_DIR = "/workspace/puffer_breakout_sparse"
OUT_JSONL = "/workspace/puffer_explore/breakout_sparse_500k_results.jsonl"
TEL_DIR = os.environ.get("PUF_TEL_DIR", "/workspace/puffer_explore/logs/puf")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

def setup_sparse_build():
    if not os.path.exists(WORK_DIR):
        os.makedirs(WORK_DIR, exist_ok=True)
        for item in os.listdir(SRC_REPO):
            if item in ("logs", "checkpoints", "ocean_ckpts", "ocean_logs", "veps_ckpts", "veps_logs", ".git"):
                continue
            s = os.path.join(SRC_REPO, item)
            d = os.path.join(WORK_DIR, item)
            if os.path.isdir(s):
                shutil.copytree(s, d, symlinks=True)
            else:
                shutil.copy2(s, d)

    bh = os.path.join(WORK_DIR, "ocean/breakout/breakout.h")
    txt = open(bh).read()
    if "int sparse;" not in txt:
        # 1. Add sparse + clears fields to Breakout struct
        txt = txt.replace(
            "    int half_max_score;\n",
            "    int half_max_score;\n    int sparse;\n    int clears;\n",
            1,
        )
        # 2. Read optional env.sparse in puf_init
        txt = txt.replace(
            '    env->continuous = dict_get(kwargs, "continuous");\n',
            '    env->continuous = dict_get(kwargs, "continuous");\n'
            '    DictItem* _sp = dict_find(kwargs, "sparse");\n'
            '    env->sparse = _sp ? (int)_sp->value : 0;\n',
            1,
        )
        # 3. Log sparse clear rate cleanly into perf when sparse > 0
        txt = txt.replace(
            "    env->log.perf += env->score / (float)env->max_score;\n",
            "    env->log.perf += env->sparse ? (float)(env->clears > 0) : (env->score / (float)env->max_score);\n",
            1,
        )
        # 4. Suppress per-brick reward when sparse > 0
        txt = txt.replace(
            "    env->agents[0].rewards[0] += gained_points;\n",
            "    if (!env->sparse) env->agents[0].rewards[0] += gained_points;\n",
            1,
        )
        # 5. Reset clears in puf_reset
        txt = txt.replace(
            "    env->score = 0;\n",
            "    env->score = 0;\n    env->clears = 0;\n",
            1,
        )
        # 6. Sparse terminal: sparse==1 -> +1.0 on clearing 1 full board (half_max_score);
        #    sparse==2 -> +1.0 on clearing both boards (max_score).
        txt = txt.replace(
            "    if (env->num_balls < 0 || env->score == env->max_score) {\n",
            "    int _win = (env->sparse == 1) ? (env->score >= env->half_max_score) : (env->score == env->max_score);\n"
            "    if (_win) {\n"
            "        env->clears = 1;\n"
            "        if (env->sparse) env->agents[0].rewards[0] += 1.0f;\n"
            "    }\n"
            "    if (env->num_balls < 0 || _win) {\n",
            1,
        )
        open(bh, "w").write(txt)
        print("Patched sparse breakout.h cleanly", flush=True)

    # Add sparse = 0 to config/breakout.ini so Protein/CLI recognizes env.sparse cleanly
    bi = os.path.join(WORK_DIR, "config/breakout.ini")
    itxt = open(bi).read()
    if "sparse =" not in itxt:
        itxt = itxt.replace("continuous = 0\n", "continuous = 0\nsparse = 0\n", 1)
        open(bi, "w").write(itxt)

    bin_path = os.path.join(WORK_DIR, "puffer_bo_sparse")
    if not os.path.exists(bin_path):
        print("Building puffer_bo_sparse...", flush=True)
        r = subprocess.run(["bash", "build.sh", "breakout", "puffer_bo_sparse"], cwd=WORK_DIR,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("BUILD FAILED:", (r.stderr + r.stdout)[-1000:], flush=True)
            sys.exit(1)
        print("Built puffer_bo_sparse OK", flush=True)
    return bin_path

def load_ini(path):
    cp = configparser.ConfigParser()
    cp.read(path)
    kv = {}
    for sec in cp.sections():
        if sec not in ("base", "vec", "env", "policy", "train"):
            continue
        for k, v in cp.items(sec):
            kv[f"{sec}.{k}"] = v.strip()
    return kv

def parse_metrics(text):
    clean = ANSI_RE.sub("", text)
    out = {}
    for key in ("perf", "score", "episode_return", "episode_length"):
        ms = re.findall(rf"\b{key}\s+(-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)", clean)
        if ms:
            out[key] = float(ms[-1])
    m_ev = re.search(r"Eval\s+(\d+)\s+games.*?perf=([-0-9.]+).*?score=([-0-9.]+)", clean)
    if m_ev:
        out["eval_games"] = int(m_ev.group(1))
        out["perf_exact"] = float(m_ev.group(2))
        out["score_exact"] = float(m_ev.group(3))
    return out

done_ids = set()
if os.path.exists(OUT_JSONL):
    for l in open(OUT_JSONL):
        if l.strip():
            try:
                r = json.loads(l)
                if "error" not in r:
                    done_ids.add(r["run_id"])
            except Exception:
                pass

def record(obj):
    with open(OUT_JSONL, "a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()

def run_one(bin_path, group, rid, ov, eval_eps=512, eval_agents=256):
    if rid in done_ids:
        return None
    kv = load_ini(os.path.join(WORK_DIR, "config/breakout.ini"))
    kv.update(ov)
    kv["base.run_id"] = rid
    kv["base.eval_episodes"] = "0"
    kv["base.telemetry"] = TEL_DIR
    kv["base.checkpoint_dir"] = "bo_sp_ckpts"
    kv["base.log_dir"] = "bo_sp_logs"
    os.makedirs(os.path.join(WORK_DIR, "bo_sp_ckpts"), exist_ok=True)
    os.makedirs(os.path.join(WORK_DIR, "bo_sp_logs"), exist_ok=True)

    t0 = time.time()
    p_tr = subprocess.run([bin_path, "train"] + [f"--{k}={v}" for k, v in kv.items()],
                          cwd=WORK_DIR, capture_output=True, text=True)
    t_tr = time.time() - t0
    if p_tr.returncode != 0:
        rec = {"run_id": rid, "group": group, "error": f"rc={p_tr.returncode}",
               "stderr": (p_tr.stderr + p_tr.stdout)[-400:]}
        record(rec)
        print(f"[ERR] {rid}: {rec['error']}", flush=True)
        return rec
    tr_m = parse_metrics(p_tr.stdout)
    ckpt_dir = os.path.join(WORK_DIR, "bo_sp_ckpts", "breakout", rid)
    bins = sorted(glob.glob(os.path.join(ckpt_dir, "*.bin")))
    ev_m = {}
    if bins:
        ev_kv = dict(kv)
        ev_kv["base.seed"] = str(int(kv.get("base.seed", "73")) + 500000)
        ev_kv["base.eval_episodes"] = str(eval_eps)
        ev_kv["base.eval_agents"] = str(eval_agents)
        ev_kv["base.telemetry"] = "off"
        p_ev = subprocess.run([bin_path, "eval", bins[-1], "--headless"] +
                              [f"--{k}={v}" for k, v in ev_kv.items()],
                              cwd=WORK_DIR, capture_output=True, text=True)
        if p_ev.returncode == 0:
            ev_m = parse_metrics(p_ev.stdout)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    rec = {"run_id": rid, "group": group, "train_sec": round(t_tr, 2),
           "train": tr_m, "eval": ev_m, "ov": ov}
    record(rec)
    pf = ev_m.get("perf_exact", ev_m.get("perf", tr_m.get("perf", -1)))
    sc = ev_m.get("score_exact", ev_m.get("score", tr_m.get("score", -1)))
    print(f"[OK] {rid:38s} t={t_tr:4.2f}s perf={pf:.4f} score={sc:.2f}", flush=True)
    return rec

def run_sweep(bin_path, name, sparse, brick_rows, brick_cols, min_steps, max_steps, mode):
    sdir = f"/workspace/{name}"
    out_log = f"/workspace/puffer_explore/{name}.out"
    if os.path.exists(out_log) and open(out_log).read().count("sweep run=") >= 100:
        print(f"[SKIP SWEEP] {name}", flush=True)
        return
    os.makedirs(os.path.join(sdir, "config"), exist_ok=True)
    for fn in ("default.ini",):
        shutil.copy2(os.path.join(WORK_DIR, "config", fn), os.path.join(sdir, "config", fn))
    shutil.copy2(bin_path, os.path.join(sdir, "puffer"))

    ini_txt = open(os.path.join(WORK_DIR, "config/breakout.ini")).read()
    # Adjust env & sweep section
    ini_txt = re.sub(r"brick_rows = \d+", f"brick_rows = {brick_rows}", ini_txt)
    ini_txt = re.sub(r"brick_cols = \d+", f"brick_cols = {brick_cols}", ini_txt)
    ini_txt = re.sub(r"sparse = \d+", f"sparse = {sparse}", ini_txt)
    ini_txt = re.sub(r"min = 3e7", f"min = {min_steps}", ini_txt)
    ini_txt = re.sub(r"max = 2e8", f"max = {max_steps}", ini_txt)
    ini_txt = re.sub(r"mean = 8e7", f"mean = {int((min_steps * max_steps) ** 0.5)}", ini_txt)
    ini_txt = re.sub(r"total_timesteps = [0-9_]+", f"total_timesteps = {int((min_steps * max_steps) ** 0.5)}", ini_txt)
    ini_txt = re.sub(r"minibatch_size = [0-9_]+", "minibatch_size = 8192", ini_txt)
    ini_txt = re.sub(r"total_agents = [0-9_]+", "total_agents = 1024", ini_txt)

    extra_train = (
        "ent_coef = 0.0\nanneal_ent_coef = 0\nmin_ent_coef_ratio = 0.0\n"
        "uniform_kl_coef = 0.003\nuniform_kl_anneal_start = 0.0\nuniform_kl_anneal_end = 1.0\n"
        if mode == "bar" else
        "uniform_kl_coef = 0.0\nuniform_kl_anneal_start = 0.0\nuniform_kl_anneal_end = 1.0\n"
    )
    ini_txt = ini_txt.replace("[sweep]\n", extra_train + "\n[sweep]\nmetric = perf\nmax_runs = 100\nnum_random_samples = 24\n")
    if mode == "bar":
        ini_txt += (
            "\n[sweep.train.ent_coef]\ndistribution = log_normal\nmin = 0.0\nmax = 0.0\nscale = auto\n"
            "\n[sweep.train.uniform_kl_coef]\ndistribution = log_normal\nmin = 0.00001\nmax = 0.1\nscale = auto\n"
        )
    else:
        ini_txt += "\n[sweep.train.ent_coef]\ndistribution = log_normal\nmin = 0.00001\nmax = 0.1\nscale = auto\n"

    # Also allow smaller total_agents / minibatch for 500k steps!
    ini_txt += (
        "\n[sweep.vec.total_agents]\ndistribution = uniform_pow2\nmin = 128\nmax = 4096\nscale = auto\n"
        "\n[sweep.train.minibatch_size]\ndistribution = uniform_pow2\nmin = 1024\nmax = 32768\nscale = auto\n"
        "\n[sweep.train.horizon]\ndistribution = uniform_pow2\nmin = 16\nmax = 128\nscale = auto\n"
    )
    open(os.path.join(sdir, "config/breakout.ini"), "w").write(ini_txt)
    print(f"=== SWEEP {name} (sparse={sparse}, {brick_rows}x{brick_cols}, steps={min_steps}..{max_steps}, mode={mode}) ===", flush=True)
    with open(out_log, "w") as outf:
        subprocess.run(
            ["./puffer", "sweep", "--base.seed=5001", "--base.eval_episodes=512", "--base.eval_agents=256",
             f"--base.telemetry={TEL_DIR}", f"--base.run_id={name}"],
            cwd=sdir, stdout=outf, stderr=subprocess.STDOUT,
        )
    lines = [l for l in open(out_log) if "sweep run=" in l]
    print(f"DONE {name}: {len(lines)} runs; last: {lines[-1].strip() if lines else 'NONE'}", flush=True)

if __name__ == "__main__":
    bin_path = setup_sparse_build()

    ARMS = [
        ("ent_stock", {"train.uniform_kl_coef": "0.0"}),
        ("bar003_c0", {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0",
                       "train.uniform_kl_coef": "0.003", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ("bar010_c0", {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0",
                       "train.uniform_kl_coef": "0.010", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ("bar030_c0", {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0",
                       "train.uniform_kl_coef": "0.030", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
    ]

    # A. Stock Dense Breakout at 500k, 1M, 2M, 5M steps (scaled batch so 500k has plenty of PPO updates!)
    print("=== [6A] STOCK DENSE BREAKOUT LOW-STEP (500k / 1M / 2M / 5M) ===", flush=True)
    for steps, tag in [(500_000, "500k"), (1_000_000, "1m"), (2_000_000, "2m"), (5_000_000, "5m")]:
        for s in range(9001, 9006):
            for arm, ov in ARMS:
                d = dict(ov)
                d.update({
                    "base.seed": str(s),
                    "env.sparse": "0",
                    "vec.total_agents": "512",
                    "train.horizon": "32",
                    "train.minibatch_size": "4096",
                    "train.replay_ratio": "4.0",
                    "train.total_timesteps": str(steps),
                })
                run_one(bin_path, f"dense_{tag}", f"bo_dense_{tag}_s{s}_{arm}", d)

    # B. Sparse (+1 on clear) Mini-Breakout (2x6 = 12 bricks, 3x6 = 18 bricks) & Stock-Size (6x18 = 108 bricks)
    print("=== [6B] SPARSE BREAKOUT (+1 ON CLEAR ONLY) ===", flush=True)
    for rows, cols, btag, step_list in [
        (2, 6, "sp2x6", [500_000, 2_000_000]),
        (3, 6, "sp3x6", [500_000, 2_000_000, 5_000_000]),
        (6, 18, "sp6x18", [500_000, 2_000_000, 20_000_000]),
    ]:
        bw = 576 // cols
        bh = 12
        for steps in step_list:
            stag = f"{steps // 1000}k" if steps < 1_000_000 else f"{steps // 1_000_000}m"
            for s in range(9001, 9006):
                for arm, ov in ARMS:
                    d = dict(ov)
                    d.update({
                        "base.seed": str(s),
                        "env.sparse": "1",
                        "env.brick_rows": str(rows),
                        "env.brick_cols": str(cols),
                        "env.brick_width": str(bw),
                        "env.brick_height": str(bh),
                        "vec.total_agents": "512" if steps <= 2_000_000 else "2048",
                        "train.horizon": "32",
                        "train.minibatch_size": "4096" if steps <= 2_000_000 else "16384",
                        "train.replay_ratio": "4.0",
                        "train.total_timesteps": str(steps),
                    })
                    run_one(bin_path, f"{btag}_{stag}", f"bo_{btag}_{stag}_s{s}_{arm}", d)

    # C. Matched 100-trial Protein sweeps down to 500k steps (Dense stock + Sparse 3x6)!
    print("=== [6C] MATCHED 100-TRIAL 500k..5M PROTEIN SWEEPS ===", flush=True)
    run_sweep(bin_path, "bo_500k_dense_ent100", 0, 6, 18, 500_000, 5_000_000, "ent")
    run_sweep(bin_path, "bo_500k_dense_bar100", 0, 6, 18, 500_000, 5_000_000, "bar")

    print("=== ALL_BREAKOUT_SPARSE_500K_COMPLETE ===", flush=True)
