#!/usr/bin/env python3
"""Stage 4B: Hard planning & flagship PufferLib 5.0 Ocean envs (ZERO School):
  - boxoban (DeepMind Sokoban, difficulty=2, 150M steps, 3 seeds)
  - maze (8,192 procedural mazes, 150M steps, 3 seeds)
  - tower_climb (Sokoban-style climbing puzzle, 150M steps, 3 seeds)
  - moba (5v5 combat + tower risk-reward, full 39M steps, 5 seeds)
  - nmmo3 (Neural MMO 3.0 flagship — 300M paired A/B x 3 seeds + 1.2B full headline run!)
"""
import configparser, glob, json, os, re, shutil, subprocess, sys, time

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
TEL_DIR = os.environ.get("PUF_TEL_DIR", "off")
OUT_JSONL = sys.argv[1] if len(sys.argv) > 1 else "ocean_extra_results.jsonl"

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
    for key in ("perf", "score", "episode_return", "episode_length", "return_comb_lvl",
                "return_prof_lvl", "return_item_atk_lvl", "return_item_def_lvl",
                "min_comb_prof", "purchases", "sales", "uniform_kl", "entropy"):
        ms = re.findall(rf"\b{key}\s+(-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)", clean)
        if ms:
            out[key] = float(ms[-1])
    m_sps = re.findall(r"\bSPS\s+([0-9.]+)([kKM])?", clean)
    if m_sps:
        val, suf = m_sps[-1]
        mult = 1e6 if suf == "M" else (1e3 if suf in ("k", "K") else 1.0)
        out["SPS"] = float(val) * mult
    m_ev = re.search(r"Eval\s+(\d+)\s+games.*?perf=([-0-9.]+).*?score=([-0-9.]+)", clean)
    if m_ev:
        out["eval_games"] = int(m_ev.group(1))
        out["perf_exact"] = float(m_ev.group(2))
        out["score_exact"] = float(m_ev.group(3))
    return out

def record(obj):
    with open(OUT_JSONL, "a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()

def build_env(env_name, bin_out):
    if os.path.exists(bin_out):
        return True
    print(f"=== BUILDING {env_name} -> {bin_out} ===", flush=True)
    r = subprocess.run(["bash", "build.sh", env_name], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[BUILD_ERR] {env_name}: {(r.stderr + r.stdout)[-400:]}", flush=True)
        return False
    shutil.copy2("puffer", bin_out)
    return True

def run_one(bin_path, env_name, ini_path, rid, ov, eval_eps=512, eval_agents=256):
    if rid in done_ids:
        print(f"[SKIP] {rid}", flush=True)
        return None
    kv = load_ini(ini_path)
    kv.update(ov)
    kv["base.run_id"] = rid
    kv["base.eval_episodes"] = "0"
    kv["base.telemetry"] = TEL_DIR
    kv["base.checkpoint_dir"] = "ocean_ckpts"
    kv["base.log_dir"] = "ocean_logs"
    os.makedirs("ocean_ckpts", exist_ok=True)
    os.makedirs("ocean_logs", exist_ok=True)

    t0 = time.time()
    p_tr = subprocess.run([bin_path, "train"] + [f"--{k}={v}" for k, v in kv.items()],
                          capture_output=True, text=True)
    t_tr = time.time() - t0
    if p_tr.returncode != 0:
        rec = {"run_id": rid, "env": env_name, "error": f"train rc={p_tr.returncode}",
               "stderr": (p_tr.stderr + p_tr.stdout)[-500:]}
        record(rec)
        print(f"[ERR] {rid}: {rec['error']}", flush=True)
        return rec

    tr_m = parse_metrics(p_tr.stdout)
    ckpt_dir = os.path.join("ocean_ckpts", env_name, rid)
    bins = sorted(glob.glob(os.path.join(ckpt_dir, "*.bin")))
    ev_m = {}
    t_ev = 0.0
    if bins and eval_eps > 0:
        ev_kv = dict(kv)
        ev_kv["base.seed"] = str(int(kv.get("base.seed", "73")) + 500000)
        ev_kv["base.eval_episodes"] = str(eval_eps)
        ev_kv["base.eval_agents"] = str(eval_agents)
        ev_kv["base.telemetry"] = "off"
        t1 = time.time()
        p_ev = subprocess.run([bin_path, "eval", bins[-1], "--headless"] +
                              [f"--{k}={v}" for k, v in ev_kv.items()],
                              capture_output=True, text=True)
        t_ev = time.time() - t1
        if p_ev.returncode == 0:
            ev_m = parse_metrics(p_ev.stdout)
        else:
            ev_m = {"eval_err": (p_ev.stderr + p_ev.stdout)[-300:]}
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    rec = {"run_id": rid, "env": env_name, "train_sec": round(t_tr, 2), "eval_sec": round(t_ev, 2),
           "train": tr_m, "eval": ev_m, "ov": ov}
    record(rec)
    sc = ev_m.get("score_exact", ev_m.get("score", tr_m.get("score", -1)))
    pf = ev_m.get("perf_exact", ev_m.get("perf", tr_m.get("perf", -1)))
    print(f"[OK] {rid:34s} train={t_tr:5.1f}s perf={pf:.4f} score={sc:.3f}", flush=True)
    return rec

# 2. BOXOBAN (Sokoban, difficulty=1 easy locally-generated, 50M steps, 3 paired seeds)
if build_env("boxoban", "./puffer_boxoban"):
    for s in range(8001, 8004):
        for arm, ov in [
            ("stock_ent",    {"env.difficulty": "1", "train.total_timesteps": "50000000", "train.uniform_kl_coef": "0.0"}),
            ("bar001_c0",    {"env.difficulty": "1", "train.total_timesteps": "50000000", "train.ent_coef": "0.0", "train.anneal_ent_coef": "0",
                              "train.uniform_kl_coef": "0.001", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar003_c0",    {"env.difficulty": "1", "train.total_timesteps": "50000000", "train.ent_coef": "0.0", "train.anneal_ent_coef": "0",
                              "train.uniform_kl_coef": "0.003", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ]:
            d = dict(ov); d["base.seed"] = str(s)
            run_one("./puffer_boxoban", "boxoban", "config/boxoban.ini", f"oc_boxo_easy_s{s}_{arm}", d, eval_eps=512, eval_agents=256)

# 3. MAZE (8,192 procedural mazes, 150M steps, 3 paired seeds)
if build_env("maze", "./puffer_maze"):
    for s in range(8001, 8004):
        for arm, ov in [
            ("stock_ent",    {"train.total_timesteps": "150000000", "train.uniform_kl_coef": "0.0"}),
            ("bar001_c0",    {"train.total_timesteps": "150000000", "train.ent_coef": "0.0", "train.anneal_ent_coef": "0",
                              "train.uniform_kl_coef": "0.001", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar003_c0",    {"train.total_timesteps": "150000000", "train.ent_coef": "0.0", "train.anneal_ent_coef": "0",
                              "train.uniform_kl_coef": "0.003", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("ent_plus_bar", {"train.total_timesteps": "150000000", "train.uniform_kl_coef": "0.003",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ]:
            d = dict(ov); d["base.seed"] = str(s)
            run_one("./puffer_maze", "maze", "config/maze.ini", f"oc_maze_s{s}_{arm}", d, eval_eps=512, eval_agents=256)

# 4. TOWER_CLIMB (Sokoban-style climbing puzzle, 150M steps, 3 paired seeds)
if build_env("tower_climb", "./puffer_tower_climb"):
    for s in range(8001, 8004):
        for arm, ov in [
            ("stock_ent",    {"train.total_timesteps": "150000000", "train.uniform_kl_coef": "0.0"}),
            ("bar003_c0",    {"train.total_timesteps": "150000000", "train.ent_coef": "0.0", "train.anneal_ent_coef": "0",
                              "train.uniform_kl_coef": "0.003", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar010_c0",    {"train.total_timesteps": "150000000", "train.ent_coef": "0.0", "train.anneal_ent_coef": "0",
                              "train.uniform_kl_coef": "0.01", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("ent_plus_bar", {"train.total_timesteps": "150000000", "train.uniform_kl_coef": "0.003",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ]:
            d = dict(ov); d["base.seed"] = str(s)
            run_one("./puffer_tower_climb", "tower_climb", "config/tower_climb.ini", f"oc_tower_s{s}_{arm}", d, eval_eps=512, eval_agents=256)

# 5. NEURAL MMO 3.0 (Joseph's flagship! 300M steps x 3 paired seeds — stock ent=0.001636 vs pure 1-knob barrier vs ent+bar!)
if build_env("nmmo3", "./puffer_nmmo3"):
    for s in range(8001, 8004):
        for arm, ov in [
            ("stock_ent",    {"train.total_timesteps": "300000000", "base.checkpoint_interval": "0", "train.uniform_kl_coef": "0.0"}),
            ("bar001_c0",    {"train.total_timesteps": "300000000", "base.checkpoint_interval": "0",
                              "train.ent_coef": "0.0", "train.anneal_ent_coef": "0",
                              "train.uniform_kl_coef": "0.001", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar003_c0",    {"train.total_timesteps": "300000000", "base.checkpoint_interval": "0",
                              "train.ent_coef": "0.0", "train.anneal_ent_coef": "0",
                              "train.uniform_kl_coef": "0.003", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("ent_plus_bar", {"train.total_timesteps": "300000000", "base.checkpoint_interval": "0",
                              "train.uniform_kl_coef": "0.003", "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ]:
            d = dict(ov); d["base.seed"] = str(s)
            run_one("./puffer_nmmo3", "nmmo3", "config/nmmo3.ini", f"oc_nmmo3_s{s}_{arm}", d, eval_eps=0, eval_agents=0)

# 1. MOBA (full stock 39M steps, 5 paired seeds — super fast!)
if build_env("moba", "./puffer_moba"):
    for s in range(8001, 8004):
        for arm, ov in [
            ("stock_ent",    {"vec.total_agents": "640", "train.uniform_kl_coef": "0.0"}),
            ("bar003_c0",    {"vec.total_agents": "640", "train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.003",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar010_c0",    {"vec.total_agents": "640", "train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.01",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("ent_plus_bar", {"vec.total_agents": "640", "train.uniform_kl_coef": "0.003",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ]:
            d = dict(ov); d["base.seed"] = str(s)
            run_one("./puffer_moba", "moba", "config/moba.ini", f"oc_moba_s{s}_{arm}", d, eval_eps=256, eval_agents=250)


print("ALL_OCEAN_EXTRA_COMPLETE", flush=True)
