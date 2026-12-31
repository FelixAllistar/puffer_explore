#!/usr/bin/env python3
"""
Stock PufferLib 5.0 Ocean benchmark suite (ZERO custom School, ZERO custom rewards):
  1. Breakout: controlled SPS overhead microbenchmark + matched 150-trial Protein sweeps
     (Stock ent_coef vs. Pure 1-knob uniform_kl c=0, cosine 0->1).
  2. Multi-env paired A/B across stock Ocean envs: chain_mdp (10 seeds), g2048 (5 seeds),
     pacman (5 seeds), craftax_classic (5 seeds), and stock NetHack depth.ini (3 seeds,
     head-to-head against Joseph's verbatim verb_eps=0.005!).
"""
import configparser, glob, json, os, re, shutil, subprocess, sys, time

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
TEL_DIR = os.environ.get("PUF_TEL_DIR", "off")
OUT_JSONL = sys.argv[1] if len(sys.argv) > 1 else "ocean_suite_results.jsonl"
STAGE = sys.argv[2] if len(sys.argv) > 2 else "all"  # breakout_sps | breakout_sweep | fast_ocean | craftax_classic | nethack | all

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
    # Capture last occurrence of key metrics from training/eval dashboard
    for key in ("SPS", "perf", "score", "episode_return", "episode_length", "max_depth",
                "depth", "achievements", "achievement_rate", "uniform_kl", "entropy"):
        ms = re.findall(rf"\b{key}\s+(-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)", clean)
        if ms:
            out[key] = float(ms[-1])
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

def run_train_eval(bin_path, env_name, ini_path, rid, ov, eval_eps=512, eval_agents=256,
                   use_tel=True, eval_seed_off=500000):
    if rid in done_ids:
        print(f"[SKIP] {rid}", flush=True)
        return None
    kv = load_ini(ini_path)
    kv.update(ov)
    kv["base.run_id"] = rid
    kv["base.eval_episodes"] = "0"
    kv["base.telemetry"] = TEL_DIR if use_tel else "off"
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
               "stderr": (p_tr.stderr + p_tr.stdout)[-600:]}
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
        ev_kv["base.seed"] = str(int(kv.get("base.seed", "73")) + eval_seed_off)
        ev_kv["base.eval_episodes"] = str(eval_eps)
        ev_kv["base.eval_agents"] = str(eval_agents)
        ev_kv["base.telemetry"] = "off"
        ev_kv["train.verb_eps"] = "0.0"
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
    rec = {
        "run_id": rid, "env": env_name, "train_sec": round(t_tr, 3), "eval_sec": round(t_ev, 3),
        "train": tr_m, "eval": ev_m, "ov": ov,
    }
    record(rec)
    sc = ev_m.get("score_exact", ev_m.get("score", tr_m.get("score", -1)))
    pf = ev_m.get("perf_exact", ev_m.get("perf", tr_m.get("perf", -1)))
    sps = tr_m.get("SPS", -1)
    print(f"[OK] {rid:34s} train={t_tr:5.2f}s SPS={sps:9.0f} eval_perf={pf:.4f} eval_score={sc:.2f}", flush=True)
    return rec

def build_env(env_name, bin_out):
    if os.path.exists(bin_out):
        return
    print(f"=== BUILDING {env_name} -> {bin_out} ===", flush=True)
    subprocess.run(["bash", "build.sh", env_name, "--cu"], check=True)
    shutil.copy2("puffer", bin_out)

if STAGE in ("breakout_sps", "all"):
    build_env("breakout", "./puffer_breakout")
    # 5 paired seeds, telemetry OFF for pure zero-overhead SPS timing check
    for s in range(6001, 6006):
        for arm, ov in [
            ("stock_ent", {"train.ent_coef": "0.00489364704", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.0"}),
            ("bar003_c0", {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.003",
                           "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar010_c0", {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.01",
                           "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("ent_plus_bar", {"train.ent_coef": "0.00489364704", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.003",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ]:
            d = dict(ov)
            d["base.seed"] = str(s)
            run_train_eval("./puffer_breakout", "breakout", "config/breakout.ini",
                           f"oc_bo_s{s}_{arm}", d, eval_eps=1024, eval_agents=512, use_tel=False)

if STAGE in ("fast_ocean", "all"):
    # 1. chain_mdp (10 paired seeds, ~0.5s/run)
    build_env("chain_mdp", "./puffer_chain_mdp")
    for s in range(7001, 7011):
        for arm, ov in [
            ("stock_ent10f", {"train.ent_coef": "0.1", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.0"}),
            ("ent10_ann",    {"train.ent_coef": "0.1", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.0", "train.uniform_kl_coef": "0.0"}),
            ("ent01_ann",    {"train.ent_coef": "0.01", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.0", "train.uniform_kl_coef": "0.0"}),
            ("bar003_c0",    {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.003",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar010_c0",    {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.01",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar030_c0",    {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.03",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ]:
            d = dict(ov); d["base.seed"] = str(s)
            run_train_eval("./puffer_chain_mdp", "chain_mdp", "config/chain_mdp.ini",
                           f"oc_chain_s{s}_{arm}", d, eval_eps=1024, eval_agents=256)

    # 2. g2048 (3 paired seeds x 3 core arms, full stock 340M config/g2048.ini)
    build_env("g2048", "./puffer_g2048")
    for s in range(7001, 7004):
        for arm, ov in [
            ("stock_ent",    {"train.ent_coef": "0.0230212156", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.0"}),
            ("bar003_c0",    {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.003",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar010_c0",    {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.01",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ]:
            d = dict(ov); d["base.seed"] = str(s)
            run_train_eval("./puffer_g2048", "g2048", "config/g2048.ini",
                           f"oc_g2048_s{s}_{arm}", d, eval_eps=512, eval_agents=256)

    # 3. pacman (5 paired seeds, stock config/pacman.ini)
    build_env("pacman", "./puffer_pacman")
    for s in range(7001, 7006):
        for arm, ov in [
            ("stock_ent",    {"train.ent_coef": "0.2", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.0"}),
            ("ent_ann",      {"train.ent_coef": "0.2", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.0", "train.uniform_kl_coef": "0.0"}),
            ("bar010_c0",    {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.01",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar030_c0",    {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.03",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("ent_plus_bar", {"train.ent_coef": "0.2", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.003",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ]:
            d = dict(ov); d["base.seed"] = str(s)
            run_train_eval("./puffer_pacman", "pacman", "config/pacman.ini",
                           f"oc_pacman_s{s}_{arm}", d, eval_eps=512, eval_agents=256)

if STAGE in ("craftax_classic", "all"):
    build_env("craftax_classic", "./puffer_craftax_classic")
    for s in range(7001, 7006):
        for arm, ov in [
            ("stock_ent",    {"train.uniform_kl_coef": "0.0"}),
            ("ent03_ann",    {"train.ent_coef": "0.03", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.0", "train.uniform_kl_coef": "0.0"}),
            ("bar001_c0",    {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.001",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar003_c0",    {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.uniform_kl_coef": "0.003",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("ent_plus_bar", {"train.uniform_kl_coef": "0.003",
                              "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ]:
            d = dict(ov); d["base.seed"] = str(s)
            run_train_eval("./puffer_craftax_classic", "craftax_classic", "config/craftax_classic.ini",
                           f"oc_cxclassic_s{s}_{arm}", d, eval_eps=512, eval_agents=256)

if STAGE in ("nethack", "all"):
    build_env("nethack", "./puffer_nethack_stock")
    # Joseph's literal upstream ocean/nethack/depth.ini (ZERO custom rewards or custom School!)
    # Run at 150M steps across 3 paired seeds (fast ~2.5 min/run on 128-core 5090 -> ~30 min for 12 runs,
    # or 366M full depth.ini if total time allows; let's use 150M first with --train.total_timesteps override)
    nh_steps = os.environ.get("NH_STEPS", "150000000")
    for s in range(7001, 7004):
        for arm, ov in [
            ("ent_only",      {"train.verb_eps": "0.0", "train.uniform_kl_coef": "0.0"}),
            ("stock_veps005", {"train.verb_eps": "0.005", "train.verb_eps_anneal_start": "0.4", "train.verb_eps_anneal_end": "1.0",
                               "train.uniform_kl_coef": "0.0"}),
            ("ent_plus_bar",  {"train.verb_eps": "0.0", "train.uniform_kl_coef": "0.003",
                               "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
            ("bar003_c0",     {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.verb_eps": "0.0",
                               "train.uniform_kl_coef": "0.003",
                               "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"}),
        ]:
            d = dict(ov)
            d["base.seed"] = str(s)
            d["train.total_timesteps"] = nh_steps
            run_train_eval("./puffer_nethack_stock", "nethack", "ocean/nethack/depth.ini",
                           f"oc_nhstock_s{s}_{arm}", d, eval_eps=512, eval_agents=256)

print("OCEAN_STAGE_COMPLETE:", STAGE, flush=True)
