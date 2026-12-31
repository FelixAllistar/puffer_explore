#!/usr/bin/env python3
"""
Head-to-head benchmark on strategy_lock:
  1. Joseph's verbatim verb_eps (uniform legal-action mixture floor) vs.
     Annealed Forward KL (uniform_kl) vs. Shannon entropy on P4 (bc=1, bc=0) & P5 (Shortcut Trap).
  2. 1-knob deletion test: pure cosine [0.0 -> 1.0] (zero schedule knobs, c=0) vs plateau [0.2 -> 1.0]
     across P1, P2, P3 (bc=0, School OFF) & P4, P5 (School ON).
  3. School-OFF 2-stage separation probe (S=2, bc=0, pool=0, 10 seeds).

Streams all runs live into PufferTel Observatory when PUF_TEL_DIR is set.
"""
import configparser, csv, glob, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

BIN = sys.argv[1] if len(sys.argv) > 1 else "./puffer_sl_veps"
OUT_JSONL = sys.argv[2] if len(sys.argv) > 2 else "veps_1knob_results.jsonl"
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
CKPT_ROOT = "veps_ckpts"
LOG_ROOT = "veps_logs"
os.makedirs(CKPT_ROOT, exist_ok=True)
os.makedirs(LOG_ROOT, exist_ok=True)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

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

def parse_eval(text):
    clean = ANSI_RE.sub("", text)
    m_all = {}
    for m in re.finditer(r"([a-zA-Z0-9_/]+)\s+(-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)", clean):
        k, v = m.group(1), m.group(2)
        if k in ("perf", "score", "episode_return", "episode_length", "commit", "safe",
                 "decoy", "lottery", "corridor_surv", "commit_surv", "max_stage",
                 "stage_clear", "sweep_score", "shortcut", "school_share", "SPS"):
            m_all[k] = float(v)
    m_exact = re.search(r"Eval\s+(\d+)\s+games.*?perf=([0-9.]+).*?score=([-0-9.]+)", clean)
    if m_exact:
        m_all["games"] = int(m_exact.group(1))
        m_all["perf_exact"] = float(m_exact.group(2))
        m_all["score_exact"] = float(m_exact.group(3))
    return m_all

def build_jobs():
    jobs = []
    # Base arm definitions
    arms_p45 = {
        "ent_base":    {"train.ent_coef": "0.003", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.1",
                        "train.verb_eps": "0.0", "train.uniform_kl_coef": "0.0"},
        "veps005":     {"train.ent_coef": "0.003", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.1",
                        "train.verb_eps": "0.005", "train.verb_eps_anneal_start": "0.4", "train.verb_eps_anneal_end": "1.0",
                        "train.uniform_kl_coef": "0.0"},
        "veps020":     {"train.ent_coef": "0.003", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.1",
                        "train.verb_eps": "0.02", "train.verb_eps_anneal_start": "0.4", "train.verb_eps_anneal_end": "1.0",
                        "train.uniform_kl_coef": "0.0"},
        "veps050":     {"train.ent_coef": "0.003", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.1",
                        "train.verb_eps": "0.05", "train.verb_eps_anneal_start": "0.4", "train.verb_eps_anneal_end": "1.0",
                        "train.uniform_kl_coef": "0.0"},
        "veps100":     {"train.ent_coef": "0.003", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.1",
                        "train.verb_eps": "0.10", "train.verb_eps_anneal_start": "0.4", "train.verb_eps_anneal_end": "1.0",
                        "train.uniform_kl_coef": "0.0"},
        "veps050_fix": {"train.ent_coef": "0.003", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.1",
                        "train.verb_eps": "0.05", "train.verb_eps_anneal_start": "2.0", "train.verb_eps_anneal_end": "2.0",
                        "train.uniform_kl_coef": "0.0"},
        "veps050_c0":  {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.min_ent_coef_ratio": "0.0",
                        "train.verb_eps": "0.05", "train.verb_eps_anneal_start": "0.4", "train.verb_eps_anneal_end": "1.0",
                        "train.uniform_kl_coef": "0.0"},
        "bar_1knob":   {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.min_ent_coef_ratio": "0.0",
                        "train.verb_eps": "0.0", "train.uniform_kl_coef": "0.003",
                        "train.uniform_kl_anneal_start": "0.0", "train.uniform_kl_anneal_end": "1.0"},
        "bar_plat":    {"train.ent_coef": "0.0", "train.anneal_ent_coef": "0", "train.min_ent_coef_ratio": "0.0",
                        "train.verb_eps": "0.0", "train.uniform_kl_coef": "0.003",
                        "train.uniform_kl_anneal_start": "0.2", "train.uniform_kl_anneal_end": "1.0"},
    }
    # Part 1A: P4 (bc=1, bc=0) & P5 (bc=1), School ON, 10 paired seeds 1001..1010
    for grp, cfg, bc in [
        ("p4b1", "config/strategy_lock/preset_4_multi_stage_school.ini", "1"),
        ("p4b0", "config/strategy_lock/preset_4_multi_stage_school.ini", "0"),
        ("p5b1", "config/strategy_lock/preset_5_shortcut_trap_school.ini", "1"),
    ]:
        for s in range(1001, 1011):
            for arm, ov in arms_p45.items():
                d = dict(ov)
                d["env.pool"] = "1"
                d["env.breadcrumbs"] = bc
                d["base.seed"] = str(s)
                d["env.seed"] = str(s + 100)
                jobs.append({"run_id": f"jv_{grp}_s{s}_{arm}", "group": grp, "arm": arm,
                             "seed": s, "eval_seed": s + 500000, "config": cfg, "ov": d})

    # Part 1B: 1-knob deletion + verb_eps check on P1, P2, P3 (bc=0, School OFF, 10 seeds)
    for grp, cfg in [
        ("p1b0", "config/strategy_lock/preset_1_needle_hold.ini"),
        ("p2b0", "config/strategy_lock/preset_2_investment_ladder.ini"),
        ("p3b0", "config/strategy_lock/preset_3_reversal_corridor.ini"),
    ]:
        for s in range(1001, 1011):
            for arm in ("ent_base", "veps020", "veps050", "bar_1knob", "bar_plat"):
                d = dict(arms_p45[arm])
                d["env.pool"] = "0"
                d["env.breadcrumbs"] = "0"
                d["base.seed"] = str(s)
                d["env.seed"] = str(s + 100)
                jobs.append({"run_id": f"jv_{grp}_s{s}_{arm}", "group": grp, "arm": arm,
                             "seed": s, "eval_seed": s + 500000, "config": cfg, "ov": d})

    # Part 1C: School-OFF 2-stage separation probe (S=2, bc=0, pool=0, reachable without School!)
    arms_s2 = {
        "ent_base":  arms_p45["ent_base"],
        "ent03a":    {"train.ent_coef": "0.03", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.0",
                      "train.verb_eps": "0.0", "train.uniform_kl_coef": "0.0"},
        "ent10a":    {"train.ent_coef": "0.10", "train.anneal_ent_coef": "1", "train.min_ent_coef_ratio": "0.0",
                      "train.verb_eps": "0.0", "train.uniform_kl_coef": "0.0"},
        "veps020":   arms_p45["veps020"],
        "veps050":   arms_p45["veps050"],
        "bar_1knob": arms_p45["bar_1knob"],
        "bar_plat":  arms_p45["bar_plat"],
    }
    for s in range(1001, 1011):
        for arm, ov in arms_s2.items():
            d = dict(ov)
            d.update({
                "env.num_stages": "2", "env.prep_steps": "16", "env.skill_steps": "24",
                "env.k_min": "6", "env.k_max": "6", "env.haz_min": "2", "env.haz_max": "2",
                "env.pool": "0", "env.breadcrumbs": "0", "env.fork": "1", "env.skill_type": "2",
                "train.total_timesteps": "33554432",
                "base.seed": str(s), "env.seed": str(s + 100),
            })
            jobs.append({"run_id": f"jv_s2off_s{s}_{arm}", "group": "s2off", "arm": arm,
                         "seed": s, "eval_seed": s + 500000,
                         "config": "config/strategy_lock/preset_4_multi_stage_school.ini", "ov": d})
    return jobs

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

preset_cache = {}
def run_one(job):
    rid = job["run_id"]
    if rid in done_ids:
        return None
    cfg = job["config"]
    if cfg not in preset_cache:
        preset_cache[cfg] = load_ini(cfg)
    kv = dict(preset_cache[cfg])
    kv.update(job["ov"])
    kv["base.run_id"] = rid
    kv["base.eval_episodes"] = "0"
    kv["base.telemetry"] = os.environ.get("PUF_TEL_DIR", "off")
    kv["base.checkpoint_dir"] = CKPT_ROOT
    kv["base.log_dir"] = LOG_ROOT

    t0 = time.time()
    p_tr = subprocess.run([BIN, "train"] + [f"--{k}={v}" for k, v in kv.items()], capture_output=True, text=True)
    t_tr = time.time() - t0
    if p_tr.returncode != 0:
        return {"run_id": rid, "group": job["group"], "arm": job["arm"], "seed": job["seed"],
                "error": f"train rc={p_tr.returncode}", "stderr": (p_tr.stderr + p_tr.stdout)[-500:]}

    ckpt_dir = os.path.join(CKPT_ROOT, "strategy_lock", rid)
    bins = sorted(glob.glob(os.path.join(ckpt_dir, "*.bin")))
    if not bins:
        return {"run_id": rid, "group": job["group"], "arm": job["arm"], "seed": job["seed"], "error": "no ckpt"}
    ckpt = bins[-1]

    ev_kv = dict(kv)
    ev_kv["base.seed"] = str(job["eval_seed"])
    ev_kv["base.eval_episodes"] = "4096"
    ev_kv["base.eval_agents"] = "512"
    ev_kv["base.telemetry"] = "off"
    ev_kv["train.verb_eps"] = "0.0"  # pure softmax eval!
    t1 = time.time()
    p_ev = subprocess.run([BIN, "eval", ckpt, "--headless"] + [f"--{k}={v}" for k, v in ev_kv.items()],
                          capture_output=True, text=True)
    t_ev = time.time() - t1

    shutil.rmtree(ckpt_dir, ignore_errors=True)
    for fn in glob.glob(os.path.join(LOG_ROOT, "strategy_lock", f"{rid}*")):
        try: os.remove(fn)
        except OSError: pass

    if p_ev.returncode != 0:
        return {"run_id": rid, "group": job["group"], "arm": job["arm"], "seed": job["seed"],
                "error": f"eval rc={p_ev.returncode}", "stderr": (p_ev.stderr + p_ev.stdout)[-500:]}
    return {
        "run_id": rid, "group": job["group"], "arm": job["arm"], "seed": job["seed"],
        "train_sec": round(t_tr, 2), "eval_sec": round(t_ev, 2), "eval": parse_eval(p_ev.stdout),
    }

jobs = build_jobs()
todo = [j for j in jobs if j["run_id"] not in done_ids]
print(f"TOTAL={len(jobs)} DONE={len(done_ids)} TODO={len(todo)} WORKERS={WORKERS}", flush=True)
t_start = time.time()
done = errs = 0
with ThreadPoolExecutor(max_workers=WORKERS) as ex, open(OUT_JSONL, "a") as out_f:
    futs = [ex.submit(run_one, j) for j in todo]
    for fut in as_completed(futs):
        r = fut.result()
        if r is None: continue
        out_f.write(json.dumps(r) + "\n")
        out_f.flush()
        done += 1
        if "error" in r:
            errs += 1
            print(f"[{done}/{len(todo)}] ERR {r['run_id']}: {r['error']} {r.get('stderr','')[:120]}", flush=True)
        elif done % 20 == 0 or done == len(todo):
            el = time.time() - t_start
            eta = (len(todo) - done) / max(done / max(el, 0.1), 1e-6)
            ev = r["eval"]
            print(f"[{done}/{len(todo)}] {r['run_id']} perf={ev.get('perf_exact', ev.get('perf', -1)):.4f} ({el:.0f}s, ETA {eta:.0f}s, errs={errs})", flush=True)
print(f"ALL_DONE done={done} errs={errs} sec={time.time()-t_start:.1f}", flush=True)
