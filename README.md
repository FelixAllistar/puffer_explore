# puffer_explore

Practical exploration fixes, custom CUDA encoders, curiosity baselines, benchmarks, and core bugfixes built by **Felix Allistar** on top of [**PufferLib 5.0**](https://github.com/PufferAI/PufferLib) ([puffer.ai](https://puffer.ai/)).  
Credit to **Finlay Sanders** ([github.com/FinlaySanders](https://github.com/FinlaySanders)) — who independently built `verb_eps` in PufferLib's NetHack code and built PufferHack — to **Joseph Suarez** & **PufferAI** for PufferLib 5.0, and to the prior RL theory work on log-barrier / Forward-KL regularization.

![Puffer Explore Results Summary](docs/images/results_summary.png)

---

## Repo Outline, Data & Telemetry

Every experiment referenced here is archived directly in this repo as plain JSONL / text logs (`~2.4 MB` total, `4,458` logged RTX 5090 runs) so anyone can inspect or re-plot the numbers without extra tooling:

```text
puffer_explore/
├── results/                       # Raw benchmark logs (~2.4 MB, plain .jsonl/.jsonl.gz/.out/.txt)
│   ├── paper_full_1593.jsonl.gz   # 1,593-run 6-preset strategy_lock matrix (Barrier vs Entropy, School ON/OFF)
│   ├── veps_1knob_results.jsonl   # 490-run verb_eps vs 1-knob Forward KL suite (strategy_lock + stock NetHack)
│   ├── sweep_{bar,ent}_500.out    # 500-trial 19-D Protein sweeps + protein_confirm.jsonl (140 fresh-seed confirms)
│   ├── bo_{bar,ent}150.out        # 150-trial stock Breakout wall-clock Pareto Protein sweeps
│   ├── ocean_suite_results.jsonl  # Zero-School 1-knob screen across 11 stock PufferLib Ocean envs (+ ocean_extra)
│   ├── breakout_sparse_500k_results.jsonl  # Sparse-reward Breakout + bo_500k_dense_{bar,ent}100.out
│   ├── nethack_r25_sweep.out      # Hierarchical NetHack sweep log
│   ├── nethack_r29_2b_autopsy256.txt # NetHack R29 2.0B 13-role 256-ep clean autopsy (5,147 mean / 9.9k Val / 14.5% BALROG)
│   ├── r22_4b_true_unseen1024.txt # Craftax v4 unseen-seed 1,024-ep evaluation log (175.75 mean / 50% Necromancer)
│   └── dag_timeline/              # Full Observatory DAG export (93 nodes, 3,828+ runs, 65 reports) + raw surgery/thaw/NetHack autopsies
│       ├── TIMELINE_AND_NOTES.md  # Verbatim chronological DAG hypotheses, results, notes & citations
│       ├── observatory_bundle/    # experiments.json, runs_summary.csv, Mermaid DAG, and attached JSON/MD reports
│       └── raw_autopsies/         # Unmodified Craftax Magnetic Surgery, JSD, Stage 4/5 thaw, and NetHack R32-R34 autopsy logs
├── repro/                         # Launch & benchmark reproduction scripts for results/
├── src/
│   ├── algo.cu                    # Fused legal-action Forward KL, Split-K puf_mm_tn, 3-way GAE truncation, RND/BYOL hooks
│   ├── pufferl.cu                 # Trainer loop, PUF1 binary telemetry, RND/BYOL integration, Craftax School hooks
│   ├── rnd.cu                     # GPU curiosity baselines: ELU RND, PufferNet Fast RND, RND-MinGRU, one-step BYOL
│   ├── rewind_school.h            # Game-agnostic Universal Failure Rewind School (pool_mode = 4)
│   ├── protein.cu                 # Fixed Nelder-Mead / FP32 logit / double OLS Protein sweep optimizer
│   └── ocean.cu                   # Custom CUDA encoder & RND feature wiring
├── ocean/
│   ├── strategy_lock/             # GPU-native exploration & Mode-2 School diagnostic benchmark
│   ├── craftax/                   # Full Craftax v4 bundle (ResCNN, Spatial MLP, SwiGLU, Spatial Mixer + School)
│   ├── nethack/                   # NetHack V9 env, V7-Lean encoder, School, semantic RND (auto-builds FelixAllistar/PufferHack)
│   ├── nmmo3/                     # NMMO3 2048-feat CUDA Spatial MLP (+75% training SPS) + env bugfixes
│   └── civ/                       # Pure-Blood multi-agent civilization sim (lib.blood) + CUDA Spatial MLP (WIP)
├── config/                        # Default configs + presets (strategy_lock/, craftax/, nethack*.ini)
├── docs/                          # Figures, Atari notes, and WIP agent skill (docs/skills/rl-autopsy-and-blindness/)
├── tools/                         # Offline autopsy/replay/video renderers (nethack/, civ/, nmmo3/)
└── tests/                         # CPU ASan/UBSan and GPU parity/verification tests
```

> **Live Telemetry — [Observatory (`puffertel`)](https://github.com/FelixAllistar/observatory):**  
> All training runs, sweeps, and live curves were tracked with [**Observatory**](https://github.com/FelixAllistar/observatory) — a 100% pure-Blood single-binary telemetry hub (`puffertel`) and 120 FPS native GPU dashboard we built for PufferLib 5.0 (`base.telemetry = auto` streams zero-overhead `PUF1` frames directly to it). You don't need Observatory to use this repo or read `results/`, but it pairs directly with `src/pufferl.cu` out of the box.

---

## 1. Full Timeline: Frozen Boss → Magnetic Surgery → Struggling Post-Hoc → Global Forward KL

Every experiment, dead end, note, and raw autopsy from the real chronological progression is archived verbatim in [`results/dag_timeline/TIMELINE_AND_NOTES.md`](results/dag_timeline/TIMELINE_AND_NOTES.md) and [`results/dag_timeline/observatory_bundle/experiments.json`](results/dag_timeline/observatory_bundle/experiments.json) (`93` DAG nodes, `3,828+` Observatory runs, `65+` reports):

1. **Early warning on PvP Pokémon Red (`pk1_ctrl_500m`):** Multi-step lines and slower OU species (`Rhydon`, `Golem`, `Gengar`) got punished early by a young critic and went extinct (`0.0%`) by Q2 under standard PPO entropy (`ent=0.01`). Bumping entropy / forcing cores got around it there, so it didn't yet look like a general failure mode.
2. **Hitting the Frozen Boss Wall on Craftax (`r1_1024_20b` → `boss1_2b`, [`craftax_boss1_2b_true_unseen512.txt`](results/dag_timeline/raw_autopsies/craftax_boss1_2b_true_unseen512.txt)):** Moving to Craftax broke every curiosity method (RND, MinGRU-RND, BYOL) and high-entropy recipe. `boss1_2b` reached `166.21` (`40.82%` Floor-8 reach, `209/512`), then hit a brick wall on **Wave 6 (`172 → 2` deaths)**: `Iceball` was frozen at **`0.00%` (logit `-60`)** because Waves 0–5 trained `Fireball` so hard that standard PPO entropy let `Iceball` die permanently.
3. **Failed Repulsor vs First Forward-KL Thaw (`boss1_jsd_repulsor`, `boss1_f8_fwd_kl`, `f8_specialist`, `w6_only_specialist`, `f8spec_full_5050`):**
   - **Bounded JSD Self-Repulsor (`boss1_jsd_repulsor`, [`craftax_jsd005_1b_unseen512.txt`](results/dag_timeline/raw_autopsies/craftax_jsd005_1b_unseen512.txt)):** Failed (`154.61`, `0.04%` W6 Ice, `2/512 = 0.39%` Necromancer kills) — pushing away from `q_boss1` just pushed `π` into a *different* sharp corner (`ent 0.09 → 0.019`) without reviving the `-60` logit.
   - **F8-gated Forward KL (`boss1_f8_fwd_kl` & `f8_specialist`):** First mechanism that actually **revived the dead `-60` Iceball logit (`0.00% → 8.66%` / `4.70%`)** — *but* on full Floor 8, `97.4%` of steps were Waves 0–5 (`Fireball` optimal) and only `2.6%` were Wave 6, so Iceball decayed back down before clearing (`f8_specialist_v2`).
   - **Isolating the wall (`w6_only_specialist` → `f8spec_full_5050`, [`craftax_f8spec_full_5050_500m_unseen200.txt`](results/dag_timeline/raw_autopsies/craftax_f8spec_full_5050_500m_unseen200.txt)):** Spawning 100% on Wave 6 (`250M`, 9 min) cracked `74.6%` W6 clears / `56.3%` Necromancer wins, and a 50/50 arrival+W6 specialist (`500M`, 18 min) hit **`47.5%` (`95/200`) unseen F8 Necromancer kills** with crisp elemental switching (`W6 Ice 9.12% vs Fire 0.43%`, `W7 Fire 8.68% vs Ice 0.63%`).
4. **Magnetic Surgery — Covering the Frozen Boss Over (`boss1_magnet_graft`, `boss1_graft_indepH0`, `boss1_graftH1_ppo_polish_2b`):**
   - Grafted the `47.5%` F8 specialist onto `boss1_2b` using **F8-gated Forward Magnet KL** (`KL(π_specialist || π_main)`, `magnet_tau = 0`, `magnet_gate = f8`) — pulling the frozen main policy directly onto the specialist only on Floor 8.
   - Ran the `magnet_independent_hidden = 1 vs 0` A/B ([`craftax_graft_indepH1_1b_unseen512.txt`](results/dag_timeline/raw_autopsies/craftax_graft_indepH1_1b_unseen512.txt) vs [`craftax_graft_indepH0_1b_unseen512.txt`](results/dag_timeline/raw_autopsies/craftax_graft_indepH0_1b_unseen512.txt)): giving the frozen specialist its own MinGRU carry won decisively (`158.44` vs `152.78`, `49` vs `40` Necromancer kills, `-2.8 GB` VRAM, first **`226.0`** max!).
   - Once the magnet annealed to `0`, the grafted skill **stayed permanently locked in** (`69.7%` W6 clear, `59.0%` W7→Necro), and a 2B PPO polish ([`craftax_graftH1_ppo_polish_2b_unseen512.txt`](results/dag_timeline/raw_autopsies/craftax_graftH1_ppo_polish_2b_unseen512.txt)) jumped to **`72/512` (`14.06%`) unseen full-game Necromancer kills** (`161.10`, `p50=175`).
5. **Applying Post-Hoc Forward KL & Struggling Against Dead Logits (`fresh22b_v4_mode2_buildmask_r2` → `v4_f8thaw_500m` → `v4_f8polish_2b` → `v4_stage4b_polish_1p4b` → Stage 5 `s5_armA..J` → `cx_r20_f8_pilot`):**
   - A fresh 22B scratch run without Forward KL ([`craftax_v4_r2_22b_unseen512.txt`](results/dag_timeline/raw_autopsies/craftax_v4_r2_22b_unseen512.txt)) hit `161.29` with **`0%` Necromancer wins** purely because F8 `Fireball` froze at `0.00%` (152 Frost Troll deaths on W7).
   - Pure **post-hoc F8 Forward-KL thaws + polish** (no specialist, no magnetic surgery) revived `Fireball` (`0% → 3.13%`) and drove Necromancer wins **`0% → 30.9%`** ([`craftax_v4_f8polish_2b_unseen512.txt`](results/dag_timeline/raw_autopsies/craftax_v4_f8polish_2b_unseen512.txt), `169.70` / `172.04` eval) → **`36.4%`** ([`craftax_s4b_true_unseen1024.txt`](results/dag_timeline/raw_autopsies/craftax_s4b_true_unseen1024.txt), `172.35`).
   - **Where post-hoc broke down:** When we tried to keep patching remaining frozen habits (`sleep_safe`, `heal_waste`, potions) via Stage 5 (`s5_armA..J`: `logit_tail_coef`, `opp_loss_coef`, [`craftax_s5_armF_opp5e4_unseen1024.txt`](results/dag_timeline/raw_autopsies/craftax_s5_armF_opp5e4_unseen1024.txt), [`craftax_s5_armI_opp1e3_600m_unseen1024.txt`](results/dag_timeline/raw_autopsies/craftax_s5_armI_opp1e3_600m_unseen1024.txt)) and `cx_r20_f8_pilot` ([`r20_cx_f8_C_fkl008_global.json`](results/dag_timeline/observatory_bundle/reports/r20_cx_f8_C_fkl008_global.json)), the logits had already slammed to **`worst_legal_gap = -357` / `max|z| = 550`**, and post-hoc thaws stalled. Fighting ossified logits after the fact was losing upstream.
6. **The Real Payoff — Global Forward KL From Step 0 (Pokémon OU → Craftax R21/R22 → `strategy_lock` → NetHack R29–R34):**
   - **Pokémon Gen 1 OU (`pk1_veps002_fixed_500m` vs `pk1_bplus_500m_fkl005` / `pk1_bplus_2b_fkl005`):** Directly testing Finlay's `verb_eps = 0.02` ([`r14_pk1_500m_veps002_s73.json`](results/dag_timeline/observatory_bundle/reports/r14_pk1_500m_veps002_s73.json)) saved Rhydon/Golem (`+29 Elo` vs ctrl) but **killed Chansey (`0.0%`) via Jacobian damping and lost `-91 Elo` (`37.1%`) vs `HIGH_AE1`**. Switching to **global annealed Forward KL from Step 0** (`uniform_kl_coef = 0.05`) crushed matched AE1 by **`+232 Elo` (`79.2%`)** at 500M ([`bplus_v3_500m_rr2_fkl005.json`](results/dag_timeline/observatory_bundle/reports/bplus_v3_500m_rr2_fkl005.json)), and at 2.0B ([`bplus_v3_2b_rr2_fkl005.json`](results/dag_timeline/observatory_bundle/reports/bplus_v3_2b_rr2_fkl005.json), 20 min, 255K params, 0 experts) shattered our tabula-rasa Metamon record at **`48.6%` Strong Mean (`+13.9 pp` over 2B AE1, `+45.9 pp` vs `TaurosV0 gar_egg_zap`)** by keeping Golem (`39.8%`) and Rhydon (`26.5%`) alive!
   - **Craftax v4 From Scratch (`cx_r21_scratch22b_fkl0025` → `cx_r22_polish4b_from20b`, [`r22_4b_true_unseen1024.txt`](results/r22_4b_true_unseen1024.txt)):** Turning on global Forward KL (`0.0025`, `gate=0`) from Step 0 eliminated specialists, Magnetic Surgery, and post-hoc thaws entirely: `max|z|` stayed `163` (instead of `550`), `100%` F5–F7 bunkers, `F6 ice:fire = 207:1`, `F7 fire:ice = 42:1`, hitting **`46.7%` → `50.0%` unseen Necromancer wins (`175.75` mean)** and a verified bit-exact **`226/226` perfect clear** straight from scratch!
   - **Isolating the mechanism (`strategy_lock` 4,458 runs + 11 Stock Ocean envs + NetHack R29–R34):** Built `strategy_lock` to mathematically prove why annealed Forward KL beats both Shannon entropy (`10/10` vs `0/140` on P4/P5) and `verb_eps` (`70/70` vs `1/200` on P3–P5), beat unmodified stock NetHack `depth.ini` (`+76.7%`, `-20.6%` wall time), and scaled NetHack from R29 (`5,147` score) → R32 8B (`12,452` score, `22.51` Mastery, `D=26` Castle) → **R34 V9 3B fine-tune (`15,452` score / `306,688` max, `23.31` Mastery / `p95 47.07`, `50.0%` Minetown, `D=28`)** ([`nethack_r34_v9_ft_3b_autopsy256.txt`](results/dag_timeline/raw_autopsies/nethack_r34_v9_ft_3b_autopsy256.txt)).

PufferLib is already stable and entropy settles naturally on its own — you don't need curiosity networks, specialists, or magnetic grafting once legal actions are prevented from freezing from Step 0. Keeping legal actions alive while annealing works like shaking a box with pieces inside: while the barrier is on, nothing jams in a dead corner; once annealing falls off, everything settles right where it belongs (and if you later fine-tune a converged policy onto new features/rewards, a gentle burst like `0.0010` re-opens exploration cleanly).

---

## 2. Why Entropy Freezes Actions — and Why Forward KL ≠ `verb_eps`

![Why Standard Entropy Freezes Actions and How Annealed Forward KL Frees Them](docs/images/fkl_vs_entropy.png)

### 2.1 Standard PPO Entropy (`ent_coef`) Dies as `p_a -> 0`

Standard PPO entropy (`-ent_coef * H(pi)`) pushes a suppressed action back up with logit gradient:

```text
-dL_ent / dz_a  =  ent_coef * p_a * (-log(p_a) - H(pi))   --->  0   as p_a -> 0
```

Because of the `p_a` factor, once an early critic knocks an action below `~1e-3`, entropy's restoring gradient dies completely and the action freezes permanently (in Craftax `v4_r2`, dead logits hit `-357` to `-550`).

### 2.2 Forward KL (`uniform_kl_coef`) Keeps Raw Logits Alive

Using **Forward KL to uniform over the `K` legal actions**, `KL(Unif(K) || pi) = -(1/K) * sum_{j legal} log pi(j) - log K`, gives a bounded restoring force that never vanishes:

```text
-dL_fkl / dz_a  =  uniform_kl_coef(t) * (1/K - p_a)       --->  +uniform_kl_coef(t)/K   as p_a -> 0
```

- **Never vanishes** as `p_a -> 0` (algebraic soft floor `~ beta / (K * d_a)` instead of exponential freeze `~ exp(-d_a / c)`)
- **Bounded** in `[-beta, +beta/K]` (no `1/p` blowups or NaNs)
- **Legal-action masked** (ignores invalid actions and trivial `K <= 1` states)
- **Cosine-annealed to `0`** (starts open, finishes sharp with zero late-game execution tax)
- **Zero overhead** (15 lines fused directly inside PufferLib's `ppo_loss_compute` CUDA kernel)

### 2.3 Why Forward KL Is Fundamentally Different From `verb_eps`

Finlay Sanders's `verb_eps` in PufferLib's NetHack code (`ocean/nethack/nethack_policy.cu`) mixes a uniform floor **outside** the softmax: `pi_tilde(a) = (1 - eps) * pi(a) + eps / K`. That looks similar on a 1-step trap, but behaves completely differently in multi-step RL:

1. **Raw logit collapse + crushed recovery gradient (Jacobian damping):** With `verb_eps`, nothing stops the raw softmax `pi(a)` from collapsing to `10^-6` (logit `-> -15`). Worse, differentiating `log pi_tilde(a)` multiplies the PG gradient by:

```text
scale  =  (1 - eps) * pi(a) / ((1 - eps) * pi(a) + eps / K)   --->  0   as pi(a) << eps / K
```

   Once `pi(a) << eps/K`, **`scale -> 0`** — so even when the `eps` floor forces the dead action to fire and it receives a strong positive advantage, **the gradient to pull its raw logit back up is crushed to `~0`**. When `eps` anneals away, the action stays dead. With **Forward KL**, every legal action's raw logit gets a non-vanishing `+c(t)/K` pull on every update even when unsampled, and when it hits positive advantage it gets **full un-damped PG (`scale = 1`)**.
2. **Blind flat noise tax vs adaptive soft floor:** `verb_eps` forces every legal action — including suicidal ones — at `>= eps/K`, compounding `(1 - eps)^L` misfires on long trajectories and causing a train/eval policy shift when setting `verb_eps = 0` at eval. Forward KL gives an **adaptive equilibrium floor**: `+c(t)/K` balances against each action's actual negative advantage, so catastrophic moves still drop far lower than uncertain ones, and train/eval run the exact same `pi`.
3. **Empirical separation across 3 domains:**
   - **Pokémon Gen 1 OU:** `verb_eps = 0.02` ([`r14_pk1_500m_veps002_s73.json`](results/dag_timeline/observatory_bundle/reports/r14_pk1_500m_veps002_s73.json)) lost **`-91 Elo`** (`37.1%`) vs `HIGH_AE1` and killed Chansey (`0.0%`) via Jacobian damping; Forward KL ([`bplus_v3_2b_rr2_fkl005.json`](results/dag_timeline/observatory_bundle/reports/bplus_v3_2b_rr2_fkl005.json)) beat matched AE1 by **`+232 Elo`** at 500M and hit **`48.6%` Strong Mean** vs Metamon at 2B (`+13.9 pp`, `+45.9 pp` vs `gar_egg_zap`).
   - **`strategy_lock` ([`results/veps_1knob_results.jsonl`](results/veps_1knob_results.jsonl), 490 runs):** `verb_eps` solved 1-stage `P2` (`20/20`), then collapsed to **`1/200` (`0.5%`) on `P3–P5`** (`1/20` on `P3`, `0/180` across 6 variants on `P4–P5`). 1-knob Forward KL solved **`70/70` (`100%`)**.
   - **Unmodified stock NetHack `depth.ini` (150M, 3 seeds):** Replacing stock `ent=.0099 + verb_eps=.005` (`337.4` score) with 1-knob Forward KL `0.003` (`ent=0, veps=0`) jumped to **`596.2` (`+76.7%` score, `+88.1%` depth, `6.86x` survival, `-20.6%` wall time)**.

### The Entire Code Change (`src/algo.cu`)

```diff
--- a/src/algo.cu
+++ b/src/algo.cu
@@ -1566,18 +1566,30 @@ __global__ void ppo_loss_compute(
                 int act = (int)g.actions[nt * a.num_atns + h];
                 float ent = 0.0f;
+                int K_legal = 0;
+                float sum_legal_logp = 0.0f;
                 for (int j = 0; j < A; ++j) {
                     float logp = a.grad_logits[at_base + logits_offset + j];
                     ent -= __expf(logp) * logp;
+                    if (a.uniform_kl_coef
+                            && to_float(a.action_mask[at_base + logits_offset + j]) != 0.0f) {
+                        K_legal++;
+                        sum_legal_logp += logp;
+                    }
                 }
                 total_entropy += ent;
+                float inv_K = (a.uniform_kl_coef && K_legal > 1)
+                    ? (1.0f / (float)K_legal) : 0.0f;
+                if (inv_K > 0.0f) {
+                    total_uniform_kl += (-sum_legal_logp * inv_K - logf((float)K_legal));
+                }
                 for (int j = 0; j < A; ++j) {
                     float logp = a.grad_logits[at_base + logits_offset + j];
                     float p = __expf(logp);
-                    a.grad_logits[at_base + logits_offset + j] =
-                        ((j == act ? 1.0f : 0.0f) - p) * d_logp
+                    float grad = ((j == act ? 1.0f : 0.0f) - p) * d_logp
                         + d_entropy_term * p * (-ent - logp);
+                    if (uniform_kl_coef > 0.0f && inv_K > 0.0f
+                            && to_float(a.action_mask[at_base + logits_offset + j]) != 0.0f) {
+                        grad += inv_NT * uniform_kl_coef * (p - inv_K);
+                    }
+                    a.grad_logits[at_base + logits_offset + j] = grad;
                 }
```

---

## 3. How Mode-2 School Works (and Universal Failure Rewind)

![Mode-2 School — Automatic Bottleneck Replay Curriculum](docs/images/school_how_it_works.png)

Forward KL keeps actions from freezing, but on deep multi-stage games (8 floors in Craftax, 25+ floors and branches in NetHack) even a healthy policy wastes 95%+ of its rollouts replaying Floor 1 before it ever gets enough reps on the late-game wall that actually kills it.

**Mode-2 School** (`ocean/craftax/craftax.h`, `ocean/nethack/nethack_school.h`, `ocean/strategy_lock/strategy_lock.cu`) fixes that automatically without hand-tuned curricula or scripted resets:

1. **Normal games run from scratch (`1 - share`):** Most environments play full normal episodes from Step 0. Whenever a normal game reaches a milestone (e.g., entering a new Craftax floor or NetHack branch) and passes a simple **readiness gate** (so naked shortcut rushes like XL 1 pickaxe digging can't pollute the bank), it saves a copy-on-write state snapshot into a fixed ring buffer — preserving wrapper high-water marks so already-earned progress is never double-paid.
2. **Failure-Mass EMA finds today's bottleneck automatically:** Every normal-game death adds failure mass to the stage where it died. Practice slots automatically allocate to whichever stages are actually killing runs right now. In the real 22B Craftax run above (Panel B), School starts with **73% focus on F0 Overworld**, then automatically shifts practice up to **F6 Fire / F7 Ice / F8 Necromancer Boss (57% combined mass)** as earlier floors get mastered.
3. **Backward Predecessor Chains fix the setup before the wall:** When an agent keeps dying on a boss or deep floor because it arrived undergeared, School also saves predecessor states from the steps *leading into* that milestone so the agent practices preparing, not just fighting.
4. **Cosine-annealed to `0` + strict `pool = 0` eval:** The practice share (`pool_share`) cosine-anneals cleanly to `0` by the end of training so the final policy runs 100% end-to-end. Every eval number in this repo runs strictly with `pool = 0` from scratch.
5. **Mode-4 Universal Failure Rewind (`src/rewind_school.h`):** A game-agnostic version with **zero game-specific stages or floor labels** — it clusters normal-game failures by 64-bit SimHash of observation/action rings, rewinds `d` steps before the failure, runs bounded-horizon practice (`H = min(2d, 512)` with proper PPO truncation sentinels), and graduates chains once solved.

### `strategy_lock` Benchmark (`ocean/strategy_lock/strategy_lock.cu`)

`strategy_lock` (`40` bytes/agent) is a GPU-native benchmark built to isolate action-freezing, safe traps, and School readiness gating without waiting on slow 2D/3D simulators:

- **End-to-end PPO training speed (RTX 5090):** **`~6.5M` training SPS** on default `preset_4` (2-layer `hidden=128`, School ON, `33M` steps in `~5.0s`), scaling up to **`27.1M` training SPS** on tuned 1-layer `hidden=64` (solving in **`0.48s`**).
- **Local GTX 1060:** **`~0.82M` training SPS** (`~41s` on `preset_4`), and `116.2M` (School OFF) / `70.8M` (School ON) raw env-step SPS.

| Preset | What It Tests | Stages |
|---|---|---:|
| `preset_1_needle_hold.ini` | Sustained multi-step action hold without collapsing | `1` |
| `preset_2_investment_ladder.ini` | Early negative payoff vs an easy Safe `+50` trap | `1` |
| `preset_3_reversal_corridor.ini` | Mid-corridor reversal + decoy actions under hazards | `1` |
| `preset_4_multi_stage_school.ini` | 8-stage compound chain (needs both Forward KL + School: `40/52` & `30/30` vs `0/78` Ent) | `8` |
| `preset_5_shortcut_trap_school.ini` | Premature shortcut teleport (tests readiness gate: `37/52` vs `0/78` Ent) | `8` |
| `preset_6_memory_school.ini` | 64-step delayed memory reveal (honest failure boundary: `0/286`) | `6` |

---

## 4. Native Autopsies, Blindness Probing & Future-State Testing (WIP Skill)

![Autopsy, Native CUDA Blindness Probes & Future-State Stress Testing](docs/images/autopsy_blindness_loop.png)

A huge share of "RL exploration problems" are actually silent bugs: missing observations, encoder bottlenecks crushing features before the RNN, zero-turn action-mask loops, or broken late-game rewards. Instead of guessing from reward curves, we built a fast native C/CUDA diagnostic loop (started on Craftax, expanded on NetHack, and now being packaged into a reusable agent skill — **WIP**: [`docs/skills/rl-autopsy-and-blindness/SKILL.md`](docs/skills/rl-autopsy-and-blindness/SKILL.md)):

- **Stage 0 — Pre-Flight Future-State Synthesis (`nh_edge_test.c`, `<2s`):** Don't wait billions of steps to die on late-game zones you've never reached. Force-spawn every special zone, endgame plane, and class-unique map up front (`nle_build` across 19 late-game NetHack zones + all 13 roles' Quest Homes) and run adversarial reward-hack loops. Caught and fixed before training: D1 `UP` permanently masking off Ascension with the Amulet, underleveled arrivals burning `special`/`gear`/`intr` reward bits for `0`, negative depths (`D=-1..-5`) skipping Elemental Plane floor rewards, `ZAP` ray-locking off the Castle drawbridge, and `2,522` blank radar tiles across Valkyrie Quest Home and Plane of Air.
- **Stage 1 — Single-Pass Unified `eval = autopsy` (`cx_eval_autopsy.cu`, `nh_eval_autopsy.cu`):** Instead of running a throwaway `eval` pass and then re-running a separate autopsy binary (which wastes time and goes stale behind `./puffer`), unify `eval` and `autopsy` into one unbiased per-env quota pass (`pool = 0`, `N >= 256`, `~15–30s`, zero overhead in `train`) that directly dumps true score percentiles, per-stage `CLEARED / DIED HERE / RETREATED` arrival snapshots, attributed `<Actor> via <Mechanism>` death walls, unused resources at death, **100% reward-component sums** asserted equal to `ep_return`, repeat-chain / zero-turn / top-repeated-message loop telemetry, automatic `>3σ` outlier deterministic `.nhtape` replay recordings, optional `--dump-probes`, and Observatory JSON. On NetHack V7, this immediately caught `899/1,011` known-trap walk-ins caused by `RUN` sending uppercase VI keys instead of `'G'+dir` — fixing it dropped `KnRUN` by **60×–112×** (`3.51/ep -> 0.03–0.06/ep`) and cut died-while-trapped from **`7.0% -> 1.2%`** (Panel A).
- **Stage 2 — Native CUDA Blindness Probes (`nh_probe.cu`, `14–30s`, zero PyTorch):** Runs 40 linear + MLP probes (including directional/spatial geometry, positive controls, and hidden-state cheat controls) across `raw_obs -> enc_concat -> enc_out -> rnn_h` on 48K real rollout frames with strict episode-level splits. That separated what V7 was blind to vs what the encoder was squashing — and showed at 524M steps that adding head-gated pure **BYOL-Repr** (`byol_coef = 0.05`, zero curiosity reward) raised `enc_out` probe scores by **`+0.072` average** across 26 active probes and cut encoder bottlenecks from **`11 -> 6`** (Panel B). The same directional/spatial diagnostic loop on Craftax is how we went from flat MLP → ResCNN → CNN-free `spatial_mlp` / `spatial_mixer`.

---

## 5. Craftax v4 Bundle (Spatial Encoders + School + All Knobs Labeled)

`ocean/craftax/` replaces stock Craftax with our complete **Craftax v4** codebase — the exact environment, encoders, and School machinery used to reach **`226/226` clears / `175.75` unseen-seed mean / `50%` Necromancer wins** (`results/r22_4b_true_unseen1024.txt`). Everything extra is **off (`0`) by default** in `config/craftax.ini` and cleanly labeled by section so you can run pure unshaped Craftax or toggle any curriculum piece.

### Selectable CUDA Encoders (`--policy.craftax_encoder=`)

| Encoder | File | Description |
|---|---|---|
| `spatial_mlp` | `ocean/craftax/spatial.cu` | **CNN-free 2048-feature CUDA Spatial MLP** (1 CTA/obs: per-tile features + 9-sector nearest radar + top-14 entity records + inventory/potion tail → single `puf_mm`). Reached `~1.2M` training SPS and `226/226` / `175.75` unseen mean. |
| `spatial_swiglu` | `ocean/craftax/spatial_swiglu.cu` | CNN-free Spatial MLP + RMSNorm + 256-wide SwiGLU residual (`4.61M` params). |
| `spatial_mixer` | `ocean/craftax/spatial_mixer.cu` | Fused Factored 2D Spatial Mixer (`9×11×16` row/col/channel residual block, `1.0–1.25M` training SPS on 4090/5080). |
| `rescnn` | `ocean/craftax/craftax.cu` | Optimized shared-memory im2col/col2im 2-layer 3×3 residual CNN baseline. |

### Engine Fixes, School Modes & Optional Knobs (`ocean/craftax/craftax.h`)
- **Engine & parity fixes (always clean):** `+36` discovered potion-ID observation matrix (`INVENTORY_OBS_SIZE = 87`, `879`-dim obs so learned potion color→effect mappings are actually observable), dead-slot mob occupancy erasure fix + opt-in `--env.mask_proj_slots`, `ENCHANT_*` legal-action table fix + `--env.action_mask`, and `--env.seed_offset` / `validation_offset` (auto-disabled during `eval` via `PUF_CONFIGURE`).
- **Craftax School (`env.pool = 1`, off by default):**
  - `pool_mode = 1` (PLR), `2` (Predecessor School with CoW floor-page snapshots, Bottleneck-Mass allocation, rollback chains, and optional `pool_burst`), `3` (Combined), and `4` (**Universal Failure Rewind School** in `src/rewind_school.h`, game-agnostic SimHash failure clustering + bounded-horizon truncation sentinels).
  - Optional `train.school_restore_hidden = 1` saves/restores policy RNN carries with snapshots (`PUF_CPU_COMMIT_HIDDEN`).
- **Optional practice bank, augmentations & shaping (all `0` by default in `config/craftax.ini`):** synthetic floor-6 bank (`cx_gen.h`, `practice_share`), `mirror_worlds` / `flip_aug`, and training-only shaping knobs (`boss_progress_reward`, `armour_reward`, `geo_ach_scale`, `potion_*`, etc.) used in earlier Craftax v4 sweeps — ready-to-run presets live in `config/craftax/`.

---

## 6. GPU Curiosity Baselines (`src/rnd.cu`: RND, PufferNet, MinGRU, BYOL)

Upstream PufferLib 5.0 does not ship curiosity modules. While Forward KL solved our action-freezing bottlenecks without needing curiosity, we kept our complete, CUDA-graph-safe, multi-GPU NCCL curiosity suite in `src/rnd.cu` (`train.rnd = 0` off by default, zero overhead when off) for anyone who wants to benchmark or build on it:

| `train.rnd_arch` | Architecture | Details |
|---:|---|---|
| `0` | **Legacy ELU RND** | Classic Burda et al. MLP target (`D→H→F`) + predictor (`D→H→H→F`). |
| `1` | **PufferNet Fast RND** | Fused Bias+RMSNorm+SiLU + residual predictor built in PufferNet style. |
| `2` | **PufferNet RND-MinGRU** | Fused Bias+RMSNorm+SiLU + MinGRU temporal novelty in both frozen target and trained predictor. |
| `3` | **One-Step BYOL** | Action-conditioned next-latent predictor against an FP32 EMA encoder (`rnd_ema_tau`, optional auxiliary trunk gradient `rnd_trunk_coef`). |

All 4 modes include a dedicated intrinsic value head `V_int(s)` on the policy trunk, optional episodic/non-episodic intrinsic returns (`rnd_episodic`), running return normalization (`rnd_normalize`), and cosine scale annealing (`rnd_anneal`). Ready-to-run examples: `config/craftax/spatial_mixer_rnd_mingru.ini` and `config/craftax/spatial_mixer_byol.ini`.

---

## 7. Neural MMO 3 (`ocean/nmmo3`) & Pure-Blood Civilization (`ocean/civ`)

### Neural MMO 3 (`ocean/nmmo3/` — `+75%` Training Speedup + Env Fixes)
- **2048-Feature CUDA Spatial MLP (`ocean/nmmo3/spatial.cu`, `--policy.encoder=spatial`):** Replaces the multi-layer CNN with a single-CTA spatial feature extractor (tiles + 12-category × 9-sector nearest radar + top-8 entity records + player/market tail → single `puf_mm`) and removes a redundant `saved_obs` GPU copy in `nmmo3.cu`.
  - **Training speed:** **`1.45M` training SPS** vs **`0.83M` training SPS** for stock CNN on the same RTX 4090 (**`+75%` faster** — faster on a 4090 than stock CNN on an RTX 5090 at `1.22M` SPS).
- **Env bugfixes (`nmmo3.h`, `nmmo3_net.h`):** Fixed `ATN_ONE..ATN_EQUALS` hotkeys (stock stopped at `9`), fixed broken `pow(2)/log2` tier EXP scaling to linear `TIER_EXP_BASE * tier`, fixed stale-seller market payouts (`life_gen`/`seller_gen`), added missing `return_item_tool_lvl` to episode return/logs, clamped OOB `equipment_*` / embedding indices, fixed `/ 20` truncated reward obs (always `0`) to signed `{0,1,2}` event codes, and added a 26-action legal action mask.

### Puffer Civilization (`ocean/civ/` — Pure-Blood CPU Sim + CUDA Spatial MLP, WIP)
- Experimental multi-agent survival/clan/barter environment written in **Blood** (`ocean/civ/blood_pkg/lib.blood`) paired with a 2048-feature CUDA Spatial MLP (`ocean/civ/civ.cu`, **`3.94M` training SPS** on RTX 4090) and a multi-scale God-Game offline renderer (`tools/civ/render_civ_video.cu`).

### NetHack (`ocean/nethack/` + [`FelixAllistar/PufferHack`](https://github.com/FelixAllistar/PufferHack) + `tools/nethack/`)
- Full NetHack V9 env (`ocean/nethack/nethack.h`), streamlined V7-Lean CUDA encoder + 512-dim semantic RND (`nethack.cu`), concurrent-slot readiness School (`nethack_school.h`), and deterministic autopsy/replay/slow-mo achievement video tools (`tools/nethack/`). `./build.sh nethack` auto-clones and builds our public [**PufferHack**](https://github.com/FelixAllistar/PufferHack) fork.
- **R29 → R32 8B → R34 V9 3B Fine-Tune (all unbiased `pool=0`, `N=256`, 13 roles, `score_coef=0`, `gold_coef=0`, zero bots/cheats):**
  - **R29 `2.0B` ([`results/nethack_r29_2b_autopsy256.txt`](results/nethack_r29_2b_autopsy256.txt)):** **`5,147`** mean score (max `38,936`), `14.5%` BALROG (max `57.8%`), `52.3%` D10, `29.3%` Minetown, `0.4%` starvation.
  - **R32 V8 + BYOL-Repr `8.0B` ([`nethack_r32_8b_byol_autopsy256.txt`](results/dag_timeline/raw_autopsies/nethack_r32_8b_byol_autopsy256.txt)):** **`22.51`** Mastery (max **`70.40`**), **`12,452`** mean score (max **`246,300`**, D26 Castle Samurai), **`20.3%` BALROG** (max `65.6%`), `67.2%` D10 / `35.5%` D15 / `12.1%` D20, `0.0%` starvation.
  - **R34 V9 `3.0B` Fine-Tune from R32 8B ([`nethack_r34_v9_ft_3b_autopsy256.txt`](results/dag_timeline/raw_autopsies/nethack_r34_v9_ft_3b_autopsy256.txt) — 2h27m on 1× RTX 5080, `$0.84`):** Function-preserving V8→V9 zero-pad surgery + `nle_in_getpos()` fix + gentle Forward-KL burst (`0.0010 → 0`) hit **`23.31` Mastery** (`p95 47.07`, max `69.87`), **`15,452` mean score** (`+24%`, `p95 67,864`, max **`306,688`**, Valkyrie **`55,010`** mean / `33.0%` BALROG, Barbarian `38,535`, Samurai `29,758`), **`D=28`** max depth (`3.1%` Medusa, `16.0%` Quest, `23.0%` Sokoban), **`50.0%` Minetown** (`5×` R32, `30.9%` M5+, `RawBranch 1.676` = `4.2×` R32), **`-1.51` Best AC**, **`0.0%` starvation**, **`0.0%` `TAKEOFF` bad picks**.

---

## 8. Core PufferLib 5.0 Bugfixes & Speedups

All built directly on top of upstream `PufferAI/PufferLib` (`64e4570`):

| File(s) | What It Fixes / Improves |
|---|---|
| `src/pufferl.cu` | **Unbiased per-env quota `eval_loop`** ([standalone upstream PR branch](https://github.com/PufferAI/PufferLib/compare/5.0...FelixAllistar:PufferLib-upstream:fix/unbiased-eval)) — fixes fast-death survivor bias where short episodes reset and get counted repeatedly while long high-scoring episodes are still running and dropped (`eval_quota` on CPU + CUDA-graph-captured `eval_log_step` on GPU, zero training overhead). |
| `src/pufferl.cu`, `config/default.ini` | **Configurable `train.reward_clip` (`0` = unclipped)** ([standalone upstream PR branch](https://github.com/PufferAI/PufferLib/compare/5.0...FelixAllistar:PufferLib-upstream:fix/configurable-reward-clip)) — replaces upstream's silent hardcoded `[-1.0, 1.0]` reward clamp (`src/pufferl.cu:1485`) that crushed multi-milestone / shaped rewards (Craftax boss `+25`, NetHack XL/depth/survival bursts) while keeping `1.0` as the backwards-compatible default. |
| `src/protein.cu` | Fixes Nelder-Mead's collinear 0-area simplex triangle, FP32 `logit_transform` `+inf` cliff (`1.0f - 1e-9f == 1.0f`), `double` OLS, `acq_cap` int32 overflow, negative-score failure scaling, `optimize_direction` Pareto/early-stop, and pinned `min == max` NaNs. |
| `src/algo.cu`, `src/pufferl.cu` | 3-way GAE truncation bootstrap (`-1.0` bootstrap live, `1.0` death, `2.0` dummy reset) — eliminates the `-9.90` false-death advantage spike on time-limit resets. |
| `src/algo.cu` | Split-K strided batched `puf_mm_tn` for tall-skinny `dW` GEMMs (`1.28x–2.30x` per kernel, `2.01x` total `dW` time on GTX 1060). |
| `src/pufferl.cu` | Guards continuous `logstd` with `pufferl->is_continuous` instead of casting custom discrete decoders to `DecoderWeights*` (fixes UB). |
| `src/pufferl.cu` | Saves training `.ini` before `eval_make` mutates it; probes enemy checkpoint dims in `match` mode; makes `env/draw_rate` optional. |
| `src/pufferl.cu` | Deterministic per-epoch agent shuffling (`train.shuffle_agents = 1`) via `splitmix64` Fisher-Yates. |
| `src/pufferl.cu` | Native `PUF1` binary telemetry streaming (`base.telemetry`) for [Observatory](https://github.com/FelixAllistar/observatory) + clean sweep trial ID prefixes. |
| `src/pufferl.cu` | Minimal `PUF_CONFIGURE`, `PUF_GPU_SETUP`, and `PUF_CPU_*` hooks for env configs, GPU action masks, and state-restoration schools. |

---

## 9. Quickstart

> Omit `--float` on Ampere/Ada/Blackwell GPUs (BF16); keep `--float` on Pascal/GTX 1060.

### Drop-in 1-knob Forward KL on any stock PufferLib 5.0 env

```bash
./build.sh breakout --cu
./puffer train \
    --train.ent_coef=0.0 --train.anneal_ent_coef=0 \
    --train.uniform_kl_coef=0.003 \
    --train.uniform_kl_anneal_start=0.0 --train.uniform_kl_anneal_end=1.0
```

### Build & run `strategy_lock`

```bash
./build.sh strategy_lock --cu --float

cp config/strategy_lock/preset_4_multi_stage_school.ini config/strategy_lock.ini
./puffer train                              # Solves to ~99.9 (~5s RTX 5090 / ~41s GTX 1060)
./puffer train --env.pool=0                 # Ablate School OFF
./puffer train --train.uniform_kl_coef=0.0  # Ablate Forward KL OFF
```

### Build & run Craftax v4 (Spatial MLP / Mixer / School / RND / BYOL)

```bash
./build.sh craftax

# Clean Spatial MLP + annealed Forward KL (from config/craftax.ini)
./puffer train --policy.craftax_encoder=spatial_mlp

# Spatial MLP + Mode-4 Universal Failure Rewind School + Forward KL
./puffer train --config config/craftax/spatial_mlp_mode4_rewind.ini

# Spatial Mixer + PufferNet RND-MinGRU (rnd_arch=2) or One-Step BYOL (rnd_arch=3)
./puffer train --config config/craftax/spatial_mixer_rnd_mingru.ini
./puffer train --config config/craftax/spatial_mixer_byol.ini
```

### Build & run NetHack (auto-clones `FelixAllistar/PufferHack`)

```bash
./build.sh nethack
NH_ZT_MASK=1 ./puffer train
```

### Build & run NMMO3 with the 2048-feat Spatial MLP (`+75%` SPS)

```bash
./build.sh nmmo3
./puffer train --policy.encoder=spatial --train.ent_coef=0.0 --train.uniform_kl_coef=0.003
```

### Run `strategy_lock` CPU & GPU verification tests

```bash
gcc -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
    -o /tmp/test_sl_cpu tests/test_strategy_lock.c -lm && /tmp/test_sl_cpu

nvcc -O3 -arch=sm_61 -I. -o /tmp/test_sl_gpu tests/test_strategy_lock_gpu.cu -lm && /tmp/test_sl_gpu
```
