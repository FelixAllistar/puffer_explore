# puffer_explore

Practical exploration fixes, custom CUDA encoders, curiosity baselines, benchmarks, and core bugfixes built by **Felix Allistar** on top of [**PufferLib 5.0**](https://github.com/PufferAI/PufferLib) ([puffer.ai](https://puffer.ai/)).  
Huge credit to **Finlay Sanders** ([github.com/FinlaySanders](https://github.com/FinlaySanders)) — who came up with `verb_eps` (the action exploration floor idea this builds on) and built PufferHack — and to **Joseph Suarez** & **PufferAI** for PufferLib 5.0.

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
│   └── r22_4b_true_unseen1024.txt # Craftax v4 unseen-seed 1,024-ep evaluation log (175.75 mean / 50% Necromancer)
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

## 1. How This Happened

This started while training PvP **Pokémon Red drafting** agents. It became obvious that multi-step exploration paths get punished early by an inexperienced critic — bumping entropy and forcing combinations solved it there and gave exploration essentially for free.

When moving to **Craftax**, that stopped working. Reliably beating the boss required a very high GAE, but high GAE early in training prevented the agent from ever learning basic early habits like building a bunker to sleep. Trying every curiosity method I could find didn't fix it, because it wasn't actually a state-visitation exploration problem — the policy was just learning too fast early on and freezing actions before the critic could value them. Once a young critic briefly penalizes a risky multi-step action, standard PPO entropy lets that action's probability drop to `0` and stay dead forever.

I independently realized we needed a floor to keep actions from freezing, but I didn't know how to make the math work on my own. The only person who actually came up with this and built it in code was **Finlay Sanders** ([github.com/FinlaySanders](https://github.com/FinlaySanders)) with **`verb_eps`** in PufferLib's NetHack implementation (`ocean/nethack/nethack_policy.cu`, `(1 - eps) * pi + eps / K`). Credit for the idea goes entirely to him — I didn't invent anything new here. All I did was start from what Finlay already figured out, loop through equation variants in code until swapping Shannon entropy (`ent_coef = 0`) for an **annealed legal-action Forward-KL log-barrier (`train.uniform_kl_coef`)** worked cleanly, and publish the code and data (the log-barrier equation itself also already exists in the RL theory literature).

PufferLib is already stable and entropy settles naturally on its own — you don't need curiosity networks or random noise fighting the critic. Keeping legal actions alive while annealing works like shaking a box with pieces inside: while the barrier is on, nothing can jam or freeze in a bad corner, and once annealing falls off, everything settles right where it belongs (and if you fine-tune later, you can give it another quick burst). It adds zero runtime overhead compared to curiosity, scales cleanly with action count and returns, and across our benchmarks almost everything either improved significantly or held steady.

---

## 2. Why Entropy Freezes Actions (and How Forward KL Fixes It)

![Why Standard Entropy Freezes Actions and How Annealed Forward KL Frees Them](docs/images/fkl_vs_entropy.png)

Standard PPO entropy (`-ent_coef * H(pi)`) pushes a suppressed action back up with logit gradient:

```text
-dL_ent / dz_a  =  ent_coef * p_a * (-log(p_a) - H(pi))   --->  0   as p_a -> 0
```

Because of the `p_a` factor, once an early critic knocks an action below `~1e-3`, entropy's restoring gradient dies completely and the action freezes permanently.

Using **Forward KL to uniform over the `K` legal actions**, `KL(Unif(K) || pi) = -(1/K) * sum_{j legal} log pi(j) - log K`, gives a bounded restoring force that never vanishes:

```text
-dL_fkl / dz_a  =  uniform_kl_coef(t) * (1/K - p_a)       --->  +uniform_kl_coef(t)/K   as p_a -> 0
```

- **Never vanishes** as `p_a -> 0` (soft floor instead of exponential freeze)
- **Bounded** (no `1/p` blowups or NaNs)
- **Legal-action masked** (ignores invalid actions and trivial `K <= 1` states)
- **Cosine-annealed to `0`** (starts open, finishes sharp with zero late-game tax)
- **Zero overhead** (fused directly inside PufferLib's `ppo_loss_compute` CUDA kernel)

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
- **R29 `2.0B` clean eval (`results/nethack_r29_2b_autopsy256.txt` — 256 full-life eps, all 13 roles, `NH_ZT_MASK=1`, zero bots/cheats/step cap):**
  - **All 13 roles:** **`5,147` mean score** (`max 38,936`), **`14.5%` BALROG** (`max 57.8%`), **`52.3%` reach D10**, **`29.3%` reach Minetown** (`77.3%` clear), **`4.7%` reach Role Quest**, **`0.4%` starvation** (`1/256`), uses **24/26 verbs** cleanly with `0.0%` severe stair-rushing.
  - **Top roles:** Valkyrie **`9,897`** mean (`18.7%` BALROG), Barbarian **`9,598`** (`19.0%` BALROG), Samurai **`8,191`**, Monk mean AC **`-3.0`** (min `-15`).
  - **Notable emergent episodes:** Valkyrie reaching **D21 / `38.9k` score / `AC -7`** (put on a Ring of Polymorph, morphed into an Elvenking & baby black dragon, and died to `system shock`); Priest clearing all **9 Mines floors to Mines' End** (`22.6k`, `AC -6`, picked up a Luckstone, killed an ochre jelly from inside its stomach before dying to an Olog-hai); Rogue stumbling into NetHack's **Ring of Polymorph `newman()` level-roll exploit** to jump from **XL 4 → XL 15** (`57.8%` BALROG) on D5–D7.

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
