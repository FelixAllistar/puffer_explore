---
name: rl-autopsy-and-blindness
description: >-
  Run the full PufferLib RL diagnostic and iteration loop: (0) pre-flight synthetic/forced
  late-game zone and reward-hack stress tests before training, (1) fast native C/CUDA
  unbiased behavioral autopsies with full reward decomposition, loop/outlier detection, and
  deterministic replays, (2) fast native CUDA linear+MLP representation and directional/spatial
  blindness probes across raw_obs -> concat -> enc -> rnn, and (3) atomic fix verification.
  Use when designing evals, diagnosing why an RL policy dies or stalls, hunting obs/encoder
  blind spots, auditing directional/spatial architectures, or stress-testing unseen game zones
  and reward hacks before multi-billion-step training runs.
---

# RL Autopsy, Blindness Probing & Pre-Flight Stress Testing

Never guess why an RL agent dies, stalls, or hacks rewards — and never wait billions of
steps to discover a late-game blind spot or broken mask. Run this four-stage engineering loop
across any PufferLib environment (Craftax, NetHack, Pokémon, MMO, etc.).

## Stage 0: Pre-Flight Future-State Synthesis & Stress Testing (Before Training)

**Do not wait billions of steps to die on future states the agent has never reached yet.**
Before burning GPU hours, deliberately **fake / synthesize future states** — late-game zones,
boss rooms, endgame transitions, class/role-unique maps, rare traps/terrain/statuses, and
high-level gear loadouts — directly inside the simulator using state builders (`nle_build`,
level/floor generators, save-state injection, or scripted state factories; see
`puffer_nethack/tools/nethack/nh_edge_test.c`).

Think adversarially across every future regime the trained policy will eventually enter, and
run four mandatory automated checks:
1. **Future-State Obs & Glyph Coverage Audit:** Force-spawn every special zone, late-game
   floor, endgame/portal plane, and every role/class-unique map. Scan every tile, entity,
   trap, and status against the observation packer: flag any glyphs dropped by radar or
   collapsed into generic `other`, and verify future-state flags (weight/encumbrance squeeze
   thresholds, cursed gear, traps, resistances, warning indicators, portals) populate the
   observation cleanly with **zero hidden-state leaks**.
2. **Future-State Action-Mask & Zero-Turn Deadlock Audit:** Step 25–100 legal actions inside
   every synthesized future zone. Catch:
   - Zero-turn refusal loops (trees, iron bars, locked doors, full inventory, weight thresholds).
   - Endgame mask deadlocks (e.g., `depth <= 1` masking `UP` even when carrying the Amulet!).
   - Mask/verb mismatches (e.g., `RUN` charging into known traps while `MOVE` is safe; ray-locked
     `ZAP` blocking drawbridges/moats/walls when a monster is in sight).
   - Missing verbs needed to clear a future barrier (e.g., `#invoke`, `#loot`, wishing).
3. **Adversarial Reward-Hack & Endless-Farming Audit:** Don't wait for RL to discover an exploit
   at 4B steps — explicitly simulate degenerate loops upfront and assert `delta_reward == 0`
   after initial monotonic gain:
   - Repeated equip/unequip, pickup/drop, enter/exit, heal/damage toggles.
   - Endless spawner / respawning-mob kill loops (verify XP/score/kill shaping caps cleanly).
   - Sign/regime flips in future zones (e.g., negative depth on Elemental Planes breaking
     `depth > 1` floor rewards, or AC/stat jumps crossing a hard cap in one step).
4. **Out-of-Order & Underleveled Milestone-Burn Audit:** Synthesize arriving at future zones,
   equipping late-game gear, or gaining permanent intrinsics while **underleveled** or before
   a prerequisite gate (`ready == 0`). Assert `paid` bits are ONLY set when reward actually
   fires (never burned for `0` reward on early arrival, while keeping telemetry `seen` separate).

## Stage 1: Single-Pass Unified Eval = Autopsy (Never Duplicate Eval & Autopsy)

**Never build a throwaway `eval` binary AND a separate `autopsy` binary.** Unify them so a
single `./puffer eval` (and end-of-training eval) uses the unbiased per-env quota loop and
automatically produces the full behavioral autopsy — zero wasted double-runs, zero risk of
an autopsy binary drifting stale behind `./puffer`'s obs/encoder/mask changes, and **zero**
memory or runtime overhead during `train` (hooks only activate inside eval).

Always evaluate on a fixed seed cohort (`N >= 256`) with **all training crutches OFF**
(`pool=0`, `mirror_worlds=0`, `flip_aug=0`, `verb_eps=0`, evaluation action mask matching
real play). Every single eval pass must emit:
1. **True Metric Percentiles:** `mean, std, p25, p50, p75, p90, p95, max` on true game score,
   progression/mastery, achievements, and episode length.
2. **Stage Arrival Funnel (`CLEARED` vs `DIED HERE` vs `RETREATED`):** Snapshot agent kit,
   HP, resources, and step count upon entering each major milestone gate so you separate
   "never arrived" from "arrived undergeared" from "arrived geared and threw".
3. **Attributed Death Walls (`<Actor> via <Mechanism>` by Zone):** Never accept weapon-only
   or generic labels. Attribute deaths to `(zone, actor, mechanism, condition)` (e.g.,
   sleeping, trapped, weak/hungry, burdened, specific killer + spell/projectile).
4. **Unused Resources & Blunder Audit at Death:** Track better unworn gear, unused heals,
   escape items, prayers/cooldowns, repeat-known bad consumables, known traps walked onto
   (broken down by verb, e.g., `RUN` vs `MOVE`), and missing resistances vs top killers.
5. **100% Reward-Component Decomposition:** Sum every reward term per episode and assert
   `sum(terms) == ep_return`. Expose shaping bloat or runaway terms immediately.
6. **Repeat-Chain, Zero-Turn & Message Loop Telemetry:** Report distributions of
   `MaxSameVerbStreak`, `MaxSameActionStreak`, `MaxStationaryStreak`, `ZeroTurnFrac`,
   `MaxSingleFloorFrac`, plus top repeated engine messages.
7. **Automatic Severe Outliers (`> mean + 3*sd` OR `> 3*p50`) + Deterministic Tapes:**
   Automatically flag outlier episodes across score, length, streaks, zero-turn fraction, and
   each reward term. Save compact deterministic `(seed + action stream)` tapes for top heroes,
   worst loop outliers, and worst blunders so CPU replay renderers can produce videos with
   explicit `KILLED BY: <Actor> via <Mechanism>` banners without re-running GPU eval.
8. **Observatory Attachment:** Emit structured JSON and attach via
   `puffertel report attach <run_id> <report.json>`.

## Stage 2: Native CUDA Representation & Directional/Spatial Blindness Probing

When autopsy reveals a blunder (walking into traps, ignoring armor, dying to ranged shots,
failing to build bunkers), **do not guess** whether it is obs blindness, encoder compression,
or RL credit assignment. Measure it in `< 20s` using a native C/CUDA probe suite
(`puffer_nethack/tools/nethack/nh_probe.cu` — zero Python/PyTorch) on `40–50K` real policy
frames using a **strict episode-level train/val split** (never split frames randomly).

Probe every target — explicitly including **directional and spatial geometry** (relative
`(dx, dy)`, cardinal/octant direction, clear line-of-sight ray, nearest hazard/item,
underfoot state, inventory comparisons) — with both **Linear** and **1-hidden-layer MLP**
readouts across four internal stages:
`raw_obs` → `enc_concat` → `enc_out` → `rnn_h`.

### Mandatory Controls
- **Positive Controls (`>= 2`):** Trivially observable quantities (e.g., HP/depth/underfoot
  state) must exceed `0.98` accuracy / `R^2`.
- **Negative Control (`>= 1`):** Truly hidden/unseen state (e.g., unseen trap distance) must
  remain at chance. If above chance, stop and fix the information leak/cheat.

### Diagnosis Matrix

| `raw_obs` | `enc_out` | `rnn_h` | Root Cause | Action |
|---|---|---|---|---|
| Low | Low | Low | **Obs / Env Blindness** | Add leak-free public feature to obs (never leak hidden RNG/unid state). |
| High | Drops | Low | **Encoder Bottleneck** | Add direct pass-throughs, dual `sum\|max` pooling, or explicit directional/spatial features. |
| High | High | Drops | **Recurrent Compression** | Check RNN hidden size, reset boundaries, or auxiliary repr loss (`byol_repr`). |
| High | High | High | **Policy / Action / Credit** | Check action masking, legal-action barrier annealing, curriculum (Mode 2 School), or reward shaping. |

### Spatial & Directional Encoder Distillation Pattern
When directional/spatial probes fail on a flat MLP:
1. Test whether a CNN recovers the directional/spatial probes (confirming spatial geometry is
   the bottleneck).
2. If you want higher SPS without CNN overhead, distill the winning spatial structure
   directly into a compact fused GPU feature extractor + Spatial MLP: per-region nearest-tile
   radar, sorted nearest entity/hazard tokens with explicit `(dx, dy, |dx|, |dy|, aligned,
   LOS-clear)` geometry, and direct pass-throughs for the closest/equipped entities (proven
   in both Craftax `spatial.cu` and NetHack V8 `TOKT`/`eqidx`).

## Stage 3: Atomic Fix, First-Checkpoint Verification & Hygiene

1. **One Root Cause = One Atomic Commit:** Keep engine/wrapper/mask/obs/tool changes in
   separate atomic commits citing exact autopsy and probe numbers (`file:line` + before/after
   metrics) so every change is auditable and upstreamable.
2. **Config & Observatory Discipline:** Always derive configs via `puffertel config derive`,
   verify `puffertel config diff`, and set ViewSpec IR + Experiment DAG + Ghost Baseline
   before launching.
3. **Verify on the First Checkpoint (~250M steps):** Run the native autopsy + 15s native CUDA
   probes on the very first checkpoint. Confirm targeted probes flip green and targeted
   blunders collapse *before* committing full multi-billion-step budget.

## References

- Craftax & NetHack concrete case studies, exact probe numbers, and tool paths:
  [case-studies.md](./references/case-studies.md)
