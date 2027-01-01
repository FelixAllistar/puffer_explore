# Case Studies & Tool Reference (Craftax v4 + NetHack V8)

## 1. Craftax v4 (`craftax_v4`)

- **Autopsy tool:** `/home/felix/puffertank/.agents/skills/craftax-autopsy/scripts/cx_eval_autopsy.cu`
  (evals `N=256`, `mirror_worlds=0`, `flip_aug=0`, `pool=0`, `action_mask=1`).
- **Key Autopsy Discoveries:**
  - Per-floor death walls + arrival snapshots separated F5/F6/F7/F8 undergeared arrivals from
    sleeping deaths, F6 thirst deaths, repeat-known poison drinks, and unused heal potions.
  - Reward audit caught F8 W5–8 mob-kill reward causing 21% F8 stalls (`04a7e27`) — removed
    mob-kill farming reward while keeping clean wave progression + boss kill.
- **Directional/Spatial Encoder Evolution (`MLP -> CNN -> Spatial MLP`):**
  1. Directional/spatial failure analysis showed flat MLP couldn't resolve relative mob,
     projectile, and block geometry (failed bunker building & projectile dodging).
  2. Adding a ResCNN fixed spatial perception at higher compute cost.
  3. Distilling explicit spatial/directional geometry into a single fused CUDA kernel
     (`craftax_v4/ocean/craftax/spatial.cu`: 9-region nearest block/item radar + top-14
     sorted entity tokens with `(dx, dy, |dx|, |dy|, x==0, y==0, dist4..5, LOS-clear)`)
     let a CNN-free Spatial MLP (`spatial_mlp` / `spatial_swiglu`) match/beat CNN at much
     higher training SPS.
- **Curriculum & Exploration:** Mode 2 School (predecessor/bottleneck snapshots) + annealed
  legal-action barrier solved bunker-building & multi-step exploration without curiosity
  overhead.

## 2. NetHack (`puffer_nethack` + `vendor/pufferhack`)

- **Pre-Flight Stress Harness:** `puffer_nethack/tools/nethack/nh_edge_test.c`
  - Uses `nle_build()` (`ph_build.c`) to force-spawn 19 late-game zones (Minetown, Mines' End,
    Sokoban S1/S4, Quest Home/Goal, Medusa, Castle, Valley, Orcus, Juiblex, Wizard's Tower,
    Vibrating Square, Sanctum, Elemental/Astral Planes) + all 13 roles' Quest Homes.
  - Caught in `< 2s` locally without spending a dollar of GPU time:
    - `D1 UP` permanently masked (`depth <= 1`), blocking Ascension with the Amulet.
    - Underleveled arrival burning `special_seen`, `paid.gear_bits`, and `paid.intr_bits`
      with `0` reward forever.
    - `ZAP` hostile-ray lock blocking Castle drawbridge / wall digging / moat freezing while
      any monster is within range 8.
    - Negative `NLE_BL_DEPTH` (`-1..-5`) on Elemental/Astral Planes skipping `floor_coef`.
    - Confirmed zero-turn `S_tree`/`S_bars` masks clean across all 13 Quest Homes, `WEAR`/`TAKEOFF`
      and `exp_coef > XL6` non-exploitable, and V8 `RUN` (`G<dir>`) stopping before known traps.
- **Autopsy Tool:** `puffer_nethack/tools/nethack/nh_eval_autopsy.cu`
  - Re-uses exact forward-only CUDA graph + OpenMP PufferHack; outputs 14-term reward sums
    asserted equal to `ep_return`, repeat-chain/zero-turn/top-message loop telemetry,
    attributed `<Actor> via <Mechanism>` deaths (`nle_death_info`), automatic `>3*sd / >3*p50`
    severe outliers, deterministic `.nhtape` hero/outlier/blunder tapes, and Observatory JSON.
  - Caught on V7 baseline (`r29_gp_guided_1`, `N=256`):
    - `1,011` known traps stepped on (`3.95/ep`), **`899/1,011 (90.5%)` via `RUN`** (uppercase
      VI `context.run=1` vs `'G'+dir` `context.run=3`).
    - Priest 108K outlier trapped on Quest Home (`"It's a tree." x 3,412`, `wt > 600` diagonal
      squeeze refusals `x 185`, full 52-slot knapsack `x 191`).
    - `37.4%` died holding strictly better unworn armor; `0%` `Fire_res` vs #4 killer `fire ant`.
- **Native CUDA Blindness Probe Suite:** `puffer_nethack/tools/nethack/nh_probe.cu`
  - **14.47s** on RTX 5080 vs **417.1s** PyTorch (**29x faster**, zero Python/PyTorch, 40
    probes x 4 reps `raw -> cat -> enc -> rnn` x Linear+MLP on 48K frames, 192/64 ep split).
  - Empirical V7 bottlenecks proven before editing a single line of encoder code:
    - `nearest_seen_trap_dir_crop`: `raw 0.784 -> enc 0.273` (fixed by V8 `TOKT` + nearest-2 pass-through).
    - `nearest_seen_trap_ttyp_crop`: `raw 0.463 -> enc 0.086` (fixed by V8 48-class crop + `trap_emb`).
    - `worn_armor_count R^2`: `raw 0.999 -> enc 0.714` & `best_unworn_arm_better`: `cat 0.815 -> enc 0.684` (fixed by V8 `eqidx` 7->13 armor pass-throughs).
    - `any_cursed_worn`: `cat 0.928 -> enc 0.775` (fixed by explicit V8 flag).
    - `max_known_wand_charges_gt7`: `raw 0.719 -> rnn 0.541` (fixed by widening `spe` `[-7,7] -> [-7,15]`).
    - Confirmed `controls_ok=True` and `hidden_trap_ctrl_blind=True` (zero cheats/leaks).
