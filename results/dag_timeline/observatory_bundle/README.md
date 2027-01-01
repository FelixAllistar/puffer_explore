# Observatory Research Bundle (all envs)

Exported: `2027-01-01 22:37:38 UTC` · Runs: **3828** · Experiments: **93** · Reports: **65**

## Experiment DAG

```mermaid
flowchart LR
  nh_zero_rew_base["Zero-Reward Exploration Base (planned)"]
  nh_rnd0_off["RND 0 · Control (No RND) (planned)"]
  nh_rnd1_elu["RND 1 · Legacy ELU MLP (planned)"]
  nh_rnd2_puffernet["RND 2 · PufferNet Fast (planned)"]
  nh_rnd3_mingru["RND 3 · PufferNet MinGRU (planned)"]
  r1_1024_20b["r1_1024_20b (done)"]
  boss1_2b["boss1_2b (done)"]
  boss2_3b["boss2_3b (abandoned)"]
  boss1_ft1b_sweep["boss1_ft1b_sweep (done)"]
  f8_specialist["F8-Only Boss Specialist (500M) (done)"]
  boss1_magnet_graft["F8-Gated Forward Magnet Graft -> boss1 (1B) (done)"]
  boss1_f8_fwd_kl["School/F8-Gated Forward KL Unfreeze (750M-1B) (done)"]
  boss1_jsd_repulsor["Bounded JSD Self-Repulsor (1B) (done)"]
  f8_specialist_v2["F8 Specialist v2 Crisp Polish (500M, mirror=0) (done)"]
  w6_only_specialist["100% Wave-6-Only Specialist (250M, mirror=0) (done)"]
  f8spec_full_5050["Full-F8 50/50 (Arrivals+W6) Specialist (500M) (done)"]
  boss1_graft_indepH0["boss1_graft_indepH0 (done)"]
  boss1_global_jsd_qd_1b["boss1_global_jsd_qd_1b (done)"]
  boss1_graftH1_ppo_polish_2b["boss1_graftH1_ppo_polish_2b (done)"]
  r4_survival_2b_sweep["r4_survival_2b_sweep (done)"]
  phaseA_rescnn_early_graft["phaseA_rescnn_early_graft (abandoned)"]
  p3_f34_sibling_spec["p3_f34_sibling_spec (abandoned)"]
  p3_f67_sibling_spec["p3_f67_sibling_spec (abandoned)"]
  p3_f34_fwdkl_spec["p3_f34_fwdkl_spec (abandoned)"]
  fresh_mixer1024x4_30b_v1["fresh_mixer1024x4_30b_v1 (abandoned)"]
  early_proxy_2b_sweep["early_proxy_2b_sweep (done)"]
  fresh_early2b_t2_20b["fresh_early2b_t2_20b (abandoned)"]
  pilot12_mode4_t7["pilot12_mode4_t7 (done)"]
  fresh22b_v3_mode4_tankymage["fresh22b_v3_mode4_tankymage (abandoned)"]
  fresh22b_v4_mode2_buildmask["fresh22b_v4_mode2_buildmask (done)"]
  fresh22b_v4_mode2_buildmask_r2["fresh22b_v4_mode2_buildmask_r2 (done)"]
  v4_f8thaw_500m["v4_f8thaw_500m (done)"]
  v4_f8polish_2b["v4_f8polish_2b (done)"]
  v4_stage3_8k_gear_3b["v4_stage3_8k_gear_3b (done)"]
  v4_stage4a_thaw_300m["v4_stage4a_thaw_300m (done)"]
  v4_stage4b_polish_1p4b["v4_stage4b_polish_1p4b (done)"]
  s5_armA_ctrl["Stage 5 Arm A: Control (heal_waste=-0.50, pool=0.08, 1.25B) (abandoned)"]
  s5_armB_tail["Stage 5 Arm B: Universal Logit Tail (1e-6, D=16, 1.25B) (abandoned)"]
  s5_armC_opp["Stage 5 Arm C: Targeted Opportunity Loss (5e-5, 1.25B) (abandoned)"]
  s5_armD_both["Stage 5 Arm D: Combined Tail + Opportunity (1e-6 + 5e-5, 1.25B) (abandoned)"]
  s5_armE_tail1e5["Stage 5 Arm E: 10x Tail (1e-5, opp=0, 300M Gate) (abandoned)"]
  s5_armF_opp5e4["Stage 5 Arm F: 10x Opp (tail=0, opp=5e-4, 300M Gate) (done)"]
  s5_armG_both1e5["Stage 5 Arm G: 10x Combined (1e-5 + 5e-4, 300M Gate) (abandoned)"]
  s5_armH_aggr2e5["Stage 5 Arm H: 20x Aggressive (2e-5 + 1e-3, 300M Gate) (done)"]
  s5_armI_opp1e3_600m["Stage 5 Arm I: Pure Opp 1e-3 (tail=0, 600M) (done)"]
  s5_armJ_opp1p5e3_600m["Stage 5 Arm J: Pure Opp 1.5e-3 (tail=0, 600M) (done)"]
  s6_8knob_1b_sweep["Stage 6: Astra 8-Knob 1B Protein Sweep (from S4b, eval512) (done)"]
  pk1_ctrl_500m["Gen 1 OU 500M Baseline (ent=0.01 fixed) (done)"]
  pk1_high_ae1_500m["High Cosine-Annealed Entropy (0.08->0.004) (done)"]
  pk1_veps002_fixed_500m["Joseph verb_eps=0.02 (25->75%, ent=0.01 fixed) (done)"]
  pk1_r15_cool_ctrl_500m["Cooling-Only Control (ent=0.01->0.004, veps=0) (done)"]
  pk1_r15_veps002_ae1_500m["Fair Annealed verb_eps=0.02 (ent=0.01->0.004) (done)"]
  pk1_r15_combo_500m["Combo: High Annealed Ent (0.08->0.004) + verb_eps=0.02 (done)"]
  pk1_bplus_v3_500m_rr2["B+ v3 500M rr=2 async=1 pure self-play (1.7M SPS) (done)"]
  pk1_bplus_v3_500m_rr1["B+ v3 500M rr=1 async=1 pure self-play (2.9M SPS) (done)"]
  pk1_bplus_v3_1b_combo["B+ v3 1.0B rr=1 Combo (ent 0.08->0.004 + veps 0.02) (done)"]
  pk1_bplus_v3_2b_rr2_ae1["B+ v3 2.0B rr=2 AE1 (ent 0.08->0.004, 20m matched wall-clock vs HIGH_AE1) (done)"]
  pk1_bplus_v3_2b_rr2_combo["B+ v3 2.0B rr=2 Combo (ent 0.08->0.004 + veps 0.02) (done)"]
  pk1_bplus_500m_fkl005["pk1_bplus_500m_fkl005 (done)"]
  pk1_bplus_2b_fkl005["pk1_bplus_2b_fkl005 (done)"]
  cx_r20_f8_pilot["cx_r20_f8_pilot (done)"]
  cx_r21_scratch22b_fkl0025["cx_r21_scratch22b_fkl0025 (done)"]
  nh_r22_fkl0025["R22 NetHack Multi-Role 5B Global FKL (0.0025) (planned)"]
  nh_r22_ctrl["R22 NetHack Multi-Role 5B Control (FKL=0) (planned)"]
  nh_r22_score_fkl_sweep["R22 NetHack Multi-Role Score + FKL Sweep (2x5080) (abandoned)"]
  nh_r23_mastery_fkl_sweep["R23 NetHack Multi-Role Mastery v1 + FKL Sweep (2x5080) (done)"]
  nh_r24_mode2_mastery_fkl_sweep["R24 NetHack Mode 2 School (anneal->0) + Mastery + FKL Sweep (done)"]
  nh_r25_mode2_keyfix_sweep["R25 Mode 2 KeyFix (Branch-Aware 32 Stages + Readiness Gate + Period 512) (active)"]
  cx_r22_polish4b_from20b["R22 4B Cold Polish from R21 20.0B (Target 180+) (active)"]
  sl_design200["Confirmatory 200-run Strategy Lock Matrix (Presets 1-4) (done)"]
  sl_p4_ent500["Wide 500-run Protein Sweep: Entropy-Only PPO (Preset 4, 64 random) (done)"]
  sl_p4_bar500["Wide 500-run Protein Sweep: Barrier-Only PPO (Preset 4, ent=0, 64 random) (done)"]
  sl_bc0_ablation["Breadcrumbs=0 Paired Ablation (Presets 2-4, 75 runs) (done)"]
  r23_cx_hillclimb750m["r23 750M Hill-Climb Reward+FKL+Ent+LR Sweep (load_model_path=latest from r22 4.0B) (active)"]
  nh_r26_ready_soko_sweep["R26 Readiness-Gated Mastery + Mode 2 Sweep (V6-min) (done)"]
  nh_r27_ab_v7_m00["R27 A/B Control: V7-Lean + #37 hypers (masks 0/0) (done)"]
  nh_r27_ab_v7_m11["R27 A/B Treatment: V7-Lean + #37 hypers (masks 1/1) (done)"]
  nh_r28_v7_zt1_sweep["R28 V7-Lean + NH_ZT_MASK=1 Protein Sweep (2x 5080) (active)"]
  nmmo3_20b_cnn_bar003["NMMO3 20B CNN + Forward-KL Log-Barrier (RTX 4090) (active)"]
  nmmo3_4b_fix["NMMO3 4B CNN Fixed LR/GAE (abandoned)"]
  civ_1p5b["Blood Civ 1.5B (Neolithic Phase Transition) (done)"]
  r29_surv_2b10b["R29 2B-10B Survival/Armor/Branch-Fix Sweep (active)"]
  r29_gp_guided_1["R29 GP-Guided #1 (2B, pred=19.13, ac=.34, desc=.65, surv=.60, fkl=.00236) (active)"]
  r29_gp_guided_2["R29 GP-Guided #2 (2B, pred=18.03, ac=.50, dpen=-1.20, surv=.60, rr=1.54) (active)"]
  r30_g1_8b["R30 GPU0: Pure r29_gp_guided_1 scaled to 8B (zero BYOL) (active)"]
  r31_v8_blindness["R31 V8 Encoder: Fix Blindness (Traps, Raw+Item Weights, Slots, Intrinsics, Hazards, Armor) (active)"]
  r31_v8_8b["R31 GPU0: V8 Blindness Fixes 8B (Pure Barrier, Zero BYOL) (abandoned)"]
  r31_v8_byol_8b["R31 GPU1: V8 Blindness Fixes + Head-Gated BYOL-Repr 8B (coef=0.05) (abandoned)"]
  r32_v8_8b["NetHack V8.1 Pure 8B (GPU 0) (done)"]
  r32_v8_byol_8b["NetHack V8.1 + BYOL-Repr 0.05 8B (GPU 1) (done)"]
  r33_v9_byol_8b["V9 Mines/Soko/Branch Progress + TOKT dir8 + TAKEOFF/Pray + BYOL 0.15 (100M warmup) (planned)"]
  r33_v9_pure_8b["V9 Pure Control (byol=0.0, 8B A/B vs r33_v9_byol_8b) (abandoned)"]
  r34_v9_ft_3b["V9 Fine-Tune 3B Polish from r32 8B (Mast 22.51) (done)"]
  nh_zero_rew_base -->|"train.rnd=0"| nh_rnd0_off
  nh_zero_rew_base -->|"train.rnd=1, train.rnd_arch=0"| nh_rnd1_elu
  nh_zero_rew_base -->|"train.rnd=1, train.rnd_arch=1"| nh_rnd2_puffernet
  nh_zero_rew_base -->|"train.rnd=1, train.rnd_arch=2"| nh_rnd3_mingru
  r1_1024_20b --> boss1_2b
  boss1_2b --> boss2_3b
  boss1_2b --> boss1_ft1b_sweep
  boss1_2b --> f8_specialist
  f8_specialist --> boss1_magnet_graft
  boss1_2b --> boss1_f8_fwd_kl
  boss1_2b --> boss1_jsd_repulsor
  f8_specialist --> f8_specialist_v2
  f8_specialist --> w6_only_specialist
  w6_only_specialist --> f8spec_full_5050
  f8spec_full_5050 --> boss1_graft_indepH0
  boss1_2b --> boss1_global_jsd_qd_1b
  boss1_magnet_graft --> boss1_graftH1_ppo_polish_2b
  boss1_graftH1_ppo_polish_2b --> r4_survival_2b_sweep
  r4_survival_2b_sweep --> phaseA_rescnn_early_graft
  r4_survival_2b_sweep --> p3_f34_sibling_spec
  r4_survival_2b_sweep --> p3_f67_sibling_spec
  r4_survival_2b_sweep --> p3_f34_fwdkl_spec
  early_proxy_2b_sweep --> fresh_early2b_t2_20b
  r4_survival_2b_sweep --> pilot12_mode4_t7
  r1_1024_20b --> fresh22b_v3_mode4_tankymage
  r1_1024_20b --> fresh22b_v4_mode2_buildmask
  fresh22b_v4_mode2_buildmask --> fresh22b_v4_mode2_buildmask_r2
  fresh22b_v4_mode2_buildmask_r2 --> v4_f8thaw_500m
  v4_f8thaw_500m --> v4_f8polish_2b
  v4_f8polish_2b --> v4_stage3_8k_gear_3b
  v4_stage3_8k_gear_3b --> v4_stage4a_thaw_300m
  v4_stage4a_thaw_300m --> v4_stage4b_polish_1p4b
  v4_stage4b_polish_1p4b -->|"logit_tail_coef=0.0, opp_loss_coef=0.0, potion_heal_waste_penalty=0.50, pool_share=0.08, lr=4e-5"| s5_armA_ctrl
  v4_stage4b_polish_1p4b -->|"logit_tail_coef=1e-6, opp_loss_coef=0.0, potion_heal_waste_penalty=0.50, pool_share=0.08, lr=4e-5"| s5_armB_tail
  v4_stage4b_polish_1p4b -->|"logit_tail_coef=0.0, opp_loss_coef=5e-5, potion_heal_waste_penalty=0.50, pool_share=0.08, lr=4e-5"| s5_armC_opp
  v4_stage4b_polish_1p4b -->|"logit_tail_coef=1e-6, opp_loss_coef=5e-5, potion_heal_waste_penalty=0.50, pool_share=0.08, lr=4e-5"| s5_armD_both
  v4_stage4b_polish_1p4b -->|"logit_tail_coef=1e-5, opp_loss_coef=0.0, stable_fraction=0.60"| s5_armE_tail1e5
  v4_stage4b_polish_1p4b -->|"logit_tail_coef=0.0, opp_loss_coef=5e-4, stable_fraction=0.60"| s5_armF_opp5e4
  v4_stage4b_polish_1p4b -->|"logit_tail_coef=1e-5, opp_loss_coef=5e-4, stable_fraction=0.60"| s5_armG_both1e5
  v4_stage4b_polish_1p4b -->|"logit_tail_coef=2e-5, opp_loss_coef=1e-3, stable_fraction=0.60"| s5_armH_aggr2e5
  v4_stage4b_polish_1p4b -->|"logit_tail_coef=0.0, opp_loss_coef=1e-3, stable_fraction=0.60"| s5_armI_opp1e3_600m
  v4_stage4b_polish_1p4b -->|"logit_tail_coef=0.0, opp_loss_coef=1.5e-3, stable_fraction=0.60"| s5_armJ_opp1p5e3_600m
  v4_stage4b_polish_1p4b -->|"eval_episodes=512, validation_offset=200000, knobs=8, tail=0, opp=0"| s6_8knob_1b_sweep
  pk1_ctrl_500m -->|"train.ent_coef=0.08, train.anneal_ent_coef=1, train.min_ent_coef_ratio=0.05"| pk1_high_ae1_500m
  pk1_ctrl_500m -->|"train.verb_eps=0.02, train.verb_eps_anneal_start=0.25, train.verb_eps_anneal_end=0.75"| pk1_veps002_fixed_500m
  pk1_ctrl_500m -->|"train.ent_coef=0.01, train.anneal_ent_coef=1, train.min_ent_coef_ratio=0.40"| pk1_r15_cool_ctrl_500m
  pk1_r15_cool_ctrl_500m -->|"train.verb_eps=0.02, train.verb_eps_anneal_start=0.25, train.verb_eps_anneal_end=0.75"| pk1_r15_veps002_ae1_500m
  pk1_high_ae1_500m -->|"train.verb_eps=0.02, train.verb_eps_anneal_start=0.25, train.verb_eps_anneal_end=0.75"| pk1_r15_combo_500m
  pk1_high_ae1_500m -->|"policy.pokemon_arch=bplus_v3, base.async=1, env.expert_fraction=0, train.replay_ratio=2"| pk1_bplus_v3_500m_rr2
  pk1_bplus_v3_500m_rr2 -->|"train.replay_ratio=1"| pk1_bplus_v3_500m_rr1
  pk1_bplus_v3_500m_rr1 -->|"train.verb_eps=0.02, train.total_timesteps=1000341504"| pk1_bplus_v3_1b_combo
  pk1_bplus_v3_500m_rr2 -->|"train.total_timesteps=2000683008, base.checkpoint_interval=954"| pk1_bplus_v3_2b_rr2_ae1
  pk1_bplus_v3_2b_rr2_ae1 -->|"train.verb_eps=0.02"| pk1_bplus_v3_2b_rr2_combo
  pk1_bplus_500m_fkl005 --> pk1_bplus_2b_fkl005
  cx_r20_f8_pilot --> cx_r21_scratch22b_fkl0025
  nh_r23_mastery_fkl_sweep -->|"env.pool=1, env.pool_share=0.08..0.35, env.pool_max_steps=8192, env.pool_anneal_start=0.65, env.pool_anneal_end=0.95"| nh_r24_mode2_mastery_fkl_sweep
  nh_r24_mode2_mastery_fkl_sweep -->|"env.pool_period=512, train.ent_coef=0.0001..0.003, train.gamma=0.990..0.9995, train.uniform_kl_coef=0.0003..0.006"| nh_r25_mode2_keyfix_sweep
  cx_r21_scratch22b_fkl0025 -->|"env.pool=0, env.reset_pool_size=32768, train.learning_rate=6e-5, train.ent_coef=4.5e-4, train.fwd_kl_coef=1e-4, env.death_penalty=0.85, env.potion_poison_penalty=2.0, env.potion_heal_waste_penalty=0.35, env.diamond_armour_reward=1.0, env.eat_plant_reward=0.50"| cx_r22_polish4b_from20b
  sl_design200 -->|"train.uniform_kl_coef=0, sweep.num_random_samples=64"| sl_p4_ent500
  sl_design200 -->|"train.ent_coef=0, sweep.num_random_samples=64"| sl_p4_bar500
  sl_design200 -->|"env.breadcrumbs=0"| sl_bc0_ablation
  nh_r25_mode2_keyfix_sweep --> nh_r26_ready_soko_sweep
  nh_r26_ready_soko_sweep -->|"encoder=V7-Lean, env.mask_search20=0, env.mask_run=0, train.rnd=0"| nh_r27_ab_v7_m00
  nh_r27_ab_v7_m00 -->|"env.mask_search20=1, env.mask_run=1"| nh_r27_ab_v7_m11
  nh_r27_ab_v7_m00 -->|"encoder=V7-Lean, NH_ZT_MASK=1, env.mask_run=0, env.mask_search20=0, train.rnd=0"| nh_r28_v7_zt1_sweep
  r29_surv_2b10b --> r29_gp_guided_1
  r29_surv_2b10b --> r29_gp_guided_2
  r29_gp_guided_1 -->|"train.total_timesteps=8000000000, base.checkpoint_interval=1000"| r30_g1_8b
  r30_g1_8b -->|"obs.raw_weight=1, obs.pct_weight=1, obs.item_weights=1, obs.inv_slots_count=1, obs.trap_fixes=1, obs.utrap=1, obs.known_props_32=1, obs.mon_haz_full=1"| r31_v8_blindness
  r31_v8_blindness -->|"train.byol_coef=0.0, train.total_timesteps=8000000000"| r31_v8_8b
  r31_v8_blindness -->|"train.byol_coef=0.05, train.byol_lr=0.0003, train.byol_ema_tau=0.999, train.total_timesteps=8000000000"| r31_v8_byol_8b
  r31_v8_blindness -->|"byol_coef=0.0"| r32_v8_8b
  r31_v8_blindness -->|"byol_coef=0.05"| r32_v8_byol_8b
  r32_v8_byol_8b -->|"train.byol_coef=0.15, train.byol_warmup_steps=100000000, v9.mines_soko_progress=1, v9.tokt_dir8=1, v9.takeoff_layering=1, v9.turns_since_pray=1"| r33_v9_byol_8b
  r33_v9_byol_8b -->|"train.byol_coef=0.0, train.byol_warmup_steps=0"| r33_v9_pure_8b
  r32_v8_byol_8b -->|"init=r32_8b_v9init, v9.getpos_fix=1, train.lr=1.8e-4, train.clip_coef=0.15, train.uniform_kl_coef=0.001, train.byol_coef=0.15, train.byol_warmup_steps=150M, env.pool_share=0.23"| r34_v9_ft_3b
```

## Top Runs

| Run ID | Env | Status | Score | Steps | Uptime (s) |
|---|---|---|---:|---:|---:|
| `r32_v8_byol_8b` | nethack | done | 11915.35 | 7999848448 | 44106 |
| `r34_v9_ft_3b` | nethack | done | 10748.88 | 2999975936 | 8825 |
| `r29_gp_guided_1` | nethack | done | 8137.28 | 1999896576 | 10481 |
| `r32_v8_8b` | nethack | running | 8089.61 | 5963513856 | 30626 |
| `sweep_1798741309569_0002` | nethack | done | 6698.09 | 2389180416 | 13512 |
| `sweep_1798570952098_0000` | nethack | done | 6338.49 | 499908608 | 2745 |
| `sweep_1798754834685_0005` | nethack | done | 6272.83 | 2080374784 | 11219 |
| `sweep_1798730687900_0000` | nethack | done | 5590.10 | 1999896576 | 10610 |
| `r33_v9_byol_8b` | nethack | running | 5528.78 | 2396520448 | 13532 |
| `sweep_1798575540609_0000` | nethack | done | 5522.20 | 499908608 | 3229 |
| `oc_g2048_s7003_bar010_c0` | g2048 | done | 5242.18 | 339476480 | 306 |
| `oc_g2048_s7001_bar003_c0` | g2048 | done | 5128.06 | 339476480 | 304 |
| `oc_g2048_s7003_bar003_c0` | g2048 | done | 4762.95 | 339476480 | 306 |
| `sweep_1798620050941_0031` | nethack | done | 4697.64 | 634912768 | 3736 |
| `oc_g2048_s7001_bar010_c0` | g2048 | done | 4609.62 | 339476480 | 306 |
| `oc_g2048_s7002_bar003_c0` | g2048 | done | 4386.01 | 339476480 | 306 |
| `sweep_1798603430830_0017` | nethack | done | 4296.60 | 491782144 | 3237 |
| `r29_gp_guided_2` | nethack | done | 4277.43 | 1999896576 | 11218 |
| `sweep_1798589569763_0002` | nethack | done | 4191.17 | 314310656 | 2433 |
| `oc_g2048_s7002_bar010_c0` | g2048 | done | 4129.25 | 339476480 | 306 |

