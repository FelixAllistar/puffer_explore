# Experiment DAG Timeline, Verbatim Notes & Citations

Extracted directly from Observatory's live Experiment DAG (`observatory_bundle/experiments.json`, 93 nodes, 3,828+ logged runs) and paired with the unmodified raw autopsy logs in `raw_autopsies/` and `observatory_bundle/reports/`.

## Act 1 — The Frozen Boss Wall on Craftax (Wave 6 Iceball = 0.00%, logit -60)

### `r1_1024_20b` — r1_1024_20b
- **Env:** `craftax` | **Status:** `done` | **Parent:** `(root)`
- **Hypothesis:** 1024x4 spatial_mixer fresh 20B scratch (clean base rewards, zero RND, F8 fix)
- **Recorded Result:** 154.75 N=512 pool, F8=30.86%, 4/512 necro kills

### `boss1_2b` — boss1_2b
- **Env:** `craftax` | **Status:** `done` | **Parent:** `r1_1024_20b`
- **Hypothesis:** +2B boss finisher (gam=0.99982, lam=0.90, arm=4.5, hlt=0.28, boss=5.0)
- **Recorded Result:** 166.21 NEW RECORD (73.54%), F8=40.82% (209/512), stuck Wave 6 (172->2, 0% F8 ice)
- **Raw Log / Report:** [`raw_autopsies/craftax_boss1_2b_true_unseen512.txt`](raw_autopsies/craftax_boss1_2b_true_unseen512.txt)

## Act 2 — Failed Repulsor vs First Forward-KL Thaw & Wave-6 Specialist

### `boss1_jsd_repulsor` — Bounded JSD Self-Repulsor (1B)
- **Env:** `craftax` | **Status:** `done` | **Parent:** `boss1_2b`
- **Hypothesis:** Bounded -beta*JS(p, q_boss1) (tau=0, F8-gated) safely pushes policy away from saturated boss1 habits without blowing up; test what behaviors emerge in autopsy
- **Recorded Result:** 1.0B done (true unseen N=512): score=154.61 (0.684), F8=32.6% (167/512), Wave-6 Ice=0.04%, only 2/117 (1.7%) W6 clears & 2/512 (0.39%) Necro kills. Confirmed JSD pushes p to a different sharp corner (ent 0.09->0.019) without thawing dead -60 Iceball.
- **DAG Note:** Launched on 67733679 GPU 1 (derived from boss1): Bounded -0.05*JS(p, q_boss1) on F8 transitions (magnet_mode=1, magnet_gate=1, tau=0), 1.0B
- **DAG Note:** Relaunched on GPU 1 with minibatch_size=32768 (65536 OOMed at 16.15GB on 16.3GB 5070 Ti)
- **Raw Log / Report:** [`raw_autopsies/craftax_jsd005_1b_unseen512.txt`](raw_autopsies/craftax_jsd005_1b_unseen512.txt)

### `boss1_global_jsd_qd_1b` — boss1_global_jsd_qd_1b
- **Env:** `craftax` | **Status:** `done` | **Parent:** `boss1_2b`
- **Hypothesis:** Full-game Quality Diversity test (1.0B, magnet_mode=1, magnet_gate=0, pulsed JSD + moderate ent floor): test whether global bounded JSD repulsion produces a genuinely distinct full-game Craftax strategy across F0-F8
- **Recorded Result:** 1.0B DONE (true unseen N=512): 500M=153.95 (F8=28.1%, 9252 F8 steps, 3/512 necro), 750M=153.24 (F8=33.2%, F7->F8=76.2%, 42 F7 deaths), 1.0B=162.76 (F6=71.9% beat boss1!, F8=36.1%, F7->F8=73.1%, only 20 F5 deaths, 0/512 necro, W6 Ice=0.01%).
- **Raw Log / Report:** [`raw_autopsies/craftax_global_jsd_qd_1b_unseen512.txt`](raw_autopsies/craftax_global_jsd_qd_1b_unseen512.txt)

### `boss1_f8_fwd_kl` — School/F8-Gated Forward KL Unfreeze (750M-1B)
- **Env:** `craftax` | **Status:** `done` | **Parent:** `boss1_2b`
- **Hypothesis:** Direct masked uniform forward KL gated on stuck F8 practice transitions revives dead Iceball logit with zero extra network
- **Recorded Result:** 1.0B done: N=512 score=161.62 (0.715), line8_fail dropped 0.994->0.985, thawed Wave-6 Iceball 0.00%->4.70%@500M / 2.51%@1B + Pot 0.31%->1.00%, 0/200 unmirrored W6 clears (W6 only 1.9% of F8 steps)
- **DAG Note:** Launched on 67733679 GPU 1: exact Boss1 PPO/shaping + reward_clip=0, fwd_kl_coef=0.008->0 on School F8-stuck practice (fwd_kl_gate=2, line_n>=16 atomic stuck_mask)

### `f8_specialist` — F8-Only Boss Specialist (500M)
- **Env:** `craftax` | **Status:** `done` | **Parent:** `boss1_2b`
- **Hypothesis:** 100% Floor-8 spawns (70% arrivals, 25% Wave-6 stalls, 5% Wave-7) + masked uniform forward KL cracks Wave 6-8 to >=60-80% conditional F8 wins
- **Recorded Result:** Thawed Wave-6 Iceball 0.00%->8.66% (fwd_kl 55->3.5), but too hot (ent=1.16) + mirror_worlds=0.5 rewarded Fireball on 50% W6 -> 0/200 unmirrored wins (148/200 W6, 23 steps/W6). Ready for crisp v2 polish!
- **DAG Note:** Launched on 67733679 GPU 0: 901-state bank (788 arr, 105 W6 stalls, 8 W7), fwd_kl=0.01->0, exact Boss1 PPO/shaping, reward_clip=0

### `f8_specialist_v2` — F8 Specialist v2 Crisp Polish (500M, mirror=0)
- **Env:** `craftax` | **Status:** `done` | **Parent:** `f8_specialist`
- **Hypothesis:** Start from f8_specialist_500m (8.66% W6 Iceball ALREADY unfrozen) with fwd_kl=0, cool ent=5e-4, mirror_worlds=0.0 -> drops ent 1.16->0.15 and drives conditional F8 wins to 60-80%+
- **Recorded Result:** 500M done (mirror=0, fwd_kl=0): Wave-6 Iceball decayed 8.66%->4.01% vs Fire=24.44%, 0/200 W6 clears. ROOT CAUSE FOUND: 97.4% of F8 steps (205k/211k) were Waves 0-5 (Fireball optimal) and only 2.6% (5.4k) were Wave 6 (31.8 steps/visit)!
- **DAG Note:** Launched on 67733679 GPU 0 (derived from f8_specialist_500m): mirror_worlds=0.0, fwd_kl=0.0, cool ent=5e-4, boss_progress_reward=10.0, lr=8e-5

### `w6_only_specialist` — 100% Wave-6-Only Specialist (250M, mirror=0)
- **Env:** `craftax` | **Status:** `done` | **Parent:** `f8_specialist`
- **Hypothesis:** 100% Wave-6 spawns (banks/w6_stalls_only.cxpb, 40x W6 density, zero W0-W5 Fireball distraction) + grave_kill=3.0 + boss=15.0 cracks Wave 6->7->8 to 60%+ wins in 9 minutes
- **Recorded Result:** BREAKTHROUGH! 250M 100% W6-only (9m, bash.025): 74.6% W6 clears & 56.3% Necromancer wins on W6 bank; on 200 brand-new unseen F8 arrivals hit 15/63 (23.8%) W6 clears & 10/200 (5.0%) Necro kills with TRUE elemental switching (W6 Ice=1.10% -> W7 Fire=8.70%/Ice=0.03%!). Only 63/200 reached W6 due to W0-W5 forgetting -> next: 50/50 arrival+W6 polish!

### `f8spec_full_5050` — Full-F8 50/50 (Arrivals+W6) Specialist (500M)
- **Env:** `craftax` | **Status:** `done` | **Parent:** `w6_only_specialist`
- **Hypothesis:** Start from w6only (56% W6 wins + true W6 Ice/W7 Fire switching) on 50% F8 arrivals + 50% W6 stalls (mirror=0, fwd_kl=0, ent=5e-4) -> recovers W0-W5 reach to 80%+ while keeping 55-75% W6->8 wins = 50-65%+ full unseen F8 specialist ready to Magnet-graft into boss1!
- **Recorded Result:** HUGE BREAKTHROUGH (500M, 18m, $0.05): 95/200 (47.5%) Necromancer kills & 133/200 (66.5%) Wave-7 reach on 200 brand-new unseen full F8 arrivals! 159/200 W0-5 -> 133/159 (83.6%) W6 clear (Ice=9.12% vs Fire=0.43%, 21x!) -> 95/133 (71.4%) W7->Necro (Fire=8.68% vs Ice=0.64%, 13.6x!). W6 bank: 123/200 (61.5%) wins, 156/200 (78.0%) W6 clears.
- **Raw Log / Report:** [`raw_autopsies/craftax_f8spec_full_5050_500m_unseen200.txt`](raw_autopsies/craftax_f8spec_full_5050_500m_unseen200.txt)

## Act 3 — Magnetic Surgery (Forward Magnet KL Grafting & Independent Hidden A/B)

### `boss1_magnet_graft` — F8-Gated Forward Magnet Graft -> boss1 (1B)
- **Env:** `craftax` | **Status:** `done` | **Parent:** `f8_specialist`
- **Hypothesis:** Graft 47.5%-unseen-win F8 specialist into boss1_2b via strictly F8-gated Forward Magnet KL (tau=0, mirror=0, practice_share=0.10 on f8_5050); A/B test magnet_independent_hidden=1 vs 0 at minibatch_size=32768
- **Recorded Result:** 1.0B done (true unseen N=512): score=158.44 (0.701, max 226.0!), F8=30.9% (158/512, recovered +4.3% from 500M), F7->F8=66.4% (+7.8% from 500M), W6 Ice=7.88% vs Fire=1.77% (69.7% W6 clear), W7 Fire=8.76% vs Ice=0.63% (59.0% W7->Necro), 49/512 (9.57%) unseen full-game Necro kills, school_line8_fail=0.772 (down from 0.994!). Grafted skill stayed permanently locked after magnet annealed to 0!
- **Raw Log / Report:** [`raw_autopsies/craftax_graft_indepH1_1b_unseen512.txt`](raw_autopsies/craftax_graft_indepH1_1b_unseen512.txt)

### `boss1_graft_indepH0` — boss1_graft_indepH0
- **Env:** `craftax` | **Status:** `done` | **Parent:** `f8spec_full_5050`
- **Hypothesis:** A/B Arm 2 (identical to boss1_graft_indepH1_mb32k_1b except magnet_independent_hidden=0): tests whether sharing boss1's MinGRU hidden state hurts vs helps frozen F8 specialist grafting
- **Recorded Result:** 1.0B A/B DONE (true unseen N=512): H0 score=152.78 (0.676), F8=27.0% (138/512), 40/512 (7.81%) Necro kills, 5668 F8 steps, 9848 MiB VRAM vs H1 score=158.44 (+5.66!), F8=30.9%, 49/512 (9.57%) Necro kills, 1691 F8 steps, 7042 MiB (-2.8GB!). DECISIVE WIN FOR magnet_independent_hidden=1!
- **Raw Log / Report:** [`raw_autopsies/craftax_graft_indepH0_1b_unseen512.txt`](raw_autopsies/craftax_graft_indepH0_1b_unseen512.txt)

### `boss1_graftH1_ppo_polish_2b` — boss1_graftH1_ppo_polish_2b
- **Env:** `craftax` | **Status:** `done` | **Parent:** `boss1_magnet_graft`
- **Hypothesis:** Pure PPO + School polish (2.0B, magnet=0, practice_share=0, pool_share=0.22, mirror=0) from F8-unlocked graft_indepH1@1B: recover 40-50%+ F8 reach while keeping 35-50% F8->Necro conversion -> SOTA (>180.8)
- **Recorded Result:** 2.0B DONE (true unseen N=512): score=161.10 (live eval 165.75!, p50=175, p95=220, max=225), F8=32.6% (167/512, 0 trunc!), W6 Ice=8.49% vs Fire=1.06% (74.8% W6 clear!), W7 Fire=9.48% vs Ice=0.39% (24.3x!, 65.5% W7->Necro!), NEW ALL-TIME RECORD 72/512 (14.06%) UNSEEN NECROMANCER KILLS (43.1% F8->Necro!). Only bottleneck left: F0-F4 early deaths (26.4%) + F7->F8 (65.7% with mirror=0 vs 77.5% with mirror=0.5).
- **DAG Note:** @500M true unseen N=512: score jumped 158.44->162.32 (p50=178.5, p95=221.4, max=226.0!), F7=52.2% (RECORD!), F8=33.8%, W6 Ice=8.59% vs Fire=1.09%, W7 Fire=9.25% vs Ice=0.53%, 67/512 (13.09%) UNSEEN NECRO KILLS (RECORD, 38.7% F8->Necro, 67.7% W7->Necro!).
- **Raw Log / Report:** [`raw_autopsies/craftax_graftH1_ppo_polish_2b_unseen512.txt`](raw_autopsies/craftax_graftH1_ppo_polish_2b_unseen512.txt)

## Act 4 — Post-Hoc Thaws & Struggling Against Dead Logits (max|z| = 550)

### `fresh22b_v4_mode2_buildmask_r2` — fresh22b_v4_mode2_buildmask_r2
- **Env:** `craftax` | **Status:** `done` | **Parent:** `fresh22b_v4_mode2_buildmask`
- **Hypothesis:** Seamless resume from 2.0B optimizer state (epoch 3816, build_explore cosine 0->8B matching global 2B->10B) on 90d Japan RTX 5080 (68162205).
- **Recorded Result:** 22B scratch: 161.29 unseen (p50=188, p75=204, F7=57.0%, F8=46.7%, W7=34.8%!), d/s/i=4/2/4 @ F8, blk2+ sleep 92-99%. 0% Necro solely because F8 Fireball=0.00% (152 Frost Troll deaths on W7).
- **DAG Note:** 3.0B PASS: score=98.0 (peak 105.1; #0001=99.1), f_score=96.9 (peak 109.8), iron_pick=79.2%, F3=66.3%, F4=48.8%, F5=26.9%, F6=7.1%, ench_ach=21.0%, ench_pc=0.311, ench_both=3.3% (peak 9.1%), vloss=0.513, ent=0.191, SPS=385K.
- **DAG Note:** 6.0B mid-anneal: score=124.9 (peak 137.8; #0001=124.4), f_score=123.2 (peak 141.7), F5=50.6%, F6=40.5%, F7=10.4% (#0001=7%), F8=0.6% (#0001=0%), ench_pc=0.380 (peak 0.604), ench_both=3.2%, dgn_slp_die=17.7%, f3/f4_int2=0% (forced=20.1%), vloss=0.705, ent=0.132, SPS=382K.
- **DAG Note:** 8.27B: FIRST NECRO WINS! score=136.2 (peak 150.2, forced peak 207.0; #0001=132.8), F6=52.1%, F7=25.1% (#0001=17%), F8=7.4% (#0001=3%), necro_win=0.1% (peak 1.3%), ench_pc=0.414, dgn_slp_die=15.2%, forced=4.4%, vloss=0.789, ent=0.102 (watch), SPS=383K.
- **DAG Note:** 9.80B: score=141.5 (peak 154.4; #0001=137.3), F6=55.4%, F7=32.8% (#0001=23%), F8=16.0% (peak 30.0%; #0001=9%), necro_win=0.1% (peak 2.2%), ench_pc=0.383, dgn_slp_die=13.8%, f6_ice=5.1%, f7_fire=6.4%, forced=0.0%, vloss=0.897, ent=0.096 (stabilized from 0.094), kl=0.018, clipfrac=0.053.
- **DAG Note:** 11.09B: score=146.7 (peak 161.3; #0001=140.9, +5.8!), F7=39.6% (#0001=27%), F8=23.7% (peak 34.6%; #0001=13%), prac_boss_prog=2.35 (up from 1.70), prac_reach_w7=20.3% (peak 41.7%), prac_f8_kills=10.9, necro_win=0.1%, dgn_slp_die=14.1%, vloss=0.954 (flat), ent=0.097, kl=0.016.
- **DAG Note:** 11.95B: score=147.9 (peak 170.3; #0001=144.0), F7=41.6% (#0001=31%), F8=26.2% (peak 39.8%; #0001=17%), prac_boss_prog=2.65 (peak 4.76), prac_reach_w7=23.7% (peak 48.1%), prac_win=3.5% (peak 14.8%), prac_f8_kills=11.5, necro_win=0.2% (peak 2.5%), ench_pc=0.396 (peak 0.650), dgn_slp_die=13.3% (new low), kl=0.014, clipfrac=0.048, ent=0.095.
- **DAG Note:** 16.90B NEW SCRATCH RECORD: score=156.6 (peak 171.7; ALREADY beat #0001 20B final 154.9!), F7=51.5% (#0001 20B=42%), F8=39.8% (peak 56.4%; ALREADY beat T7 35.2% & #0001 20B 29%!), prac_reach_w7=42.4%, prac_win=5.9% (peak 33.3%), necro_win=0.3%, slp_die=19.8% (dgn 12.5%), vloss=1.031, ent=0.088, kl=0.006.
- **Raw Log / Report:** [`raw_autopsies/craftax_v4_r2_22b_unseen512.txt`](raw_autopsies/craftax_v4_r2_22b_unseen512.txt)

### `v4_f8thaw_500m` — v4_f8thaw_500m
- **Env:** `craftax` | **Status:** `done` | **Parent:** `fresh22b_v4_mode2_buildmask_r2`
- **Hypothesis:** Unfreeze ossified F8 CAST_FIREBALL (0.00% -> 5%+) via F8-only fwd_kl=0.008->0 (gate=1), gae=0.92, graveyard_kill_bonus=1.5, armour=4.5 from 46.7% F8 / 4-2-4 INT4 base.
- **Recorded Result:** Unseen-512 eval: 160.49 (+2.20 vs v4_r2 158.29); necro_win 2.3% (was 0%); f8_fire_rate thawed 0->0.8% train / 0.3% eval; F8 reach 50.1%; loss/fwd_kl 14.8->5.77

### `v4_f8polish_2b` — v4_f8polish_2b
- **Env:** `craftax` | **Status:** `done` | **Parent:** `v4_f8thaw_500m`
- **Hypothesis:** 2B clean PPO polish (fwd_kl=0, lr=3.5e-5, pool_share=0.05) converting 46.7%+ F8 reach & thawed F8 Fireball into 30-40%+ Necromancer wins and 175-182+ unseen score.
- **Recorded Result:** NEW ALL-TIME RECORD! Built-in unseen-512: 172.04; Autopsy unseen-512: 169.70 (p50=197, p90=217, max=226, F8=52.5%, Necro=30.9%, F8->win=58.7%, F8 fire=3.13%); Seen-512: 170.95 (p50=198, F8=54.1%, Necro=29.3%)
- **Raw Log / Report:** [`raw_autopsies/craftax_v4_f8polish_2b_unseen512.txt`](raw_autopsies/craftax_v4_f8polish_2b_unseen512.txt)

### `v4_stage3_8k_gear_3b` — v4_stage3_8k_gear_3b
- **Env:** `craftax` | **Status:** `done` | **Parent:** `v4_f8polish_2b`
- **Hypothesis:** 8K worlds + diamond_armour_reward=8.5 + stronger enchant/geo/potion/sleep shaping + trimmed clear/boss bloat + Mode2 pool_share=0.15 (3B) pushes past 180.8 SOTA via Diamond Armour (10->50%+), Enchant Armour (37->65%+), and lower F0-F4/F6-F8 deaths
- **Recorded Result:** Built-in unseen-512: 174.17; Autopsy N=1024 unseen: 169.08 (p50=195, F8=49.9%, Necro=30.0%, F8->win=60.3%, IronPk=78.2%, DiaArm=15.2%, EnchArm=41.4%); N=1024 seen: 170.46 (p50=201!, p90=219, F8=54.5%, Necro=35.1%, F8->win=64.9%, F7->F8=86.2%)

### `v4_stage4a_thaw_300m` — v4_stage4a_thaw_300m
- **Env:** `craftax` | **Status:** `done` | **Parent:** `v4_stage3_8k_gear_3b`
- **Hypothesis:** 300M surgical gate=8 thaw (hurt F6-F8 potions + tired exposed F1/3/4 stone + at-table dia>=3) with blk2 sleep_exposure=0.35, potion_heal=4, dia_arm=12
- **Recorded Result:** Built-in unseen-64: 176.11; fwd_kl 5.26->3.07; worst_legal_gap -357->-308; f68_pot 0.0002->0.0004; sleep_safe_f1/f3/f4 0->0.003; f8_fire held 0.026

### `v4_stage4b_polish_1p4b` — v4_stage4b_polish_1p4b
- **Env:** `craftax` | **Status:** `done` | **Parent:** `v4_stage4a_thaw_300m`
- **Hypothesis:** 1.4B clean PPO polish (8K worlds, Mode2=0.18) cementing F1/3/4 blk3+ shelters, F6-F8 combat heal potions, and Diamond Armour toward 180.8+ SOTA
- **Recorded Result:** TRUE 1-ep/world N=1024 unseen: 172.35 (NEW RECORD! p50=200, Necro=36.4%, F8=53.7%, F8->win=68.3%, DiaArm=16.3%, IronPk=79.9%, EnchArm=42.4%); TRUE N=1024 seen: 167.10 (Necro=30.8%, DiaArm=17.2%); Combined N=2048: 169.72, Necro=33.6% (+1.6pp vs S3), DiaArm=16.8% (+3.4pp)
- **Raw Log / Report:** [`raw_autopsies/craftax_s4b_true_unseen1024.txt`](raw_autopsies/craftax_s4b_true_unseen1024.txt)

### `s5_armA_ctrl` — Stage 5 Arm A: Control (heal_waste=-0.50, pool=0.08, 1.25B)
- **Env:** `craftax` | **Status:** `abandoned` | **Parent:** `v4_stage4b_polish_1p4b`
- **Hypothesis:** Astra 4-Arm Control (1.25B from S4b) | tail=0, opp=0, heal_waste=-0.50, pool=0.08, lr=4e-5 | Target: score>=175, F8>=58%, Necro>=37%, waste<=55%, blk3+>=20%
- **Recorded Result:** Killed at ~1.0B (Astra agreed): dead-flat across all 4 arms (score 168.9-169.9, necro 34.3-35.1%, heal_waste 82-83%, sleep_safe 0.3-0.6%, loss/opp flat ~19). Launching E-H 10x-20x.

### `s5_armF_opp5e4` — Stage 5 Arm F: 10x Opp (tail=0, opp=5e-4, 300M Gate)
- **Env:** `craftax` | **Status:** `done` | **Parent:** `v4_stage4b_polish_1p4b`
- **Hypothesis:** Astra 10x-20x Sweep Arm F (from S4b, 300M hard gate) | tail=0, opp=5e-4, stable=60% | Gate @300M: >=25% drop in opp/nll_* or >=3x opp_sel_* with necro preserved
- **Recorded Result:** TRUE N=2048: 167.02 (seen 170.39, unseen 163.65) | Necro 31.3% (F8 49.4%, F8->Win 63.5%) | F5 73.1% | DiaArm 16.3%, EnchArm 42.1% | SlpF3/4=0/2048 | HealWaste 80.4% (1436/1786) | F3/4 blk3+=0.6/1.2% | pstone F3/4=0.58/1.06
- **Raw Log / Report:** [`raw_autopsies/craftax_s5_armF_opp5e4_unseen1024.txt`](raw_autopsies/craftax_s5_armF_opp5e4_unseen1024.txt)

### `s5_armH_aggr2e5` — Stage 5 Arm H: 20x Aggressive (2e-5 + 1e-3, 300M Gate)
- **Env:** `craftax` | **Status:** `done` | **Parent:** `v4_stage4b_polish_1p4b`
- **Hypothesis:** Astra 10x-20x Sweep Arm H (from S4b, 300M hard gate) | tail=2e-5, opp=1e-3, stable=60% | Gate @300M: >=25% drop in opp/nll_* or >=3x opp_sel_* with necro preserved
- **Recorded Result:** TRUE N=2048: 159.78 (seen 158.66, unseen 160.91) | Necro 26.2% (F8 43.3%, F8->Win 60.5%) | F5 70.0% | DiaArm 17.3%, EnchArm 38.1% | SlpF3/4=0/2048 | HealWaste 81.6% (1564/1916) | F3/4 blk3+=0.7/0.8% | pstone F3/4=0.87/0.83

### `s5_armI_opp1e3_600m` — Stage 5 Arm I: Pure Opp 1e-3 (tail=0, 600M)
- **Env:** `craftax` | **Status:** `done` | **Parent:** `v4_stage4b_polish_1p4b`
- **Hypothesis:** Astra Free GPU-0 Swap (from S4b, 600M, stable=60%) | tail=0, opp=1e-3 | Tests H's breakthrough WITHOUT logit_tail collateral tax
- **Recorded Result:** TRUE N=2048: 166.52 (seen 167.66, unseen 165.37) | Necro 31.1% (F8 50.0%, F8->Win 62.0%) | F5 74.3% | DiaArm 18.3%, EnchArm 39.9% | SlpF3/4=0/2048 | HealWaste 82.9% (1446/1744) | F3/4 blk3+=0.3/1.1% | pstone F3/4=0.47/1.46
- **Raw Log / Report:** [`raw_autopsies/craftax_s5_armI_opp1e3_600m_unseen1024.txt`](raw_autopsies/craftax_s5_armI_opp1e3_600m_unseen1024.txt)

### `cx_r20_f8_pilot` — cx_r20_f8_pilot
- **Env:** `craftax` | **Status:** `done` | **Parent:** `(root)`
- **Hypothesis:** 4-arm 67M pilot: Clean PPO vs F8-only 0.008 vs Global 0.008 vs Global 0.0025 on pre-thaw 22B
- **Recorded Result:** 67M too short to thaw max_logit_abs=550 (all 4 arms 0% F8 win, even F8-only); Global 0.008 woke up PLACE_STONE +72% (5.43/ep) and Global 0.0025 hit best ValF8 boss_prog (6.379 vs PPO 6.188)
- **Raw Log / Report:** [`observatory_bundle/reports/r20_cx_f8_C_fkl008_global.json`](observatory_bundle/reports/r20_cx_f8_C_fkl008_global.json)

## Act 5 — Pokémon Gen 1 OU: verb_eps Jacobian Damping vs Global Forward KL

### `pk1_ctrl_500m` — Gen 1 OU 500M Baseline (ent=0.01 fixed)
- **Env:** `pokemon` | **Status:** `done` | **Parent:** `(root)`
- **Hypothesis:** Baseline free-pick Gen 1 OU 500M (128x2, H=128, 50% vs 14 frozen experts). Check late-game Ground/OU species ossification.
- **Recorded Result:** Q4 vs_exp=88.37%, vs_master=91.7%, vs_zam_egg_mie=90.4%. Rhydon=0.0%, Golem=0.0%, Gengar=0.0% (extinct Q2); Jolteon=69.9%, Zapdos=50.1%, Chansey=48.3%, Snorlax=25.2%, Starmie=11.9%.
- **Raw Log / Report:** [`observatory_bundle/reports/ctrl_pk1_500m_s73.json`](observatory_bundle/reports/ctrl_pk1_500m_s73.json)

### `pk1_high_ae1_500m` — High Cosine-Annealed Entropy (0.08->0.004)
- **Env:** `pokemon` | **Status:** `done` | **Parent:** `pk1_ctrl_500m`
- **Hypothesis:** Keep all 149 species alive through Q2 before cooling to 0.004 so Rhydon/Golem/Chansey survive to punish Electric spam.
- **Recorded Result:** CHAMPION: beats all 5 rivals in BOTH free-pick (69.5% BASE, 62.5% COOL, 62.7% VEPS_AE1, 52.4% COMBO) AND pure OU mirror (59.9% BASE, 64.5% COOL, 69.8% VEPS_AE1, 52.0% COMBO)
- **Raw Log / Report:** [`observatory_bundle/reports/r13_pk1_500m_ent008_ae1_s73.json`](observatory_bundle/reports/r13_pk1_500m_ent008_ae1_s73.json)

### `pk1_veps002_fixed_500m` — Joseph verb_eps=0.02 (25->75%, ent=0.01 fixed)
- **Env:** `pokemon` | **Status:** `done` | **Parent:** `pk1_ctrl_500m`
- **Hypothesis:** Isolate Joseph NetHack verb_eps=0.02 on Gen 1 OU with un-annealed ent=0.01.
- **Recorded Result:** H2H vs ctrl: 54.20% (+29 Elo, 4433g); vs high_ae1: 37.14% (-91 Elo, 4375g). Saved Rhydon 20.6%, Golem 12.1%, Starmie 66.7%, Jolteon 17.0%, BUT Chansey died (0.0%) via Jacobian damping + un-annealed ent=1.368.
- **Raw Log / Report:** [`observatory_bundle/reports/r14_pk1_500m_veps002_s73.json`](observatory_bundle/reports/r14_pk1_500m_veps002_s73.json)

### `pk1_bplus_v3_500m_rr2` — B+ v3 500M rr=2 async=1 pure self-play (1.7M SPS)
- **Env:** `pokemon` | **Status:** `done` | **Parent:** `pk1_high_ae1_500m`
- **Hypothesis:** Option B+ v3 at 1.7M SPS matches or beats stock HIGH_AE1 (411K SPS) in both free-pick and 4-team mirror OU
- **Recorded Result:** 5m03s (1.7M SPS, 0 experts): BEAT stock HIGH_AE1 53.5% (+25 Elo) Free-Pick, 46.8% avg across 4-team Mirror OU (48.9% M1), 84.5% vs rr=1, smogon=20.4%, eff_sp=13.45
- **Raw Log / Report:** [`observatory_bundle/reports/bplus_v3_500m_rr2_ae1.json`](observatory_bundle/reports/bplus_v3_500m_rr2_ae1.json)

### `pk1_bplus_500m_fkl005` — pk1_bplus_500m_fkl005
- **Env:** `pokemon` | **Status:** `done` | **Parent:** `bplus_v3_500m_rr2_ae1`
- **Hypothesis:** Annealed legal-action Forward KL to uniform replaces high entropy with inverse-gap exploration
- **Recorded Result:** CRUSHED matched B+ AE1 79.16% (+232 Elo) Free-Pick & 53.84% (+27 Elo) 4-Team Mirror; beat Stock HIGH_AE1 54.34% Free-Pick & 53.84% Mirror in 5m21s with 0 experts; 24.4% Smogon sets
- **Raw Log / Report:** [`observatory_bundle/reports/bplus_v3_500m_rr2_fkl005.json`](observatory_bundle/reports/bplus_v3_500m_rr2_fkl005.json)

### `pk1_bplus_v3_2b_rr2_ae1` — B+ v3 2.0B rr=2 AE1 (ent 0.08->0.004, 20m matched wall-clock vs HIGH_AE1)
- **Env:** `pokemon` | **Status:** `done` | **Parent:** `pk1_bplus_v3_500m_rr2`
- **Hypothesis:** Matched wall-clock (20m) pure tabula rasa B+ v3 rr=2 crushes stock HIGH_AE1 in BOTH Free-Pick and 4-team Mirror OU without cycling
- **Recorded Result:** NEW CHAMPION (20m22s, 0 experts): 82.4% (+268 Elo) Free-Pick & 66.7% (+120 Elo) 4-Team Mirror vs HIGH_AE1; 70.5% Free-Pick & 55.2% Mirror vs 2B Combo; 46.9% Smogon sets; 99.2% vs own 1B!
- **Raw Log / Report:** [`observatory_bundle/reports/bplus_v3_2b_rr2_ae1.json`](observatory_bundle/reports/bplus_v3_2b_rr2_ae1.json)

### `pk1_bplus_2b_fkl005` — pk1_bplus_2b_fkl005
- **Env:** `pokemon` | **Status:** `done` | **Parent:** `pk1_bplus_500m_fkl005`
- **Hypothesis:** Scale FKL 0.05 to 2.0B rr=2 matched wall clock against 2B AE1
- **Recorded Result:** NEW TABULA RASA METAMON RECORD: 48.6% Strong Mean (48.6% SyntheticRLV2, 48.6% TaurosV0; 68.8% vs TaurosV0 gar_egg_zap!), beating 2B AE1 (34.7%) by +13.9 pp and Stock HIGH_AE1 (35.9%) by +12.7 pp!
- **Raw Log / Report:** [`observatory_bundle/reports/bplus_v3_2b_rr2_fkl005.json`](observatory_bundle/reports/bplus_v3_2b_rr2_fkl005.json)

## Act 6 — Global Forward KL From Step 0 (Zero Surgery: Craftax R21/R22 -> strategy_lock -> NetHack R29/R32/R34)

### `cx_r21_scratch22b_fkl0025` — cx_r21_scratch22b_fkl0025
- **Env:** `craftax` | **Status:** `done` | **Parent:** `cx_r20_f8_pilot`
- **Hypothesis:** Global annealed Forward KL (0.0025, gate=0) from scratch prevents early bunker/PLACE_STONE and late F6-F8 elemental ossification without needing floor-specific thaws
- **Recorded Result:** DONE 22.0B (23h29m, RTX 5070). N=1024 true unseen (seeds 100k..101023, mirror=0, pool=0, greedy=0): 20.0B=171.94 NEW ALL-TIME PR (perf 0.7608, 55.18/67 ach, F8 55.96%, Necro 45.21%); 21.0B=168.93 (Necro 46.68% PR!, 82.4% F8->W); 22.0B=169.42 (F8 56.93% PR!, Necro 46.48%, 81.6% F8->W, 100% F5/F6/F7 bunkers, F6 ice:fire 207:1, F7 fire:ice 42:1, max|z|=163, ent=0.30). Beat matched parent r2 (161.29, 0% Necro) by +10.65 pts & +46.5pp wins from scratch!
- **DAG Note:** 8.9B BREAKTHROUGH: score=155.4 (peak 168.2; matched parent r2 @8.3B=136.2, @9.8B=141.5, @16.9B=156.6!), F5/F6/F7/F8=75%/67%/47%/32% (r2 @8.3B: F8=7.4%), necro_win=14-18% (peak 30% vs r2 0.1% @9B & 0% @22B!), f8_fire=3.1-4.4% (r2 0.00% @22B!), dgn_slp_die=1-2% (r2 15%), sleep_safe_f3/f4=99%, max|z|=55.7, fwd_kl=4.54, ent=0.55 with 13.1B left!
- **DAG Note:** 9.0B TRUE UNSEEN AUTOPSY (256g, seed=100k, mirror=0, pool=0, build_explore=0, greedy=0): mean=150.48 (p50=162, p75=198, p90=211, p95=215, max=220!), ach=51.87/67 (77.4%), F5=70.7% F6=62.1% F7=42.6% F8=28.9% (74/256), NECRO_WIN=17.58% (45/256 = 60.8% F8 conversion!! vs r2 0.0% @22B!), F6 ice=5.97%/fire=0.26%, F7 fire=8.06%/ice=0.63%, F8 fire=3.31%/ice=6.26%, sleep blk>=3 98.7-99.8% F2-F7, d/s/i=4.0/2.0/4.0 @ F8, F3/F4 enchant@0=88%!
- **DAG Note:** 12.0B MILESTONE: live score=165.9 (latest 176.0, peak 185.5; parent r2 @12B=147.9!), F5/F6/F7/F8=78%/73%/59%/47% (ALREADY beat r2 22B final F7=57% & F8=46.7%!), NECRO_WIN=36.0-36.7% (peak 50%! ~77% F8 conversion!!), f8_fire=3.2-4.7%, f8_ice=5.4-6.8%, dgn_slp_die=1%, sleep_safe_f3/f4=99-100%, ench_pc=0.47 (watch slight dip from 0.53), max|z|=78.9, fwd_kl=5.28, ent=0.50 with 10B steps (60.6% FKL) STILL LEFT!
- **DAG Note:** 12.0B TRUE UNSEEN AUTOPSY (256g, seed=100k+, mirror=0, pool=0, build_explore=0, greedy=0): mean=160.73 (+10.25 vs 9B! p50=178, p75=208.2, p90=214, max=222! ALREADY matched parent r2 22B final 161.29 at 12B w/ 0.50 entropy!), ach=53.15/67 (79.3%), F5=74.2% F6=68.8% F7=53.5% F8=42.2% (108/256), NECRO_WIN=34.38% (88/256 = 81.5% F8 CONVERSION!! W7->Win=91.7% 88/96!), F6 ice:fire 43:1, F8 fire=3.05%/ice=7.13%, sleep blk>=3 98.5-100% F1-F7 (only 5 sleep deaths in 256 games!), F3/F4 enchant@0=88.2%/84.4% (zero collapse!), 22 poison deaths left to melt as FKL->0.
- **DAG Note:** 14.0B MILESTONE: live score=170.0 (latest 178.6, peak 186.3!), F5/F6/F7/F8=80%/75%/63%/54% (>50% F8 reach!), NECRO_WIN=43% (peak 60%! ~80% F8 conversion!), f8_fire=4%, f8_ice=6-7%, dgn_slp_die=1%, sleep_safe_f3/f4=100%, ench_pc=0.46 (stabilized!), max|z|=102.7, fwd_kl=5.97, ent=0.45-0.46 with 8.0B steps (43% FKL) still left!
- **DAG Note:** 14.0B TRUE UNSEEN AUTOPSY (256g, seed=100k+, mirror=0, pool=0, build_explore=0, greedy=0): mean=165.75 (+5.02 vs 12B! p25=147, p50=194, p75=210, p90=214, max=222; BEAT parent r2 22B final 161.29 by +4.5 pts!), ach=53.96/67 (80.54%, perf=0.7334!), F5=79.7% F6=75.0% F7=58.6% F8=51.6% (132/256; F7->F8=88.0%!), NECRO_WIN=41.80% (107/256 = 81.1% F8 conversion, W7->Win=93.9% 107/114!), repeat-known poison halved 14.8%->7.4% (poison deaths 22->10), known-heal injured ratio jumped 27.3%->46.9%, F7 fire:ice 48.5:1, F6/F7 bunkers 100.0%/100.0%, F3/F4 enchant@0=98.0%/87.5% & repeat=35.3%/35.3% (ZERO collapse!), 8.0B steps still left!

### `cx_r22_polish4b_from20b` — R22 4B Cold Polish from R21 20.0B (Target 180+)
- **Env:** `craftax` | **Status:** `active` | **Parent:** `cx_r21_scratch22b_fkl0025`
- **Hypothesis:** R21 ended hot (pool_share=0.218, ent=0.30-0.34, lr=4.75e-5). Cold 4B pool=0 polish from 20.0B (preserving gamma/gae to avoid critic shock, cooling ent 4.5e-4->8.1e-5 w/ gentle FKL=1e-4->0 seatbelt, plugging poison/heal-waste/diamond-armour leaks) targets 180+.
- **Raw Log / Report:** [`../r22_4b_true_unseen1024.txt`](../r22_4b_true_unseen1024.txt)

### `sl_design200` — Confirmatory 200-run Strategy Lock Matrix (Presets 1-4)
- **Env:** `strategy_lock` | **Status:** `done` | **Parent:** `(root)`
- **Hypothesis:** Annealed legal-action log barrier unlocks 10/10 super-additive synergy with School (+99.86pp, p=0.00195) and eliminates constant-barrier execution tax (+5.35pp vs dose-matched fixed).
- **Raw Log / Report:** [`../paper_design200.jsonl`](../paper_design200.jsonl)

### `sl_p4_ent500` — Wide 500-run Protein Sweep: Entropy-Only PPO (Preset 4, 64 random)
- **Env:** `strategy_lock` | **Status:** `done` | **Parent:** `sl_design200`
- **Hypothesis:** Test whether wide-seeded Protein tuning over arch/batch/horizon/PPO/entropy can solve S=8 without log barrier.
- **Recorded Result:** 500 trials: 1/64 (1.56%) rand, 11/435 (2.53%) GP. Top-3 confirmed on 10 fresh seeds: 5/30 (16.7%) solved (Top-1 r207: 1/10 = 10.0%).
- **Raw Log / Report:** [`../sweep_ent_500.out`](../sweep_ent_500.out)

### `sl_p4_bar500` — Wide 500-run Protein Sweep: Barrier-Only PPO (Preset 4, ent=0, 64 random)
- **Env:** `strategy_lock` | **Status:** `done` | **Parent:** `sl_design200`
- **Hypothesis:** Matched 500-run Protein sweep with pure annealed legal-action barrier (ent=0) finds fast, high-win-rate configs across wide arch/batch space.
- **Recorded Result:** 500 trials (ent=0): 8/64 (12.50%) rand, 413/435 (94.94%) GP. Top-3 confirmed on 10 fresh seeds: 23/30 (76.7%) solved (Top-1 r418 1x64 9.3M: 9/10 = 89.94%; crossed no-barrier/ent=0.003/School-off all 0/10).
- **Raw Log / Report:** [`../sweep_bar_500.out`](../sweep_bar_500.out)

### `sl_bc0_ablation` — Breadcrumbs=0 Paired Ablation (Presets 2-4, 75 runs)
- **Env:** `strategy_lock` | **Status:** `done` | **Parent:** `sl_design200`
- **Hypothesis:** Test whether annealed legal-action barrier retains advantage when intermediate skill breadcrumbs are removed.
- **Raw Log / Report:** [`../paper_breadcrumbs0.jsonl`](../paper_breadcrumbs0.jsonl)

### `r29_gp_guided_1` — R29 GP-Guided #1 (2B, pred=19.13, ac=.34, desc=.65, surv=.60, fkl=.00236)
- **Env:** `nethack` | **Status:** `active` | **Parent:** `r29_surv_2b10b`
- **Hypothesis:** Protein GP trained on unbiased 256-ep R29 mastery (#5=18.97, #2=17.76, #0=17.63); blends #5 depth/surv with #2 armor
- **Raw Log / Report:** [`../nethack_r29_2b_autopsy256.txt`](../nethack_r29_2b_autopsy256.txt)

### `r32_v8_8b` — NetHack V8.1 Pure 8B (GPU 0)
- **Env:** `nethack` | **Status:** `done` | **Parent:** `r31_v8_blindness`
- **Hypothesis:** V8 blindness fixes + future-state late-game mask/reward/glyph fixes beat r29_gp_guided_1 cleanly on traps, armor, and deep branches.
- **Recorded Result:** Stopped @ ~5.9B to launch r33_v9_byol_8b on GPU0. 5.24B autopsy: Mastery 19.56 (max 52.14), BALROG 0.179, MaxScore 105,271, KnRUN 25 (36x drop); trailed BYOL on encoder probes (-0.097, 11 vs 6 bottlenecks) and BetterUnwornArmor (44.1% vs 20.3%).
- **Raw Log / Report:** [`observatory_bundle/reports/r32_v8_8b.json`](observatory_bundle/reports/r32_v8_8b.json)

### `r32_v8_byol_8b` — NetHack V8.1 + BYOL-Repr 0.05 8B (GPU 1)
- **Env:** `nethack` | **Status:** `done` | **Parent:** `r31_v8_blindness`
- **Hypothesis:** Head-gated pure BYOL-Repr (coef=0.05) on V8.1 improves representation/depth by 500M-1B; kill loser at checkpoint comparison and drop to 1 GPU.
- **DAG Note:** Completed 8.00B cleanly (ckpt_8.00B.bin SHA256 verified locally).
- **Raw Log / Report:** [`raw_autopsies/nethack_r32_8b_byol_autopsy256.txt`](raw_autopsies/nethack_r32_8b_byol_autopsy256.txt)

### `r33_v9_byol_8b` — V9 Mines/Soko/Branch Progress + TOKT dir8 + TAKEOFF/Pray + BYOL 0.15 (100M warmup)
- **Env:** `nethack` | **Status:** `planned` | **Parent:** `r32_v8_byol_8b`
- **Hypothesis:** Continuous Mines/Sokoban/Quest/Gehennom progress rewards fix 95%+ branch retreat, TOKT dir8 kills KnMOVE traps, TAKEOFF layering removes 29.5% bad picks, turns_since_pray cuts 48% unused prayers, and hardened BYOL (coef=0.15, 100M warmup) clears BF16 floor.
- **DAG Note:** Paused cleanly at step 2,359,296,000 (state/.bin/.byol SHA256 verified in saved_checkpoints/r33_v9_byol_8b_resume_2359296000/) ready for 1x GPU base.resume=1; 2x5080 Vast 68805573 destroyed.
- **DAG Note:** Paused cleanly at 2.36B (SHA256-verified resume bundle saved locally); fallback if r34 524M canary fails.
- **Raw Log / Report:** [`raw_autopsies/nethack_r33_236b_v9_autopsy256.txt`](raw_autopsies/nethack_r33_236b_v9_autopsy256.txt)

### `r34_v9_ft_3b` — V9 Fine-Tune 3B Polish from r32 8B (Mast 22.51)
- **Env:** `nethack` | **Status:** `done` | **Parent:** `r32_v8_byol_8b`
- **Hypothesis:** Exact V8->V9 zero-pad transfer of r32 8B (Mast 22.51, D26 Castle) + getpos stall fix + gentle 3B polish redirects strong combat/gear policy into Mines/Sokoban, cuts known-trap walk-ins & unused prayers, and pushes past 25+ mastery for < on 1x5080+7950X3D.
- **Recorded Result:** DONE 3.00B (2h27m, bash.84, 1x5080+7950X3D). NEW ALL-TIME RECORD (unbiased pool=0 N=256, score_coef=0): Mastery 23.31 (p90 41.16, p95 47.07, Max 69.87), Score 15,452 (p95 67,864, Max 306,688!), BALROG 0.196 (Max 0.602), MaxD 28 (D20 13.3%, D25 2.0%, Medusa 3.1%, Quest 16.0%), BestAC -1.51, Minetown 50.0% (5x r32!), M5+ 30.9% (4.4x r32!), RawBranch 1.676 (4.2x r32!), Starvation 0.0%, TAKEOFF Bad 0.0%, PRAY ZeroT 0.0%, Valkyrie 55,010 mean / 36.73 Mast. Remaining: S1 still 0% cleared (59/59 retreat), trap_dir_crop enc=0.301.
- **Raw Log / Report:** [`raw_autopsies/nethack_r34_v9_ft_3b_autopsy256.txt`](raw_autopsies/nethack_r34_v9_ft_3b_autopsy256.txt)
