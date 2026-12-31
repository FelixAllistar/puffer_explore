#!/usr/bin/env python3
"""Prepare matched 150-trial Protein sweeps on stock PufferLib 5.0 Breakout:
  - /workspace/bo_ent150: stock ent_coef ([1e-5, 0.1]), uniform_kl=0
  - /workspace/bo_bar150: pure 1-knob uniform_kl ([1e-5, 0.1], cosine 0->1), ent_coef=0
Both share identical 17 swept dims, num_random_samples=32, base.seed=5001, max_runs=150,
early_stop_quantile=0.0, and stream live into PufferTel Observatory!
"""
import os, shutil

SRC = "/workspace/puffer_explore"
COMMON_HEAD = """[base]
env_name = breakout
run_id = {run_id}
async = 1
seed = 5001
checkpoint_interval = 0
eval_episodes = 512
eval_agents = 256
telemetry = /workspace/puffer_explore/logs/puf

[vec]
total_agents = 4096
num_buffers = 1
num_threads = 8

[policy]
num_layers = 4
hidden_size = 32

[env]
num_agents = 1
frameskip = 3
width = 576
height = 330
paddle_width = 62
paddle_height = 8
ball_width = 32
ball_height = 32
brick_width = 32
brick_height = 12
brick_rows = 6
brick_cols = 18
initial_ball_speed = 256
max_ball_speed = 448
paddle_speed = 620
continuous = 0

[train]
total_timesteps = 55_000_000
learning_rate = 0.0627130643
gamma = 0.96761483
gae_lambda = 0.982877254
replay_ratio = 1.88528275
clip_coef = 0.81228894
vf_coef = 3.46657705
vf_clip_coef = 4.97819614
max_grad_norm = 1.10759413
momentum = 0.869982362
minibatch_size = 65536
horizon = 32
{reg_block}

[sweep]
metric = score
goal = maximize
max_suggestion_cost = 6
max_runs = 150
num_random_samples = 32
gpus = 1
downsample = 5
prune_pareto = 1
early_stop_quantile = 0.0

[sweep.train.total_timesteps]
distribution = log_normal
min = 3e7
max = 2e8
mean = 8e7
scale = auto

[sweep.env.frameskip]
distribution = int_uniform
min = 1
max = 8
mean = 4
scale = 2.0

{sweep_reg_block}
"""

ENT_REG = """ent_coef = 0.00489364704
anneal_ent_coef = 0
min_ent_coef_ratio = 0.1
uniform_kl_coef = 0.0
uniform_kl_anneal_start = 0.0
uniform_kl_anneal_end = 1.0"""

ENT_SWEEP = """[sweep.train.ent_coef]
distribution = log_normal
min = 0.00001
max = 0.1
scale = auto"""

BAR_REG = """ent_coef = 0.0
anneal_ent_coef = 0
min_ent_coef_ratio = 0.0
uniform_kl_coef = 0.00489364704
uniform_kl_anneal_start = 0.0
uniform_kl_anneal_end = 1.0"""

BAR_SWEEP = """[sweep.train.ent_coef]
distribution = log_normal
min = 0.0
max = 0.0
scale = auto

[sweep.train.uniform_kl_coef]
distribution = log_normal
min = 0.00001
max = 0.1
scale = auto"""

for name, reg, sreg in [
    ("bo_ent150", ENT_REG, ENT_SWEEP),
    ("bo_bar150", BAR_REG, BAR_SWEEP),
]:
    d = f"/workspace/{name}"
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(f"{d}/config", exist_ok=True)
    os.makedirs(f"{d}/logs", exist_ok=True)
    os.makedirs(f"{d}/checkpoints", exist_ok=True)
    shutil.copy2(f"{SRC}/config/default.ini", f"{d}/config/default.ini")
    with open(f"{d}/config/breakout.ini", "w") as f:
        f.write(COMMON_HEAD.format(run_id=name, reg_block=reg, sweep_reg_block=sreg))
    os.symlink(f"{SRC}/puffer_breakout", f"{d}/puffer")
    if os.path.exists(f"{SRC}/resources"):
        os.symlink(f"{SRC}/resources", f"{d}/resources")
    print(f"Prepared {d}")
