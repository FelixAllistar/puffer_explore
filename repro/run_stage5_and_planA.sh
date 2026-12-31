#!/usr/bin/env bash
set -euo pipefail
cd /workspace/puffer_explore
export PUF_TEL_DIR=/workspace/puffer_explore/logs/puf

echo "=== [INSTALLING BISON/FLEX & BUILDING STOCK NETHACK] ==="
apt-get update -qq && apt-get install -y -qq bison flex >/dev/null 2>&1 || true
rm -rf vendor/pufferhack/build 2>/dev/null || true
if [ ! -x ./puffer_nethack_stock ]; then
  bash build.sh nethack && cp puffer puffer_nethack_stock || echo "NETHACK_BUILD_FAILED_2"
fi
if [ -x ./puffer_nethack_stock ]; then
  echo "=== [STAGE 5] STOCK UPSTREAM NETHACK (depth.ini: ent vs verb_eps vs uniform_kl) ==="
  NH_STEPS=150000000 python3 run_ocean_suite.py ocean_suite_results.jsonl nethack
fi

echo "=== [STAGE 7] TOWER_CLIMB CONTROL + NMMO3 PLAN A ==="
python3 /workspace/puffer_explore/run_plan_a_and_tower_ctrl.py

echo "=== ALL_FINAL_STAGES_COMPLETE ==="
