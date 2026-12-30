#!/bin/bash
# G5: final ladders + RQ3 on GPU-built libraries (8 task repeats), GPU execution.
set -eo pipefail
cd "$(dirname "$0")/../.."
DATA_ROOT="${DATA_ROOT:-$PWD/data}"
export TMPDIR=$DATA_ROOT/tmp WARP_CACHE_PATH=$DATA_ROOT/warp_cache PROBING_GPU_MAX_WORLDS=16384
L=$DATA_ROOT/g5/libs; R=$DATA_ROOT/results/g5; G=$DATA_ROOT/g5/gru
F='^Module\|EPA horizon = \|To disable'
[ -f $L/train.npz ]
C="--robust --observe sim --execute sim --backend gpu --wave-size 100000 --selectors none random fixed info_gain task_aware oracle --lambdas task_aware=0.01,0.04,0.08,0.15,0.3,0.6 info_gain=0.1,0.4,0.8,1.6,3.2,6.4"
GRU="--belief gru --checkpoint $G/seed0/ensemble.pt --gru-histories $G/sim_train_gpu.npz --workers 16"
run() { name=$1; shift; [ -f $R/$name/summary.csv ] && return; echo "== $name $(date)"; .venv/bin/python scripts/run_ladder_batched.py $C "$@" --output $R/$name 2>&1 | grep -v "$F" | tail -2; }
run pf_test_nominal --belief pf --workers 22 --belief-lib $L/train.npz --truth-lib $L/test.npz --world nominal
run pf_test_reality_gap_030 --belief pf --workers 22 --belief-lib $L/train.npz --truth-lib $L/test.npz --world reality_gap_030
run gru_test_nominal $GRU --belief-lib $L/train.npz --truth-lib $L/test.npz --world nominal
run gru_test_reality_gap_030 $GRU --belief-lib $L/train.npz --truth-lib $L/test.npz --world reality_gap_030
while [ ! -f $L/train_plus_heldout.npz ]; do sleep 60; done
run pf_heldout_mild --belief pf --workers 22 --belief-lib $L/train.npz --truth-lib $L/heldout_mild.npz --world nominal
run pf_heldout_wide --belief pf --workers 22 --belief-lib $L/train.npz --truth-lib $L/heldout.npz --world nominal
run pf_heldout_mild_otf --belief pf --workers 22 --belief-lib $L/train_plus_heldout.npz --truth-lib $L/heldout_mild.npz --world nominal
run pf_heldout_wide_otf --belief pf --workers 22 --belief-lib $L/train_plus_heldout.npz --truth-lib $L/heldout.npz --world nominal
for lam in; do
  [ -f $R/rq3/decisions_lambda$lam.jsonl ] && continue
  echo "== rq3 $lam $(date)"
  .venv/bin/python scripts/stopping_check.py --backend gpu --belief-lib $L/train.npz --truth-lib $L/test.npz --per-shape 300 --k 8 --penalty $lam --out $R/rq3 2>&1 | grep -v "$F" | tail -2
done
echo "== done $(date)"
