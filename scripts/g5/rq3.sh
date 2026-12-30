#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../.."
DATA_ROOT="${DATA_ROOT:-$PWD/data}"
export TMPDIR=$DATA_ROOT/tmp WARP_CACHE_PATH=$DATA_ROOT/warp_cache PROBING_GPU_MAX_WORLDS=16384
L=$DATA_ROOT/g5/libs; R=$DATA_ROOT/results/g5
for lam in 0.08 0.3; do
  echo "== rq3 $lam $(date)"
  .venv/bin/python scripts/stopping_check.py --backend gpu --belief-lib $L/train.npz --truth-lib $L/test.npz --per-shape 300 --k 8 --penalty $lam --out $R/rq3.tmp$lam 2>&1 | grep -v '^Module\|EPA horizon = \|To disable' | tail -n 3
  mv $R/rq3.tmp$lam/decisions_lambda$lam.jsonl $R/rq3/
done
echo "== rq3 done $(date)"
