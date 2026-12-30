#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../.."
DATA_ROOT="${DATA_ROOT:-$PWD/data}"
export TMPDIR=$DATA_ROOT/tmp WARP_CACHE_PATH=$DATA_ROOT/warp_cache PROBING_GPU_MAX_WORLDS=16384
for spec in "test 500" "train 2048"; do
  set -- $spec
  [ -f $DATA_ROOT/g5/libs/$1.npz ] && continue
  .venv/bin/python scripts/build_library.py --split $1 --n $2 --backend gpu --n-noise-repeats 6 --task-repeats 8 --batch-size 16384 --out $DATA_ROOT/g5/libs/$1.npz 2>&1 | grep -v "^Module\|EPA horizon = \|To disable"
done
