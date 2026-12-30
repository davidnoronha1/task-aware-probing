#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../.."
DATA_ROOT="${DATA_ROOT:-$PWD/data}"
export TMPDIR=$DATA_ROOT/tmp WARP_CACHE_PATH=$DATA_ROOT/warp_cache PROBING_GPU_MAX_WORLDS=16384
B="--backend gpu --n-noise-repeats 6 --task-repeats 8 --batch-size 16384"
F='^Module\|EPA horizon = \|To disable'
L=$DATA_ROOT/g5/libs
[ -f $L/heldout.npz ] || .venv/bin/python scripts/build_library.py --split heldout --shapes wide_box --n 500 $B --out $L/heldout.npz 2>&1 | grep -v "$F"
[ -f $L/heldout_mild.npz ] || .venv/bin/python scripts/build_library.py --split heldout --shapes medium_box short_bottle --n 300 $B --out $L/heldout_mild.npz 2>&1 | grep -v "$F"
[ -f $L/heldout_train.npz ] || .venv/bin/python scripts/build_library.py --split heldout_train --shapes wide_box medium_box short_bottle --n 2048 $B --out $L/heldout_train.npz 2>&1 | grep -v "$F"
[ -f $L/train_plus_heldout.npz ] || .venv/bin/python scripts/merge_libraries.py $L/train.npz $L/heldout_train.npz --out $L/train_plus_heldout.npz
