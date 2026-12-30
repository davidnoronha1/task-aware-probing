"""Write a property library as float32 tables for the web demo (library.json + library.bin)."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from probing.library.store import Library
from probing.types import PROBES, TASKS, load_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("library", type=Path)
parser.add_argument("out", type=Path, help="Output directory")
parser.add_argument("--shape", default="bottle")
args = parser.parse_args()
full = Library.load(args.library)
lib = full.subset(full.shape == args.shape)
cfg = load_config()
blocks, meta, offset = [], {}, 0


def put(array):
    global offset
    a = np.ascontiguousarray(array, dtype="<f4")
    blocks.append(a.tobytes())
    entry = dict(offset=offset, rows=a.shape[0], cols=a.shape[1])
    offset += a.size
    return entry


meta = dict(n=len(lib.theta), shape=args.shape, prior=cfg["prior"], theta=put(lib.theta),
            feat={p: put(lib.feat[p]) for p in PROBES}, sigma={p: lib.sigma[p].tolist() for p in PROBES},
            success={t: put(lib.success[t]) for t in TASKS}, actions={t: lib.actions[t].tolist() for t in TASKS},
            source={k: lib.meta.get(k) for k in ("mujoco_version", "n_noise_repeats", "task_repeats", "split", "seed", "date")})
args.out.mkdir(parents=True, exist_ok=True)
(args.out / "library.bin").write_bytes(b"".join(blocks))
(args.out / "library.json").write_text(json.dumps(meta))
print(f"{meta['n']} {args.shape} objects, {(args.out / 'library.bin').stat().st_size/1e6:.2f} MB")
