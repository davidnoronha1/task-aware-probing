"""Write simplified copies of the SO-101 visual meshes for the web demo.

Needs `pip install fast-simplification numpy-stl`. Every SO-101 body has an
explicit <inertial> and the CAD meshes are contact-free in the probing scene,
so simplifying them changes only what is drawn, not the dynamics.
"""
import argparse
from pathlib import Path

import fast_simplification
import numpy as np
from stl import mesh

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("src", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--keep", type=float, default=.08, help="Fraction of faces to keep")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
for path in sorted(args.src.glob("*.stl")):
    m = mesh.Mesh.from_file(str(path))
    tri = m.vectors.reshape(-1, 3).astype(np.float64)
    verts, inverse = np.unique(np.round(tri, 7), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    target = 1 - max(args.keep, 400 / max(len(faces), 1))
    v, f = (verts, faces) if target <= 0 else fast_simplification.simplify(verts, faces, target_reduction=target)
    out = mesh.Mesh(np.zeros(len(f), dtype=mesh.Mesh.dtype))
    out.vectors[:] = v[f]
    out.save(str(args.out / path.name))
    print(f"{path.name}: {len(faces)} -> {len(f)} faces")
