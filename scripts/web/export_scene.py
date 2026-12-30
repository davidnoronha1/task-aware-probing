"""Export the bottle scene for the browser and check it reproduces the reference.

Usage: .venv/bin/python scripts/web/export_scene.py MESHDIR web/assets --check-json web/test/reference_check.json
MESHDIR holds simplified copies of assets/so101/assets (see decimate_meshes.py).

The physics model drops the CAD meshes: they never collide in this scene and
every body has an explicit <inertial>, so the dynamics are unchanged (checked
below). The meshes are written separately for drawing (visual.json/visual.bin).
"""
import xml.etree.ElementTree as ET
import argparse
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from probing.sim import probes, scene, tasks
from probing.types import PROBES, TASKS, Theta, load_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("meshdir", type=Path)
parser.add_argument("out", type=Path, help="Output directory")
parser.add_argument("--check-json", type=Path, help="Also write noise-free reference features here")
args = parser.parse_args()
cfg = load_config()
spec, sim = cfg["shapes"]["bottle"], cfg["sim"]
xml = scene.scene_xml(spec, sim, Theta(.2, .6, 0., 0., "bottle"))
xml = xml.replace(str(scene.ROOT / "assets/so101/assets"), str(args.meshdir.resolve()))
visual = mj.MjModel.from_xml_string(xml)
root = ET.fromstring(xml)
for parent in root.iter():
    for child in list(parent):
        if child.tag in ("mesh", "material") or (child.tag == "geom" and child.get("type") == "mesh"):
            parent.remove(child)
web = scene.Env(mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), spec, sim, "bottle")
ref = scene.make_env("bottle", cfg)
for name in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "dof_damping"):
    np.testing.assert_allclose(getattr(web.model, name), getattr(ref.model, name), err_msg=name)
primitive = ref.model.geom_type != mj.mjtGeom.mjGEOM_MESH
np.testing.assert_allclose(web.model.geom_size, ref.model.geom_size[primitive])

class ZeroNoise:
    """Stands in for a Generator so task rollouts are deterministic for the JS parity check."""
    def normal(self, loc=0., scale=1., size=None):
        return loc + np.zeros(() if size is None else size)


objects = [Theta(.055, .55, 0., 0., "bottle"), Theta(.42, .55, .004, -.005, "bottle"),
           Theta(.30, .30, -.022, -.012, "bottle")]
reference = []
for env in (ref, web):
    probes.make_env = tasks.make_env = lambda shape, cfg, env=env: env
    rows = []
    for theta in objects:
        f = {p: probes.run_probe(p, theta, np.random.default_rng(0), cfg, noise=False).features.tolist()
             for p in PROBES}
        r = {t: [tasks.run_task(t, a, theta, ZeroNoise(), cfg).margin for a in (0, 7, 31)] for t in TASKS}
        inertial = [a.tolist() for a in scene.inertial(spec, theta)]
        rows.append(dict(theta=theta.vec().tolist(), features=f, margins=r, inertial=inertial,
                         actions={t: tasks.action_table(t, cfg)[[0, 7, 31]].tolist() for t in TASKS}))
    reference.append(rows)
for a, b in zip(*reference):
    for p in PROBES:
        np.testing.assert_allclose(a["features"][p], b["features"][p], rtol=1e-6, atol=1e-9, err_msg=p)
    for t in TASKS:
        np.testing.assert_allclose(a["margins"][t], b["margins"][t], rtol=1e-6, atol=1e-9, err_msg=t)
print("Simplified meshes reproduce reference probe features and task margins")
args.out.mkdir(parents=True, exist_ok=True)
mj.mj_saveModel(web.model, str(args.out / "bottle_scene.mjb"))
if args.check_json:
    args.check_json.write_text(json.dumps(reference[1], indent=1))

# Visual meshes in body frames: positions are float32 xyz, faces uint32, packed in order.
v, parts, chunks = visual, [], []
offset = 0
for g in np.flatnonzero((v.geom_type == mj.mjtGeom.mjGEOM_MESH) & (v.geom_group == 2)):
    mesh = v.geom_dataid[g]
    a, n = v.mesh_vertadr[mesh], v.mesh_vertnum[mesh]
    fa, fn = v.mesh_faceadr[mesh], v.mesh_facenum[mesh]
    rgba = v.mat_rgba[v.geom_matid[g]] if v.geom_matid[g] >= 0 else v.geom_rgba[g]
    chunks += [v.mesh_vert[a:a+n].astype("<f4").tobytes(), v.mesh_face[fa:fa+fn].astype("<u4").tobytes()]
    parts.append(dict(body=v.body(v.geom_bodyid[g]).name, pos=v.geom_pos[g].tolist(),
                      quat=v.geom_quat[g].tolist(), rgba=rgba.tolist(), offset=int(offset), nvert=int(n), nface=int(fn)))
    offset += 12*n + 12*fn
(args.out / "visual.bin").write_bytes(b"".join(chunks))
(args.out / "visual.json").write_text(json.dumps(parts))
for f in ("bottle_scene.mjb", "visual.bin"):
    print(f"Saved {args.out / f} ({(args.out / f).stat().st_size/1e6:.2f} MB)")
