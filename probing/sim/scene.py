"""SO-101 workcell with compliant fingertip pads and a weighted rigid shell."""
from functools import lru_cache
import json
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from probing.types import ROOT, Theta


def dimensions(spec: dict) -> np.ndarray:
    """Bounding-box half extents in the object's own frame."""
    if spec["type"] == "cylinder":
        return np.array([spec["radius"], spec["radius"], spec["half_height"]])
    return np.asarray(spec["half_size"])


def inertial(spec: dict, theta: Theta) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform shell approximation plus a point weight, about the composite CoM."""
    shell = spec["shell_mass"]
    if theta.mass < shell or theta.friction <= 0:
        raise ValueError("Object mass must cover the shell and friction must be positive")
    x, y, z = dimensions(spec)
    offset = np.array([theta.com_x, theta.com_y, 0.])
    # Project an out-of-envelope prior draw onto the inside of this shape.
    if spec["type"] == "cylinder":
        offset /= max(1., np.linalg.norm(offset) / x)
        diag = shell * np.array([x*x/4 + z*z/3]*2 + [x*x/2])
    else:
        offset = np.clip(offset, [-x, -y, -z], [x, y, z])
        diag = shell / 3 * np.array([y*y+z*z, x*x+z*z, x*x+y*y])
    fraction = 1 - shell / theta.mass
    inertia = np.diag(diag) + shell * fraction * (offset @ offset * np.eye(3) - np.outer(offset, offset))
    moments, axes = np.linalg.eigh(inertia)
    axes[:, -1] *= np.linalg.det(axes)
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, axes.flatten())
    return fraction * offset, moments, quat


def _vec(values) -> str:
    return " ".join(map(str, values))


def scene_xml(spec: dict, sim: dict, theta: Theta) -> str:
    """Assemble a standalone XML string, including explicit inertial parameters."""
    source = ROOT / "assets/so101/so101_new_calib.xml"
    root = ET.parse(source).getroot()
    root.find("compiler").set("meshdir", str(source.parent / "assets"))
    ET.SubElement(root, "option", timestep=str(sim["timestep"]), integrator="implicitfast",
                  cone=sim.get("cone", "elliptic"), impratio=str(sim.get("impratio", 5)))
    # Render CAD as supplied. Only the pads participate in tool contact.
    for geom in root.findall(".//geom[@class='collision']"):
        geom.attrib.update(contype="0", conaffinity="0")
    common = dict(condim="4", solref=_vec(sim.get("solref", [.008, 1])),
                  solimp=_vec(sim.get("solimp", [.95, .99, .001])))
    world = root.find("worldbody")
    # A 55 mm mounting block keeps a vertical pinch inside the calibrated
    # wrist-flex limits at the top of the tallest carried object.
    world.find("body[@name='base']").set("pos", "0 0 .055")
    ET.SubElement(world, "geom", type="box", size=".05 .044 .0275", pos="0 0 .0275",
                  contype="0", conaffinity="0", rgba=".23 .26 .28 1")
    ET.SubElement(world, "geom", name="table", type="plane", size=".6 .6 .025",
                  rgba=".34 .37 .39 1", contype="2", conaffinity="5", **common)
    for body, name, pos, size, angle in [
        ("gripper", "fixed_pad", "-.014 0 -.092", ".003 .006 .003", "0 0 0"),
        ("moving_jaw_so101_v1", "moving_pad", "-.024 -.070 .019", ".003 .003 .006", "0 0 -.65"),
    ]:
        ET.SubElement(world.find(f".//body[@name='{body}']"), "geom", name=name, type="box",
                      pos=pos, size=size, euler=angle, contype="1", conaffinity="4",
                      rgba=".16 .23 .26 1", **common)
    pos, inertia, quat = inertial(spec, theta)
    obj = ET.SubElement(world, "body", name="object", pos=_vec([*sim["object_on_table_xy"], dimensions(spec)[2]]))
    ET.SubElement(obj, "freejoint", name="object_joint", align="false")
    ET.SubElement(obj, "inertial", pos=_vec(pos), mass=str(theta.mass), diaginertia=_vec(inertia), quat=_vec(quat))
    size = dimensions(spec) if spec["type"] == "box" else dimensions(spec)[[0, 2]]
    ET.SubElement(obj, "geom", name="shell", type=spec["type"], size=_vec(size),
                  contype="4", conaffinity="3", priority="1", friction=_vec([theta.friction, .0008, .0001]),
                  rgba=".18 .53 .67 1", **common)
    return ET.tostring(root, encoding="unicode")


class Env:
    """Mutable worker-local world. Reset before beginning each rollout."""
    def __init__(self, model: mj.MjModel, spec: dict, sim: dict, shape: str):
        self.model, self.spec, self.sim, self.shape = model, spec, sim, shape
        # The nominal controller only knows the calibrated drivetrain losses.
        self.nominal_damping = model.dof_damping[:4].copy()
        self.nominal_frictionloss = model.dof_frictionloss[:4].copy()
        actuator = sim.get("actuator", {})
        model.dof_damping[:6] *= actuator.get("damping_scale", 1.)
        model.dof_frictionloss[:6] *= actuator.get("frictionloss_scale", 1.)
        self.data = mj.MjData(model)
        self.kin = mj.MjData(model)
        self.obj = model.body("object").id
        self.site = model.site("gripperframe").id
        self.size = dimensions(spec)

    def set_theta(self, theta: Theta) -> None:
        if theta.shape != self.shape:
            raise ValueError("Shape mismatch")
        m, i = self.model, self.obj
        m.body_ipos[i], m.body_inertia[i], m.body_iquat[i] = inertial(self.spec, theta)
        m.body_mass[i] = theta.mass
        m.geom("shell").friction[0] = theta.friction
        mj.mj_setConst(m, self.kin)

    def reset(self, rng: np.random.Generator, noise: bool = True) -> None:
        mj.mj_resetData(self.model, self.data)
        if noise:
            self.data.qpos[6:8] += rng.normal(0., .0006, 2)
        self.model.actuator_forcerange[5] = [-3.35, 3.35]
        mj.mj_forward(self.model, self.data)


@lru_cache(maxsize=16)
def _world(shape: str, spec_json: str, sim_json: str) -> Env:
    spec, sim = json.loads(spec_json), json.loads(sim_json)
    initial = Theta(max(.2, spec["shell_mass"]), .6, 0., 0., shape)
    model = mj.MjModel.from_xml_string(scene_xml(spec, sim, initial))
    return Env(model, spec, sim, shape)


def make_env(shape: str, cfg: dict) -> Env:
    """Reuse a compiled world per shape and physics configuration in this process."""
    specs = {**cfg.get("heldout_shapes", {}), **cfg["shapes"]}
    sim = cfg["sim"]
    if "gap" in cfg:
        gap = cfg["gap"]
        sim = {**sim, **gap.get("contact", {}), "actuator": gap.get("actuator", {})}
    return _world(shape, json.dumps(specs[shape], sort_keys=True), json.dumps(sim, sort_keys=True))
