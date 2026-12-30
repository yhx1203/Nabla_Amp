"""Build the G1 scene used by NablaEngine and standalone MuJoCo from the same MJCF."""

from pathlib import Path
import re

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent
SCENE = Path("robots/unitree_g1/xmls/scene_g1_flat.xml")
MOTIONS = Path("motions/g1/nabla_amp")
DT = 0.02
SUBSTEPS = 4

# The actor and the MuJoCo model share this 29-DoF joint order.
JOINT_NAMES = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)


def _inertia(rotor, intermediate, output, first, second):
  """Reflect a two-stage gearbox's inertias to the joint, in kg m²."""
  return rotor * (first * second)**2 + intermediate * second**2 + output


# Unitree motor groups in actuator order. The waist and ankles each use two 5020s.
_I5020 = _inertia(0.139e-4, 0.017e-4, 0.169e-4, 1 + 46 / 18, 1 + 56 / 16)
_MOTORS = (
  (r".*_(shoulder_(pitch|roll|yaw)|elbow|wrist_roll)", _I5020, 25),
  (r".*_hip_(pitch|yaw)|waist_yaw", _inertia(0.489e-4, 0.098e-4, 0.533e-4, 4.5, 1 + 48 / 22), 88),
  (r".*_(hip_roll|knee)", _inertia(0.489e-4, 0.109e-4, 0.738e-4, 4.5, 5), 139),
  (r".*_wrist_(pitch|yaw)", _inertia(0.068e-4, 0., 0., 5, 5), 5),
  (r"waist_(pitch|roll)", 2 * _I5020, 50),
  (r".*_ankle_(pitch|roll)", 2 * _I5020, 50),
)
_HOME = {
  "hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2,
  "shoulder_pitch": 0.35, "shoulder_roll": 0.18, "elbow": 0.87,
}


def _add_servos(spec):
  joints = spec.joints[1:]  # Skip the floating pelvis.
  if (tuple(j.name for j in joints) != JOINT_NAMES
      or spec.joints[0].type != mujoco.mjtJoint.mjJNT_FREE):
    raise ValueError("G1 XML must match the 29-joint order in the reference clips")
  home = {}
  for joint in joints:
    name = joint.name.removesuffix("_joint")
    kind = name.removeprefix("left_").removeprefix("right_")
    home[joint.name] = _HOME.get(kind, 0.) * (-1 if name == "right_shoulder_roll" else 1)

  omega = 10 * 2 * 3.1415926535  # 10 Hz, damping ratio 2.
  for pattern, inertia, limit in _MOTORS:
    kp, kd = inertia * omega**2, 4 * inertia * omega
    for joint in joints:
      if not re.fullmatch(pattern, joint.name.removesuffix("_joint")):
        continue
      joint.armature = inertia
      # Permit targets past the joint stops while limiting the applied torque.
      actuator = spec.add_actuator(
        name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
        biastype=mujoco.mjtBias.mjBIAS_AFFINE, forcelimited=True, forcerange=(-limit, limit),
        ctrllimited=False, ctrlrange=joint.range + np.array([-limit, limit]) / kp,
      )
      actuator.gainprm[0] = kp
      actuator.biasprm[1:3] = -kp, -kd
  if {a.name for a in spec.actuators} != set(home):
    raise ValueError("G1 actuator groups do not match the joints in g1.xml")
  spec.add_key(name="init_state", qpos=[0, 0, 0.8, 1, 0, 0, 0, *home.values()],
               ctrl=[home[a.name] for a in spec.actuators])


def load_robot(assets=ASSETS, *, visuals=False):
  """Load scene_g1_flat.xml (which includes g1.xml) and apply the nabla_amp settings."""
  scene = Path(assets).resolve() / SCENE
  for file in (scene, scene.with_name("g1.xml")):
    if not file.is_file():
      raise FileNotFoundError(f"Missing G1 XML: {file}")
  spec = mujoco.MjSpec.from_file(str(scene))
  spec.option.timestep = DT / SUBSTEPS
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.iterations = 10
  spec.option.ls_iterations = 20
  spec.option.ccd_iterations = 50
  floor = spec.geom("floor")
  floor.name = "terrain"
  floor.size[2] = 0.01
  for geom in spec.geoms:
    if geom.classname.name == "foot_capsule":
      geom.condim, geom.priority, geom.friction[0] = 3, 1, 0.6
    elif geom.name.endswith("_collision"):
      geom.condim, geom.priority = 1, 0
    elif geom.meshname and not visuals:
      spec.delete(geom)
  for sensor in spec.sensors:
    spec.delete(sensor)
  if visuals:
    spec.meshdir = str(scene.parent / spec.meshdir)
  else:
    for mesh in spec.meshes:
      spec.delete(mesh)
  _add_servos(spec)
  # The canonical MJCF expands includes and resolves capsule endpoints. Preserve
  # the full-precision servo gains and inertias separately from its rounded text.
  model = spec.compile()
  return dict(xml=spec.to_xml(), joints=np.array(JOINT_NAMES),
              body_names=tuple(model.body(i).name for i in range(1, model.nbody)),
              home=model.key_qpos[0, 7:].copy(), kp=model.actuator_gainprm[:, 0].copy(),
              kd=-model.actuator_biasprm[:, 2], armature=model.dof_armature.copy(), dt=DT)


def apply_parameters(model, robot):
  model.actuator_gainprm[:, 0] = robot["kp"]
  model.actuator_biasprm[:, 1] = -robot["kp"]
  model.actuator_biasprm[:, 2] = -robot["kd"]
  model.dof_armature[:] = robot["armature"]
  model.key_qpos[0, 7:] = robot["home"]
  mujoco.mj_setConst(model, mujoco.MjData(model))
