"""Single-robot nabla_amp simulation using the CPU MuJoCo API."""

from pathlib import Path

import mujoco
import numpy as np

from deploy.nabla_amp.sim2sim.g1 import (
    JOINT_NAMES, NUM_JOINTS, OBS_DIM, DeployParameters, build_observation,
)
from deploy.nabla_amp.sim2sim.policy import load_policy
from src.assets.g1 import ASSETS, DT, MOTIONS, SUBSTEPS, apply_parameters, load_robot


def build_model(assets: Path = ASSETS, *, visuals=False) -> mujoco.MjModel:
    robot = load_robot(assets, visuals=visuals)
    model = mujoco.MjModel.from_xml_string(robot["xml"])
    apply_parameters(model, robot)
    return model


def check_joints(model):
    names = tuple(model.joint(i).name for i in range(1, model.njnt))
    if (model.nq, model.nv) != (36, 35) or names != JOINT_NAMES:
        raise ValueError("Expected a free-base G1 with the nabla_amp joint order")


def controller(model):
    check_joints(model)
    # Actuators are grouped by motor type, but the policy uses joint order.
    motor_joint = model.actuator_trnid[:, 0] - 1
    if (not np.array_equal(np.sort(motor_joint), np.arange(NUM_JOINTS))
            or not np.isclose(model.opt.timestep * SUBSTEPS, DT)
            or not model.nkey):
        raise ValueError("Expected 29 G1 position actuators, a home pose and 200 Hz physics")
    order = np.argsort(motor_joint)
    kp = model.actuator_gainprm[order, 0]
    kd = -model.actuator_biasprm[order, 2]
    effort = model.actuator_forcerange[order, 1]
    if (np.any(kp <= 0) or np.any(kd < 0) or np.any(effort <= 0)
            or not np.allclose(model.actuator_biasprm[order, 1], -kp)
            or not model.actuator_forcelimited.all()):
        raise ValueError("Invalid G1 position actuator gains or torque limits")
    params = DeployParameters(*(np.asarray(x, np.float32) for x in (
        model.key_qpos[0, 7:], 0.25 * effort / kp, kp, kd)))
    return motor_joint, params


def fallen_pose(assets=ASSETS):
    # Start at rest in a low, nearly motionless frame of a real recovery clip.
    directory = Path(assets) / MOTIONS / "Recovery"
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as clip:
            height = clip["body_pos_w"][:, 0, 2]
            low = np.flatnonzero(height < 0.25)
            if len(low):
                i = low[np.linalg.norm(clip["joint_vel"][low], axis=1).argmin()]
                return np.r_[0, 0, height[i], clip["body_quat_w"][i, 0], clip["joint_pos"][i]]
    raise ValueError(f"No fallen pose in {directory}")


class History:
    def __init__(self, obs_dim):
        if obs_dim not in (OBS_DIM, OBS_DIM * 4):
            raise ValueError(f"Unsupported observation width: {obs_dim}")
        self.frames = np.empty((obs_dim // OBS_DIM, OBS_DIM), np.float32)
        self.fresh = True

    def push(self, frame):
        if self.fresh:
            self.frames[:] = frame
            self.fresh = False
        else:
            self.frames[:-1] = self.frames[1:]
            self.frames[-1] = frame
        # History is grouped by observation term, then by time (oldest to newest).
        terms = np.split(self.frames, (3, 6, 9, 38, 67), axis=1)
        return np.concatenate([t.ravel() for t in terms])


class Simulation:
    def __init__(self, checkpoint: Path, *, start="stand", assets=ASSETS, foot_friction=None,
                 visuals=False):
        self.assets = assets
        self.model = build_model(assets, visuals=visuals)
        if foot_friction is not None:
            if not np.isfinite(foot_friction) or foot_friction <= 0:
                raise ValueError("--foot-friction must be finite and positive")
            for side in ("left", "right"):
                for i in range(1, 8):
                    self.model.geom(f"{side}_foot{i}_collision").friction[0] = foot_friction
        self.motor_joint, defaults = controller(self.model)
        self.actor, self.params = load_policy(checkpoint, defaults)
        self.data = mujoco.MjData(self.model)
        self.joint_pos = self.data.qpos[7:]
        self.joint_vel = self.data.qvel[6:]
        self.quaternion_wxyz = self.data.qpos[3:7]
        self.angular_velocity = self.data.qvel[3:6]
        self.last_action = np.zeros(NUM_JOINTS, np.float32)
        self.reset(start)

    def reset(self, start="stand"):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        if start == "fallen":
            self.data.qpos[:] = fallen_pose(self.assets)
        self.data.ctrl[:] = self.joint_pos[self.motor_joint]
        mujoco.mj_forward(self.model, self.data)
        self.last_action.fill(0)
        self.history = History(self.actor.obs_dim)

    def step(self, command):
        frame = build_observation(self, command, self.last_action, self.params.default_pos)
        action = self.actor(self.history.push(frame))
        if action.shape != (NUM_JOINTS,) or not np.isfinite(action).all():
            raise FloatingPointError("Expected 29 finite policy actions")
        self.last_action[:] = action
        target = self.params.default_pos + self.params.action_scale * action
        # MuJoCo applies the position servo and effort limit at each 5 ms substep.
        self.data.ctrl[:] = target[self.motor_joint]
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        if (not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                or self.data.warning.number[mujoco.mjtWarning.mjWARN_BADQPOS:].any()):
            raise FloatingPointError("Unstable MuJoCo state or invalid control")

    def velocity(self):
        """Horizontal velocity in the heading frame and body angular velocity about z."""
        w, x, y, z = self.quaternion_wxyz
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, s = np.cos(yaw), np.sin(yaw)
        vx, vy = self.data.qvel[:2]
        return np.array([c * vx + s * vy, -s * vx + c * vy, self.angular_velocity[2]])
