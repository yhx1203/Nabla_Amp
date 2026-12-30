"""Joint order, controller parameters and observations for the G1 actor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.assets.g1 import JOINT_NAMES

NUM_JOINTS = len(JOINT_NAMES)
OBS_DIM = 96
OBSERVATION_NAMES = (
    "base_ang_vel",
    "projected_gravity",
    "command",
    "joint_pos",
    "joint_vel",
    "actions",
)


class PolicyState(Protocol):
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    quaternion_wxyz: np.ndarray
    angular_velocity: np.ndarray


@dataclass(frozen=True)
class DeployParameters:
    default_pos: np.ndarray
    action_scale: np.ndarray
    kp: np.ndarray
    kd: np.ndarray


def projected_gravity(quaternion_wxyz: np.ndarray) -> np.ndarray:
    """Rotate world gravity [0, 0, -1] into the pelvis frame."""

    quat = np.asarray(quaternion_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm < 1.0e-8:
        raise FloatingPointError("Received a zero-norm IMU quaternion.")
    w, x, y, z = quat / norm
    return np.array(
        [
            -2.0 * (x * z - y * w),
            -2.0 * (y * z + x * w),
            -(1.0 - 2.0 * (x * x + y * y)),
        ],
        dtype=np.float32,
    )


def build_observation(
    state: PolicyState,
    command: np.ndarray,
    last_action: np.ndarray,
    default_pos: np.ndarray,
) -> np.ndarray:
    observation = np.concatenate(
        (
            state.angular_velocity.astype(np.float32),
            projected_gravity(state.quaternion_wxyz),
            command.astype(np.float32),
            state.joint_pos.astype(np.float32) - default_pos,
            state.joint_vel.astype(np.float32),
            last_action.astype(np.float32),
        )
    )
    if observation.shape != (OBS_DIM,) or not np.all(np.isfinite(observation)):
        raise FloatingPointError("Invalid G1 policy observation.")
    return observation
