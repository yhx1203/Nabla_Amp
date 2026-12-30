"""Batched quaternion math and the nabla_amp policy and AMP observation layouts."""

from typing import NamedTuple

import jax.numpy as jnp


def rotate(q, x, inverse=False, *, xp=jnp):
  xyz = q[..., 1:]
  t = 2 * xp.cross(xyz, x)
  return x + (-1 if inverse else 1) * q[..., :1] * t + xp.cross(xyz, t)


def yaw(q, *, xp=jnp):
  w, x, y, z = xp.moveaxis(q, -1, 0)
  return xp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def heading(q, *, xp=jnp):
  half = yaw(q, xp=xp) / 2
  zero = xp.zeros_like(half)
  return xp.stack((xp.cos(half), zero, zero, xp.sin(half)), -1)


def roll(q):
  w, x, y, z = jnp.moveaxis(q, -1, 0)
  return jnp.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))


def alignment(q):
  return 1 - 2 * jnp.sum(q[..., 1:3] ** 2, -1)


def policy_frame(q, v, command, home, action):
  gravity = rotate(q[:, 3:7], jnp.array([0., 0., -1.]), inverse=True)
  return jnp.concatenate((v[:, 3:6], gravity, command, q[:, 7:] - home, v[:, 6:], action), -1)


def flatten_history(history, splits=(3, 6, 9, 38, 67)):
  # Concatenate all four frames of each term before the next term.
  return jnp.concatenate([t.reshape(history.shape[0], -1)
                          for t in jnp.split(history, splits, axis=2)], axis=1)


def privileged_frame(q, v, imu_offset, foot_height, air_time, contact, forces, route):
  """Privileged G1 observations for the critic."""
  # The velocimeter sits off the pelvis origin and measures in its local frame.
  velocity = rotate(q[:, 3:7], v[:, :3], inverse=True) + jnp.cross(v[:, 3:6], imu_offset)
  log_force = jnp.sign(forces) * jnp.log1p(jnp.abs(forces))
  return jnp.concatenate((velocity, foot_height, air_time, contact,
                          log_force.reshape(q.shape[0], 6), route[:, None]), axis=-1)


class Pose(NamedTuple):
  height: jnp.ndarray
  quat: jnp.ndarray
  velocity: jnp.ndarray
  yaw_rate: jnp.ndarray
  feet_quat: jnp.ndarray
  foot_height: jnp.ndarray
  sole_velocity: jnp.ndarray
  motion: jnp.ndarray


def amp_features(pos, torso, h, linear, angular, joints, joint_vel, *, xp=jnp):
  """Same 88 features for NumPy reference clips and differentiable JAX rollouts."""
  axes = rotate(torso[:, None], xp.eye(3, dtype=torso.dtype)[xp.array([0, 2])], xp=xp)
  axes = rotate(h[:, None], axes, inverse=True, xp=xp)
  offsets = rotate(torso[:, None], pos - pos[:, :1], inverse=True, xp=xp)
  return xp.concatenate((
    axes.reshape(len(pos), 6), rotate(torso, linear, True, xp=xp),
    rotate(torso, angular, True, xp=xp), joints, joint_vel, offsets.reshape(len(pos), -1),
  ), -1)


def pose(q, v, kin, ids, sole_offsets):
  """ids are torso, pelvis, ankles and elbows. cvel is about the root subtree COM."""
  pos, quat, cvel, subtree_com = kin
  pos, quat, cvel = pos[:, ids], quat[:, ids], cvel[:, ids]
  ang = cvel[..., :3]
  linear = cvel[..., 3:] + jnp.cross(ang, pos - subtree_com[:, 1:2])
  torso = quat[:, 0]
  h = heading(torso)
  motion = amp_features(pos, torso, h, linear[:, 0], ang[:, 0], q[:, 7:], v[:, 6:])
  feet = quat[:, 2:4]
  foot_offsets = rotate(feet, sole_offsets)
  height = pos[:, 2:4, 2] + foot_offsets[..., 2]
  sole = linear[:, 2:4] + jnp.cross(ang[:, 2:4], foot_offsets)
  return Pose(pos[:, 0, 2], torso, rotate(h, linear[:, 0], True), ang[:, 0, 2],
              feet, height, sole, motion)
