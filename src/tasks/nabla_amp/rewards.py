"""nabla_amp task rewards. Hard episode decisions stay discrete in the forward pass."""

import jax
import jax.numpy as jnp

from .amp import style_reward
from .motion import alignment, roll, yaw


def norm(x):
  # Keep gradients finite at a perfect match or a stationary foot.
  return jnp.sqrt(jnp.sum(x * x, axis=-1) + 1e-12)


def reward(env, prev, state, action):
  p, cmd = state.pose, prev.command
  standing = (norm(cmd[:, :2]) < 0.1) & (jnp.abs(cmd[:, 2]) < 0.1)
  dv = cmd[:, :2] - p.velocity[:, :2]
  dy = cmd[:, 2] - p.yaw_rate
  ev, ew = norm(dv), jnp.abs(dy)
  tracking = 1.2 * (jnp.exp(-4 * jnp.where(standing, jnp.abs(dv).sum(-1), ev ** 2))
                    + jnp.exp(-4 * jnp.where(standing, ew, ew ** 2)))
  hard = 0.5 * (jnp.exp(-10 * ev) + jnp.exp(-10 * ew)) - 0.2 * (ev + ew)
  tracking += 0.5 * jnp.any(cmd != 0, -1) * hard

  w, x, y, z = p.quat.T
  pitch = jnp.arcsin(jnp.clip(2 * (w * y - x * z), -0.999999, 0.999999))
  posture = 0.8 * jnp.exp(-10 * (jnp.abs(roll(p.quat)) + jnp.abs(pitch)))
  posture += 0.5 * jnp.exp(-jnp.sum(state.v[:, 3:5] ** 2, -1) / jnp.pi ** 2)
  delta = yaw(p.feet_quat) - yaw(p.quat)[:, None]
  angle = jnp.abs(jnp.arctan2(jnp.sin(delta), jnp.cos(delta)))
  feet = jnp.abs(roll(p.feet_quat)) + (jnp.abs(cmd[:, 2:3]) < 0.1) * angle
  posture += 0.2 * jnp.exp(-2 * feet.sum(-1))
  slip = (norm(p.sole_velocity[..., :2]) * (state.contact_steps > 0)).sum(-1)
  stumble = (norm(state.foot_force[..., :2]) > 5 * jnp.abs(state.foot_force[..., 2]) + 1e-5).any(-1)
  support = (state.contact_steps.min(-1) > 25) & (state.grace > 75) & ~standing
  speed = norm(p.velocity[:, :2])
  slow = (speed < 0.1).astype(jnp.float32)
  # The measured double-support penalty has a step at 0.1 m/s. Give the
  # backward pass a slope near it without changing its forward value.
  soft = jax.nn.sigmoid(30 * (0.1 - speed))
  slow = jax.lax.stop_gradient(slow - soft) + soft

  qj = state.q[:, 7:]
  dev = jnp.abs(qj - env.action_origin)
  limit = (jax.nn.relu(env.lo - qj) + jax.nn.relu(qj - env.hi)).sum(-1)
  torque = (env.kp * (state.target - qj) - env.kd * state.v[:, 6:]).clip(-env.effort, env.effort)
  walk = tracking + posture - 100 * support * slow - 2 * stumble - 0.25 * slip
  walk -= (0.01 + 0.3 * standing) * dev.sum(-1) + 0.1 * dev[:, 12:15].sum(-1)
  walk -= 1e-6 * (torque ** 2).sum(-1) + 2 * limit
  recovery = jnp.exp(-((p.height - 0.81) / 0.3) ** 2) - 5 * jax.nn.relu(p.velocity[:, 2] - 1.1) - 10 * limit
  acc = (state.v[:, 6:] - prev.v[:, 6:]) / env.dt
  common = -0.1 * state.collision - 200 * env.terminated(state)
  common -= 2.5e-7 * (acc ** 2).sum(-1) + 0.01 * ((action - prev.prev_a) ** 2).sum(-1)
  task = env.dt * (common + jnp.where(state.route, recovery, walk))
  style = style_reward(env.amp, state.windows)
  active = env.amp_active(state) & ~env.terminated(state) & ~env.truncated(state)
  total = jnp.where(active, 0.75 * task + 0.25 * style, task)
  # The trainer divides all logged terms by max_reward. Keep fractions and
  # slip speed in their original units, independent of the reward scale.
  upright = (p.height > 0.72) & (alignment(p.quat) > 0.8)
  return total, {"task": task, "style": jnp.where(active, style, 0.),
                 "recovering": env.max_reward * state.route, "upright": env.max_reward * upright,
                 "slip": env.max_reward * slip}
