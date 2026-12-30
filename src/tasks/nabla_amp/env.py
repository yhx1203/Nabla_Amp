"""Batched nabla_amp environment for the official NablaPO window collector."""

import copy
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.tasks.api import ObsLayout, Segment

from src.assets.g1 import DT
from . import amp, motion, rewards


class State(NamedTuple):
  index: jax.Array
  group: jax.Array
  ep: jax.Array
  key: jax.Array
  q: jax.Array
  v: jax.Array
  warm: jax.Array
  prev_a: jax.Array
  target: jax.Array
  friction: jax.Array
  com: jax.Array
  bias: jax.Array
  command: jax.Array
  change_at: jax.Array
  push_at: jax.Array
  pose: motion.Pose
  history: jax.Array
  privileged: jax.Array
  noise: jax.Array
  windows: jax.Array
  route: jax.Array
  moving: jax.Array
  fallen: jax.Array
  stable: jax.Array
  grace: jax.Array
  contact_steps: jax.Array
  air_steps: jax.Array
  foot_force: jax.Array
  collision: jax.Array
  attempt_age: jax.Array
  start_force: jax.Array
  completed: jax.Array
  success: jax.Array


def route(group, pose):
  return (group != 0) & ((pose.height < 0.65) | (motion.alignment(pose.quat) < 0.7))


def moving(cmd):
  return (rewards.norm(cmd[:, :2]) > 0.1) | (jnp.abs(cmd[:, 2]) > 0.1)


def command(u, full):
  lo = jnp.where(full, jnp.array([-1., -1., -1.]), jnp.array([-0.5, -0.5, -1.]))
  hi = jnp.where(full, jnp.array([1.4, 1., 1.]), jnp.array([1., 0.5, 1.]))
  return jnp.where(u[:, 3:4] < 0.05, 0., lo + (hi - lo) * u[:, :3])


def pushes(s, v, ep, stable, u):
  """World velocity kicks, with root angular velocity stored in the pelvis frame."""
  due = ep >= s.push_at
  walk = due & (s.group == 0)
  strong = due & (s.group > 0) & (stable >= 25) & (ep <= 600)
  dv = (2 * u[:, :6] - 1) * jnp.array([1., 0.5, 0.4, 0.52, 0.52, 0.78])
  xy = jnp.where(u[:, :2] < 0.5, -1., 1.) * jnp.array([4., 2.])
  flip = (rewards.norm(v[:, :2]) > 0.2) & ((v[:, :2] * xy).sum(-1) < 0)
  kick = jnp.zeros_like(dv).at[:, :2].set(jnp.where(flip[:, None], -xy, xy))
  kick = kick.at[:, 5].set(6 * u[:, 5] - 3)
  delta = jnp.where(walk[:, None], dv, jnp.where(strong[:, None], kick, 0.))
  at = jnp.where(walk, ep + 50 + (101 * u[:, 6]).astype(jnp.int32), s.push_at)
  return delta, jnp.where(strong, 1001, at)


class NablaAmpEnv:
  batched = True
  dt = DT
  action_dim = 29
  max_reward = 0.1
  wm_state = None
  row_groups = 2
  hazard_thresholds = ()
  reward = rewards.reward

  def __init__(self, cfg, data, physics):
    self.cfg, self.data, self.physics = cfg, data, physics
    m = physics.model
    self.ids = jnp.array([m.body(str(name)).id for name in data["bodies"]])
    self.soles = jnp.array([m.site(f"{s}_foot").pos for s in ("left", "right")], jnp.float32)
    self.imu_offset = jnp.asarray(m.site("imu_in_pelvis").pos, jnp.float32)
    order = np.argsort(m.actuator_trnid[:, 0])
    self.kp = jnp.asarray(data["kp"][order], jnp.float32)
    self.kd = jnp.asarray(data["kd"][order], jnp.float32)
    self.effort = jnp.asarray(m.actuator_forcerange[order, 1], jnp.float32)
    self.action_scale = 0.25 * self.effort / self.kp
    self.action_origin = jnp.asarray(data["home"], jnp.float32)
    limits = jnp.asarray(m.jnt_range[1:], jnp.float32)
    mid = limits.mean(-1)
    self.lo, self.hi = mid + 0.9 * (limits.T - mid)
    # Each input block already includes its own 4-frame history.
    self.noise_scale = jnp.repeat(jnp.array([0.2, 0.05, 0., 0.01, 1.5, 0.]),
                                  np.array([3, 3, 3, 29, 29, 29]), total_repeat_length=96)
    terms = tuple(Segment(name, 4 * size) for name, size in zip(
      ("base_ang_vel", "projected_gravity", "command", "joint_pos", "joint_vel", "actions"),
      (3, 3, 3, 29, 29, 29)))
    extras = tuple(Segment(name, 4 * size) for name, size in zip(
      ("base_lin_vel", "foot_height", "foot_air_time", "foot_contact", "foot_contact_forces",
       "recovery_route"), (3, 2, 2, 2, 6, 1)))
    self.obs = ObsLayout(terms, 1, (), critic=terms + extras, actor_norm="running")

  def tables(self):
    return {"frames": jnp.asarray(np.concatenate((self.data["walk"], self.data["recovery"]))),
            "full_speed": jnp.bool_(False)}

  def bind(self, tables):
    e = copy.copy(self)
    e.frames = tables["frames"]
    e.full_speed = tables["full_speed"]
    e.amp = tables["aux/" + amp.NAME]
    return e

  def reset(self, keys, starts):
    # The library sampler supplies a uniform all-clip frame for mixed starts.
    # Assign by lane so asynchronous falls cannot change the 2:1:1 split.
    n = starts.shape[0]
    keys = jax.vmap(jax.random.split)(keys)
    u = jax.vmap(lambda k: jax.random.uniform(k, (138,)))(keys[:, 0])
    rank = (jnp.arange(n) + 0.5) / n if n >= 4 else u[:, 0]
    group = jnp.where(rank < 0.5, 0, jnp.where(rank < 0.75, 1, 2))
    nw, nr = len(self.data["walk"]), len(self.data["recovery"])
    subset = jnp.where(group == 0, u[:, 1] * nw, nw + u[:, 2] * nr)
    index = jnp.where(group == 2, starts, subset.astype(jnp.int32))
    frame = self.frames[index]
    q = jnp.concatenate((frame[:, :7], frame[:, 13:42].clip(self.lo, self.hi)), -1)
    v = jnp.concatenate((frame[:, 7:13], frame[:, 42:]), -1)
    com = (u[:, 3:6] - 0.5) * 0.1
    friction = 0.3 + u[:, 6] * 1.3
    bias = (u[:, 7:36] - 0.5) * 0.03
    cmd = command(u[:, 36:40], self.full_speed)
    change = 150 + (u[:, 40] * 251).astype(jnp.int32)
    push_at = jnp.where(group == 0, 50, 150) + (u[:, 41] * 101).astype(jnp.int32)
    p = motion.pose(q, v, self.physics.reset(q, v, com), self.ids, self.soles)
    route0 = route(group, p)
    zero = jnp.zeros(n, jnp.int32)
    actions = jnp.zeros((n, self.action_dim))
    frame = motion.policy_frame(q, v, cmd, self.action_origin, actions)
    steps = jnp.zeros((n, 2), jnp.int32)
    feet = jnp.zeros((n, 2, 3))
    extra = motion.privileged_frame(q, v, self.imu_offset, p.foot_height, steps * self.dt,
                                    steps > 0, feet, route0)
    noise = (2 * u[:, 42:138] - 1) * self.noise_scale
    descriptor = jnp.concatenate((p.motion, route0[:, None]), -1)
    return State(
      index=index, group=group, ep=zero, key=keys[:, 1], q=q, v=v, warm=jnp.zeros_like(v),
      prev_a=actions, target=actions + self.action_origin, friction=friction, com=com, bias=bias,
      command=cmd, change_at=change, push_at=push_at, pose=p,
      history=jnp.repeat(frame[:, None], 4, 1), noise=jnp.repeat(noise[:, None], 4, 1),
      privileged=jnp.repeat(extra[:, None], 4, 1),
      windows=jnp.repeat(descriptor[:, None], amp.HISTORY, 1), route=route0, moving=moving(cmd),
      fallen=zero, stable=zero, grace=zero + 75, contact_steps=steps, air_steps=steps,
      foot_force=feet, collision=zero > 0, attempt_age=zero - 1,
      start_force=jnp.zeros(n), completed=zero > 0, success=zero > 0,
    )

  def with_age(self, state, ages):
    # Commands, push timers and the AMP history all start at the actual reset.
    return state

  def policy_obs(self, state, keys):
    x = motion.flatten_history(state.history + state.noise)
    return x, x[:, :0]

  def critic_obs(self, state):
    return jnp.concatenate((motion.flatten_history(state.history),
                            motion.flatten_history(state.privileged, (3, 5, 7, 9, 15))), axis=-1)

  def batch_step(self, s, action):
    ep = s.ep + 1
    keys = jax.vmap(jax.random.split)(s.key)
    u = jax.vmap(lambda k: jax.random.uniform(k, (108,)))(keys[:, 0])
    target = self.action_origin + self.action_scale * action - s.bias
    force = self.amp["force"]
    q, v, warm, kin, feet, contact, collision = self.physics.step(s, target, force * s.route)
    p = motion.pose(q, v, kin, self.ids, self.soles)
    recovering = route(s.group, p)
    fell = (q[:, 2] < 0.5) | (motion.alignment(q[:, 3:7]) < np.cos(np.deg2rad(70)))
    fallen = jnp.where(fell, s.fallen + 1, 0)
    upright = (p.height > 0.72) & (motion.alignment(p.quat) > 0.8)
    stable = jnp.where(upright & ~fell, s.stable + 1, 0)
    grace = jnp.where(~recovering & (upright | (s.grace >= 25)), s.grace + 1, 0)
    delta, push_at = pushes(s, v, ep, stable, u[:, :7])
    if self.cfg.pushes:
      v = v.at[:, :3].add(delta[:, :3])
      v = v.at[:, 3:6].add(motion.rotate(q[:, 3:7], delta[:, 3:6], inverse=True))
    change = ep >= s.change_at
    cmd = jnp.where(change[:, None], command(u[:, 7:11], self.full_speed), s.command)
    change_at = jnp.where(change, ep + 150 + (251 * u[:, 11]).astype(jnp.int32), s.change_at)
    frame = motion.policy_frame(q, v, cmd, self.action_origin, action)
    air_steps = jnp.where(contact, 0, s.air_steps + 1)
    extra = motion.privileged_frame(q, v, self.imu_offset, p.foot_height, air_steps * self.dt,
                                    contact, feet, recovering)
    noise = (2 * u[:, 12:] - 1) * self.noise_scale
    desc = jnp.concatenate((p.motion, recovering[:, None]), -1)

    # One attempt per episode. A success must start by 5 s and last 0.5 s.
    begin = s.route & (s.attempt_age == -1)
    age = jnp.where(begin, 0, s.attempt_age)
    age += (age >= 0).astype(jnp.int32)
    success = (age >= 25) & (stable >= 25)
    done = (fallen >= 250) | (ep >= 1000)
    completed = (age >= 0) & (success | done | (age >= 274))
    return s._replace(
      q=q, v=v, warm=warm, ep=ep, key=keys[:, 1], prev_a=action, target=target, pose=p,
      command=cmd, change_at=change_at, push_at=push_at,
      history=jnp.concatenate((s.history[:, 1:], frame[:, None]), axis=1),
      privileged=jnp.concatenate((s.privileged[:, 1:], extra[:, None]), axis=1),
      noise=jnp.concatenate((s.noise[:, 1:], noise[:, None]), axis=1),
      windows=jnp.concatenate((s.windows[:, 1:], desc[:, None]), axis=1),
      route=recovering, moving=moving(s.command), fallen=fallen, stable=stable, grace=grace,
      contact_steps=jnp.where(jnp.abs(feet[..., 2]) > 0., s.contact_steps + 1, 0),
      air_steps=air_steps,
      foot_force=feet, collision=collision, attempt_age=jnp.where(completed, -2, age),
      start_force=jnp.where(begin, force, s.start_force), completed=completed, success=success,
    )

  def terminated(self, state):
    return (state.fallen > 0) & ((state.group == 0) | (state.fallen >= 250))

  def truncated(self, state):
    return state.ep >= 1000

  def amp_active(self, state):
    return (state.ep >= amp.HISTORY - 1) & (state.route | state.moving)

  def aux_record(self, state):
    return dict(windows=state.windows, active=self.amp_active(state), completed=state.completed,
                success=state.success, start_force=state.start_force)

  def row_group(self, state):
    return state.route.astype(jnp.int32)

  def compact(self, state):
    return state._asdict()

  def restore(self, row):
    return State(**row)
