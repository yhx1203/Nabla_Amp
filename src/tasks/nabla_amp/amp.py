"""Differentiable 10-frame style reward and the NablaPO auxiliary learner."""

import jax
import jax.numpy as jnp
import optax
from nablapo.nets.mlp import mlp_init

HISTORY = 10
WIDTH = 89  # 88 motion features and a binary head selector
NAME = "nabla_amp"


def normalize(windows, state):
  x = (windows[..., :-1] - state["mean"]) * jax.lax.rsqrt(state["var"] + 1e-8)
  return jnp.concatenate((x.clip(-5, 5), windows[..., -1:]), axis=-1)


def score(params, windows):
  x = windows.reshape((windows.shape[0], -1))
  for w, b in params[:-1]:
    x = jax.nn.relu(x @ w + b)
  scores = x @ params[-1][0] + params[-1][1]
  return jnp.where(windows[:, -1, -1] > 0.5, scores[:, 1], scores[:, 0])


def style_reward(state, windows):
  # NablaPO differentiates w.r.t. simulated motion, holding the discriminator fixed.
  value = score(state["params"], normalize(windows, state))
  return 0.1 * jax.nn.relu(1 - 0.25 * (value - 1) ** 2)


def discriminator_loss(params, policy, expert):
  fake, real = score(params, policy), score(params, expert)
  mse = 0.5 * ((fake + 1) ** 2 + (real - 1) ** 2).mean()
  g = jax.grad(lambda x: score(params, x).sum())(expert)[..., :-1]
  penalty = 10 * jnp.sum(g ** 2, axis=(1, 2)).mean()
  return mse + penalty


def update_force(state, record):
  """Count one result per attempt at this force. Persist the 128 most recent results."""
  valid = record["completed"] & (record["start_force"] == state["force"])
  valid = valid.flatten()
  outcomes = record["success"].flatten()
  count = valid.sum()
  # Put the latest valid results first, then fill the tail with previous ones.
  idx = jnp.nonzero(valid[::-1], size=128, fill_value=0)[0]
  i = jnp.arange(128)
  buf = jnp.where(i < count, outcomes[::-1][idx], state["outcomes"][jnp.maximum(i - count, 0)])
  filled = jnp.minimum(128, state["attempts"] + count)
  drop = (filled == 128) & (buf.sum() > 0.8 * 128) & (state["force"] > 0)
  return dict(force=jnp.maximum(0.0, state["force"] - 20.0 * drop),
              outcomes=jnp.where(drop, False, buf), attempts=jnp.where(drop, 0, filled))


def append_replay(state, windows, active, key, limit):
  """Insert complete, nonterminal windows. Keep several updates in the FIFO even at 4096 x 32."""
  replay = state["replay"]
  capacity = replay.shape[0]
  active = active.reshape(-1)
  k = min(active.size, capacity, limit)
  count = active.sum(dtype=jnp.int32)
  # Shuffle indices only. Never materialize a shuffled copy of all H x N windows.
  order = jnp.arange(active.size)
  if k < active.size:
    order = jax.lax.cond(count > k, lambda x: jax.random.permutation(key, x), lambda x: x, order)
  src = order[jnp.nonzero(active[order], size=k, fill_value=0)[0]]
  values = jax.lax.stop_gradient(windows.reshape(-1, HISTORY, WIDTH)[src])
  n = jnp.minimum(count, k)
  slots = jnp.arange(k)
  dst = jnp.where(slots < n, (state["replay_pos"] + slots) % capacity, capacity)
  return dict(replay=replay.at[dst].set(values, mode="drop"),
              replay_pos=(state["replay_pos"] + n) % capacity,
              replay_size=jnp.minimum(capacity, state["replay_size"] + n))


class AmpLearner:
  """Update the discriminator and keep the replay buffer in memory during training."""

  def init(self, key, env):
    self.expert = jnp.asarray(env.data["expert"])
    self.starts = jnp.asarray(env.data["starts"], jnp.int32)
    self.counts = jnp.asarray(env.data["counts"], jnp.int32)
    self.batch_size = env.cfg.amp_batch_size
    self.discriminator_steps = env.cfg.amp_discriminator_steps
    self.insert_limit = env.cfg.amp_replay_insert_size
    self.optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-4, weight_decay=1e-4))
    params = mlp_init(key, [HISTORY * WIDTH, 1024, 512, 256, 2], init="he", out_scale=0.1)
    return dict(params=params, opt=self.optimizer.init(params),
                replay=jnp.zeros((env.cfg.amp_replay_buffer_size, HISTORY, WIDTH), jnp.float32),
                replay_pos=jnp.int32(0), replay_size=jnp.int32(0),
                mean=jnp.zeros(WIDTH - 1), var=jnp.ones(WIDTH - 1), count=jnp.float32(1e-4),
                force=jnp.float32(env.cfg.assistance_n), attempts=jnp.int32(0),
                outcomes=jnp.zeros(128, dtype=bool), loss=jnp.float32(0), updates=jnp.int32(0))

  def sample_expert(self, key, route):
    # Each start is a complete single-clip window. Sample from the matching head.
    start = jax.random.randint(key, route.shape, 0, self.counts[route])
    start = self.starts[start + route * self.counts[0]]
    return self.expert[start[:, None] + jnp.arange(HISTORY)]

  def update(self, state, batch, key):
    record = batch["aux"]
    # Insert and count recovery attempts once per rollout, regardless of how many times we train.
    keys = jax.random.split(key, 1 + 2 * self.discriminator_steps)
    replay = append_replay(state, record["windows"], record["active"] & ~batch["done"],
                           keys[0], self.insert_limit)
    state = {**state, **update_force(state, record), **replay}

    def fit(s, sample_keys):
      policy_key, expert_key = sample_keys
      ids = jax.random.randint(policy_key, (self.batch_size,), 0, s["replay_size"])
      policy = s["replay"][ids]
      expert = self.sample_expert(expert_key, policy[:, -1, -1].astype(jnp.int32))
      x = jnp.concatenate((policy, expert))[..., :-1].reshape(-1, WIDTH - 1)
      delta = x.mean(0) - s["mean"]
      count = s["count"] + x.shape[0]
      r = x.shape[0] / count
      var = (1 - r) * s["var"] + r * x.var(0) + r * (1 - r) * delta ** 2
      s = {**s, "mean": s["mean"] + delta * r, "var": var, "count": count}
      loss, grad = jax.value_and_grad(discriminator_loss)(
        s["params"], normalize(policy, s), normalize(expert, s))
      updates, opt = self.optimizer.update(grad, s["opt"], s["params"])
      return {**s, "params": optax.apply_updates(s["params"], updates), "opt": opt,
              "updates": s["updates"] + 1}, loss

    def train(s):
      # Draw fresh paired batches inside the loop. Only the scalar losses are stacked.
      s, losses = jax.lax.scan(fit, s, (keys[1::2], keys[2::2]))
      return {**s, "loss": losses.mean()}

    return jax.lax.cond(state["replay_size"] > 0, train, lambda s: s, state)
