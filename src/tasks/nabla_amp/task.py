"""Register the nabla_amp task with NablaPO."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from nablaengine import jax_ffi
from nablapo import __version__
from nablapo.config.schema import opt
from nablapo.core import aux
from nablapo.tasks import registry
from nablapo.tasks.api import Built, SamplerSpace, Task

from . import amp
from .env import NablaAmpEnv
from .physics import G1Physics, load_assets


@dataclass(frozen=True)
class NablaAmpConfig:
  family: str = opt("nabla_amp", "G1 velocity tracking and recovery", choices=("nabla_amp",))
  physics: str = opt("engine", "NablaEngine forest with per-world wrenches", choices=("engine",))
  assets: str = opt("src/assets", "Directory containing the G1 XML and reference motion folders")
  pushes: bool = opt(True, "Apply walking perturbations and strong recovery pushes")
  assistance_n: float = opt(200.0, "Initial upward force at the head in newtons", min=0.)
  warmup_updates: int = opt(0, "Updates before widening the command range", min=0)
  amp_batch_size: int = opt(24576, "Policy windows per discriminator step, each paired with an expert", min=1)
  amp_discriminator_steps: int = opt(20, "Discriminator optimizer steps per training update", min=1)
  amp_replay_buffer_size: int = opt(100000, "Capacity in complete 10-frame policy windows", min=1)
  amp_replay_insert_size: int = opt(8192, "Maximum new policy windows retained per update", min=1)


class NablaAmpTask(Task):
  name = "nabla_amp"
  Config = NablaAmpConfig
  actor_family = "mlp"

  def __init__(self, cfg):
    super().__init__(cfg)
    self.data = load_assets(cfg.assets)

  def build(self, ctx):
    data = self.data
    if jax.default_backend() != "gpu":
      raise RuntimeError("NablaEngine requires a visible CUDA GPU. Check nvidia-smi and JAX.")
    physics = G1Physics(data)
    env = NablaAmpEnv(self.cfg, data, physics)
    record = {"physics": {"backend": "engine", **{k: physics.info.get(k) for k in
                          ("engine", "version", "key", "arch", "maxcon", "nefc")}},
              "clips": len(data["clips"]), "frames": len(data["expert"]),
              "reference_clips": data["clips"].tolist()}
    n = len(data["walk"]) + len(data["recovery"])
    space = SamplerSpace("library", n, bin_size=1, valid=np.ones(n, dtype=bool))
    return Built(env, space, record, tuple(ctx["batch_sizes"]),
                 jax_ffi.remat_policy(), lambda: jax_ffi.read_diagnostics(reset=True))

  def on_update(self, it, tables, outs):
    changes = {"full_speed": jnp.bool_(it >= self.cfg.warmup_updates)} if (
      outs is None or it == self.cfg.warmup_updates) else {}
    metrics = {}
    if outs is not None and (it <= 3 or (it - 1) % 10 == 0):
      s = tables["aux/" + amp.NAME]
      metrics = {"amp_loss": float(s["loss"]), "amp_updates": int(s["updates"]),
                 "amp_replay_size": int(s["replay_size"]),
                 "assistance_n": float(s["force"]), "attempts": int(s["attempts"])}
      if not np.isfinite(metrics["amp_loss"]):
        raise FloatingPointError("Non-finite AMP loss")
    return changes, metrics

  def policy_spec(self, env):
    return {
      "library_version": __version__,
      "robot": {"model": "nabla_amp_g1", "joint_names": env.data["joints"].tolist(),
                "kp": env.kp, "kd": env.kd, "effort_limit": env.effort, "default_pose": env.action_origin},
      "control": {"dt": env.dt, "action_mode": "absolute", "action_origin": env.action_origin,
                  "action_scale": env.action_scale},
    }


def register():
  registry.register(NablaAmpTask.name, NablaAmpTask)
  learner = amp.AmpLearner()
  aux.register_aux(amp.NAME, learner.init, learner.update)
