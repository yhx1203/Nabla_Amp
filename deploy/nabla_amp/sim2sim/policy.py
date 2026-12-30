"""CPU actors for standalone G1 simulation. No training environment is created."""

import json
from pathlib import Path

import numpy as np

from deploy.nabla_amp.sim2sim.g1 import (
    JOINT_NAMES, NUM_JOINTS, OBS_DIM, OBSERVATION_NAMES, DeployParameters,
)

HISTORY_DIM = 4 * OBS_DIM


class Actor:
    """The nabla_amp ELU MLP. Each loader converts weights to [out, in] once."""

    def __init__(self, layers, mean, std, *, clip=False):
        self.layers = layers
        self.mean = np.asarray(mean, np.float32).reshape(-1)
        self.std = np.asarray(std, np.float32).reshape(-1)
        self.clip = clip
        self.obs_dim = width = self.mean.size
        if (width != HISTORY_DIM or self.std.shape != self.mean.shape
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
                or np.any(self.std <= 0)):
            raise ValueError("Invalid actor observation size or normalization statistics")
        for weight, bias in layers:
            if (bias.ndim != 1 or weight.shape != (bias.size, width)
                    or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                raise ValueError("Invalid nabla_amp actor layer")
            width = bias.size
        if width != NUM_JOINTS:
            raise ValueError("Expected a 29-action nabla_amp actor")

    def __call__(self, observation):
        x = (observation - self.mean) / self.std
        if self.clip:
            np.clip(x, -10, 10, out=x)
        for i, (weight, bias) in enumerate(self.layers):
            # Single-vector inference without starting a BLAS thread pool per frame.
            x = np.einsum("ij,j->i", weight, x) + bias
            if i < len(self.layers) - 1:
                np.expm1(x, out=x, where=x < 0)
        return x


def load_policy(path: Path, defaults: DeployParameters):
    """Load a NablaPO actor and verify its controller against the MuJoCo model."""
    path = path.expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Policy not found: {path}")
    if not path.match("actor_*.npz"):
        raise ValueError("Select ckpt/actor_*.npz for NablaPO simulation")
    spec_path = path.parent.parent / "policy_spec.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"Keep policy_spec.json next to the ckpt directory: {spec_path}")
    spec = json.loads(spec_path.read_text())
    net, robot, control = spec["network"], spec["robot"], spec["control"]
    terms = spec["observation"]["history"]
    # Older runs keep their original task name in policy_spec.json.
    if (spec["format"] != "nablapo.policy/1" or spec["task"]["name"] not in ("nabla_amp", "reloco")
            or (net["family"], net["activation"], net["norm"]) != ("mlp", "elu", "none")
            or (net["hist_dim"], net["goal_dim"], net["action_dim"]) != (HISTORY_DIM, 0, NUM_JOINTS)
            or tuple(robot["joint_names"]) != JOINT_NAMES
            or tuple(t["name"] for t in terms) != OBSERVATION_NAMES
            or tuple(t["dim"] for t in terms) != (12, 12, 12, 116, 116, 116)
            or any(t.get("scale", 1.0) != 1.0 for t in terms)
            or control["action_mode"] != "absolute" or not np.isclose(control["dt"], 0.02)):
        raise ValueError("Expected a 50 Hz nabla_amp policy for Unitree G1")
    with np.load(path, allow_pickle=False) as z:
        layers = [(z[f"actor/['net'][{i}][0]"].T.copy(), z[f"actor/['net'][{i}][1]"])
                  for i in range(len(net["hidden"]) + 1)]
        mean, std = np.zeros(HISTORY_DIM), np.ones(HISTORY_DIM)
        if net["input_norm"]:
            mean = z["actor/['obs_norm'][0]"]
            std = np.sqrt(z["actor/['obs_norm'][1]"] + net["input_norm_eps"])
    params = DeployParameters(*(np.asarray(a, np.float32) for a in (
        control["action_origin"], control["action_scale"], robot["kp"], robot["kd"])))
    actor = Actor(layers, mean, std, clip=net["input_norm"])
    for name, value in vars(params).items():
        if value.shape != (NUM_JOINTS,) or not np.allclose(
                value, getattr(defaults, name), atol=5.1e-4, rtol=1e-6):
            raise ValueError(f"Policy {name} does not match the G1 model")
    return actor, params
