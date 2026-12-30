"""The G1 robot in NablaEngine's forest backend, with head assistance."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablaengine import engines, jax_ffi
from nablaengine.envs.convert import to_engine
from nablaengine.params import PhysicsParams

from src.assets.g1 import DT, SUBSTEPS, apply_parameters, load_robot
from .reference import load_motions


def load_assets(path):
  root = Path(path).expanduser()
  robot = load_robot(root)
  return {**robot, **load_motions(root, robot["body_names"])}


def build_model(data):
  # The engine converts the model's collision filters into explicit contact pairs.
  model = to_engine(data["xml"]).model
  engines.prefer_forest(model)
  if (model.nq, model.nv, model.nu) != (36, 35, 29) or not np.isclose(model.opt.timestep * SUBSTEPS, DT):
    raise ValueError("nabla_amp requires the 29-DoF G1 at 4 x 5 ms")
  names = [model.joint(i + 1).name for i in range(model.nu)]
  if names != list(data["joints"]) or sorted(model.actuator_trnid[:, 0]) != list(range(1, 30)):
    raise ValueError("Unexpected G1 joint or actuator mapping")
  apply_parameters(model, data)
  floor = model.geom("terrain").id
  feet = {model.geom(f"{side}_foot{i}_collision").id for side in ("left", "right") for i in range(1, 8)}
  pairs = [i for i, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2))
           if (a == floor and b in feet) or (b == floor and a in feet)]
  if len(pairs) != 14:
    raise ValueError(f"Expected 14 foot-floor pairs, found {len(pairs)}")
  return model, pairs


class G1Physics:
  def __init__(self, data):
    self.model, pairs = build_model(data)
    m = self.model
    self.info = jax_ffi.init(
      model=m, foot_pairs=pairs, com_body="torso_link", contact_forces=True,
      params=PhysicsParams(("xfrc",), xfrc_bodies=("torso_link",)),
      max_contacts=128, max_rows=640,
    )
    if self.info["com_words"] != 12 or self.info["engine"] != "forest":
      raise ValueError(f"Unexpected NablaEngine layout: {self.info['com_layout']}")
    self.head = jnp.asarray(m.geom("head_collision").pos, jnp.float32)
    self.foot_ids = jnp.asarray([m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")])
    self.ctrl_order = jnp.asarray(m.actuator_trnid[:, 0] - 1, jnp.int32)

  def parameters(self, com, force):
    # xfrc takes world-frame force and torque, then the application point in
    # local torso coordinates. The engine computes its moment on each substep.
    wrench = jnp.zeros((com.shape[0], 9)).at[:, 2].set(force).at[:, 6:].set(self.head)
    return jnp.concatenate((com, wrench), axis=1)

  def reset(self, q, v, com):
    return jax_ffi.kinematics_forward(q, v, self.parameters(com, 0.0))[1:]

  def step(self, state, target, force):
    q, v, warm, contacts, _, *kin = jax_ffi.step(
      state.q, state.v, state.warm, target[:, self.ctrl_order], state.friction,
      self.parameters(state.com, force), iterations=10, substeps=SUBSTEPS, kinematics=True, contacts=True,
    )
    c = jax_ffi.contact_table(jax.lax.stop_gradient(contacts))
    bodies = c["body"]
    # Forces on the second body have positive sign. Ignore foot self-contacts.
    a, b = bodies[..., 0, None], bodies[..., 1, None]
    sign = ((a == 0) & (b == self.foot_ids)).astype(jnp.float32) - ((b == 0) & (a == self.foot_ids))
    sign = jnp.where(c["valid"][..., None], sign, 0.)
    found = jnp.any(sign != 0, axis=1)
    feet = jnp.einsum("bnf,bnd->bfd", sign, c["force"])
    collision = jnp.any((a[..., 0] > 0) & (b[..., 0] > 0) & (jnp.sum(c["force"] ** 2, -1) > 100), axis=1)
    return q, v, warm, kin, feet, found, collision
