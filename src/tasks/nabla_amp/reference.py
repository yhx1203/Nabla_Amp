"""Read raw G1 motions once at training startup for resets and AMP sampling."""

from pathlib import Path
import re

import numpy as np

from src.assets.g1 import DT, JOINT_NAMES, MOTIONS
from . import amp, motion

KEY_BODIES = ("torso_link", "pelvis", "left_ankle_roll_link", "right_ankle_roll_link",
              "left_elbow_link", "right_elbow_link")
POOLS = ("Walk", "Recovery")
# Exclude running clips even when the label is embedded in a name such as arc_jog_left.
_RUNNING = re.compile(r"(?<![a-z])(?:jog(?:ging)?|run(?:ning)?|sprint(?:ing)?)(?![a-z])", re.I)


def reference_files(assets):
  pools = []
  for name in POOLS:
    directory = Path(assets) / MOTIONS / name
    files = sorted(p for p in directory.glob("*.npz") if not _RUNNING.search(p.stem))
    if not files:
      raise FileNotFoundError(f"No eligible G1 motions in {directory}")
    pools.append(files)
  return pools


def _read_clip(path, ids, body_count):
  with np.load(path, allow_pickle=False) as clip:
    required = {"fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
                "body_lin_vel_w", "body_ang_vel_w"}
    missing = required.difference(clip.files)
    if missing:
      raise ValueError(f"{path}: missing motion fields {sorted(missing)}")
    if clip["fps"].size != 1:
      raise ValueError(f"{path}: expected a single frame rate")
    fps = clip["fps"].item()
    if not np.isclose(fps * DT, 1.0):
      raise ValueError(f"{path}: expected {1 / DT:g} Hz, got {fps:g} Hz")
    joints = np.asarray(clip["joint_pos"], np.float32)
    if (joints.ndim != 2 or not len(joints) or joints.shape[1] != len(JOINT_NAMES)
        or not np.isfinite(joints).all()):
      raise ValueError(f"{path}: expected nonempty, finite G1 joint positions with 29 columns")
    n = len(joints)

    def field(name, *shape):
      x = np.asarray(clip[name], np.float32)
      if x.shape != (n, *shape) or not np.isfinite(x).all():
        raise ValueError(f"{path}: expected finite {name} with shape {(n, *shape)}")
      return x

    vel = field("joint_vel", len(JOINT_NAMES))
    pos = field("body_pos_w", body_count, 3)
    quat = field("body_quat_w", body_count, 4)
    linear = field("body_lin_vel_w", body_count, 3)
    angular = field("body_ang_vel_w", body_count, 3)

  torso, pelvis = ids[:2]
  if not np.allclose(np.linalg.norm(quat[:, [torso, pelvis]], axis=-1), 1., atol=1e-3):
    raise ValueError(f"{path}: expected unit quaternions for torso and pelvis")
  q = quat[:, torso]
  features = motion.amp_features(pos[:, ids], q, motion.heading(q, xp=np), linear[:, torso],
                                 angular[:, torso], joints, vel, xp=np)
  # MuJoCo's free joint uses world linear velocity and local angular velocity.
  root = quat[:, pelvis]
  omega = motion.rotate(root, angular[:, pelvis], inverse=True, xp=np)
  reset = np.concatenate((pos[:, pelvis], root, linear[:, pelvis], omega, joints, vel), axis=1)
  reset[:, :2] = 0
  return features, reset


def load_motions(assets, body_names):
  # Reference arrays omit MuJoCo's world body and follow the G1 body order.
  ids = [body_names.index(name) for name in KEY_BODIES]
  clips, expert, starts, counts, resets = [], [], [], [], []
  offset = 0
  for route, files in enumerate(reference_files(assets)):
    frames, count = [], 0
    for path in files:
      features, reset = _read_clip(path, ids, len(body_names))
      clips.append(f"{path.parent.name}/{path.name}")
      frames.append(reset)
      labels = np.full((len(reset), 1), route, dtype=np.float32)
      expert.append(np.concatenate((features, labels), axis=1))
      # Window indices never cross a clip boundary, even within the same pool.
      n = max(0, len(reset) - amp.HISTORY + 1)
      starts.append(np.arange(offset, offset + n, dtype=np.int64))
      offset += len(reset)
      count += n
    if not count:
      raise ValueError(f"No complete {amp.HISTORY}-frame AMP windows in {files[0].parent}")
    counts.append(count)
    resets.append(np.concatenate(frames))
  return dict(bodies=np.array(KEY_BODIES), clips=np.array(clips), expert=np.concatenate(expert),
              starts=np.concatenate(starts), counts=np.array(counts), walk=resets[0], recovery=resets[1])
