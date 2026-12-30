"""Train the nabla_amp policy for Unitree G1 with NablaPO."""

import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/nabla_amp.toml"
SMOKE = (
  "run.updates=3", "run.log_every=1", "learner.num_envs=16", "learner.window.horizon=12",
  "learner.targets.batch=1024", "task.amp_batch_size=64", "task.amp_replay_buffer_size=1024",
)


def training_args(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, help="New run directory (default: timestamped under logs/nabla/)")
  parser.add_argument("--smoke", action="store_true", help="Run a short, small-batch training check")
  parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
  opts = parser.parse_args(argv)
  if any(not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.]*=.+", item) for item in opts.set):
    parser.error("Expected KEY=VALUE overrides")
  if "," in os.environ.get("CUDA_VISIBLE_DEVICES", ""):
    parser.error("Select a single GPU with CUDA_VISIBLE_DEVICES")

  name = "smoke" if opts.smoke else "train"
  out = opts.out or Path(f"logs/nabla/{name}_{datetime.now():%Y%m%d_%H%M%S}")
  if (out / "config.json").exists() or any((out / "ckpt").glob("*.npz")):
    parser.error(f"{out} already contains a run. Choose a new --out directory.")
  overrides = [*SMOKE, *opts.set] if opts.smoke else opts.set
  print(f"NablaPO {name} -> {out}", flush=True)
  return out, overrides


def main(argv=None):
  os.chdir(ROOT)
  out, overrides = training_args(argv)
  os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
  os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  os.environ.setdefault("DK_CACHE_DIR", str(ROOT / "logs/nabla/cache"))
  os.environ.setdefault("NABLAPO_JAX_CACHE", str(ROOT / "logs/nabla/jax"))
  nvcc = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"
  if nvcc.is_file():
    os.environ.setdefault("NVCC", str(nvcc))

  sys.path.insert(0, str(ROOT))
  from nablapo.config import resolve, write_record
  from src.tasks.nabla_amp.task import NablaAmpTask, register
  from src.tasks.nabla_amp.trainer import NablaAmpTrainer

  register()
  resolved = resolve(CONFIG, overrides)
  cfg = resolved.config
  try:
    task = NablaAmpTask(cfg.task)
  except (FileNotFoundError, ValueError) as exc:
    sys.exit(str(exc))
  write_record(resolved, out)
  print(f"AMP discriminator: batch_size={cfg.task.amp_batch_size}, "
        f"steps_per_update={cfg.task.amp_discriminator_steps}", flush=True)
  NablaAmpTrainer(cfg, task, out, log=lambda s: print(s, flush=True)).run()


if __name__ == "__main__":
  main()
