"""Run a nabla_amp policy for Unitree G1 in MuJoCo on the CPU."""

import argparse
import json
import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from deploy.nabla_amp.sim2sim import CMD_MAX, CMD_MIN
from deploy.nabla_amp.sim2sim.simulator import DT, Simulation


def run_headless(sim, command, steps):
    samples = deque(maxlen=round(1 / DT))
    for _ in range(steps):
        sim.step(command)
        samples.append(sim.velocity())
    return {
        "steps": steps,
        "sim_s": round(steps * DT, 3),
        "command": command.tolist(),
        "mean_velocity_last_s": np.mean(samples, axis=0).round(4).tolist(),
        "pelvis_z": round(float(sim.data.qpos[2]), 4),
    }


def run_viewer(sim, command, steps, *, gamepad=None):
    import mujoco.viewer

    # Give the native viewer the actual physics state. Its sync() applies the
    # mouse perturbation to data.xfrc_applied and clears it when released.
    before = set(threading.enumerate())
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        threads = set(threading.enumerate()) - before
        with viewer.lock():
            viewer.opt.geomgroup[3] = 0
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = sim.model.body("pelvis").id
            viewer.cam.lookat[:] = sim.data.qpos[:3]
            viewer.cam.distance = 2.8
            viewer.cam.azimuth = 130
            viewer.cam.elevation = -15

        tick = 0
        deadline = time.perf_counter()
        while viewer.is_running() and (steps is None or tick < steps):
            viewer.sync()
            current = gamepad.read() if gamepad is not None else command
            with viewer.lock():
                sim.step(current)
            tick += 1
            deadline = max(deadline + DT, time.perf_counter() - 4 * DT)
            time.sleep(max(0, deadline - time.perf_counter()))

    # MuJoCo's passive viewer closes asynchronously. Let it finish destroying
    # the OpenGL context before Python exits, especially with --duration.
    for thread in threads:
        if "_launch_internal" in thread.name:
            thread.join(timeout=3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-file", "--policy-file", type=Path, required=True,
                        help="NablaPO ckpt/actor_*.npz")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--command", type=float, nargs=3, metavar=("VX", "VY", "YAW"),
                         help="Fixed m/s, m/s, rad/s (default: stand)")
    control.add_argument("--gamepad", type=int, nargs="?", const=-1, metavar="ID",
                         help="Left stick to move, right stick to turn (default: first gamepad)")
    parser.add_argument("--gamepad-deadzone", type=float, help="Stick deadzone in [0, 1) (default: 0.08)")
    # Accept the original per-axis flags for existing local command lines.
    for axis in ("x", "y", "yaw"):
        parser.add_argument(f"--cmd-{axis}", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--start", choices=("stand", "fallen"), default="stand")
    parser.add_argument("--foot-friction", type=float, help="Override G1 foot sliding friction")
    parser.add_argument("--headless", action="store_true", help="Run without a display or pacing")
    parser.add_argument("--duration", type=float, help="Simulated seconds (default: 10 if headless)")
    args = parser.parse_args(argv)
    axes = (args.cmd_x, args.cmd_y, args.cmd_yaw)
    if (args.command is not None or args.gamepad is not None) and any(v is not None for v in axes):
        parser.error("Use --command, --gamepad or the individual --cmd-* flags separately")
    if args.gamepad is not None and args.headless:
        parser.error("--gamepad requires the interactive viewer. Remove --headless.")
    if args.gamepad_deadzone is not None and args.gamepad is None:
        parser.error("--gamepad-deadzone requires --gamepad")
    command = np.array(args.command or [v or 0.0 for v in axes], dtype=float)
    if not np.all((command >= CMD_MIN) & (command <= CMD_MAX)):
        parser.error("--command requires vx in [-1, 1.4], vy and yaw in [-1, 1]")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    steps = math.ceil(args.duration / DT) if args.duration else None
    try:
        gamepad = None
        if args.gamepad is not None:
            from deploy.nabla_amp.sim2sim.gamepad import Gamepad

            gamepad = Gamepad(args.gamepad, deadzone=args.gamepad_deadzone)
        if (not args.headless and sys.platform.startswith("linux")
                and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))):
            if gamepad is not None:
                parser.error("--gamepad requires a display and access to the local controller")
            parser.error("Cannot open a display. Use --headless for CPU-only evaluation.")
        sim = Simulation(args.checkpoint_file, start=args.start, foot_friction=args.foot_friction,
                         visuals=not args.headless)
        if args.headless:
            print(json.dumps(run_headless(sim, command, steps or round(10 / DT))))
        else:
            run_viewer(sim, command, steps, gamepad=gamepad)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
