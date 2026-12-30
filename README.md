# Nabla_Amp for Unitree G1

`Nabla_Amp` trains a single policy for velocity tracking and fall recovery in **about 10 minutes on one GPU**. In simulation, this policy enables the Unitree G1 to **walk, get back up after a fall, and resume walking**.

The policy learns from a dual-head adversarial motion prior (AMP) discriminator adapted from [ReLoco](https://lequn-f.github.io/ReLoco/index.html). The two heads share a feature extractor and score walking and get-up motions separately.

[NablaEngine](https://github.com/sailab-ai/NablaEngine) provides differentiable physics. [NablaPO](https://github.com/sailab-ai/NablaPO) updates the policy using gradients from both the task reward and the AMP style reward, computed through the simulation.

## Installation


```bash
uv sync --locked
```

## Training with NablaPO

```bash
uv run scripts/train.py --out logs/nabla/run1
```

## Sim2Sim

### Fixed velocity 

```bash
uv run deploy/nabla_amp/sim2sim/sim2sim.py \
  --checkpoint-file logs/nabla/run/ckpt/actor_005000.npz \
  --command 1.3 0 0
```

![Unitree G1 in Sim2Sim with a forward velocity command of 1.3 m/s](docs/sim.gif)

### Gamepad controls

```bash
uv run deploy/nabla_amp/sim2sim/sim2sim.py \
  --checkpoint-file logs/nabla/run/ckpt/actor_005000.npz \
  --gamepad
```

- **Left Stick** ↑ / ↓ — Move forward or backward (`vx`)
- **Left Stick** ← / → — Sidestep left or right (`vy`)
- **Right Stick** ← / → — Turn left or right (`wz`)

## Acknowledgements

- [ReLoco](https://lequn-f.github.io/ReLoco/index.html)
- [NablaPO](https://github.com/sailab-ai/NablaPO)
- [NablaEngine](https://github.com/sailab-ai/NablaEngine)


