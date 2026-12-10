<div align="center">

# 🏎️ Super Mario Kart — the PPO agent

**The default driver: a CNN policy that learns from a dense "how far along the road" reward.**

![Algo](https://img.shields.io/badge/algo-PPO-FF6F00) ![Status](https://img.shields.io/badge/status-not%20trained%20yet-yellow) ![CPU](https://img.shields.io/badge/CPU-only-lightgrey)

</div>

Part of [Super Mario Kart](../README.md) (Mario Circuit 1, Time Trial). **Goal: finish one lap.**

> **Status:** the environment, reward and training script are built and smoke-tested (a few thousand steps), but **no real training run has been done yet**. Results will be added here after the first run.

## 🤔 Why PPO first

* Works well with a **dense** reward like progress along the road.
* Needs **no replay buffer**, which matters because RAM is the tight resource on this PC.
* Stable default; several emulators collect experience in parallel.

## 🧠 Settings

| | |
|---|---|
| Observation | the 3D driving view, grayscale 128×64, 4 frames stacked, frame-skip 4 |
| Actions (7) | accelerate, accelerate+left, accelerate+right, hop-drift left, hop-drift right, brake, coast |
| Reward | 0.1 × progress along the road (read from the minimap), −0.01 per step, +10 for the lap, −1 for wandering off the road |
| PPO | `n_steps 256` × 4 envs, batch 256, 4 epochs, γ 0.99, GAE λ 0.95, lr 2.5e-4, clip 0.1, entropy bonus 0.01 |
| Cleared | one full lap — saved as `gifs\ppo\cleared_ppo_steps_<n>_lap_<progress>.gif` with the training step in the name |

## 🚀 Run it

Setup (ROM + start state + track file) is in the [game README](../README.md). Run from the repo root:

```powershell
# train; stops as soon as a lap is finished (or after 1,000,000 steps)
.\.venv\Scripts\python.exe mario_kart\train.py --algo ppo --envs 4 --steps 1000000 --until_clear --threads 6

# continue the newest checkpoint
.\.venv\Scripts\python.exe mario_kart\train.py --algo ppo --resume latest --steps 500000

# learning curves
.\.venv\Scripts\python.exe -m tensorboard.main --logdir mario_kart\tb_logs
```

**Outputs** (git-ignored, generated locally): `mario_kart\models\ppo_kart_<steps>_steps.zip` every 25k steps, `ppo_kart_cleared.zip`, `ppo_kart_final.zip`;
`mario_kart\gifs\ppo\` clips of training episodes 1, 10, 20 … with the lap progress in the file name.

**If PPO struggles:** a recurrent policy (LSTM), more laps per episode (`--laps 3`), or a longer run.
