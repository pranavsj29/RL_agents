<div align="center">

# 🏎️ Super Mario Kart — the DQN agent

**The value-based rival: estimates how good each button press is and learns from replayed experience.**

![Algo](https://img.shields.io/badge/algo-DQN-1f77b4) ![Status](https://img.shields.io/badge/status-not%20trained%20yet-yellow) ![CPU](https://img.shields.io/badge/CPU-only-lightgrey)

</div>

Part of [Super Mario Kart](../README.md) (Mario Circuit 1, Time Trial). Same environment, reward and actions as the [PPO agent](../ppo/README.md) —
built so the two algorithms can be compared on the same track.

> **Status:** the training script supports DQN, but **no DQN run has been done yet**; results will be added here after the first run.

## 🧠 Settings

| | |
|---|---|
| Observation / actions / reward | identical to PPO (see its README) |
| DQN | lr 1e-4, batch 32, γ 0.99, learn every 4 steps, target network update every 1,000 steps |
| Exploration | ε-greedy, 1.0 → 0.05 over the first 20% of training |
| Replay buffer | 50,000 steps (`--buffer-size`), memory-efficient: about **1.6 GiB of RAM** (32 kB per step) |
| Learning starts | after 5,000 collected steps |
| Playing | greedy (always the best-valued action) |

DQN typically needs more steps than PPO on a task like this and uses one emulator, so expect a long run. Because the replay buffer is not
saved, a resumed run refills it before learning continues.

## 🚀 Run it

Setup is in the [game README](../README.md). Run from the repo root:

```powershell
# train (the buffer size sets the memory use)
.\.venv\Scripts\python.exe mario_kart\train.py --algo dqn --steps 300000 --buffer-size 50000 --threads 4

# continue the newest checkpoint
.\.venv\Scripts\python.exe mario_kart\train.py --algo dqn --resume latest --steps 100000 --buffer-size 50000
```

**Outputs** (git-ignored, generated locally): `mario_kart\models\dqn_kart_<steps>_steps.zip` every 25k steps, `dqn_kart_cleared.zip`, `dqn_kart_final.zip`;
`mario_kart\gifs\dqn\` clips of training episodes 1, 10, 20 … and `cleared_dqn_steps_<n>_lap_<progress>.gif`.
