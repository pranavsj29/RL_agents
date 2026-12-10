<div align="center">

# 🥊 Street Fighter II — the DQN agent

**Value-based fighter: estimates how good every button press is, then replays old experience to learn.**

![Algo](https://img.shields.io/badge/algo-DQN-1f77b4) ![Steps](https://img.shields.io/badge/trained-300k%20steps-brightgreen) ![Result](https://img.shields.io/badge/vs%20CPU%20Guile-3%2F3%20wins-success) ![CPU](https://img.shields.io/badge/CPU-only-lightgrey)

</div>

Part of [Street Fighter II: PPO vs DQN](../README.md). Same game, same opponent (CPU Guile), same actions and reward as the PPO agent — only the learning algorithm differs.

## 🏆 Result

| | |
|---|---|
| Training | **300,000 agent steps**, one emulator (DQN learns from a replay buffer, so it does not need parallel environments) |
| Speed | about 35–45 steps per second on a laptop CPU (the training update runs every 4 steps) — roughly 2 hours |
| vs CPU Guile | **won 3 of 3** recorded showcase matches |
| vs the PPO agent | won 0 of 3 — **PPO won all 3** (see [PPO vs DQN](../ppo_vs_dqn/README.md)) |

The last 50k steps were trained after a restart: the replay buffer is not saved, so it was refilled before learning resumed.

## 🧠 Settings

| | |
|---|---|
| Policy | the same CNN as PPO (84×84 grayscale, 4 stacked frames, frame-skip 4) |
| DQN | lr 1e-4, batch 32, γ 0.99, learn every 4 steps, target network update every 1,000 steps |
| Exploration | ε-greedy, 1.0 → 0.05 over the first 10% of training |
| Replay buffer | 50,000 steps (`--buffer-size`), stored memory-efficiently: **1.3 GiB of RAM** (100k steps would need 2.6 GiB) |
| Learning starts | after 10,000 collected steps |
| Playing | greedy (always the best-valued action), unlike PPO which samples |

## 🚀 Run it

Setup (ROM + start states) is in the [game README](../README.md). Run from the repo root:

```powershell
# train (watch your RAM: the buffer size sets the memory use)
.\.venv\Scripts\python.exe streetfighter\train.py --algo dqn --steps 300000 --buffer-size 50000 --threads 4

# continue the newest checkpoint (the buffer is refilled first)
.\.venv\Scripts\python.exe streetfighter\train.py --algo dqn --resume latest --steps 50000 --buffer-size 50000 --threads 4

# watch live / record a GIF
.\.venv\Scripts\python.exe streetfighter\watch.py --algo dqn
.\.venv\Scripts\python.exe streetfighter\play.py --algo dqn --tries 5 --out dqn_vs_cpu.gif
```

**Outputs** (git-ignored, generated locally): `streetfighter\models\dqn_sf2_<steps>_steps.zip` every 25k steps and `dqn_sf2_final.zip`;
`streetfighter\gifs\dqn\` clips of training episodes 1, 10, 20 … and `cleared_dqn_steps_<n>.gif`.
