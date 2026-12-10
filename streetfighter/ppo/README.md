<div align="center">

# 🥊 Street Fighter II — the PPO agent

**Policy-gradient fighter: learns by trying, keeping the moves that win rounds.**

![Algo](https://img.shields.io/badge/algo-PPO-FF6F00) ![Steps](https://img.shields.io/badge/trained-500k%20steps-brightgreen) ![Result](https://img.shields.io/badge/vs%20CPU%20Guile-3%2F3%20wins-success) ![CPU](https://img.shields.io/badge/CPU-only-lightgrey)

</div>

Part of [Street Fighter II: PPO vs DQN](../README.md). The agent plays **Ryu (P1)** against the built-in **CPU Guile**; first to win 2 rounds takes the match.

## 🏆 Result

| | |
|---|---|
| Training | **500,000 agent steps** (a first run to 75k steps, then resumed for 425k more) |
| Speed | about 100–115 steps per second on a laptop CPU with 4 emulators (~55 minutes for the 425k-step part) |
| vs CPU Guile | **won 3 of 3** recorded showcase matches |
| vs the DQN agent | **won 3 of 3** (see [PPO vs DQN](../ppo_vs_dqn/README.md)) |

Guile is the easiest opponent: the PPO win rate was already around 80% at about 70k steps, so the later steps mostly polish.

## 🧠 Settings

| | |
|---|---|
| Policy | CNN on 84×84 grayscale frames, 4 stacked, action repeated for 4 emulator frames |
| Actions | 16 (movement, punches, kicks, Hadouken and Shoryuken macros, jump-ins, sweep …) |
| Reward | damage dealt − damage taken (×0.02), ±5 per round, ±10 for the match |
| PPO | `n_steps 256` × 4 envs, batch 256, 4 epochs, γ 0.99, GAE λ 0.95, lr 2.5e-4, clip 0.1, entropy bonus 0.01 |
| Parallelism | 4 emulators in separate processes (`--envs 4`) |

## 🚀 Run it

Setup (ROM + start states) is in the [game README](../README.md). Run from the repo root:

```powershell
# train from scratch / continue the newest checkpoint
.\.venv\Scripts\python.exe streetfighter\train.py --algo ppo --envs 4 --steps 500000 --threads 6
.\.venv\Scripts\python.exe streetfighter\train.py --algo ppo --envs 4 --resume latest --steps 425000 --threads 6

# watch live (reloads newer checkpoints) / record a GIF of 5 tries
.\.venv\Scripts\python.exe streetfighter\watch.py --algo ppo
.\.venv\Scripts\python.exe streetfighter\play.py --algo ppo --tries 5 --out ppo_vs_cpu.gif

# learning curves (win rate is logged as sf2/win_rate_last50)
.\.venv\Scripts\python.exe -m tensorboard.main --logdir streetfighter\tb_logs
```

**Outputs** (git-ignored, generated locally): `streetfighter\models\ppo_sf2_<steps>_steps.zip` every 25k steps and `ppo_sf2_final.zip`;
`streetfighter\gifs\ppo\` clips of training episodes 1, 10, 20 … and `cleared_ppo_steps_<n>.gif` the first time a full match is won.

PPO is on-policy: no replay buffer, so memory stays small, but it needs fresh experience from several emulators — that is why it uses 4 environments.
