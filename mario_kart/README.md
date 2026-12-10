<div align="center">

# 🏎️ Super Mario Kart — PPO / DQN time trial

**The reward comes from the minimap: no RAM hunting, just pixels.**

![Algo](https://img.shields.io/badge/algo-PPO%20%7C%20DQN-FF6F00) ![Env](https://img.shields.io/badge/env-gym--retro%20(custom%20SNES%20integration)-blue) ![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white) ![Status](https://img.shields.io/badge/status-env%20ready%2C%20training%20next-yellow)

</div>

An agent drives **Mario Circuit 1** in Time Trial (Mario, no other karts) and is rewarded for distance along the road.
**Cleared = one full lap.** Runs natively on Windows in the same Python 3.8 venv as Contra and Street Fighter
(`.venv`: gym-retro 0.8 + Stable-Baselines3 1.8, CPU only). Run everything from the repo root.

> 🕹️ You need **your own legally obtained Super Mario Kart (SNES) ROM**. It is never committed: put it in `mario_kart\rom\` and run the setup.

## 👥 The agents

| Agent | README |
|---|---|
| 🟠 PPO (default driver) | [`ppo/`](ppo/README.md) |
| 🔵 DQN (comparison) | [`dqn/`](dqn/README.md) |

## ⚡ Setup (once)

```powershell
.\.venv\Scripts\python.exe mario_kart\setup_rom.py        # ROM -> integration, start state (menu script), track file
```

## What is here

| File | What it does |
|---|---|
| `setup_rom.py` | one-time: imports your ROM, records the start state by pressing the menus, runs `build_track.py` |
| `rom\` | put your ROM here (`.sfc` / `.smc`, 512 KB, or a `.zip` with it); git-ignored |
| `integration\SuperMarioKart-Snes\` | custom gym-retro integration, created by `setup_rom.py`: minimal `data.json` / `scenario.json` are committed; the ROM and the start state `TimeTrial.MarioCircuit1.state` are generated locally |
| `build_track.py` | records a kart-free minimap and computes the distance-along-the-road field `track_mc1.npz` (called by the setup; re-run if you change the track) |
| `kart_env.py` | the Gym environment `KartEnv` (reward, done rules, actions) |
| `train.py` | PPO or DQN training, GIFs, lap-clear detection |
| `mk_tool.py` | developer tool: drive the game from a button script and save screenshots / states |

## How the environment works

* **Observation:** the 3D driving view (top half of the screen), grayscale 128x64, 4 frames stacked, frame-skip 4.
* **Actions (7, discrete):** accelerate, accelerate+left, accelerate+right, hop-drift left, hop-drift right (accelerate + R + direction), brake, coast.
  (In this game B accelerates, Y brakes, R / L hop.)
* **Reward / progress:** the lower half of the screen is a top-down minimap with the kart marker. The environment finds the marker every step
  (pixels that differ from the clean minimap) and looks up its distance along the road from the finish line (the loop is cut across the
  start straight, so the distance goes 0 -> 420 minimap pixels = one lap). Reward = 0.1 x distance gained - 0.01 per step, +10 for the lap.
  No RAM addresses are needed (the game recomputes its position variables every frame, so I did not use them).
* **Anti-cheat rules** (an untrained policy first "finished a lap" by circling on the grass *outside* the track, because the nearest road
  pixel advanced): progress counts only while the marker is within 6 px of the road, the jump back onto the road gives no credit, one
  step can add at most 6 px, and the episode ends after 45 steps far from the road, after 240 steps without new progress, or after 160 s.
* Known limits: the marker is a ~21x24 px sprite, so the position is accurate to a pixel or two (the reward noise cancels over a lap);
  only Mario Circuit 1 / Mario / Time Trial is set up. Other tracks need their own start state and `build_track.py` run.

## Train

```powershell
# PPO, stops as soon as a lap is finished (or after 1,000,000 steps)
.\.venv\Scripts\python.exe mario_kart\train.py --algo ppo --envs 4 --steps 1000000 --until_clear --threads 6

# DQN (replay buffer ~32 kB per step: 50,000 steps = 1.6 GiB)
.\.venv\Scripts\python.exe mario_kart\train.py --algo dqn --steps 300000 --buffer-size 50000 --threads 4

# continue the newest checkpoint
.\.venv\Scripts\python.exe mario_kart\train.py --algo ppo --resume latest --steps 500000
```

Outputs in `mario_kart\`: `models\<algo>_kart_<steps>_steps.zip` every 25k steps, `models\<algo>_kart_cleared.zip` and
`gifs\<algo>\cleared_<algo>_steps_<n>_lap_<progress>.gif` when the first lap is finished (the step is in the name),
`gifs\<algo>\<algo>_episode_00001_...gif`, `..._00010_...`, `..._00020_...` after training episodes 1, 10, 20, ... (progress in the name),
TensorBoard logs in `tb_logs\`. Like the other games, trainings should run one at a time (see the queue in the main README).

## Why PPO first

PPO with a CNN on stacked frames suits a dense progress reward, needs no replay buffer (RAM is the tight resource on this PC) and is
the stable default. DQN (`--algo dqn`) is there for the PPO-vs-DQN comparison; it needs roughly 3x more steps. Next steps if PPO
struggles: a recurrent policy (LSTM), more laps per episode (`--laps 3`), or other tracks.
