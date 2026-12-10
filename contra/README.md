<div align="center">

# 🔫 Contra — PPO from pixels

**An agent learns to run, jump and shoot its way to the boss fortress of Stage 1 — on a CPU.**

![Algo](https://img.shields.io/badge/algo-PPO-FF6F00) ![Env](https://img.shields.io/badge/env-gym--retro%200.8-blue) ![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white) ![CPU](https://img.shields.io/badge/CPU-only-lightgrey)

</div>

## 🏆 Result

After ~1.76 million training steps (with a death penalty) the PPO agent **reached the end of Stage 1 — the boss fortress**.
The training script saves a clip of the *current* policy after training episode 1, 10, 20 … so you can watch it go from dying at the
start to fighting through the level.

## 🧠 How it works

| | |
|---|---|
| **Observation** | game frame → grayscale 84×84, frame-skip 4, 4 frames stacked |
| **Actions (15)** | idle, left/right/up/down, shoot (B), jump (A) and the useful combinations (run-and-shoot, jump-and-shoot …) |
| **Reward** | game score, clipped to {-1, 0, +1}; optional **death penalty** (`--death-penalty 10`) for every lost life |
| **Algorithm** | PPO, CNN policy, 4 parallel emulators (`--envs 4`) |
| **Cleared** | the scroll lock of the boss fortress (stage 1 final) is reached — saved as a clip with the training step in the name |

The run that got there was continued from earlier checkpoints with a death penalty of 10 per lost life and an entropy bonus of 0.02 (`--death-penalty 10 --ent-coef 0.02`).

## 🚀 Run it

> Needs the Python 3.8 environment from the [main README](../README.md) and **your own legally obtained Contra (USA) NES ROM**. No ROM is included.

```powershell
# once: import your ROM into gym-retro
.\.venv\Scripts\python.exe contra\train.py --rom contra\roms --steps 1000

# train
.\.venv\Scripts\python.exe contra\train.py --envs 4 --steps 2000000

# train with a death penalty, resuming from the newest checkpoint of a folder
.\.venv\Scripts\python.exe contra\train.py --resume latest --resume-from models --save-dir models_dp --death-penalty 10 --ent-coef 0.02 --envs 4 --steps 2000000 --tb-name PPO_deathpen

# watch live (newest checkpoint) / record a GIF
.\.venv\Scripts\python.exe contra\watch.py --folder models_dp
.\.venv\Scripts\python.exe contra\play.py --model models_dp/ppo_contra_975000_steps.zip --out contra_dp.gif

# learning curves
.\.venv\Scripts\python.exe -m tensorboard.main --logdir contra\tb_logs
```

### 🎞️ Clips during training

`train.py` saves a GIF of the current policy after training episode 1 and then every 10th episode into `contra\gifs\`
(`--gif_every 50` for fewer, `--no_gifs` to turn off; each is a few MB). `--until_clear` stops training once a stage counter goes up
and saves `gifs\cleared_steps_<n>.gif` plus the model that did it.

## 📁 Files

| File | Purpose |
|---|---|
| `contra_env.py` | environment: button table, frame-skip / grayscale / stack, death-penalty wrapper, GIF capture |
| `train.py` | PPO training, checkpoints every N steps, TensorBoard, periodic GIFs, `--until_clear` |
| `callbacks.py` | GIF recording in a separate process, stage-clear detection |
| `watch.py` / `play.py` | live window / record a GIF of a saved model |
| `contra_nespy_env.py` | experimental, untested: Contra as a Gymnasium env on nes-py (not used for the results above) |

Ctrl+C stops training without writing the final model — use the newest `ppo_*_steps.zip` checkpoint (`--resume latest` does this).

<sub>Models, GIFs and ROMs are git-ignored: this repo holds the scripts only.</sub>
