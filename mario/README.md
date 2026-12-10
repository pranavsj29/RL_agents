<div align="center">

# 🍄 Super Mario Bros 1-1 — PPO from pixels

**An agent learns World 1-1 from nothing but the screen and a progress reward — until it touches the flag.**

![Algo](https://img.shields.io/badge/algo-PPO-FF6F00) ![Env](https://img.shields.io/badge/env-nes--py%20%2B%20gym--super--mario--bros-blue) ![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![CPU](https://img.shields.io/badge/CPU-only-lightgrey)

</div>

## 🏆 Result

The PPO agent **reached the flag of World 1-1 after about 925,000 training steps** (training episode ~1,780).
Clear clips are saved with the training step in the file name, and the periodic clips (episode 1, 10, 20 …) show the whole learning journey.

## 🧠 How it works

| | |
|---|---|
| **Observation** | frame → grayscale 84×84, frame-skip 4, 4 frames stacked |
| **Actions (7)** | `SIMPLE_MOVEMENT`: nothing, right, right+A, right+B, right+A+B, A, left |
| **Reward** | distance reward / 10, **+5** when the flag is reached, **−5** when Mario dies |
| **Algorithm** | PPO, CNN policy, 4 parallel emulators |
| **Cleared** | Mario reaches the flag in a recorded run; the script then saves `gifs\cleared_steps_<n>.gif` and `models\ppo_mario_cleared.zip` |

## 🚀 Run it

> Needs the Python 3.13 environment (`.venv-mario`) from the [main README](../README.md). The Mario ROM ships inside the
> `gym-super-mario-bros` package.

```powershell
# train (checkpoints every N steps in mario\models)
.\.venv-mario\Scripts\python.exe mario\train.py --envs 4 --steps 1000000

# continue from a checkpoint / the newest one, stop as soon as the flag is reached
.\.venv-mario\Scripts\python.exe mario\train.py --resume models/ppo_mario_375352_steps.zip --steps 1000000
.\.venv-mario\Scripts\python.exe mario\train.py --resume latest --envs 4 --steps 3000000 --until_clear

# watch live / record a GIF of the best of 10 tries
.\.venv-mario\Scripts\python.exe mario\watch.py
.\.venv-mario\Scripts\python.exe mario\play.py --model models/ppo_mario_375352_steps.zip --tries 10 --out mario_best.gif

# learning curves
.\.venv-mario\Scripts\python.exe -m tensorboard.main --logdir mario\tb_logs
```

### 🎞️ Clips during training

A GIF of the **current policy** is saved after training episode 1 and then every 10th episode into `mario\gifs\`
(`--gif_every 50` for fewer, `--no_gifs` to turn off; Mario GIFs are small, a few hundred KB).

## 📁 Files

| File | Purpose |
|---|---|
| `mario_env.py` | environment: button set, frame-skip / grayscale / stack, progress reward, live-render and GIF-capture wrappers |
| `train.py` | PPO training, checkpoints, TensorBoard, periodic GIFs, `--until_clear` |
| `callbacks.py` | GIF recording in a separate process, flag detection |
| `watch.py` / `play.py` | live window / record a GIF of a saved model |

Ctrl+C stops training without writing `ppo_*_final.zip` — use the newest `ppo_*_steps.zip` checkpoint.

### 🧬 Want evolution instead of gradients?

See [`../mario_ga`](../mario_ga/README.md): 20–40 Marios in one scene, the best ones breed.

<sub>Models and GIFs are git-ignored: this repo holds the scripts only.</sub>
