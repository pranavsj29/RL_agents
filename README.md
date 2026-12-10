<div align="center">

# 🎮 RL Agents Arcade

### Teaching AIs to beat classic games — on a plain laptop CPU

**No GPU · No WSL · No Docker · just Python, an emulator and patience**

![Python](https://img.shields.io/badge/Python-3.8%20%7C%203.13-3776AB?logo=python&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO%20%7C%20DQN-FF6F00)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20only-EE4C2C?logo=pytorch&logoColor=white)
![Platform](https://img.shields.io/badge/Windows-native-0078D6?logo=windows&logoColor=white)
![Games](https://img.shields.io/badge/games-5-brightgreen)

<br>

<img src="docs/mario_ga_crowd.gif" width="512" alt="40 Marios evolving in one scene">

<sub>🧬 40 Marios running World 1-1 at the same time — generation 575 of the genetic algorithm (the red <b>#1</b> is the camera)</sub>

</div>

Five projects, one idea: **let an agent learn a retro game from pixels and reward alone**, then turn the best runs into
clips you can actually watch — GIFs, side-by-side fights and a 9:16 reel for social media.

> 🕹️ **Legal note:** no ROMs are included (and none ever will be). Bring your own legally obtained copies — the setup scripts
> import them locally and git is configured to never track them.

---

## 🏆 What the agents achieved

| | Game | Method | Result |
|---|---|---|---|
| 🍄 | **Super Mario Bros 1-1** | PPO | **Reached the flag** after ~925k training steps |
| 🔫 | **Contra, stage 1** | PPO + death penalty | **Reached the boss fortress** at ~1.76M steps |
| 🥊 | **Street Fighter II SCE** | PPO *vs* DQN | Both beat the built-in CPU Guile — and in 3 head-to-head matches **PPO beat DQN 3–0** |
| 🧬 | **Mario – genetic algorithm** | evolution, 40 Marios in one scene | Best Mario at **x = 2851 / ~3160** and still evolving (no gradients, no PyTorch) |
| 🏎️ | **Super Mario Kart** | PPO / DQN | Environment + progress reward built and tested, training next |

*Everything above was trained on a laptop CPU.*

---

## 📂 The projects

| Folder | What it is | Highlights |
|---|---|---|
| [`mario/`](mario/README.md) | PPO plays Mario 1-1 | GIFs of training episodes 1, 10, 20 … until the flag |
| [`contra/`](contra/README.md) | PPO plays Contra | death penalty, 15-action controller, clear detection |
| [`streetfighter/`](streetfighter/README.md) | PPO and DQN fight CPU Guile, then **each other** | custom ROM integration, Hadouken/Shoryuken macros, 9:16 reel renderer |
| ↳ [`streetfighter/ppo/`](streetfighter/ppo/README.md) | the PPO agent (500k steps) | beat Guile 3/3, beat DQN 3/3 |
| ↳ [`streetfighter/dqn/`](streetfighter/dqn/README.md) | the DQN agent (300k steps) | replay-buffer learner, beat Guile 3/3 |
| ↳ [`streetfighter/ppo_vs_dqn/`](streetfighter/ppo_vs_dqn/README.md) | the AI FIGHT CLUB match | GIFs + 9:16 reel |
| [`mario_ga/`](mario_ga/README.md) | genetic algorithm, 20–40 Marios **in one scene** | top-5 breeding, ghost-crowd GIFs, stagnation shake-ups |
| [`mario_kart/`](mario_kart/README.md) | Super Mario Kart time trial | reward read from the **minimap** (no RAM hunting), anti-exploit rules |
| ↳ [`mario_kart/ppo/`](mario_kart/ppo/README.md) | the PPO driver | settings ready, training next |
| ↳ [`mario_kart/dqn/`](mario_kart/dqn/README.md) | the DQN driver | for the PPO-vs-DQN comparison |

---

## ⚙️ How every project works

```mermaid
flowchart LR
    ROM[your ROM] --> EMU[emulator<br/>gym-retro / nes-py]
    EMU --> WRAP[wrappers<br/>frame-skip · grayscale 84x84 · 4-frame stack]
    WRAP --> NET[CNN policy<br/>PPO or DQN]
    NET -- button combo --> EMU
    EMU -- reward: score · health · progress --> NET
    NET --> OUT[GIFs · checkpoints · TensorBoard]
```

* **Observation:** raw pixels, grayscale, stacked frames. **Actions:** a small table of button combos.
* **Rewards are shaped per game** — damage dealt minus damage taken (Street Fighter), distance (Mario, Mario Kart), score and lives (Contra).
* **Clips are first-class output.** Every trainer saves a GIF of the *current* policy after training episode 1, 10, 20 … so you can
  watch the agent go from flailing to winning. When a stage is cleared, the clip is saved with the **training step in its file name**.
* **One training at a time:** a tiny job queue ([`train_queue.py`](train_queue.py)) runs the trainings back to back so a CPU-only PC stays usable.

---

## 🚀 Quick start

```powershell
# clone, then from the repo root:

# 1) Python 3.8 environment for Contra, Street Fighter and Mario Kart (gym-retro)
py -3.8 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir "pip<24.1" "setuptools<=65.5.0" "wheel<0.40.0"
.\.venv\Scripts\python.exe -m pip install --no-cache-dir gym-retro==0.8.0 gym==0.21.0 "stable-baselines3[extra]==1.8.0" "numpy<1.25" imageio imageio-ffmpeg opencv-python-headless
.\.venv\Scripts\python.exe -m pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

# 2) Python 3.13 environment for Mario and the Mario GA (nes-py)
py -3.13 -m venv .venv-mario
.\.venv-mario\Scripts\python.exe -m pip install gym-super-mario-bros nes-py stable-baselines3 imageio pillow opencv-python-headless tensorboard
.\.venv-mario\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

> ⚠️ Do **not** `pip install stable-retro` on Windows — there are no wheels and it compiles for a very long time. gym-retro 0.8 works.

### 🕹️ How to add the ROMs

The repo contains **no ROMs** — bring your own, dumped from cartridges you own. Each game has a `rom` folder with a README that says which file to use:

| Game | Put your ROM in | Then run once |
|---|---|---|
| Mario | nothing to do — the ROM ships inside the `gym-super-mario-bros` package | – |
| Contra (NES) | [`contra/roms/`](contra/roms/README.md) | `.\.venv\Scripts\python.exe contra\train.py --rom contra\roms --steps 1000` |
| Street Fighter II SCE (Genesis) | [`streetfighter/rom/`](streetfighter/rom/README.md) | `.\.venv\Scripts\python.exe streetfighter\setup_rom.py` |
| Super Mario Kart (SNES) | [`mario_kart/rom/`](mario_kart/rom/README.md) | `.\.venv\Scripts\python.exe mario_kart\setup_rom.py` |

The setup scripts import the ROM locally and record the start states; everything they create from a ROM stays git-ignored.

Then pick a project and follow its README. Each one has copy-paste commands for **train → watch → record GIF**.
Run every command from the repo root.

### Train one job at a time (queue)

```powershell
Start-Process .\.venv\Scripts\python.exe -ArgumentList 'train_queue.py' -WindowStyle Hidden
Get-Content train_queue.log -Tail 20          # which job started / ended
```

`train_queue.txt` lists the jobs (`name | command`); edit the waiting lines while it runs. Finished jobs are marked `# done`.

---

## 🗺️ Repo layout

```
.
├── mario/          PPO · Mario 1-1                       (.venv-mario)
├── contra/         PPO · Contra stage 1                  (.venv)
├── streetfighter/  PPO · DQN · PPO-vs-DQN · reel         (.venv)
├── mario_ga/       genetic algorithm · Mario             (.venv-mario)
├── mario_kart/     PPO / DQN · Super Mario Kart          (.venv)
├── train_queue.py  one-job-at-a-time runner
└── train_queue.txt the job list
```

Models, checkpoints, GIFs, videos, logs and ROMs are **git-ignored** — scripts only. Generate your own by training.

---

## 🔭 What's next

- 🥊 Street Fighter **self-play** so PPO and DQN learn to fight *each other* (the current reel is two agents that only ever trained against the CPU)
- 🏎️ Train Mario Kart, then PPO vs DQN ghost races
- 🧬 Get the genetic Mario over the last stretch of 1-1

<div align="center">

**Built for fun, shared for learning.** If you like it, ⭐ the repo and share the clips.

`#reinforcementlearning` `#ai` `#machinelearning` `#retrogaming` `#supermario` `#streetfighter` `#contra` `#mariokart` `#python` `#pytorch` `#stablebaselines3`

</div>
