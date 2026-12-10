<div align="center">

# 🥊 AI FIGHT CLUB — PPO vs DQN

**Two trained agents, one screen: Ryu (PPO) against Ryu (DQN) in 2-player V.S. mode.**

![Matchup](https://img.shields.io/badge/matchup-PPO%20500k%20vs%20DQN%20300k-FF6F00) ![Score](https://img.shields.io/badge/head--to--head-PPO%203%20%E2%80%93%200-success) ![Output](https://img.shields.io/badge/output-GIFs%20%2B%209%3A16%20reel-ff69b4)

</div>

Part of [Street Fighter II: PPO vs DQN](../README.md). The [PPO agent](../ppo/README.md) and the [DQN agent](../dqn/README.md) fight each other
in the game's 2-player V.S. mode and the match is turned into GIFs and a 1080×1920 reel for social media.

## 🏆 Result

**PPO won 3 of 3 matches** (PPO trained for 500k steps, DQN for 300k).

Honest caveat: both agents only ever trained against the built-in CPU Guile, never against each other, so the fights look unrefined.
Self-play (each agent training against the other, or against its past selves) is the planned next step.

## 🎬 How the match is set up

* **P1 (left, white gi):** PPO. **P2 (right, alternate colours):** DQN. Both are Ryu.
* Both agents were trained as the **left-hand fighter**. For P2 the screen is flipped horizontally before the network sees it and LEFT/RIGHT are swapped in the predicted buttons.
* Each player keeps its own frame stack. First to 2 rounds wins; on a time-out the fighter with more rounds, then more health, wins.
* The 2-player start state `VS.RyuVsRyu` is recorded by [`setup_rom.py`](../setup_rom.py) from your own ROM.

## 🚀 Run it

```powershell
# 3 matches of each: PPO vs CPU, DQN vs CPU and PPO vs DQN, saved as GIFs in streetfighter\showcase\
.\.venv\Scripts\python.exe streetfighter\showcase.py --episodes 3

# PPO (P1) vs DQN (P2) as a 1080x1920 H.264 reel
.\.venv\Scripts\python.exe streetfighter\battle_and_render.py --output reels/ppo_vs_dqn.mp4

# pick the exact models
.\.venv\Scripts\python.exe streetfighter\battle_and_render.py --p1_model models/ppo_sf2_final.zip --p2_model models/dqn_sf2_final.zip --output reels/final.mp4
```

Models default to the newest PPO / DQN checkpoint in `streetfighter\models\`. The reel needs `imageio-ffmpeg`.

## 📱 What you get

* **GIFs** — named with the result and the training steps of both agents, e.g. `3_ppo_vs_dqn_ep01_PPO_WINS_ppo500000_dqn300000steps.gif`.
* **Reel** — header "AI FIGHT CLUB: PPO vs. DQN", red `P1` / cyan `P2` labels, HP bars, round counters and a winner banner for the last 3 seconds, 25 fps.

<sub>Models, GIFs and videos are git-ignored; generate them locally with the commands above.</sub>
