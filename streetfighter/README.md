<div align="center">

# 🥊 AI FIGHT CLUB — PPO vs DQN in Street Fighter II

**Two agents learn Street Fighter II' Special Champion Edition from pixels… and then fight each other.**

![Algo](https://img.shields.io/badge/algo-PPO%20vs%20DQN-FF6F00) ![Env](https://img.shields.io/badge/env-gym--retro%20(custom%20Genesis%20integration)-blue) ![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white) ![Output](https://img.shields.io/badge/output-GIFs%20%2B%209%3A16%20reel-ff69b4) ![Platform](https://img.shields.io/badge/Windows-native%2C%20no%20WSL-0078D6)

</div>

## 🏆 Results

| Matchup | Training | Outcome (3 recorded matches each) |
|---|---|---|
| PPO vs CPU Guile | 500k steps | won 3 / 3 |
| DQN vs CPU Guile | 300k steps | won 3 / 3 |
| **PPO vs DQN** (2-player V.S.) | – | **PPO won 3 / 3** |

Honest caveat: Guile is the easiest opponent, and both agents only ever trained against the CPU — so the PPO-vs-DQN fights look
unrefined (two agents that never met each other). **Self-play** is the planned next step to make them fight like they mean it.

Two agents learn **Street Fighter II' Special Champion Edition (Sega Genesis)** and then fight each other.

## 👥 The agents

| Agent | README |
|---|---|
| 🟠 PPO — trained 500k steps | [`ppo/`](ppo/README.md) |
| 🔵 DQN — trained 300k steps | [`dqn/`](dqn/README.md) |
| 🥊 PPO vs DQN — GIFs and the 9:16 reel | [`ppo_vs_dqn/`](ppo_vs_dqn/README.md) |

**Who plays whom**

| Stage | Matchup |
|---|---|
| Training (PPO, DQN separately) | the agent controls **Ryu** (P1, left side) against the game's built-in **CPU Guile** ("Battle 01", round 1 of Champion mode). One training episode = one match: first fighter to win 2 rounds. |
| `showcase.py` | PPO vs CPU, DQN vs CPU, then PPO vs DQN |
| `battle_and_render.py` | PPO (P1 Ryu, left) vs DQN (P2 Ryu, right, alternate colours) in 2-player V.S. mode, rendered as a 9:16 Reel |

It runs natively on Windows in the same Python 3.8 venv as Contra (`.venv`: gym-retro 0.8 + Stable-Baselines3 1.8, CPU only).
You must supply your own legally obtained ROM; it is not included.

| File | Purpose |
|---|---|
| `setup_rom.py` | one-time: imports your ROM and records the start states |
| `wrappers.py` | 16-action table (incl. Hadouken / Shoryuken macros), 84x84 grayscale + frame skip/stack, health-based reward, env factories |
| `train.py` | train `--algo ppo` or `--algo dqn`; checkpoints, TensorBoard, GIFs of episodes 1, 10, 20, ..., `--until_win` |
| `callbacks.py` | GIF every N episodes, win-rate logging, "stage cleared" detection |
| `watch.py` / `play.py` | live window of the newest checkpoint / record a match as a GIF |
| `showcase.py` | GIFs of PPO vs CPU, DQN vs CPU and PPO vs DQN |
| `battle_and_render.py` | 2-player match + 9:16 Instagram Reel (`.mp4`, H.264) |

Run everything from the repo root with `.\.venv\Scripts\python.exe`. Paths you pass (`--model`, `--save-dir`, `--out`) are relative to `streetfighter\`.

## 1. ROM and start states (once)

Put the **Sega Genesis / Mega Drive** ROM (a `.md` / `.bin` / `.gen` file, 3 MB, or a `.zip` containing it) into `streetfighter\rom\`, then:

```powershell
.\.venv\Scripts\python.exe streetfighter\setup_rom.py
```

The arcade (MAME) romset (`s92_*.bin`, `sf2ce.22`, ...) is a different machine and does not work with gym-retro.
gym-retro only knows the checksum of the USA dump, so the script builds a small *custom integration* in `integration\`
(your ROM, the RAM addresses for health / round wins, reward rules) and records two start states by pressing the menu
buttons from a cold boot:

* `Champion.Level1.RyuVsGuile` - 1 player, round 1, fight is live (training and showcase)
* `VS.RyuVsRyu` - 2-player V.S. match, Ryu (P1) vs Ryu (P2) on Ryu's stage (battle / reel)

Use `--force-states` to record them again. If your dump has different menus and the script reports that it could not reach a fight, see "Recording your own state" below.

## 2. Train

```powershell
# PPO, 4 emulators in parallel
.\.venv\Scripts\python.exe streetfighter\train.py --algo ppo --envs 4 --steps 1000000
# DQN, 1 emulator (replay buffer of 50k steps = 1.3 GiB RAM; --buffer-size 100000 needs 2.6 GiB)
.\.venv\Scripts\python.exe streetfighter\train.py --algo dqn --steps 1000000

# keep going from the newest checkpoint / stop as soon as the agent beats the CPU in a full match
.\.venv\Scripts\python.exe streetfighter\train.py --algo ppo --resume latest --steps 1000000 --until_win

# curves (win rate is logged as sf2/win_rate_last50)
.\.venv\Scripts\python.exe -m tensorboard.main --logdir streetfighter\tb_logs
```

* Checkpoints every 25k steps: `models\<algo>_sf2_<steps>_steps.zip`; at the end `models\<algo>_sf2_final.zip`.
  Ctrl+C does not write the final file - use the newest checkpoint (`--resume latest` does this).
* **GIFs:** after training episode 1 and every 10th episode the current policy plays one match and is saved to
  `gifs\<algo>\<algo>_episode_NNNNN_steps_<timesteps>_WIN|LOSS.gif` (first ~90 s of the match, a few MB).
  `--gif_every 50` saves fewer, `--no_gifs` turns it off.
* **Stage clear:** beating Guile in a full match counts as clearing the stage. When a training episode is a win, the policy
  is replayed until it wins in a recorded run: `gifs\<algo>\cleared_<algo>_steps_<n>.gif` and `models\<algo>_sf2_cleared.zip`.
  With `--until_win` training then stops.
* The console prints `[stats]` every 25 episodes (win rate of the last 50, enemy health left at the end).

## 3. Watch and record

```powershell
.\.venv\Scripts\python.exe streetfighter\watch.py --algo ppo        # live window, reloads newer checkpoints
.\.venv\Scripts\python.exe streetfighter\play.py --algo dqn --tries 5 --out dqn_vs_cpu.gif
```

## 4. Showcase GIFs and the Reel

```powershell
# agent 1 (PPO) vs CPU, agent 2 (DQN) vs CPU, agent 1 vs agent 2 - 3 matches each, results in the file names
.\.venv\Scripts\python.exe streetfighter\showcase.py --episodes 3

# PPO (P1) vs DQN (P2) as a 1080x1920 H.264 Reel
.\.venv\Scripts\python.exe streetfighter\battle_and_render.py --output reels/ppo_vs_dqn.mp4
```

Models default to the newest PPO / DQN checkpoint in `models\`; pass `--p1_model` / `--p2_model` to choose, e.g. `models/ppo_sf2_cleared.zip`.
`--max_steps` / `--max_seconds` shorten the matches (quick test: `--episodes 1 --max_steps 300 --max_seconds 20`). Only every 5th emulator
frame is kept while a match is recorded (about 0.5 GB of RAM for a long match instead of 2.7 GB).
Showcase GIFs go to `showcase\`, one set of three per episode: `1_` PPO vs CPU, `2_` DQN vs CPU, `3_` PPO vs DQN. The result and the training steps
of the agents are in the file name and in the caption, e.g. `1_ppo_vs_cpu_ep01_WIN_500000steps.gif`,
`2_dqn_vs_cpu_ep01_LOSS_300000steps.gif`, `3_ppo_vs_dqn_ep01_PPO_WINS_ppo500000_dqn300000steps.gif`.
The Reel needs `imageio-ffmpeg` (`.\.venv\Scripts\python.exe -m pip install imageio-ffmpeg`, already installed here).
`reels\sample_reel_untrained_agents.mp4` shows the Reel layout with untrained agents; the real one comes after PPO and DQN are trained.

## How it works

* **Observation:** RGB frame (cropped 256x200) -> grayscale -> 84x84, an action repeats for 4 emulator frames, 4 frames stacked.
* **Actions (16):** idle, left, right, jump, crouch, light/heavy punch, light/heavy kick, Hadouken, Shoryuken, jump forward/back,
  crouch punch, sweep, medium kick. Special moves are played as a 3-stage input (12 emulator frames) inside one agent step.
* **Reward:** `(enemy damage dealt) - (damage taken)` scaled by 0.02, +/-5 when a round ends, extra +/-10 when the match ends.
  Each damage term is clipped at 0 so the health bars refilling at a new round give no fake reward.
  The episode ends when either fighter has won 2 rounds (or after 4,500 agent steps).
* **Player 2:** both agents were trained as the left-hand fighter. For P2 the frame is flipped before preprocessing and
  LEFT/RIGHT are swapped in the predicted buttons. Each player has its own frame stack.
* **Reel:** 1080x1920 black canvas, the game scaled to the full width, header "AI FIGHT CLUB: PPO vs. DQN", red `P1` / cyan `P2`
  labels, HP bars and numbers, round counters, a winner banner for the last 3 seconds. 25 fps (real time for the 50 Hz Europe ROM).
* **RAM variables** (`integration\...\data.json`): `health`, `enemy_health` (176 = full bar), `matches_won` / `enemy_matches_won`
  (rounds won in the current match), `score`, `continuetimer`.

## Recording your own state

If `setup_rom.py` cannot reach a fight (a different ROM dump), start the game by hand and save a state from Python:

```python
import gzip, retro, retro.data
retro.data.add_custom_integration(r"streetfighter\integration")
env = retro.make("StreetFighterIISpecialChampionEdition-Genesis", state=retro.State.NONE, inttype=retro.data.Integrations.CUSTOM, use_restricted_actions=retro.Actions.ALL)
env.reset()
# ... env.step(buttons) through the menus until round 1 is live ...
with gzip.open(r"streetfighter\integration\StreetFighterIISpecialChampionEdition-Genesis\Champion.Level1.RyuVsGuile.state", "wb") as f:
    f.write(env.unwrapped.em.get_state())
```

## Troubleshooting

* `Street Fighter is not set up yet`: run `setup_rom.py` (needs the ROM in `rom\`).
* The CPU is shared with other trainings: PPO with 4 emulators needs about 4 cores; check Task Manager if `fps` in the training table is very low.
* Fights stall or the agent stands still: train longer; the reward only moves when health changes.
* The stock gym-retro start states crash on the Europe ROM (the screen shows a register dump): use the states `setup_rom.py` records.
