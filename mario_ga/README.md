<div align="center">

# 🧬 Super Mario Bros 1-1 — evolved, not trained

**20–40 Marios run the level at the same time. The 5 that get furthest breed. Repeat.**

![Algo](https://img.shields.io/badge/algo-genetic%20algorithm-8A2BE2) ![Brain](https://img.shields.io/badge/brain-1%2C959%20weights-orange) ![Deps](https://img.shields.io/badge/deps-numpy%20%2B%20emulator-blue) ![GPU](https://img.shields.io/badge/GPU-none%20needed-lightgrey)

</div>

No gradients, no PyTorch: a population of tiny neural networks ("Marios") plays level 1-1 at the same time, the ones that get
furthest breed, and generation after generation they get further. Every generation is saved as **one GIF with the whole crowd in a
single scene** — the best Mario is the camera, everyone else is a coloured ghost at their real position.

## 🏆 Result so far

The evolution reached **x = 2851 of about 3160** (the flag) — not cleared yet. The first run (20 Marios, mutation fading to its minimum)
stalled at x = 2162 for 100+ generations; a bigger population (40) with stronger, slower-fading mutation reached 2851, and the stagnation
**shake-ups** below were added for the next plateau.

## 🎲 Stuck? Shake it up

When the best distance does not improve for `--stagnation` generations (default 15), the next generation gets extra randomness:
the mutation strength is reset, the mutation rate is multiplied (`--shake_rate`), a big share of the generation are brand-new random
Marios (`--shake_random`) and a few Marios from *outside* the top 5 may breed (`--shake_parents`). The elites are kept, so progress is never lost.

A separate project from `mario\` (PPO). Own code, own models, own GIFs. Only the Python environment `.venv-mario` is shared (the GA itself needs just numpy + Pillow + the emulator).

Run every command from the repo root (paths you pass are relative to this folder, `mario_ga`).

```powershell
# train: 20 Marios per generation, up to 100 generations, stop as soon as one reaches the flag
.\.venv-mario\Scripts\python.exe mario_ga\train.py --generations 100 --population 20 --workers 3 --until_clear

# same on a busy PC: 2 emulators, below-normal CPU priority
.\.venv-mario\Scripts\python.exe mario_ga\train.py --generations 100 --workers 2 --low_priority --until_clear

# continue where it stopped (loads models\population.npy)
.\.venv-mario\Scripts\python.exe mario_ga\train.py --resume --generations 100 --until_clear

# watch the best Mario live (repeats until you close the window / press q); --show-grid draws what the network sees
.\.venv-mario\Scripts\python.exe mario_ga\watch.py --show-grid

# play the best genome once and save a GIF
.\.venv-mario\Scripts\python.exe mario_ga\play.py --out gifs/best_run.gif

# quick smoke test (about a minute)
.\.venv-mario\Scripts\python.exe mario_ga\train.py --generations 3 --population 10 --workers 2
```

A fresh `train.py` run (without `--resume`) first moves the previous `models\`, `gifs\` and `history.csv` into `archive\run_<time>\`, so nothing is overwritten.
Ctrl+C stops training; the last finished generation is already saved (`--resume` continues from it).

## What it writes (all inside `mario_ga\`)

| file | what |
|---|---|
| `gifs\gen_NNN.gif` | **one scene per generation** with all Marios of that generation in it (see below) |
| `gifs\final_single_play.gif` | after the last generation: the best Mario ever found plays once, alone, in natural colours |
| `history.csv` | one row per generation: best fitness / distance, flag, **top-5 distances**, mean, median, best ever, mutation sigma, seconds, GIF name |
| `models\best_genome.npy` | the best genome so far (1,959 numbers) - what `play.py` and `watch.py` load |
| `models\population.npy`, `models\ga_state.json` | the whole last generation, for `--resume` |

Each generation prints one line: `gen 007 | best fitness 1234 (x_pos 1234, flag False) | top5 x [1234, 1210, 1180, 1100, 1090] | mean 456 | time 21s`

### The generation GIF: all Marios in ONE scene

Super Mario Bros has one player per emulator, so every Mario of the generation runs in its own emulator. For the GIF they are drawn
into a single picture: **the best Mario (natural red colours) is the real game screen and the camera follows him; every other Mario
is drawn into that screen at its real position in the level.** The best Mario carries the label `#1`; the next four of the top 5 are strong
coloured ghosts (blue, green, yellow, magenta) with their `#rank`, and the rest of the population are lighter pastel ghosts in several tints.
A Mario that died, got stuck or finished simply disappears; the top line shows `gen N  best X  alive k/N`.
(The sprite pixels are read from the NES memory and the game's own tile data by `sprites.py`.)

## How it works

* **Brain** = a tiny network with 1,959 weights (the *genome*): 114 inputs -> 16 tanh units -> 7 outputs. The 7 outputs are the
  `SIMPLE_MOVEMENT` button combinations (nothing, right, right+A, right+B, right+A+B, A, left); the strongest output is pressed for 4 frames.
* **Input** = what is around Mario, read straight from the NES memory: a grid of 10 rows x 11 columns of tiles (2 columns behind, Mario's column,
  8 ahead; 0 = empty, 1 = solid block / pipe / ground, -1 = enemy) plus 4 numbers (standing on the ground, vertical speed, horizontal speed, height).
  `watch.py --show-grid` draws exactly this grid over the game: green = solid, red = enemy, yellow frame = Mario's column.
* **Fitness** = furthest x position reached (+ a big bonus and a small time bonus when the flag is reached). A run ends when Mario dies,
  reaches the flag, makes no new progress for 100 decisions (about 7 s) or after 1,500 decisions.
* **Selection**: only the **top 5** (`--top_k`) by distance breed. Next generation = the 5 elites copied unchanged
  + 13 children (80 %: crossover of two random top-5 parents, 20 %: a mutated clone of one top-5 parent) + 2 brand-new random Marios.
  Every child gets Gaussian mutation (8 % of the weights, sigma 0.25 shrinking by 1.5 % per generation, each child's strength randomly 0.5x-2x).
  Crossover works per hidden unit (a unit's incoming and outgoing weights stay together).
* The emulator is deterministic, so a genome always plays exactly the same run: elites are not re-evaluated, GIFs show exactly what was measured.

## Main options of `train.py`

| option | default | meaning |
|---|---|---|
| `--generations` | 40 | generations to run in this call |
| `--population` | 20 | Marios per generation (all drawn into the scene) |
| `--top_k` / `--elite` | 5 / 5 | how many Marios breed / are copied unchanged |
| `--random` | population/10 | brand-new random Marios per generation |
| `--workers` | 3 | parallel emulators (use 2 or `--low_priority` while other jobs are running) |
| `--until_clear` | off | stop as soon as a Mario reaches the flag |
| `--resume` | off | continue from `models\population.npy` |
| `--seed` | 0 | random seed |
| `--gif_every` / `--no_gifs` | 1 / off | save the generation GIF every N generations / never (the final single-play GIF is always saved) |
| `--max_steps` / `--stuck` | 1500 / 100 | decisions per run / decisions without progress before a run is cut |
| `--mutation_rate`, `--sigma`, `--sigma_decay` | 0.08, 0.25, 0.985 | mutation settings |
| `--stagnation` | 15 | shake-up after this many generations without a new best distance (0 = never) |
| `--shake_random`, `--shake_rate`, `--shake_parents` | 0.4, 2.5, 6 | shake-up strength: share of random Marios, mutation-rate multiplier, extra parents from outside the top K |
| `--level` | `SuperMarioBros-1-1-v0` | other levels work in principle, but the settings were tuned for 1-1 |

`play.py`: `--genome`, `--out`, `--max-steps`, `--level`. `watch.py`: `--genome`, `--scale`, `--show-grid`, `--once`, `--fps`.

## Files

`train.py` (the GA, GIFs, logging) - `ga_env.py` (emulator, tile grid, network, one run, tracking) - `gif_tools.py` (small GIF writers) -
`sprites.py` (Mario's sprite pixels from the NES state) - `play.py` - `watch.py`.
No GPU, no PyTorch. Each emulator process needs about 50-80 MB of memory (numpy is limited to one BLAS thread to keep the memory commit small).
