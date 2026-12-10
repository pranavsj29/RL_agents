"""Self-contained Super Mario Bros environment + neural policy for the genetic algorithm.

Nothing here depends on the other game folders. Contents:

* make_env()         - gym-super-mario-bros + SIMPLE_MOVEMENT joypad (nes-py emulator)
* observe()          - what the network "sees": a grid of tiles read from the NES RAM next to Mario + 4 scalars
* Policy             - a tiny MLP (numpy only) whose weights are the genome
* run_episode()      - play one run with a genome (optionally recording it, see gif_tools.py)
* worker_*           - the functions the multiprocessing workers run (evaluate / replay a genome)
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):    # tiny matrices: one BLAS thread per process
    os.environ.setdefault(_v, "1")                                           # (importing numpy otherwise commits ~230 MB)

import numpy as np

import sprites

LEVEL = "SuperMarioBros-1-1-v0"
FRAME_SKIP = 4            # one decision every 4 emulator frames (15 decisions per second of game time)
ACTION_NAMES = ["NOOP", "right", "right+A", "right+B", "right+A+B", "A", "left"]   # SIMPLE_MOVEMENT order

# --------------------------------------------------------------------------------------------------
# Network input
#   tile grid: the level has 13 tile rows (y = 32 + 16*row). We look at rows FIRST_ROW..12 (absolute, so the
#   ground and pits stay at the same input while Mario jumps) and at columns around Mario (relative).
#   scalars: on_ground, vertical speed, horizontal speed, Mario's height.
# --------------------------------------------------------------------------------------------------
FIRST_ROW = 3
N_ROWS = 13 - FIRST_ROW               # 10
COLS_BEHIND, COLS_AHEAD = 2, 8
N_COLS = COLS_BEHIND + 1 + COLS_AHEAD  # 11
N_SCALARS = 4
N_INPUTS = N_ROWS * N_COLS + N_SCALARS
N_HIDDEN = 16
N_OUTPUTS = len(ACTION_NAMES)
W1_SIZE = N_HIDDEN * (N_INPUTS + 1)
GENOME_SIZE = W1_SIZE + N_OUTPUTS * (N_HIDDEN + 1)

NON_SOLID_TILES = (0x00, 0x60)        # 0x60 is the invisible (hidden 1-up / coin) block: sky-coloured, only hit from below
_ROWS = np.arange(FIRST_ROW, 13)


def make_env(level=LEVEL):
    """The raw emulator environment (gymnasium API: reset() -> (obs, info), step() -> 5-tuple)."""
    from gym_super_mario_bros import make as make_smb
    from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
    from nes_py.wrappers import JoypadSpace

    return JoypadSpace(make_smb(level), SIMPLE_MOVEMENT)


def mario_position(ram):
    """(x in level, y of the top of the sprite on screen, is_big)"""
    x = int(ram[0x6D]) * 256 + int(ram[0x86])
    y_top = int(ram[0x3B8]) + 16
    return x, y_top, int(ram[0x756]) > 0


def window_origin(ram):
    """(first column of the window in level tiles, x of the screen's left edge)."""
    x, _, _ = mario_position(ram)
    screen_left = int(ram[0x71A]) * 256 + int(ram[0x71C])
    return (x + 8) // 16 - COLS_BEHIND, screen_left


def tile_window(ram):
    """int8 grid (N_ROWS, N_COLS): 0 empty, 1 solid tile, -1 enemy. Row 0 is level row FIRST_ROW, column COLS_BEHIND is Mario's."""
    first_col, screen_left = window_origin(ram)
    cols = first_col + np.arange(N_COLS)
    addr = 0x500 + ((cols // 16) % 2 * 208 + cols % 16)[None, :] + _ROWS[:, None] * 16
    tiles = ram[addr]
    grid = ((tiles != 0) & (tiles != 0x60)).astype(np.int8)
    loaded = (cols * 16 >= screen_left) & (cols * 16 < screen_left + 256 + 16)   # columns beyond the screen are stale
    grid[:, ~loaded] = 0
    for i in range(5):
        if ram[0x0F + i]:
            ex = int(ram[0x6E + i]) * 256 + int(ram[0x87 + i])
            c = (ex + 8) // 16 - first_col
            r = (int(ram[0xCF + i]) + 8 - 32) // 16 - FIRST_ROW
            if 0 <= c < N_COLS and 0 <= r < N_ROWS:
                grid[r, c] = -1
    return grid


def observe(ram):
    """Network input vector (float32, length N_INPUTS)."""
    y_speed = int(ram[0x9F]) - 256 if ram[0x9F] > 127 else int(ram[0x9F])
    x_speed = int(ram[0x57]) - 256 if ram[0x57] > 127 else int(ram[0x57])
    y_top = int(ram[0x3B8]) + 16
    scalars = np.array([1.0 if ram[0x1D] == 0 else 0.0, y_speed / 5.0, x_speed / 30.0, (y_top - 120) / 80.0], dtype=np.float32)
    return np.concatenate([tile_window(ram).ravel().astype(np.float32), scalars])


def ascii_grid(grid):
    chars = {0: ".", 1: "#", -1: "E"}
    return "\n".join("".join(chars[int(v)] for v in row) for row in grid)


# --------------------------------------------------------------------------------------------------
# Policy: a one-hidden-layer MLP stored in a flat genome
# --------------------------------------------------------------------------------------------------
class Policy:
    """genome layout: W1 (hidden x (inputs+1)) row-major, then W2 (outputs x (hidden+1)); the last column of each is the bias."""

    def __init__(self, genome):
        genome = np.asarray(genome, dtype=np.float32)
        self.w1 = genome[:W1_SIZE].reshape(N_HIDDEN, N_INPUTS + 1)
        self.w2 = genome[W1_SIZE:].reshape(N_OUTPUTS, N_HIDDEN + 1)

    def act(self, x):
        h = np.tanh(self.w1[:, :-1] @ x + self.w1[:, -1])
        return int(np.argmax(self.w2[:, :-1] @ h + self.w2[:, -1]))


def random_genome(rng, scale=0.5, right_bias=0.5):
    """Random weights; the output biases of the 'right' actions start a little higher so many individuals move at all."""
    g = rng.normal(0.0, scale, GENOME_SIZE).astype(np.float32)
    w2 = g[W1_SIZE:].reshape(N_OUTPUTS, N_HIDDEN + 1)
    w2[1:5, -1] += right_bias
    return g


# --------------------------------------------------------------------------------------------------
# Playing one run
# --------------------------------------------------------------------------------------------------
def run_episode(env, genome, max_steps=1500, stuck_steps=100, recorders=(), on_frame=None):
    """Play one run from the start of the level and return a result dict.

    max_steps    hard cap on decisions (4 emulator frames each)
    stuck_steps  stop when the furthest x has not improved for this many decisions (None = never)
    recorders    objects with add(ram, screen), called after every emulator frame (gif_tools.Recorder, Tracker); they keep only what they need
    on_frame     callback(screen, info, action) after every emulator frame (live viewer); it may raise to abort
    fitness = furthest x reached (+ 5000 + 5 per second of game time left when the flag is reached)
    """
    policy = Policy(genome)
    env.reset()
    ram, screen = env.unwrapped.ram, env.unwrapped.screen
    for rec in recorders:
        rec.add(ram, screen)
    max_x, best_step, flag, info, steps = 0, 0, False, {}, 0
    for steps in range(1, max_steps + 1):
        action = policy.act(observe(ram))
        done = False
        for _ in range(FRAME_SKIP):
            _, _, terminated, truncated, info = env.step(action)
            for rec in recorders:
                rec.add(ram, screen)
            if on_frame is not None:
                on_frame(screen, info, action)
            if terminated or truncated:
                done = True
                break
        x = int(info.get("x_pos", 0))
        if x > max_x:
            max_x, best_step = x, steps
        if info.get("flag_get"):
            flag = True
            break
        if done or (stuck_steps and steps - best_step >= stuck_steps):
            break
    time_left = int(info.get("time", 0)) if flag else 0
    fitness = max_x + (5000 + 5 * time_left if flag else 0)
    return {"fitness": float(fitness), "x": max_x, "flag": flag, "steps": steps, "time_left": time_left}


# --------------------------------------------------------------------------------------------------
# Where is Mario, what does he look like? (for the "whole generation in one scene" GIF; pixels come from sprites.py)
# --------------------------------------------------------------------------------------------------
class Tracker:
    """Records where Mario is and what he looks like, every `step`-th emulator frame (the same moments for every Mario, because
    every run starts from the same state), so a whole generation can later be drawn into ONE scene (gif_tools.write_crowd_gif).

    Sprite pixels are read with sprites.py. That module needs the sprite state taken after EVERY emulator frame (the picture returned
    by step() shows the previous step's sprites and scroll), so add() is called for every frame and keeps the last state.

    export() -> dict
        n       number of recorded moments (moment t = emulator frame t * step)
        camera  world x of the screen's left edge in that frame, per moment
        wx, y   Mario's left edge in world pixels / top edge on the screen, per moment
        sid     index into `atlas` (-1 = Mario hidden), per moment
        atlas   the distinct sprite shapes (uint8 luminance arrays (h, w), 0 = transparent) - only a few dozen per run
    """

    def __init__(self, step=4):
        self.step, self.count = step, 0
        self.state = None
        self.camera, self.wx, self.y, self.sid = [], [], [], []
        self.atlas, self._ids = [], {}

    def add(self, ram, screen):
        if self.state is None:                                 # right after reset(): there is no earlier state; use the current one
            self.state = sprites.sprite_state(ram)
        if self.count % self.step == 0:
            sp = sprites.extract(self.state, screen)
            self.camera.append(self.state[2])
            if sp is None:
                self.wx.append(0)
                self.y.append(0)
                self.sid.append(-1)
            else:
                key = (sp.lum.shape, sp.lum.tobytes())
                sid = self._ids.get(key)
                if sid is None:
                    sid = self._ids[key] = len(self.atlas)
                    self.atlas.append(sp.lum)
                self.wx.append(sp.wx)
                self.y.append(sp.y)
                self.sid.append(sid)
        self.state = sprites.sprite_state(ram)
        self.count += 1

    def export(self):
        return {"n": len(self.camera), "camera": np.array(self.camera, np.int32), "wx": np.array(self.wx, np.int32),
                "y": np.array(self.y, np.int16), "sid": np.array(self.sid, np.int16), "atlas": self.atlas}


# --------------------------------------------------------------------------------------------------
# multiprocessing workers (each builds its emulator once)
# --------------------------------------------------------------------------------------------------
_WORKER = {}


def worker_init(level, max_steps, stuck_steps, track=True):
    import warnings

    warnings.filterwarnings("ignore")
    _WORKER["env"] = make_env(level)
    _WORKER["cfg"] = (max_steps, stuck_steps)
    _WORKER["track"] = track


def worker_eval(genome):
    """Evaluate one genome. Returns (result, track); track is None when tracking is off."""
    max_steps, stuck_steps = _WORKER["cfg"]
    tracker = Tracker() if _WORKER["track"] else None
    result = run_episode(_WORKER["env"], genome, max_steps, stuck_steps, recorders=[tracker] if tracker else ())
    return result, (tracker.export() if tracker else None)


def worker_replay(task):
    """Replay one genome. task = (genome, max_steps, stuck_steps, Recorder kwargs or None, with_track).
    Returns (result, clip or None, track or None); the clip holds small palette-indexed frames (gif_tools.Recorder)."""
    from gif_tools import Recorder

    genome, max_steps, stuck_steps, rec_kwargs, with_track = task
    recorder = Recorder(**rec_kwargs) if rec_kwargs else None
    tracker = Tracker() if with_track else None
    recorders = [r for r in (recorder, tracker) if r is not None]
    result = run_episode(_WORKER["env"], genome, max_steps, stuck_steps, recorders=recorders)
    return result, (recorder.clip() if recorder else None), (tracker.export() if tracker else None)
