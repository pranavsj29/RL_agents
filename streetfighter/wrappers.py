"""Shared gym wrappers and helpers for the Street Fighter II agents (PPO / DQN) on gym-retro 0.8 (Windows, CPU).

Everything that must behave identically in training (train.py), the GIF callbacks, the viewer and the
2-player scripts (battle_and_render.py, showcase.py) lives here:

* the custom gym-retro integration loader (see setup_rom.py)
* the discrete action table (button combos + Hadouken / Shoryuken macros)
* frame preprocessing (RGB -> grayscale -> 84x84) and a manual 4-frame stacker
* the dense, health-based reward wrapper
* environment / vectorized-environment factories
"""
import os
import re
import time

import cv2
import gym
import numpy as np
from gym import spaces
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecTransposeImage

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = "StreetFighterIISpecialChampionEdition-Genesis"
INTEGRATION_DIR = os.path.join(HERE, "integration")
STATE_1P = "Champion.Level1.RyuVsGuile"     # round 1 vs the CPU (Guile); created by setup_rom.py
STATE_2P = "VS.RyuVsRyu"                    # round 1 of a 2-player V.S. match (P1 Ryu left, P2 Ryu right)

FRAME_SIZE = 84        # observation is FRAME_SIZE x FRAME_SIZE grayscale
FRAME_SKIP = 4         # every action (or macro stage) is held for this many emulator frames
N_STACK = 4            # number of consecutive frames the network sees
MAX_HP = 176           # health value of a full bar in this game
ROUNDS_TO_WIN = 2      # best-of-three: first to two rounds wins the match
EMULATOR_FPS = 50      # the Europe cartridge runs at the PAL rate (49.70 Hz)
MAX_EPISODE_STEPS = 4500   # agent steps (= 18,000 emulator frames, far longer than any real match)
GIF_STEP = 5               # GIFs keep every 5th emulator frame -> ~10 fps at real-time speed, much smaller files
MAX_GIF_FRAMES = 4500      # training GIFs cover at most this many emulator frames (~90 s of game time)

# --------------------------------------------------------------------------------------
# Discrete action table
# --------------------------------------------------------------------------------------
# Genesis 6-button layout: X/Y/Z = light/medium/heavy punch, A/B/C = light/medium/heavy kick.
# "RIGHT" means "towards the opponent" for a character standing on the left (P1 side).
# Each inner list is one stage of the input; every stage is held for FRAME_SKIP frames.
_ACTION_STAGES = {
    "idle": [[]],
    "move_left": [["LEFT"]],
    "move_right": [["RIGHT"]],
    "jump": [["UP"]],
    "crouch": [["DOWN"]],
    "light_punch": [["X"]],
    "heavy_punch": [["Z"]],
    "light_kick": [["A"]],
    "heavy_kick": [["C"]],
    # Quarter-circle forward + punch  (down, down-forward, forward+punch)
    "hadouken": [["DOWN"], ["DOWN", "RIGHT"], ["RIGHT", "X"]],
    # Dragon punch (forward, down, down-forward + punch)
    "shoryuken": [["RIGHT"], ["DOWN"], ["DOWN", "RIGHT", "X"]],
    # extras that make the agent's life easier against the CPU
    "jump_forward": [["UP", "RIGHT"]],
    "jump_back": [["UP", "LEFT"]],
    "crouch_punch": [["DOWN", "Z"]],
    "sweep": [["DOWN", "C"]],
    "medium_kick": [["B"]],
}
ACTION_NAMES = list(_ACTION_STAGES)
N_ACTIONS = len(ACTION_NAMES)


def expand_action(index, buttons, mirror=False, hold=FRAME_SKIP):
    """Turn a discrete action index into per-frame button presses.

    Returns a uint8 array of shape (n_frames, len(buttons)). Simple actions last `hold`
    frames, special-move macros last 3 * `hold` frames. With mirror=True the LEFT and
    RIGHT columns are swapped, which is how player 2 (standing on the right) reuses a
    policy that was trained as player 1.
    """
    rows = []
    for stage in _ACTION_STAGES[ACTION_NAMES[int(index)]]:
        row = np.zeros(len(buttons), dtype=np.uint8)
        for name in stage:
            row[buttons.index(name)] = 1
        rows.extend([row] * hold)
    frames = np.stack(rows)
    if mirror:
        left, right = buttons.index("LEFT"), buttons.index("RIGHT")
        frames[:, [left, right]] = frames[:, [right, left]]
    return frames


# --------------------------------------------------------------------------------------
# Observation helpers
# --------------------------------------------------------------------------------------
def preprocess_frame(rgb):
    """RGB frame (H, W, 3) -> grayscale, resized (84, 84, 1) uint8."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)
    return small[..., None]


class FrameStacker:
    """Manual frame stack with the same layout as SB3's VecFrameStack + VecTransposeImage.

    battle_and_render.py keeps one stacker per player so each can be fed its own
    (possibly mirrored) view of the screen.
    """

    def __init__(self, n=N_STACK):
        self.n = n
        self.reset()

    def reset(self):
        self.buf = np.zeros((FRAME_SIZE, FRAME_SIZE, self.n), dtype=np.uint8)

    def push(self, frame):
        self.buf = np.roll(self.buf, -1, axis=-1)
        self.buf[..., -1:] = frame
        return self.model_input()

    def model_input(self):
        """Channel-first batch of one: (1, n, 84, 84)."""
        return np.transpose(self.buf, (2, 0, 1))[None]


# --------------------------------------------------------------------------------------
# Game state helpers
# --------------------------------------------------------------------------------------
def read_state(info):
    """(hp, enemy_hp, rounds_won, enemy_rounds_won) from a retro `info` dict."""
    hp = int(np.clip(int(info.get("health", MAX_HP)), 0, MAX_HP))
    enemy_hp = int(np.clip(int(info.get("enemy_health", MAX_HP)), 0, MAX_HP))
    return hp, enemy_hp, int(info.get("matches_won", 0)) & 0xFF, int(info.get("enemy_matches_won", 0)) & 0xFF


def latest_checkpoint(folder, algo):
    """Newest `<algo>_sf2_<steps>_steps.zip` in `folder` by step count (None when there is none)."""
    best, best_steps = None, -1
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            m = re.fullmatch(rf"{algo}_sf2_(\d+)_steps\.zip", name)
            if m and int(m.group(1)) > best_steps:
                best, best_steps = os.path.join(folder, name), int(m.group(1))
    return best


def load_for_play(path, algo=None):
    """Load a trained PPO / DQN model only to play with it.

    SB3 allocates the DQN replay buffer when a model is loaded, even if it is never used: 1.3 GiB for 50k
    steps, 2.6 GiB for the old 100k default. A 1-slot buffer keeps inference-only processes small.
    """
    from stable_baselines3 import DQN, PPO

    algo = algo or ("dqn" if "dqn" in os.path.basename(path).lower() else "ppo")
    if algo == "dqn":
        return DQN.load(path, device="cpu", buffer_size=1)
    return PPO.load(path, device="cpu")


def retro_make(state=None, players=1):
    """Create the raw gym-retro environment from the custom integration written by setup_rom.py."""
    import retro
    import retro.data

    if not os.path.isfile(os.path.join(INTEGRATION_DIR, GAME, "rom.md")):
        raise SystemExit("Street Fighter is not set up yet. Put your Genesis ROM in streetfighter\\rom\\ and run:  python setup_rom.py")
    if INTEGRATION_DIR not in getattr(retro.data.Integrations, "CUSTOM_PATHS", []):
        retro.data.add_custom_integration(INTEGRATION_DIR)
    return retro.make(
        GAME,
        state=state or (STATE_1P if players == 1 else STATE_2P),
        inttype=retro.data.Integrations.CUSTOM,
        use_restricted_actions=retro.Actions.ALL,
        players=players,
    )


# --------------------------------------------------------------------------------------
# Wrappers
# --------------------------------------------------------------------------------------
class FrameRecorder(gym.Wrapper):
    """Appends raw RGB emulator frames to `sink` (used for GIFs); place it right above retro.

    Only every `every`-th emulator frame is kept and at most `limit` frames are stored: a full-rate
    recording of a long match needs several GB of RAM (one 256x200 RGB frame is 150 kB).
    """

    def __init__(self, env, sink, every=1, limit=None):
        super().__init__(env)
        self.sink, self.every, self.limit = sink, max(1, every), limit
        self._count = 0

    def _record(self, frame):
        if self._count % self.every == 0 and (self.limit is None or len(self.sink) < self.limit):
            self.sink.append(frame.copy())
        self._count += 1

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._count = 0
        self._record(obs)
        return obs

    def step(self, action):
        out = self.env.step(action)
        self._record(out[0])
        return out


class RenderEveryFrame(gym.Wrapper):
    """Shows every emulator frame in gym-retro's window and keeps real-time speed (used by watch.py)."""

    def __init__(self, env, fps=EMULATOR_FPS):
        super().__init__(env)
        self.delay = 1.0 / fps

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self.env.render()
        return obs

    def step(self, action):
        t0 = time.time()
        out = self.env.step(action)
        self.env.render()
        spare = self.delay - (time.time() - t0)
        if spare > 0:
            time.sleep(spare)
        return out


class StreetFighterActionWrapper(gym.Wrapper):
    """Discrete(N_ACTIONS) action space over the 12-button Genesis pad, with 4-frame skip and macros."""

    def __init__(self, env, hold=FRAME_SKIP):
        super().__init__(env)
        self.buttons = list(env.unwrapped.buttons)
        self.hold = hold
        self.action_space = spaces.Discrete(N_ACTIONS)

    def step(self, action):
        total_reward = 0.0
        done = False
        for row in expand_action(action, self.buttons, hold=self.hold):
            obs, reward, done, info = self.env.step(row)
            total_reward += reward
            if done:
                break
        return obs, total_reward, done, info


class StreetFighterRewardWrapper(gym.Wrapper):
    """Dense reward from health: damage dealt minus damage taken, plus round / match bonuses.

    Spec formula: (prev_enemy_hp - curr_enemy_hp) - (prev_hp - curr_hp).
    Each term is clipped at 0: when a new round starts both bars refill, and the raw difference
    would hand out a huge fake reward (or penalty) at every round change.
    The episode ends when either fighter has won ROUNDS_TO_WIN rounds (the built-in scenario only
    ends after the continue countdown), or after `max_episode_steps` agent steps. On the last step
    `info` gains: won, lost (0/1), hp, enemy_hp, rounds, enemy_rounds.
    """

    def __init__(self, env, reward_scale=0.02, round_bonus=5.0, match_bonus=10.0, max_episode_steps=MAX_EPISODE_STEPS):
        super().__init__(env)
        self.reward_scale = reward_scale
        self.round_bonus = round_bonus
        self.match_bonus = match_bonus
        self.max_episode_steps = max_episode_steps
        self._prev = (MAX_HP, MAX_HP, 0, 0)
        self._steps = 0

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._prev = read_state(self.env.unwrapped.data.lookup_all())   # works for any start state, even mid-fight
        self._steps = 0
        return obs

    def step(self, action):
        obs, _, done, info = self.env.step(action)  # built-in score reward is ignored
        hp, enemy_hp, wins, enemy_wins = read_state(info)
        prev_hp, prev_enemy_hp, prev_wins, prev_enemy_wins = self._prev

        reward = (max(0, prev_enemy_hp - enemy_hp) - max(0, prev_hp - hp)) * self.reward_scale
        if wins > prev_wins:
            reward += self.round_bonus
        if enemy_wins > prev_enemy_wins:
            reward -= self.round_bonus

        won = wins >= ROUNDS_TO_WIN
        lost = enemy_wins >= ROUNDS_TO_WIN
        if won or lost:
            reward += self.match_bonus if won else -self.match_bonus
            done = True

        self._prev = (hp, enemy_hp, wins, enemy_wins)
        self._steps += 1
        info = dict(info)
        if self._steps >= self.max_episode_steps and not done:
            done = True
            info["TimeLimit.truncated"] = True      # SB3 bootstraps the value instead of treating it as a real ending
        if done:
            info.update(won=int(won), lost=int(lost), hp=hp, enemy_hp=enemy_hp, rounds=wins, enemy_rounds=enemy_wins)
        return obs, reward, done, info


class GrayResize(gym.ObservationWrapper):
    """RGB frame -> grayscale 84x84x1."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Box(0, 255, (FRAME_SIZE, FRAME_SIZE, 1), dtype=np.uint8)

    def observation(self, obs):
        return preprocess_frame(obs)


# --------------------------------------------------------------------------------------
# Factories
# --------------------------------------------------------------------------------------
def make_sf2_env(state=None, frame_sink=None, max_episode_steps=MAX_EPISODE_STEPS, render=False,
                 record_every=1, record_limit=None):
    """Returns a thunk that builds one 1-player training environment (picklable by cloudpickle).

    state: name of a start state in the custom integration (default: Champion.Level1.RyuVsGuile).
    frame_sink: optional list that receives raw RGB frames (for GIF recording): every `record_every`-th
        emulator frame, at most `record_limit` of them.
    render: show the emulator in a window (watch.py).
    """

    def _init():
        env = retro_make(state, players=1)
        if frame_sink is not None:
            env = FrameRecorder(env, frame_sink, every=record_every, limit=record_limit)
        if render:
            env = RenderEveryFrame(env)
        env = StreetFighterActionWrapper(env)
        env = StreetFighterRewardWrapper(env, max_episode_steps=max_episode_steps)
        env = GrayResize(env)
        return Monitor(env)

    return _init


def play_match(model, state=None, max_agent_steps=MAX_EPISODE_STEPS, deterministic=None, render=False,
               record_every=1, record_limit=None):
    """Play one 1-player match (agent vs the built-in CPU) with a trained model.

    Returns (raw RGB frames, last info dict). `info["won"]` tells whether the agent won the match.
    deterministic=None picks the sensible default: greedy for DQN, sampled actions for PPO.
    The returned frames are every `record_every`-th emulator frame (at most `record_limit` frames);
    pass the same `record_every` to callbacks.save_gif(stored_every=...).
    """
    from stable_baselines3 import DQN

    if deterministic is None:
        deterministic = isinstance(model, DQN)
    frames = []
    env = make_sf2_env(state, frame_sink=frames, render=render, record_every=record_every, record_limit=record_limit)()
    stacker = FrameStacker()
    obs = env.reset()
    stacker.push(obs)
    info = {}
    for _ in range(max_agent_steps):
        action, _ = model.predict(stacker.model_input(), deterministic=deterministic)
        obs, _, done, info = env.step(int(np.asarray(action).item()))
        stacker.push(obs)
        if done:
            break
    env.close()
    return frames, info


def build_vec_env(state, n_envs):
    """SubprocVecEnv (one emulator per process) + 4-frame stack + channel-first, as SB3 CnnPolicy expects.

    Subprocesses are used even for a single environment: gym-retro allows only one emulator per
    process, and the main process needs its own emulator to record GIFs while training.
    """
    venv = SubprocVecEnv([make_sf2_env(state) for _ in range(n_envs)], start_method="spawn")
    venv = VecFrameStack(venv, n_stack=N_STACK)
    return VecTransposeImage(venv)
