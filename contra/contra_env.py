import gym
import numpy as np
import retro
from stable_baselines3.common.atari_wrappers import ClipRewardEnv, MaxAndSkipEnv, WarpFrame
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecTransposeImage

GAME_ID = "Contra-Nes"

AIRSTRIKER_COMBOS = [
    [],
    ["LEFT"],
    ["RIGHT"],
    ["UP"],
    ["DOWN"],
    ["B"],
    ["LEFT", "B"],
    ["RIGHT", "B"],
    ["UP", "B"],
    ["DOWN", "B"],
]
GAME_COMBOS = {"Contra-Nes": None, "Airstriker-Genesis": AIRSTRIKER_COMBOS}

# NES buttons: B = shoot, A = jump
CONTRA_COMBOS = [
    [],
    ["LEFT"],
    ["RIGHT"],
    ["UP"],
    ["DOWN"],
    ["B"],
    ["A"],
    ["LEFT", "B"],
    ["RIGHT", "B"],
    ["LEFT", "A"],
    ["RIGHT", "A"],
    ["DOWN", "B"],
    ["UP", "B"],
    ["RIGHT", "A", "B"],
    ["LEFT", "A", "B"],
]


class Discretizer(gym.ActionWrapper):
    def __init__(self, env, combos):
        super().__init__(env)
        buttons = env.unwrapped.buttons
        self._decode = []
        for combo in combos:
            arr = np.zeros(env.action_space.n, dtype=bool)
            for b in combo:
                arr[buttons.index(b)] = True
            self._decode.append(arr)
        self.action_space = gym.spaces.Discrete(len(self._decode))

    def action(self, act):
        return self._decode[int(act)].copy()


class DeathPenalty(gym.Wrapper):
    """Subtract `penalty` whenever the player's lives counter drops."""

    def __init__(self, env, penalty):
        super().__init__(env)
        self.penalty = penalty
        self._lives = None

    def reset(self, **kwargs):
        self._lives = None
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        lives = info.get("lives")
        if lives is not None:
            lost_life = self._lives is not None and lives < self._lives
            game_over = done and lives <= 0
            if lost_life or game_over:
                reward -= self.penalty
            self._lives = lives
        return obs, reward, done, info


class CaptureFrames(gym.Wrapper):
    """Append every emulator frame (below frame-skip) to `sink`, for full-speed GIFs."""

    def __init__(self, env, sink):
        super().__init__(env)
        self.sink = sink

    def step(self, action):
        out = self.env.step(action)
        self.sink.append(self.env.unwrapped.get_screen().copy())
        return out


def make_env(game=GAME_ID, state=None, skip=4, death_penalty=0.0, frame_sink=None):
    def _init():
        kwargs = dict(
            game=game,
            inttype=retro.data.Integrations.ALL,
            use_restricted_actions=retro.Actions.ALL,
        )
        if state:
            kwargs["state"] = state
        env = retro.make(**kwargs)
        if frame_sink is not None:
            env = CaptureFrames(env, frame_sink)
        env = Monitor(env)
        env = Discretizer(env, GAME_COMBOS.get(game) or CONTRA_COMBOS)
        env = MaxAndSkipEnv(env, skip=skip)
        env = WarpFrame(env, width=84, height=84)
        env = ClipRewardEnv(env)
        if death_penalty:
            env = DeathPenalty(env, death_penalty)
        return env

    return _init


def build_vec_env(n_envs, game=GAME_ID, state=None, death_penalty=0.0):
    venv = SubprocVecEnv([make_env(game, state, death_penalty=death_penalty) for _ in range(n_envs)])
    venv = VecFrameStack(venv, n_stack=4)
    return VecTransposeImage(venv)
