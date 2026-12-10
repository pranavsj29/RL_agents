import time

import gymnasium as gym
import numpy as np
from gym_super_mario_bros import make as make_smb
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv, WarpFrame
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecTransposeImage

LEVEL = "SuperMarioBros-1-1-v0"


class ProgressReward(gym.Wrapper):
    """Scale reward and add a bonus for finishing the level / penalty for dying."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = reward / 10.0
        if terminated or truncated:
            reward += 5.0 if info.get("flag_get") else -5.0
        return obs, reward, terminated, truncated, info


class RenderEveryFrame(gym.Wrapper):
    """Draw each emulator frame (below frame-skip) and pace to ~60 fps for a smooth live window."""

    def __init__(self, env, fps=60, scale=3, title="Mario"):
        super().__init__(env)
        self.dt = 1.0 / fps
        self.scale = scale
        self.title = title

    def _show(self):
        import cv2

        frame = self.env.unwrapped.screen
        frame = cv2.resize(frame[:, :, ::-1], None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_NEAREST)
        cv2.imshow(self.title, frame)
        cv2.waitKey(1)

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        self._show()
        return out

    def step(self, action):
        out = self.env.step(action)
        self._show()
        time.sleep(self.dt)
        return out


class CaptureFrames(gym.Wrapper):
    """Append every emulator frame (below frame-skip) to `sink` for full-speed GIFs."""

    def __init__(self, env, sink):
        super().__init__(env)
        self.sink = sink

    def step(self, action):
        out = self.env.step(action)
        self.sink.append(self.env.unwrapped.screen.copy())
        return out


def make_env(level=LEVEL, skip=4, render=False, frame_sink=None):
    def _init():
        env = make_smb(level)
        env = JoypadSpace(env, SIMPLE_MOVEMENT)
        if frame_sink is not None:
            env = CaptureFrames(env, frame_sink)
        if render:
            env = RenderEveryFrame(env)
        env = Monitor(env)
        env = MaxAndSkipEnv(env, skip=skip)
        env = WarpFrame(env, width=84, height=84)
        env = ProgressReward(env)
        return env

    return _init


def build_vec_env(n_envs, level=LEVEL):
    venv = SubprocVecEnv([make_env(level) for _ in range(n_envs)])
    venv = VecFrameStack(venv, n_stack=4)
    return VecTransposeImage(venv)
