"""Contra as a custom Gymnasium env on top of nes-py (no gym-retro / stable-retro needed).

RAM addresses and reward/done rules come from gym-retro's Contra-Nes integration.
UNTESTED: needs your own Contra (USA) ROM; START_WAIT_FRAMES may need tuning.
"""
import numpy as np
from nes_py import NESEnv
from nes_py.wrappers import JoypadSpace
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv, WarpFrame
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecTransposeImage

ADDR_LEVEL, ADDR_LIVES, ADDR_PLAYER_STATE, ADDR_SCORE, ADDR_XSCROLL = 0x30, 0x32, 0x146, 0x7E2, 0x64
START_WAIT_FRAMES = 120

# nes-py names: right, left, down, up, start, select, B, A  (B = shoot, A = jump)
ACTIONS = [
    ["NOOP"], ["left"], ["right"], ["up"], ["down"], ["B"], ["A"],
    ["left", "B"], ["right", "B"], ["left", "A"], ["right", "A"],
    ["down", "B"], ["up", "B"], ["right", "A", "B"], ["left", "A", "B"],
]


class ContraEnv(NESEnv):
    def __init__(self, rom_path):
        super().__init__(rom_path)
        self._prev_x = 0
        self._prev_level = 0
        self.reset()

    def _x(self):
        return int(self.ram[ADDR_XSCROLL]) * 256 + int(self.ram[ADDR_XSCROLL + 1])

    def _score(self):
        return int(self.ram[ADDR_SCORE]) + int(self.ram[ADDR_SCORE + 1]) * 256

    def _will_reset(self):
        self._prev_x = 0

    def _did_reset(self):
        for _ in range(30):
            self._frame_advance(0)
        for _ in range(5):
            self._frame_advance(8)  # START
            self._frame_advance(0)
        for _ in range(START_WAIT_FRAMES):
            self._frame_advance(0)
        self._prev_x = self._x()
        self._prev_level = int(self.ram[ADDR_LEVEL])

    def _get_reward(self):
        x = self._x()
        reward = float(max(0, x - self._prev_x))
        self._prev_x = x
        return reward

    def _get_done(self):
        dead = int(self.ram[ADDR_LIVES]) == 0 and int(self.ram[ADDR_PLAYER_STATE]) == 15
        return dead or int(self.ram[ADDR_LEVEL]) > self._prev_level

    def _get_info(self):
        return dict(level=int(self.ram[ADDR_LEVEL]), lives=int(self.ram[ADDR_LIVES]), score=self._score(), x=self._x())


def make_env(rom_path, skip=4):
    def _init():
        env = ContraEnv(rom_path)
        env = JoypadSpace(env, ACTIONS)
        env = Monitor(env)
        env = MaxAndSkipEnv(env, skip=skip)
        env = WarpFrame(env, width=84, height=84)
        return env

    return _init


def build_vec_env(n_envs, rom_path):
    venv = SubprocVecEnv([make_env(rom_path) for _ in range(n_envs)])
    venv = VecFrameStack(venv, n_stack=4)
    return VecTransposeImage(venv)
