"""Training callbacks for Mario: periodic GIFs of the current policy and stage-clear detection."""
import os

import imageio
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from mario_env import make_env


def play_episode(model, level, max_steps=2500, deterministic=False):
    """Play one episode with `model` in a fresh emulator; returns (raw RGB frames, last info dict)."""
    frames = []
    env = make_env(level, frame_sink=frames)()
    obs, _ = env.reset()
    stack = np.zeros((84, 84, 4), dtype=np.uint8)
    stack[..., -1:] = obs
    info = {}
    for _ in range(max_steps):
        action, _ = model.predict(np.transpose(stack, (2, 0, 1))[None], deterministic=deterministic)
        obs, _, terminated, truncated, info = env.step(int(np.asarray(action).item()))
        stack = np.roll(stack, -1, axis=-1)
        stack[..., -1:] = obs
        if terminated or truncated:
            break
    env.close()
    return frames, info


def save_gif(frames, path, fps=30):
    imageio.mimsave(path, frames[::2], fps=fps)  # emulator frames are 60 per second


class MarioGifCallback(BaseCallback):
    """GIF of the current policy after training episodes 1, N, 2N, ... and when the stage is cleared.

    A training episode is any finished episode in any parallel environment. When a training episode
    ends at the flag, up to `clear_tries` recorded rollouts are played with the current policy; the first
    one that reaches the flag is saved as cleared_*.gif and the model as ppo_mario_cleared.zip.
    With until_clear=True training then stops.
    """

    def __init__(self, level, gif_dir, save_dir, every=10, until_clear=False, clear_tries=10, retry_every=25_000):
        super().__init__(verbose=1)
        self.level, self.gif_dir, self.save_dir = level, gif_dir, save_dir
        self.every, self.until_clear = every, until_clear
        self.clear_tries, self.retry_every = clear_tries, retry_every
        self.episodes = 0
        self.training_clears = 0
        self.cleared = False
        self._last_attempt = -retry_every
        os.makedirs(gif_dir, exist_ok=True)

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done:
                continue
            self.episodes += 1
            if self.episodes == 1 or self.episodes % self.every == 0:
                frames, end = play_episode(self.model, self.level)
                path = os.path.join(self.gif_dir, f"episode_{self.episodes:05d}_steps_{self.num_timesteps}.gif")
                save_gif(frames, path)
                print(f"[gif] {path}  x_pos={end.get('x_pos')}", flush=True)
                if end.get("flag_get") and not self.cleared:
                    # the recorded GIF rollout itself reached the flag: that is a stage clear too
                    self._record_clear(frames, "reached the flag in a periodic GIF rollout")
            if info.get("flag_get"):
                self.training_clears += 1
                if not self.cleared and self.num_timesteps - self._last_attempt >= self.retry_every:
                    self._try_record_clear()
        return not (self.until_clear and self.cleared)

    def _record_clear(self, frames, how):
        path = os.path.join(self.gif_dir, f"cleared_steps_{self.num_timesteps}.gif")
        save_gif(frames, path)
        self.model.save(os.path.join(self.save_dir, "ppo_mario_cleared"))
        self.cleared = True
        print(f"[clear] STAGE CLEARED -> {path} ({how}); model saved as ppo_mario_cleared", flush=True)

    def _try_record_clear(self):
        self._last_attempt = self.num_timesteps
        print(f"[clear] a training episode reached the flag (#{self.training_clears}); recording the policy...", flush=True)
        for attempt in range(self.clear_tries):
            frames, end = play_episode(self.model, self.level)
            if end.get("flag_get"):
                self._record_clear(frames, f"attempt {attempt + 1}")
                return
        print("[clear] the sampled rollouts did not reach the flag this time; will retry later", flush=True)
