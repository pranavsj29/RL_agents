"""Training callbacks for Contra: periodic GIFs of the current policy and stage-clear detection."""
import os

import imageio
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from contra_env import GAME_ID, make_env


def play_episode(model, game, state, max_steps=6000, deterministic=False):
    """Play one episode with `model` in a fresh emulator; returns (raw RGB frames, last info dict)."""
    frames = []
    env = make_env(game, state, frame_sink=frames)()
    obs = env.reset()
    stack = np.zeros((84, 84, 4), dtype=np.uint8)
    stack[..., -1:] = obs
    info = {}
    for _ in range(max_steps):
        action, _ = model.predict(np.transpose(stack, (2, 0, 1))[None], deterministic=deterministic)
        obs, _, done, info = env.step(int(np.asarray(action).item()))
        stack = np.roll(stack, -1, axis=-1)
        stack[..., -1:] = obs
        if done:
            break
    env.close()
    return frames, info


def save_gif(frames, path, fps=15):
    imageio.mimsave(path, frames[::4], fps=fps)  # emulator runs at 60 fps; every 4th frame keeps files small


class ContraGifCallback(BaseCallback):
    """GIF of the current policy after training episodes 1, N, 2N, ... and when a stage is cleared.

    A stage clear is an episode that ends with the game's `level` counter above 0 (the integration ends
    the episode when the level number goes up). On the first such training episode, up to `clear_tries`
    recorded rollouts are played with the current policy; the first one that clears is saved as
    cleared_*.gif and the model as ppo_contra_cleared.zip. With until_clear=True training then stops.
    """

    def __init__(self, game, state, gif_dir, save_dir, every=10, until_clear=False, clear_tries=5, retry_every=50_000):
        super().__init__(verbose=1)
        self.game, self.state, self.gif_dir, self.save_dir = game, state, gif_dir, save_dir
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
                frames, end = play_episode(self.model, self.game, self.state)
                path = os.path.join(self.gif_dir, f"episode_{self.episodes:05d}_steps_{self.num_timesteps}.gif")
                save_gif(frames, path)
                print(f"[gif] {path}  level={end.get('level')} xscroll={end.get('xscroll')}", flush=True)
                if end.get("level", 0) > 0 and not self.cleared:
                    # the recorded GIF rollout itself cleared the stage: that counts as a clear too
                    self._record_clear(frames, "cleared in a periodic GIF rollout")
            if info.get("level", 0) > 0:
                self.training_clears += 1
                if not self.cleared and self.num_timesteps - self._last_attempt >= self.retry_every:
                    self._try_record_clear()
        return not (self.until_clear and self.cleared)

    def _record_clear(self, frames, how):
        path = os.path.join(self.gif_dir, f"cleared_steps_{self.num_timesteps}.gif")
        save_gif(frames, path)
        self.model.save(os.path.join(self.save_dir, "ppo_contra_cleared"))
        self.cleared = True
        print(f"[clear] STAGE CLEARED -> {path} ({how}); model saved as ppo_contra_cleared", flush=True)

    def _try_record_clear(self):
        self._last_attempt = self.num_timesteps
        print(f"[clear] a training episode cleared the stage (#{self.training_clears}); recording the policy...", flush=True)
        for attempt in range(self.clear_tries):
            frames, end = play_episode(self.model, self.game, self.state)
            if end.get("level", 0) > 0:
                self._record_clear(frames, f"attempt {attempt + 1}")
                return
        print("[clear] the rollouts did not clear the stage this time; will retry later", flush=True)
