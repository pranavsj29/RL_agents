"""Training callbacks for Street Fighter: GIFs of the current policy, win-rate stats and match-win detection."""
import collections
import multiprocessing as mp
import os
import warnings

import imageio
from stable_baselines3.common.callbacks import BaseCallback

from wrappers import EMULATOR_FPS, GIF_STEP, MAX_GIF_FRAMES, load_for_play, play_match


def save_gif(frames, path, step=GIF_STEP, caption=None, max_frames=MAX_GIF_FRAMES, stored_every=1):
    """Write frames as a GIF at real-time speed.

    frames: every `stored_every`-th emulator frame (play_match(record_every=...) already thins them out to save RAM).
    step: wanted spacing between GIF frames, in emulator frames (a multiple of stored_every).
    max_frames: the GIF covers at most this many emulator frames (None = the whole match).
    """
    sub = max(1, step // stored_every)
    if max_frames:
        frames = frames[:max(1, max_frames // stored_every)]
    frames = frames[::sub]
    if caption:
        import cv2
        import numpy as np

        out = []
        for f in frames:
            f = np.ascontiguousarray(f.copy())
            cv2.putText(f, caption, (4, 196), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(f, caption, (4, 196), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            out.append(f)
        frames = out
    imageio.mimsave(path, frames, fps=EMULATOR_FPS / (sub * stored_every))


def _gif_worker(snapshot, algo, state, path_template):
    """Runs in its own process: load a model snapshot, play one match, save it as a GIF named with the result."""
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    model = load_for_play(snapshot, algo)
    frames, end = play_match(model, state, record_every=GIF_STEP, record_limit=MAX_GIF_FRAMES // GIF_STEP)
    path = path_template.format(result="WIN" if end.get("won") else "LOSS")
    save_gif(frames, path, stored_every=GIF_STEP)
    print(f"[gif] {path}  rounds {end.get('rounds')}-{end.get('enemy_rounds')} hp {end.get('hp')} vs {end.get('enemy_hp')}", flush=True)
    os.remove(snapshot)


class StreetFighterCallback(BaseCallback):
    """GIF after training episodes 1, N, 2N, ... plus win-rate logging and match-win detection.

    An "episode" is one finished training match in any of the parallel environments (first fighter to
    win two rounds, or the step limit). The periodic GIFs are recorded by a separate short-lived process
    from a snapshot of the current model, so training keeps running while the GIF is made.

    Beating the CPU in a full match counts as clearing the stage. The first time a training episode is
    a win, up to `win_tries` recorded rollouts are played with the current policy; the first one that
    wins is saved as cleared_*.gif and the model as <algo>_sf2_cleared.zip. With until_win=True,
    training then stops.
    """

    def __init__(self, algo, state, gif_dir, save_dir, every=10, until_win=False, win_tries=3,
                 retry_every=50_000, stats_every=25):
        super().__init__(verbose=1)
        self.algo, self.state, self.gif_dir, self.save_dir = algo, state, gif_dir, save_dir
        self.every, self.until_win = every, until_win
        self.win_tries, self.retry_every, self.stats_every = win_tries, retry_every, stats_every
        self.episodes = 0
        self.training_wins = 0
        self.cleared = False
        self.recent = collections.deque(maxlen=50)          # 1 = match won, last 50 training episodes
        self.recent_enemy_hp = collections.deque(maxlen=50)  # enemy health left at the end (lower = better)
        self._last_attempt = -retry_every
        self._gif_proc = None
        os.makedirs(gif_dir, exist_ok=True)

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done:
                continue
            self.episodes += 1
            won = int(info.get("won", 0))
            self.recent.append(won)
            self.recent_enemy_hp.append(info.get("enemy_hp", 176))
            self.training_wins += won
            if self.episodes % self.stats_every == 0:
                self._log_stats()
            if self.episodes == 1 or self.episodes % self.every == 0:
                self._start_gif()
            if won and not self.cleared and self.num_timesteps - self._last_attempt >= self.retry_every:
                self._try_record_win()
        return not (self.until_win and self.cleared)

    def _on_training_end(self):
        if self._gif_proc is not None:
            self._gif_proc.join()

    def _log_stats(self):
        rate = sum(self.recent) / len(self.recent)
        enemy_hp = sum(self.recent_enemy_hp) / len(self.recent_enemy_hp)
        self.logger.record("sf2/win_rate_last50", rate)
        self.logger.record("sf2/enemy_hp_left_last50", enemy_hp)
        self.logger.record("sf2/episodes", self.episodes)
        print(f"[stats] episode {self.episodes}: win rate (last {len(self.recent)}) {rate:.0%}, "
              f"enemy health left {enemy_hp:.0f}/176, total wins {self.training_wins}", flush=True)

    def _start_gif(self):
        """Snapshot the model and let a worker process play + save the GIF (waits if the previous one is still running)."""
        if self._gif_proc is not None:
            self._gif_proc.join()
        snapshot = os.path.join(self.gif_dir, f"_snapshot_{self.algo}_{self.episodes}.zip")
        self.model.save(snapshot)
        template = os.path.join(
            self.gif_dir, f"{self.algo}_episode_{self.episodes:05d}_steps_{self.num_timesteps}_{{result}}.gif")
        self._gif_proc = mp.get_context("spawn").Process(
            target=_gif_worker, args=(snapshot, self.algo, self.state, template), daemon=True)
        self._gif_proc.start()

    def _try_record_win(self):
        self._last_attempt = self.num_timesteps
        print(f"[clear] a training episode won the match (#{self.training_wins}); recording the policy...", flush=True)
        for attempt in range(self.win_tries):
            frames, end = play_match(self.model, self.state, record_every=GIF_STEP, record_limit=MAX_GIF_FRAMES // GIF_STEP)
            if end.get("won"):
                path = os.path.join(self.gif_dir, f"cleared_{self.algo}_steps_{self.num_timesteps}.gif")
                save_gif(frames, path, caption=f"{self.algo.upper()} beats the CPU", stored_every=GIF_STEP)
                self.model.save(os.path.join(self.save_dir, f"{self.algo}_sf2_cleared"))
                self.cleared = True
                print(f"[clear] STAGE CLEARED -> {path} (attempt {attempt + 1}); model saved as {self.algo}_sf2_cleared", flush=True)
                return
        print("[clear] the rollouts did not win this time; will retry later", flush=True)
