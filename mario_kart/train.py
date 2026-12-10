"""Train PPO or DQN on Super Mario Kart (SNES), Time Trial on Mario Circuit 1. Run from anywhere.

    python train.py --algo ppo --envs 4 --steps 1000000 --until_clear
    python train.py --algo dqn --steps 300000
    python train.py --algo ppo --resume latest --steps 500000        # continue the newest checkpoint

Outputs (relative to mario_kart\\)
    models\\<algo>_kart_<steps>_steps.zip   checkpoint every 25k steps  (+ <algo>_kart_final.zip at the end)
    models\\<algo>_kart_cleared.zip         the policy that first finished a lap
    gifs\\<algo>\\...gif                    GIF of the current policy after training episodes 1, 10, 20, ...
    gifs\\<algo>\\cleared_<algo>_steps_<n>.gif   the first finished lap, named with the training step
    tb_logs\\                              TensorBoard logs
Reward = progress along the road (see kart_env.py). "Cleared" = one full lap of Mario Circuit 1.
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import multiprocessing as mp
import os
import re
import time
import warnings

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecTransposeImage

import kart_env as k

GIF_STRIDE = 2          # keep every 2nd agent step (every 8th emulator frame): 7.5 frames per second of game time x2 speed


def build_vec_env(n_envs, laps, keep_frame=False, subproc=True):
    fns = [lambda: k.KartEnv(laps=laps, keep_frame=keep_frame) for _ in range(n_envs)]
    venv = SubprocVecEnv(fns, start_method="spawn") if subproc else DummyVecEnv(fns)
    return VecTransposeImage(VecFrameStack(venv, n_stack=4))


def latest_checkpoint(folder, algo):
    best, best_steps = None, -1
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            m = re.fullmatch(rf"{algo}_kart_(\d+)_steps\.zip", name)
            if m and int(m.group(1)) > best_steps:
                best, best_steps = os.path.join(folder, name), int(m.group(1))
    return best


def load_for_play(path, algo):
    if algo == "dqn":
        return DQN.load(path, device="cpu", buffer_size=1)       # do not allocate the replay buffer just to play
    return PPO.load(path, device="cpu")


def play_and_record(model, algo, laps=1, stride=GIF_STRIDE):
    """Play one time trial with `model`; returns (frames, last info)."""
    env = build_vec_env(1, laps, keep_frame=True, subproc=False)
    obs, frames, info = env.reset(), [], {}
    for t in range(k.MAX_AGENT_STEPS):
        action, _ = model.predict(obs, deterministic=(algo == "dqn"))
        obs, _, done, infos = env.step(action)
        info = infos[0]
        if t % stride == 0:
            frames.append(info["raw_frame"].copy())
        if done[0]:
            break
    env.close()
    return frames, info


def gif_worker(snapshot, algo, laps, path_template):
    """Own process: load a snapshot, play one lap attempt, write the GIF named with the result."""
    import imageio

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    model = load_for_play(snapshot, algo)
    frames, info = play_and_record(model, algo, laps)
    path = path_template.format(lap=f"{info.get('progress', 0.0):.2f}")
    imageio.mimsave(path, frames, fps=60 / (k.FRAME_SKIP * GIF_STRIDE))
    print(f"[gif] {path}  progress {info.get('progress', 0.0):.2f} laps, {info.get('steps')} steps", flush=True)
    os.remove(snapshot)


class KartCallback(BaseCallback):
    """GIFs after training episodes 1, N, 2N, ...; progress logging; lap-clear detection."""

    def __init__(self, algo, laps, gif_every, gif_dir, save_dir, until_clear, gifs=True):
        super().__init__()
        self.algo, self.laps, self.gif_every, self.gif_dir, self.save_dir = algo, laps, gif_every, gif_dir, save_dir
        self.until_clear, self.gifs = until_clear, gifs
        self.episodes, self.recent, self.cleared, self.procs, self.best = 0, [], False, [], 0.0
        self.t0 = time.time()

    def _spawn(self, template):
        self.procs = [p for p in self.procs if p.is_alive()]
        if len(self.procs) >= 1 and "cleared" not in template:
            return                                           # a GIF is still being recorded: skip this one
        snap = os.path.join(self.gif_dir, f"_snapshot_{self.algo}_{self.num_timesteps}.zip")
        self.model.save(snap)
        p = mp.get_context("spawn").Process(target=gif_worker, args=(snap, self.algo, self.laps, template))
        p.start()
        self.procs.append(p)

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if not done:
                continue
            self.episodes += 1
            prog = float(info.get("progress", 0.0))
            self.recent = (self.recent + [prog])[-20:]
            self.best = max(self.best, prog)
            if self.episodes % 20 == 0:
                print(f"[stats] episode {self.episodes} steps {self.num_timesteps:,} mean progress (last 20) "
                      f"{np.mean(self.recent):.3f} laps, best {self.best:.3f}, {(time.time() - self.t0) / 60:.0f} min", flush=True)
            self.logger.record("kart/progress_laps", prog)
            if self.gifs and (self.episodes == 1 or self.episodes % self.gif_every == 0):
                tpl = os.path.join(self.gif_dir, f"{self.algo}_episode_{self.episodes:05d}_steps_{self.num_timesteps}_lap_{{lap}}.gif")
                self._spawn(tpl)
            if info.get("lap_done") and not self.cleared:
                self.cleared = True
                print(f"[clear] lap finished at training step {self.num_timesteps:,} (episode {self.episodes})", flush=True)
                self.model.save(os.path.join(self.save_dir, f"{self.algo}_kart_cleared"))
                if self.gifs:
                    self._spawn(os.path.join(self.gif_dir, f"cleared_{self.algo}_steps_{self.num_timesteps}_lap_{{lap}}.gif"))
                if self.until_clear:
                    return False
        return True

    def _on_training_end(self):
        for p in self.procs:
            p.join(timeout=600)


def build_model(algo, env, ent_coef, learning_starts, buffer_size):
    if algo == "ppo":
        return PPO("CnnPolicy", env, device="cpu", verbose=1, tensorboard_log="./tb_logs/",
                   n_steps=256, batch_size=256, n_epochs=4, gamma=0.99, gae_lambda=0.95,
                   learning_rate=2.5e-4, clip_range=0.1, ent_coef=ent_coef if ent_coef is not None else 0.01)
    return DQN("CnnPolicy", env, device="cpu", verbose=1, tensorboard_log="./tb_logs/", learning_rate=1e-4,
               buffer_size=buffer_size, optimize_memory_usage=True,      # 32 kB per step: 50k steps = 1.6 GiB
               replay_buffer_kwargs=dict(handle_timeout_termination=False),
               learning_starts=learning_starts, batch_size=32, gamma=0.99, train_freq=4, gradient_steps=1,
               target_update_interval=1_000, exploration_fraction=0.2, exploration_final_eps=0.05)


def main():
    _os.chdir(_HERE)
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p.add_argument("--envs", type=int, default=4, help="parallel emulators for PPO (DQN always uses 1)")
    p.add_argument("--steps", type=int, default=1_000_000, help="agent steps to train (additional steps when resuming)")
    p.add_argument("--laps", type=int, default=1, help="a lap-clear = this many laps")
    p.add_argument("--resume", help="a saved .zip model, or 'latest' for the newest checkpoint in --save-dir")
    p.add_argument("--save-dir", default="models")
    p.add_argument("--ent-coef", type=float, default=None)
    p.add_argument("--learning-starts", type=int, default=5_000)
    p.add_argument("--buffer-size", type=int, default=50_000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--gif_every", type=int, default=10)
    p.add_argument("--gif_dir", default=None)
    p.add_argument("--no_gifs", action="store_true")
    p.add_argument("--until_clear", action="store_true", help="stop as soon as the policy finishes a lap")
    p.add_argument("--tb-name", default=None)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    n_envs = args.envs if args.algo == "ppo" else 1
    os.makedirs(args.save_dir, exist_ok=True)
    gif_dir = args.gif_dir or os.path.join("gifs", args.algo)
    os.makedirs(gif_dir, exist_ok=True)
    env = build_vec_env(n_envs, args.laps)
    if args.resume == "latest":
        args.resume = latest_checkpoint(args.save_dir, args.algo)
        if not args.resume:
            print("no checkpoint found - starting from scratch")
    if args.resume:
        print(f"Resuming from {args.resume}", flush=True)
        model = (PPO if args.algo == "ppo" else DQN).load(args.resume, env=env, device="cpu")
        if args.algo == "dqn":      # the replay buffer is not saved: refill it before learning, keep epsilon at its final value
            from stable_baselines3.common.utils import get_linear_fn

            model.learning_starts = model.num_timesteps + args.learning_starts
            model.exploration_schedule = get_linear_fn(model.exploration_final_eps, model.exploration_final_eps, 1.0)
    else:
        model = build_model(args.algo, env, args.ent_coef, args.learning_starts, args.buffer_size)
    print(f"algo={args.algo} envs={n_envs} steps={args.steps:,} laps={args.laps} device=cpu", flush=True)
    callbacks = [CheckpointCallback(save_freq=max(25_000 // n_envs, 1), save_path=args.save_dir, name_prefix=f"{args.algo}_kart"),
                 KartCallback(args.algo, args.laps, args.gif_every, gif_dir, args.save_dir, args.until_clear, gifs=not args.no_gifs)]
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=callbacks, reset_num_timesteps=not args.resume,
                tb_log_name=args.tb_name or args.algo)
    final = os.path.join(args.save_dir, f"{args.algo}_kart_final")
    model.save(final)
    print(f"Done: {model.num_timesteps:,} total steps, {(time.time() - t0) / 60:.1f} min -> {final}.zip", flush=True)
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
