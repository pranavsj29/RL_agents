import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import glob
import os
import re
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from callbacks import MarioGifCallback
from mario_env import LEVEL, build_vec_env


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser()
    p.add_argument("--level", default=LEVEL, help="e.g. SuperMarioBros-1-1-v0")
    p.add_argument("--envs", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--resume", help="Saved .zip model to continue training, or 'latest' for the highest-step checkpoint in models/")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--save-dir", default="models", help="checkpoints and final model go here")
    p.add_argument("--gif_every", type=int, default=10, help="GIF after training episode 1 and every N-th episode")
    p.add_argument("--gif_dir", default="gifs")
    p.add_argument("--no_gifs", action="store_true")
    p.add_argument("--until_clear", action="store_true", help="stop training once the policy clears the stage")
    args = p.parse_args()

    if args.resume == "latest":
        found = glob.glob(os.path.join("models", "ppo_mario_*_steps.zip"))
        if not found:
            raise SystemExit("No ppo_mario_*_steps.zip checkpoints in mario/models")
        args.resume = max(found, key=lambda f: int(re.search(r"_(\d+)_steps", f).group(1)))
        print("Resuming from", args.resume, flush=True)

    torch.set_num_threads(args.threads)
    os.makedirs(args.save_dir, exist_ok=True)
    env = build_vec_env(args.envs, args.level)

    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu", tensorboard_log="./tb_logs/")
    else:
        model = PPO(
            "CnnPolicy",
            env,
            device="cpu",
            verbose=1,
            n_steps=256,
            batch_size=256,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            learning_rate=2.5e-4,
            clip_range=0.1,
            ent_coef=0.01,
            tensorboard_log="./tb_logs/",
        )

    callbacks = [CheckpointCallback(save_freq=max(1, 25_000 // args.envs), save_path=args.save_dir, name_prefix="ppo_mario")]
    if not args.no_gifs:
        callbacks.append(MarioGifCallback(args.level, args.gif_dir, args.save_dir, every=args.gif_every, until_clear=args.until_clear))
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=callbacks, reset_num_timesteps=not args.resume)
    final = os.path.join(args.save_dir, "ppo_mario_final")
    model.save(final)
    print(f"Done: {(time.time() - t0) / 60:.1f} min -> {final}.zip")
    env.close()


if __name__ == "__main__":
    main()
