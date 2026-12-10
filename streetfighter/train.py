"""Train a PPO or DQN agent against the built-in CPU opponent in Street Fighter II (1-player mode), CPU only.

Examples (run from this folder, or from anywhere - paths are relative to this folder)
    python train.py --algo ppo --envs 4 --steps 1000000
    python train.py --algo dqn --steps 1000000
    python train.py --algo ppo --resume latest --steps 500000 --until_win

Outputs (relative to streetfighter\\)
    models\\<algo>_sf2_<steps>_steps.zip   checkpoint every 25k steps  (+ <algo>_sf2_final.zip at the end)
    gifs\\<algo>\\...gif                    GIF of the current policy after training episodes 1, 10, 20, ...
    tb_logs\\                             TensorBoard logs (tensorboard --logdir tb_logs)
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import os
import time

import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import get_linear_fn

from callbacks import StreetFighterCallback
from wrappers import STATE_1P, build_vec_env, latest_checkpoint


def build_model(algo, env, ent_coef, learning_starts, buffer_size):
    if algo == "ppo":
        return PPO(
            "CnnPolicy", env, device="cpu", verbose=1, tensorboard_log="./tb_logs/",
            n_steps=256, batch_size=256, n_epochs=4,
            gamma=0.99, gae_lambda=0.95, learning_rate=2.5e-4, clip_range=0.1,
            ent_coef=ent_coef if ent_coef is not None else 0.01,
        )
    return DQN(
        "CnnPolicy", env, device="cpu", verbose=1, tensorboard_log="./tb_logs/",
        learning_rate=1e-4,
        buffer_size=buffer_size,             # uint8 observations: 28 kB per step (50k steps = 1.3 GiB of RAM)
        optimize_memory_usage=True,          # store each frame once instead of obs + next_obs
        replay_buffer_kwargs=dict(handle_timeout_termination=False),  # required together with optimize_memory_usage
        learning_starts=learning_starts, batch_size=32, gamma=0.99,
        train_freq=4, gradient_steps=1, target_update_interval=1_000,
        exploration_fraction=0.1, exploration_final_eps=0.05,
    )


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p.add_argument("--state", default=STATE_1P, help="start state name inside integration\\ (default: round 1 vs Guile)")
    p.add_argument("--envs", type=int, default=4, help="parallel emulators for PPO (DQN always uses 1)")
    p.add_argument("--steps", type=int, default=1_000_000, help="agent steps to train (additional steps when resuming)")
    p.add_argument("--resume", help="path to a saved .zip model, or 'latest' for the newest checkpoint in --save-dir")
    p.add_argument("--save-dir", default="models")
    p.add_argument("--ent-coef", type=float, default=None, help="PPO exploration bonus (default 0.01 / saved value)")
    p.add_argument("--learning-starts", type=int, default=10_000, help="DQN: random-ish steps collected before learning starts")
    p.add_argument("--buffer-size", type=int, default=50_000,
                   help="DQN replay buffer in steps; needs ~28 kB of RAM per step (50k = 1.3 GiB, 100k = 2.6 GiB)")
    p.add_argument("--tb-name", default=None, help="TensorBoard run name (default: the algorithm)")
    p.add_argument("--threads", type=int, default=2, help="Torch CPU threads")
    p.add_argument("--gif_every", type=int, default=10, help="GIF after training episode 1 and every N-th episode")
    p.add_argument("--gif_dir", default=None, help="default: gifs\\<algo>")
    p.add_argument("--no_gifs", action="store_true")
    p.add_argument("--until_win", action="store_true", help="stop training once the policy beats the CPU in a full match")
    args = p.parse_args()

    algo_cls = PPO if args.algo == "ppo" else DQN
    n_envs = args.envs if args.algo == "ppo" else 1
    if args.resume == "latest":
        args.resume = latest_checkpoint(args.save_dir, args.algo)
        if not args.resume:
            raise SystemExit(f"No {args.algo}_sf2_*_steps.zip checkpoints in {args.save_dir}")
        print("Resuming from", args.resume, flush=True)

    torch.set_num_threads(args.threads)
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"algo={args.algo} envs={n_envs} state={args.state} device=cpu", flush=True)
    env = build_vec_env(args.state, n_envs)

    if args.resume:
        model = algo_cls.load(args.resume, env=env, device="cpu", tensorboard_log="./tb_logs/")
        if args.algo == "ppo" and args.ent_coef is not None:
            model.ent_coef = args.ent_coef
        if args.algo == "dqn":
            # the replay buffer is not saved: refill it before learning, and keep exploration at its final value
            model.learning_starts = model.num_timesteps + args.learning_starts
            model.exploration_schedule = get_linear_fn(model.exploration_final_eps, model.exploration_final_eps, 1.0)
    else:
        model = build_model(args.algo, env, args.ent_coef, args.learning_starts, args.buffer_size)

    callbacks = [CheckpointCallback(save_freq=max(1, 25_000 // n_envs), save_path=args.save_dir, name_prefix=f"{args.algo}_sf2")]
    if not args.no_gifs:
        callbacks.append(StreetFighterCallback(
            args.algo, args.state, args.gif_dir or os.path.join("gifs", args.algo), args.save_dir,
            every=args.gif_every, until_win=args.until_win))

    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=callbacks, reset_num_timesteps=not args.resume,
                tb_log_name=args.tb_name or args.algo)
    final = os.path.join(args.save_dir, f"{args.algo}_sf2_final")
    model.save(final)
    print(f"Done: {args.steps:,} steps in {(time.time() - t0) / 60:.1f} min -> {final}.zip", flush=True)
    env.close()


if __name__ == "__main__":
    main()
