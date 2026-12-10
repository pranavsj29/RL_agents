import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import glob
import os
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from callbacks import ContraGifCallback
from contra_env import GAME_ID, build_vec_env


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser()
    p.add_argument("--rom", help="Folder/file with your own Contra (NES) ROM; imports it into gym-retro")
    p.add_argument("--game", default=GAME_ID, help="Contra-Nes (needs your ROM) or Airstriker-Genesis (bundled)")
    p.add_argument("--envs", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--state", default=None, help="Optional start state name, e.g. Level1")
    p.add_argument("--resume", help="Path to a saved .zip model, or 'latest' to use the newest checkpoint in --resume-from")
    p.add_argument("--resume-from", default="models", help="Folder searched when --resume latest")
    p.add_argument("--save-dir", default="models", help="Where checkpoints and the final model are written")
    p.add_argument("--death-penalty", type=float, default=0.0, help="Reward subtracted per lost life (0 = off)")
    p.add_argument("--ent-coef", type=float, default=None, help="Override exploration bonus (default 0.01 / saved value)")
    p.add_argument("--tb-name", default="PPO", help="TensorBoard run name")
    p.add_argument("--gif_every", type=int, default=10, help="GIF after training episode 1 and every N-th episode")
    p.add_argument("--gif_dir", default="gifs")
    p.add_argument("--no_gifs", action="store_true")
    p.add_argument("--until_clear", action="store_true", help="stop training once the policy clears a stage")
    p.add_argument("--threads", type=int, default=2, help="Torch CPU threads")
    args = p.parse_args()

    if args.resume == "latest":
        found = glob.glob(os.path.join(args.resume_from, "ppo_contra_*_steps.zip"))
        if not found:
            raise SystemExit(f"No ppo_contra_*_steps.zip checkpoints in {args.resume_from}")
        args.resume = max(found, key=os.path.getmtime)
        print("Resuming from", args.resume, flush=True)

    import retro.data

    if args.rom:
        files = [args.rom] if os.path.isfile(args.rom) else [
            f for f in glob.glob(os.path.join(args.rom, "**", "*"), recursive=True) if os.path.isfile(f)
        ]
        print(f"Scanning {len(files)} file(s) in {args.rom}")
        retro.data.merge(*files, quiet=False)

    try:
        retro.data.get_romfile_path(args.game, retro.data.Integrations.ALL)
    except FileNotFoundError:
        raise SystemExit(f"{args.game} ROM not imported. Run: python train.py --rom <folder or file with your Contra (USA) .nes>")

    torch.set_num_threads(args.threads)
    os.makedirs(args.save_dir, exist_ok=True)
    env = build_vec_env(args.envs, args.game, args.state, args.death_penalty)

    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu", tensorboard_log="./tb_logs/")
        if args.ent_coef is not None:
            model.ent_coef = args.ent_coef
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
            ent_coef=args.ent_coef if args.ent_coef is not None else 0.01,
            tensorboard_log="./tb_logs/",
        )

    ckpt = [CheckpointCallback(save_freq=max(1, 25_000 // args.envs), save_path=args.save_dir, name_prefix="ppo_contra")]
    if not args.no_gifs:
        ckpt.append(ContraGifCallback(args.game, args.state, args.gif_dir, args.save_dir, every=args.gif_every, until_clear=args.until_clear))
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=ckpt, reset_num_timesteps=not args.resume, tb_log_name=args.tb_name)
    final = os.path.join(args.save_dir, "ppo_contra_final")
    model.save(final)
    print(f"Done: {args.steps:,} steps in {(time.time() - t0) / 60:.1f} min -> {final}.zip")
    env.close()


if __name__ == "__main__":
    main()
