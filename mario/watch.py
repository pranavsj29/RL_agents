import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import glob
import os
import re
import warnings

import numpy as np
from stable_baselines3 import PPO

from mario_env import LEVEL, make_env

warnings.filterwarnings("ignore")


def latest_model(folder):
    files = glob.glob(os.path.join(folder, "ppo_mario_*_steps.zip"))
    if files:
        return max(files, key=lambda f: int(re.search(r"_(\d+)_steps", f).group(1)))
    final = os.path.join(folder, "ppo_mario_final.zip")
    return final if os.path.exists(final) else None


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default="models")
    p.add_argument("--level", default=LEVEL)
    p.add_argument("--episodes", type=int, default=0, help="0 = until Ctrl+C")
    args = p.parse_args()

    env = make_env(args.level, render=True)()
    loaded, model, ep = None, None, 0
    while args.episodes == 0 or ep < args.episodes:
        path = latest_model(args.folder)
        if path and path != loaded:
            model, loaded = PPO.load(path, device="cpu"), path
            print("loaded", os.path.basename(path), flush=True)
        obs, _ = env.reset()
        stack = np.zeros((84, 84, 4), dtype=np.uint8)
        stack[..., -1:] = obs
        print(f"episode {ep + 1} started ({os.path.basename(loaded or 'random')})", flush=True)
        total, done, info = 0.0, False, {}
        while not done:
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(np.transpose(stack, (2, 0, 1))[None], deterministic=False)
            obs, reward, terminated, truncated, info = env.step(int(np.asarray(action).item()))
            stack = np.roll(stack, -1, axis=-1)
            stack[..., -1:] = obs
            total += reward
            done = terminated or truncated
        ep += 1
        print(f"episode {ep}: reward={total:.1f} x_pos={info.get('x_pos')} flag={info.get('flag_get')}", flush=True)


if __name__ == "__main__":
    main()
