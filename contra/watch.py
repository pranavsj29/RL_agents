import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import glob
import os
import re
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from stable_baselines3 import PPO

from contra_env import GAME_ID, make_env


def latest_model(folder):
    files = glob.glob(os.path.join(folder, "ppo_contra_*_steps.zip"))
    if files:
        return max(files, key=lambda f: int(re.search(r"_(\d+)_steps", f).group(1)))
    final = os.path.join(folder, "ppo_contra_final.zip")
    return final if os.path.exists(final) else None


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default="models")
    p.add_argument("--game", default=GAME_ID)
    p.add_argument("--state", default=None)
    p.add_argument("--fps", type=float, default=15, help="agent steps/sec (each step = 4 game frames)")
    p.add_argument("--episodes", type=int, default=0, help="0 = run until you close the window / Ctrl+C")
    args = p.parse_args()

    env = make_env(args.game, args.state)()
    loaded, model, ep = None, None, 0
    while args.episodes == 0 or ep < args.episodes:
        path = latest_model(args.folder)
        if path and path != loaded:
            model, loaded = PPO.load(path, device="cpu"), path
            print("loaded", os.path.basename(path), flush=True)
        obs = env.reset()
        stack = np.zeros((84, 84, 4), dtype=np.uint8)
        stack[..., -1:] = obs
        total, done = 0.0, False
        print(f"episode {ep + 1} started ({os.path.basename(loaded or 'random')})", flush=True)
        while not done:
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(np.transpose(stack, (2, 0, 1))[None], deterministic=False)
            obs, reward, done, info = env.step(int(action))
            stack = np.roll(stack, -1, axis=-1)
            stack[..., -1:] = obs
            total += reward
            env.render()
            viewer = getattr(env.unwrapped, "viewer", None)
            if viewer is not None:
                viewer.window.set_caption(
                    f"Contra | episode {ep + 1} | reward {total:.0f} | x {info.get('xscroll')} | "
                    f"lives {info.get('lives')} | {os.path.basename(loaded or 'random')}"
                )
            time.sleep(1.0 / args.fps)
        ep += 1
        print(f"episode {ep}: reward={total:.0f} x={info.get('xscroll')} lives={info.get('lives')} model={os.path.basename(loaded or 'random')}", flush=True)


if __name__ == "__main__":
    main()
