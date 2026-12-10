import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse

import imageio
import numpy as np
from stable_baselines3 import PPO

from mario_env import LEVEL, make_env


def run_episode(model, level, max_steps, deterministic):
    frames = []
    env = make_env(level, frame_sink=frames)()
    obs, _ = env.reset()
    frames.clear()
    stack = np.zeros((84, 84, 4), dtype=np.uint8)
    stack[..., -1:] = obs
    total, info, steps = 0.0, {}, 0
    for steps in range(1, max_steps + 1):
        action, _ = model.predict(np.transpose(stack, (2, 0, 1))[None], deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(int(np.asarray(action).item()))
        stack = np.roll(stack, -1, axis=-1)
        stack[..., -1:] = obs
        total += reward
        if terminated or truncated:
            break
    env.close()
    return frames, total, info, steps


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ppo_mario_final.zip")
    p.add_argument("--out", default="mario_agent.gif")
    p.add_argument("--level", default=LEVEL)
    p.add_argument("--max-steps", type=int, default=3000, help="agent steps per episode (1 step = 4 frames)")
    p.add_argument("--tries", type=int, default=1, help="run this many episodes and save the furthest one")
    p.add_argument("--deterministic", action="store_true", help="always pick the most likely action")
    args = p.parse_args()

    model = PPO.load(args.model, device="cpu")
    best = None
    for t in range(1, args.tries + 1):
        frames, total, info, steps = run_episode(model, args.level, args.max_steps, args.deterministic)
        print(f"try {t}: steps={steps} frames={len(frames)} reward={total:.1f} x_pos={info.get('x_pos')} flag={info.get('flag_get')}")
        if best is None or info.get("x_pos", 0) > best[1].get("x_pos", 0):
            best = (frames, info)

    imageio.mimsave(args.out, best[0][::2], fps=30)
    print(f"saved furthest run (x_pos={best[1].get('x_pos')}, {len(best[0])} frames, ~{len(best[0]) / 60:.1f}s of game time) -> {args.out}")


if __name__ == "__main__":
    main()
