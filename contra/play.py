import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse

import imageio
import numpy as np
from stable_baselines3 import PPO

from contra_env import GAME_ID, make_env


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ppo_contra_final.zip")
    p.add_argument("--out", default="contra_agent.gif")
    p.add_argument("--game", default=GAME_ID)
    p.add_argument("--state", default=None)
    p.add_argument("--max-steps", type=int, default=3000)
    args = p.parse_args()

    model = PPO.load(args.model, device="cpu")
    env = make_env(args.game, args.state)()
    obs = env.reset()
    stack = np.zeros((84, 84, 4), dtype=np.uint8)
    stack[..., -1:] = obs

    frames, total = [], 0.0
    for _ in range(args.max_steps):
        action, _ = model.predict(np.transpose(stack, (2, 0, 1))[None], deterministic=False)
        obs, reward, done, info = env.step(int(action))
        stack = np.roll(stack, -1, axis=-1)
        stack[..., -1:] = obs
        total += reward
        frames.append(env.unwrapped.get_screen())
        if done:
            break

    env.close()
    imageio.mimsave(args.out, frames[::2], fps=30)
    print(f"steps={len(frames)} reward={total:.1f} -> {args.out}")


if __name__ == "__main__":
    main()
