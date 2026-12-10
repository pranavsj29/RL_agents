"""Watch a trained agent fight the CPU in a live window (real-time, every emulator frame is drawn).

    python watch.py                      # newest PPO checkpoint in models\\, reloaded when a newer one appears
    python watch.py --algo dqn
    python watch.py --model models/ppo_sf2_final.zip --episodes 3

Close the window or press Ctrl+C to stop (a harmless pyglet KeyError may print on exit).
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from stable_baselines3 import DQN

from wrappers import STATE_1P, FrameStacker, latest_checkpoint, load_for_play, make_sf2_env


def pick_model(args):
    if args.model:
        return args.model
    newest = latest_checkpoint(args.folder, args.algo)
    final = os.path.join(args.folder, f"{args.algo}_sf2_final.zip")
    return newest or (final if os.path.exists(final) else None)


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p.add_argument("--folder", default="models")
    p.add_argument("--model", help="explicit .zip (default: newest checkpoint of --algo in --folder)")
    p.add_argument("--state", default=STATE_1P)
    p.add_argument("--episodes", type=int, default=0, help="0 = run until you close the window / Ctrl+C")
    p.add_argument("--deterministic", action="store_true", help="always take the best action (DQN always does)")
    args = p.parse_args()

    env = make_sf2_env(args.state, render=True)()
    stacker = FrameStacker()
    loaded, model, ep = None, None, 0
    try:
        while args.episodes == 0 or ep < args.episodes:
            path = pick_model(args)
            if path and path != loaded:
                model = load_for_play(path)
                loaded = path
                print("loaded", os.path.basename(path), flush=True)
            name = os.path.basename(loaded or "random agent")
            obs = env.reset()
            stacker.reset()
            stacker.push(obs)
            total, steps, done, info = 0.0, 0, False, {}
            print(f"match {ep + 1} started ({name})", flush=True)
            while not done:
                if model is None:
                    action = env.action_space.sample()
                else:
                    action, _ = model.predict(stacker.model_input(), deterministic=args.deterministic or isinstance(model, DQN))
                obs, reward, done, info = env.step(int(np.asarray(action).item()))
                stacker.push(obs)
                total += reward
                steps += 1
                viewer = getattr(env.unwrapped, "viewer", None)
                if viewer is not None and steps % 5 == 0:
                    hp, ehp = info.get("health", 0), info.get("enemy_health", 0)
                    viewer.window.set_caption(
                        f"Street Fighter II | match {ep + 1} | Ryu HP {max(hp, 0)} vs Guile HP {max(ehp, 0)} | "
                        f"rounds {info.get('matches_won', 0) & 0xFF}-{info.get('enemy_matches_won', 0) & 0xFF} | {name}")
            ep += 1
            result = "WON" if info.get("won") else "lost"
            print(f"match {ep}: {result}  rounds {info.get('rounds')}-{info.get('enemy_rounds')}  "
                  f"hp {info.get('hp')} vs {info.get('enemy_hp')}  return {total:.1f}  steps {steps}  ({name})", flush=True)
    except KeyboardInterrupt:
        pass
    env.close()


if __name__ == "__main__":
    main()
