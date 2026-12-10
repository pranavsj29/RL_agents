"""Record GIFs of three matchups with the trained policies:

    1. agent 1 (PPO) vs the built-in CPU
    2. agent 2 (DQN) vs the built-in CPU
    3. agent 1 vs agent 2  (2-player V.S., both Ryu)

Every match of every matchup is saved as its own captioned GIF, named with the result and the training steps of the
agents, e.g.
    showcase\\1_ppo_vs_cpu_ep01_WIN_500000steps.gif
    showcase\\2_dqn_vs_cpu_ep01_LOSS_300000steps.gif
    showcase\\3_ppo_vs_dqn_ep01_PPO_WINS_ppo500000_dqn300000steps.gif

Example (models default to the newest PPO / DQN checkpoints in models\\)
    python showcase.py --episodes 3
    python showcase.py --p1_model models/ppo_sf2_cleared.zip --p2_model models/dqn_sf2_final.zip --episodes 3
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import os
import warnings

warnings.filterwarnings("ignore")

from battle_and_render import default_model, infer_algo, load_model, play_vs_match
from callbacks import save_gif
from wrappers import GIF_STEP, MAX_EPISODE_STEPS, STATE_1P, STATE_2P, play_match

# Only every GIF_STEP-th emulator frame is kept while a match is played: storing all of them needs GBs of RAM.


def steps_of(model):
    """Training steps the model had when it was saved (SB3 keeps `num_timesteps` in the zip)."""
    return int(getattr(model, "num_timesteps", 0) or 0)


def short_steps(n):
    return f"{n / 1000:.0f}k" if n >= 1000 else str(n)


def vs_cpu(model, name, state, episodes, out_dir, index, deterministic, max_steps):
    steps = steps_of(model)
    for ep in range(1, episodes + 1):
        frames, end = play_match(model, state, max_agent_steps=max_steps,
                                 deterministic=True if deterministic else None, record_every=GIF_STEP)
        won = bool(end.get("won"))
        path = os.path.join(out_dir, f"{index}_{name.lower()}_vs_cpu_ep{ep:02d}_{'WIN' if won else 'LOSS'}_{steps}steps.gif")
        save_gif(frames, path, step=GIF_STEP, max_frames=None, stored_every=GIF_STEP,
                 caption=f"{name} {short_steps(steps)} vs CPU  (rounds {end.get('rounds')}-{end.get('enemy_rounds')})")
        print(f"saved {path} ({len(frames)} frames, {os.path.getsize(path) / 1e6:.1f} MB)", flush=True)


def agent_vs_agent(model1, model2, name1, name2, state, episodes, out_dir, deterministic, max_seconds):
    steps1, steps2 = steps_of(model1), steps_of(model2)
    for ep in range(1, episodes + 1):
        frames, seen = [], [0]

        def keep(frame, *_):
            if seen[0] % GIF_STEP == 0:
                frames.append(frame.copy())
            seen[0] += 1

        res = play_vs_match(model1, model2, state, deterministic, max_seconds, on_frame=keep)
        winner = {1: f"{name1}_WINS", 2: f"{name2}_WINS", 0: "DRAW"}[res["winner"]]
        path = os.path.join(out_dir, f"3_{name1.lower()}_vs_{name2.lower()}_ep{ep:02d}_{winner}_"
                                     f"{name1.lower()}{steps1}_{name2.lower()}{steps2}steps.gif")
        save_gif(frames, path, step=GIF_STEP, max_frames=None, stored_every=GIF_STEP,
                 caption=f"{name1} {short_steps(steps1)} vs {name2} {short_steps(steps2)}  (rounds {res['wins1']}-{res['wins2']})")
        print(f"saved {path} ({len(frames)} frames, {os.path.getsize(path) / 1e6:.1f} MB)", flush=True)


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--p1_model", default=None, help="agent 1, default: newest PPO model in models\\")
    p.add_argument("--p2_model", default=None, help="agent 2, default: newest DQN model in models\\")
    p.add_argument("--state_1p", default=STATE_1P, help="1-player start state (agent vs CPU)")
    p.add_argument("--state_2p", default=STATE_2P, help="2-player V.S. start state (agent vs agent)")
    p.add_argument("--episodes", type=int, default=3, help="matches (GIFs) per matchup")
    p.add_argument("--out_dir", default="showcase")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--max_seconds", type=int, default=180, help="time limit of a 2-player match, in game seconds")
    p.add_argument("--max_steps", type=int, default=MAX_EPISODE_STEPS, help="step limit of a match against the CPU (agent steps; 4 emulator frames each)")
    args = p.parse_args()

    path1 = args.p1_model or default_model("ppo")
    path2 = args.p2_model or default_model("dqn")
    if not path1 or not path2:
        raise SystemExit("Need two trained models: train a PPO and a DQN agent first (see README) or pass --p1_model / --p2_model.")
    algo1, algo2 = infer_algo(path1), infer_algo(path2)
    name1, name2 = algo1.upper(), algo2.upper()
    model1, model2 = load_model(path1, algo1), load_model(path2, algo2)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"agent 1 = {name1} ({path1}), agent 2 = {name2} ({path2})", flush=True)

    vs_cpu(model1, name1, args.state_1p, args.episodes, args.out_dir, 1, args.deterministic, args.max_steps)
    vs_cpu(model2, name2, args.state_1p, args.episodes, args.out_dir, 2, args.deterministic, args.max_steps)
    agent_vs_agent(model1, model2, name1, name2, args.state_2p, args.episodes, args.out_dir, args.deterministic, args.max_seconds)


if __name__ == "__main__":
    main()
