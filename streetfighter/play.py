"""Record a trained agent playing the CPU as a GIF.

    python play.py                                   # newest PPO checkpoint -> ppo_vs_cpu.gif
    python play.py --algo dqn --tries 5              # play up to 5 matches, save the first win (else the last one)
    python play.py --model models/ppo_sf2_cleared.zip --out cleared.gif
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import os
import warnings

warnings.filterwarnings("ignore")
from callbacks import save_gif
from wrappers import STATE_1P, latest_checkpoint, load_for_play, play_match

GIF_EVERY = 4   # keep every 4th emulator frame (12.5 fps, real-time speed); the others are not stored, to save RAM


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p.add_argument("--model", help="explicit .zip (default: newest checkpoint of --algo in models\\, else the final model)")
    p.add_argument("--folder", default="models")
    p.add_argument("--out", default=None, help="default: <algo>_vs_cpu.gif")
    p.add_argument("--state", default=STATE_1P)
    p.add_argument("--tries", type=int, default=1, help="play up to N matches; stop at the first win")
    p.add_argument("--deterministic", action="store_true")
    args = p.parse_args()

    path = args.model or latest_checkpoint(args.folder, args.algo) or os.path.join(args.folder, f"{args.algo}_sf2_final.zip")
    if not os.path.exists(path):
        raise SystemExit(f"model not found: {path}")
    algo = "dqn" if "dqn" in os.path.basename(path).lower() else "ppo"
    model = load_for_play(path, algo)
    print("model:", path)

    for t in range(1, args.tries + 1):
        frames, end = play_match(model, args.state, deterministic=True if args.deterministic else None, record_every=GIF_EVERY)
        print(f"try {t}: {'WON' if end.get('won') else 'lost'}  rounds {end.get('rounds')}-{end.get('enemy_rounds')}  "
              f"hp {end.get('hp')} vs {end.get('enemy_hp')}  (~{len(frames) * GIF_EVERY / 50:.0f} s of game time)", flush=True)
        if end.get("won"):
            break

    out = args.out or f"{algo}_vs_cpu.gif"
    save_gif(frames, out, step=GIF_EVERY, max_frames=None, stored_every=GIF_EVERY)
    print(f"saved {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
