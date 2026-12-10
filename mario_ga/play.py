"""Play ONE run with a saved genome (no training) and save it as a GIF.

    python play.py                                          # models\\best_genome.npy  ->  gifs\\play.gif
    python play.py --genome models\\best_genome.npy --out gifs\\my_run.gif --max-steps 4000

Paths are relative to this folder (mario_ga). The emulator is deterministic, so the same genome always plays the same run.
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):    # tiny matrices: one BLAS thread (saves ~230 MB commit memory)
    _os.environ.setdefault(_v, "1")

import argparse
import os

import numpy as np

import ga_env as g
import gif_tools


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--genome", default="models/best_genome.npy", help="genome file written by train.py")
    p.add_argument("--out", default="gifs/play.gif", help="GIF to write")
    p.add_argument("--level", default=g.LEVEL)
    p.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=4000, help="decision cap (4 emulator frames each)")
    p.add_argument("--stuck", type=int, default=300, help="stop when the furthest x did not improve for this many decisions (0 = never)")
    p.add_argument("--max-gif-frames", "--max_gif_frames", dest="max_gif_frames", type=int, default=1000,
                   help="most GIF frames (15 per second of game time); a longer run is thinned to fit")
    args = p.parse_args()

    if not os.path.exists(args.genome):
        raise SystemExit(f"{args.genome} not found - run train.py first (it writes models\\best_genome.npy).")
    genome = np.load(args.genome)
    if genome.shape != (g.GENOME_SIZE,):
        raise SystemExit(f"{args.genome} has shape {genome.shape}, expected ({g.GENOME_SIZE},) - was it made by this version of train.py?")

    print(f"Playing {args.genome} on {args.level} ...", flush=True)
    env = g.make_env(args.level)
    recorder = gif_tools.Recorder(step=4, cap=args.max_gif_frames)
    r = g.run_episode(env, genome, args.max_steps, args.stuck, recorders=[recorder])
    env.close()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    n = gif_tools.write_single_gif(recorder.clip(), args.out)
    print(f"result: x_pos {r['x']} | flag {r['flag']} | steps {r['steps']} | game time left {r['time_left']} | fitness {r['fitness']:.0f}")
    print(f"GIF: {args.out} ({n} frames, {os.path.getsize(args.out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
