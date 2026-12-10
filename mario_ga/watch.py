"""Watch a saved genome play Super Mario Bros live in a window. It replays the run again and again
until you close the window (or press q / Esc).

    python watch.py                                         # models\\best_genome.npy
    python watch.py --genome models\\best_genome.npy --scale 3 --show-grid

--show-grid draws what the network sees: green = solid tile, red = enemy, yellow frame = the column Mario stands in.
Paths are relative to this folder (mario_ga). The emulator is deterministic, so every loop shows the identical run.
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):    # tiny matrices: one BLAS thread (saves ~230 MB commit memory)
    _os.environ.setdefault(_v, "1")

import argparse
import os
import time

import cv2
import numpy as np

import ga_env as g


class Quit(Exception):
    pass


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--genome", default="models/best_genome.npy", help="genome file written by train.py")
    p.add_argument("--level", default=g.LEVEL)
    p.add_argument("--scale", type=int, default=3, help="window size multiplier (the NES screen is 256x240)")
    p.add_argument("--fps", type=float, default=60.0, help="emulator frames per second shown (60 = real time, 0 = as fast as possible)")
    p.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=4000, help="decision cap per run")
    p.add_argument("--stuck", type=int, default=300, help="end a run after this many decisions without progress")
    p.add_argument("--show-grid", "--show_grid", dest="show_grid", action="store_true", help="overlay the network's tile grid")
    p.add_argument("--once", action="store_true", help="play a single run, then keep the last picture until the window is closed")
    args = p.parse_args()

    if not os.path.exists(args.genome):
        raise SystemExit(f"{args.genome} not found - run train.py first (it writes models\\best_genome.npy).")
    genome = np.load(args.genome)
    if genome.shape != (g.GENOME_SIZE,):
        raise SystemExit(f"{args.genome} has shape {genome.shape}, expected ({g.GENOME_SIZE},)")

    env = g.make_env(args.level)
    ram = env.unwrapped.ram
    title = f"Super Mario Bros - genetic algorithm ({os.path.basename(args.genome)})"
    s = max(1, args.scale)
    st = {"run": 1, "best": 0, "deadline": time.perf_counter(), "last": None}

    def draw_grid(img):
        first_col, screen_left = g.window_origin(ram)
        grid = g.tile_window(ram)
        for r in range(g.N_ROWS):
            for c in range(g.N_COLS):
                v = grid[r, c]
                if v == 0:
                    continue
                x0 = (first_col + c) * 16 - screen_left
                y0 = 32 + 16 * (g.FIRST_ROW + r)
                color = (0, 200, 0) if v > 0 else (0, 0, 255)           # BGR
                cv2.rectangle(img, (x0 * s, y0 * s), ((x0 + 16) * s - 1, (y0 + 16) * s - 1), color, 1)
        x0 = (first_col + g.COLS_BEHIND) * 16 - screen_left
        cv2.rectangle(img, (x0 * s, (32 + 16 * g.FIRST_ROW) * s), ((x0 + 16) * s - 1, 240 * s - 1), (0, 255, 255), 1)

    def show(screen, lines):
        img = cv2.cvtColor(screen, cv2.COLOR_RGB2BGR)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        if args.show_grid:
            draw_grid(img)
        line_h = 9 * s + 6                                       # info bar under the picture (keeps the game HUD visible)
        bar = np.zeros((line_h * 2 + 6, img.shape[1], 3), np.uint8)
        for i, line in enumerate(lines):
            cv2.putText(bar, line, (8, line_h * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.33 * s, (255, 255, 255), 1 if s < 3 else 2, cv2.LINE_AA)
        cv2.imshow(title, np.vstack([img, bar]))
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            raise Quit

    def on_frame(screen, info, action):
        x = int(info.get("x_pos", 0))
        st["best"] = max(st["best"], x)
        st["last"] = screen.copy()
        show(screen, [f"run {st['run']}   x {x}   furthest {st['best']}   time {info.get('time', 0)}",
                      f"action: {g.ACTION_NAMES[action]}"])
        if args.fps > 0:                                         # pace the loop to real time
            st["deadline"] += 1.0 / args.fps
            delay = st["deadline"] - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.25:
                st["deadline"] = time.perf_counter()             # we fell behind (slow machine): do not try to catch up

    print(f"Watching {args.genome} - close the window or press q / Esc to stop.", flush=True)
    try:
        while True:
            st["best"], st["deadline"] = 0, time.perf_counter()
            r = g.run_episode(env, genome, args.max_steps, args.stuck, on_frame=on_frame)
            verdict = "FLAG REACHED" if r["flag"] else "run over"
            print(f"run {st['run']}: x_pos {r['x']} | flag {r['flag']} | steps {r['steps']} | fitness {r['fitness']:.0f}", flush=True)
            end = time.perf_counter() + (1e9 if args.once else 1.5)   # show the result for a moment, then restart
            while time.perf_counter() < end:
                show(st["last"], [f"{verdict}: x {r['x']}  (run {st['run']})"])
                time.sleep(0.03)
            st["run"] += 1
    except Quit:
        pass
    finally:
        cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
