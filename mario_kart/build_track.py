"""One-time setup: record a kart-free minimap of Mario Circuit 1 and compute the progress field (track_mc1.npz).

    python build_track.py

A tiny pixel line-follower drives the first ~8 seconds of the time trial; the median of the minimaps seen on the way
removes the kart marker. Then the road is found (grey pixels), the loop is cut across the start straight just ahead of
the kart, and every road pixel gets its distance along the road from that cut (kart_env.py explains the idea).
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import warnings

import numpy as np

import kart_env as k


def road_view_mask(o):
    o = o.astype(int)
    return (abs(o[..., 0] - 96) < 10) & (abs(o[..., 1] - 96) < 10) & (abs(o[..., 2] - 96) < 10)


def centre(m):
    return None if m.sum() < 30 else float(np.average(np.arange(256), weights=m.sum(0) + 1e-9))


def record_minimaps(frames=480, every=4):
    env = k.make_base_env()
    obs = env.reset()
    btn = list(env.unwrapped.buttons)

    def act(*names):
        a = np.zeros(len(btn), np.uint8)
        for n in names:
            a[btn.index(n)] = 1
        return a

    maps, last = [obs[k.MAP_ROW:].copy()], 0.0
    for t in range(frames):
        near, far = centre(road_view_mask(obs[80:98])), centre(road_view_mask(obs[55:78]))
        tgt = far if far is not None else near
        steer = last if tgt is None else tgt - 128
        last = steer
        keys = ["B"] + (["LEFT"] if steer < -5 else ["RIGHT"] if steer > 5 else [])
        obs, _, _, _ = env.step(act(*keys))
        if t % every == 0:
            maps.append(obs[k.MAP_ROW:].copy())
    env.close()
    return np.array(maps)


def main():
    os_chdir = _os.chdir(_HERE)
    warnings.filterwarnings("ignore")
    maps = record_minimaps()
    ref = np.median(maps.astype(np.int16), axis=0).astype(np.uint8)
    road = k.road_mask(ref)
    # start marker = what differs from the clean map in the very first minimap
    import cv2

    d = (np.abs(maps[0].astype(np.int16) - ref.astype(np.int16)).sum(-1) > 120).astype(np.uint8)
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ys, xs = np.nonzero(d)
    sx, sy = float(np.median(xs)), float(np.median(ys))
    cut_row = int(sy) - 4
    cols = np.nonzero(road[cut_row])[0]
    cols = cols[(cols > sx - 25) & (cols < sx + 25)]
    dist = k.progress_field(road, cut_row, (int(cols.min()), int(cols.max()) + 1))
    length = float(dist[np.isfinite(dist)].max())
    prog = k.fill_nearest(dist)
    start_prog = float(prog[int(round(sy + k.MARKER_OFFSET[1])), int(round(sx + k.MARKER_OFFSET[0]))])
    np.savez_compressed(k.TRACK_FILE, ref=ref, road=road, prog=prog, length=length, start_prog=start_prog)
    print(f"start marker ({sx:.1f}, {sy:.1f}) cut row {cut_row} cols {cols.min()}-{cols.max()}")
    print(f"lap length {length:.1f} minimap pixels, start at {start_prog:.1f} (= {length - start_prog:.1f} px before the finish line)")
    print(f"saved {k.TRACK_FILE}")


if __name__ == "__main__":
    main()
