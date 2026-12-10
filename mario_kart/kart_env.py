"""Super Mario Kart (SNES) as a Gym environment: Time Trial on Mario Circuit 1.

Progress is measured on the minimap on the lower half of the screen (no RAM address needed):
  1. build_track.py records a kart-free minimap, finds the road and computes, for every road pixel, the distance along the
     road from the finish line (the loop is cut just ahead of the start line)  ->  track_mc1.npz
  2. every step the kart marker is found on the minimap (pixels that differ from the clean map) and its distance
     along the road is looked up. Reward = distance gained (a wrap over the finish line counts as a lap).
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import os
import warnings

import cv2
import gym
import numpy as np

GAME = "SuperMarioKart-Snes"
INTEGRATION_DIR = os.path.join(_HERE, "integration")
STATE = "TimeTrial.MarioCircuit1"
TRACK_FILE = os.path.join(_HERE, "track_mc1.npz")
FRAME_SKIP = 4
MAP_ROW = 112                       # the minimap is the lower half of the 224-row screen
VIEW = (128, 64)                    # observation width, height (3D view, grayscale)
MARKER_OFFSET = (1.5, 7.5)          # the marker sprite is drawn above-left of the kart's true spot on the road (fitted)
NEAR_ROAD = 6.0                     # minimap pixels: progress only counts while the kart marker is this close to the road
MAX_OFFROAD_STEPS = 45              # consecutive agent steps far from the road before the episode ends
MAX_STEP_PROGRESS = 6.0             # a real kart cannot move further along the road than this in one agent step
MAX_AGENT_STEPS = 2400              # 2400 * 4 frames = 160 s of game time

# discrete actions: every one accelerates (B) except coast and brake
ACTIONS = [
    ("B",), ("B", "LEFT"), ("B", "RIGHT"),
    ("B", "R", "LEFT"), ("B", "R", "RIGHT"),      # hop + steer = drift
    ("Y",), (),
]


def make_base_env(state=STATE, **kw):
    import retro
    import retro.data

    retro.data.add_custom_integration(INTEGRATION_DIR)
    return retro.make(GAME, state=state, inttype=retro.data.Integrations.CUSTOM,
                      use_restricted_actions=retro.Actions.ALL, **kw)


def road_mask(minimap):
    """Grey road pixels of an RGB minimap (112x256x3), cleaned up to one connected loop."""
    road = (np.abs(minimap.astype(int) - 96).max(-1) < 12).astype(np.uint8)
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(road, connectivity=8)
    return lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def progress_field(road, cut_row, cut_cols):
    """Distance along the road from the cut (a line across the road just ahead of the start). Dijkstra, 8-neighbours."""
    import heapq

    h, w = road.shape
    blocked = np.zeros_like(road)
    blocked[cut_row, cut_cols[0]:cut_cols[1]] = True
    dist = np.full(road.shape, np.inf, np.float64)
    heap = []
    for x in range(*cut_cols):
        if road[cut_row - 1, x]:
            dist[cut_row - 1, x] = 0.0
            heap.append((0.0, cut_row - 1, x))
    heapq.heapify(heap)
    nbr = [(-1, -1, 1.4142), (-1, 0, 1.0), (-1, 1, 1.4142), (0, -1, 1.0), (0, 1, 1.0), (1, -1, 1.4142), (1, 0, 1.0), (1, 1, 1.4142)]
    while heap:
        d, y, x = heapq.heappop(heap)
        if d > dist[y, x]:
            continue
        for dy, dx, c in nbr:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and road[ny, nx] and not blocked[ny, nx] and d + c < dist[ny, nx]:
                dist[ny, nx] = d + c
                heapq.heappush(heap, (d + c, ny, nx))
    return dist


def fill_nearest(dist):
    """Give pixels beside the road the value of the nearest road pixel (the marker may sit on the kerb)."""
    out = np.where(np.isfinite(dist), dist, 0).astype(np.float32)
    known = np.isfinite(dist).astype(np.uint8)
    for _ in range(6):
        grown = cv2.dilate(out, np.ones((3, 3), np.uint8))
        gk = cv2.dilate(known, np.ones((3, 3), np.uint8))
        new = (gk == 1) & (known == 0)
        out[new] = grown[new]
        known = gk
    return out


class KartEnv(gym.Wrapper):
    """Time trial on Mario Circuit 1. Observation: 3D view, grayscale 128x64x1 (frame stacking is done outside).

    Reward per agent step = progress along the road (minimap pixels, wrap over the finish line handled) * 0.1,
    -0.01 per step, +10 when the lap is finished. The episode ends after `laps` laps, after MAX_AGENT_STEPS, or when
    the kart made no progress for `stuck_steps` steps. `info` gains: progress (laps run so far, 0..laps), lap_done,
    steps, on_road (kart marker on the grey road), x, y (kart marker on the minimap).
    """

    def __init__(self, laps=1, stuck_steps=240, keep_frame=False, track_file=TRACK_FILE, state=STATE, **kw):
        env = make_base_env(state, **kw)
        super().__init__(env)
        t = np.load(track_file)
        self.ref, self.road = t["ref"].astype(np.int16), t["road"]
        self.prog, self.length, self.start_prog = t["prog"], float(t["length"]), float(t["start_prog"])
        self.dist_to_road = cv2.distanceTransform((~self.road).astype(np.uint8), cv2.DIST_L2, 3)
        self.laps, self.stuck_steps, self.keep_frame = laps, stuck_steps, keep_frame
        self.buttons = list(env.unwrapped.buttons)
        self.observation_space = gym.spaces.Box(0, 255, (VIEW[1], VIEW[0], 1), np.uint8)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self._act = []
        for names in ACTIONS:
            a = np.zeros(len(self.buttons), np.uint8)
            for n in names:
                a[self.buttons.index(n)] = 1
            self._act.append(a)

    # ---- helpers
    def _marker(self, frame):
        d = (np.abs(frame[MAP_ROW:].astype(np.int16) - self.ref).sum(-1) > 120).astype(np.uint8)
        d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        ys, xs = np.nonzero(d)
        return (float(np.median(xs)) + MARKER_OFFSET[0], float(np.median(ys)) + MARKER_OFFSET[1]) if len(xs) >= 8 else None

    def _view(self, frame):
        g = cv2.cvtColor(frame[:MAP_ROW - 4], cv2.COLOR_RGB2GRAY)
        return cv2.resize(g, VIEW, interpolation=cv2.INTER_AREA)[..., None]

    def reset(self, **kw):
        frame = self.env.reset(**kw)
        for _ in range(8):                              # the first frames of a state may still be blank
            frame, *_ = self.env.step(self._act[-1])
        self.steps, self.total, self.best, self.since_best, self.off_steps = 0, 0.0, 0.0, 0, 0
        self.last_xy = self._marker(frame) or (0.0, 0.0)
        self.last_p = self._progress(self.last_xy)
        self.target = (self.length - self.start_prog) + self.length * self.laps     # reach the line, then run laps laps
        return self._view(frame)

    def _progress(self, xy):
        x, y = int(round(min(max(xy[0], 0), 255))), int(round(min(max(xy[1], 0), MAP_ROW - 1)))
        return float(self.prog[y, x])

    def step(self, action):
        reward_frames, frame, done, info = 0.0, None, False, {}
        for _ in range(FRAME_SKIP):
            frame, _, done, info = self.env.step(self._act[int(action)])
            if done:
                break
        xy = self._marker(frame) or self.last_xy
        p = self._progress(xy)
        far = self.dist_to_road[min(max(int(round(xy[1])), 0), MAP_ROW - 1), min(max(int(round(xy[0])), 0), 255)] > NEAR_ROAD
        delta = p - self.last_p
        if delta < -self.length / 2:
            delta += self.length                       # crossed the finish line the right way
        elif delta > self.length / 2:
            delta -= self.length                       # ... or backwards
        delta = float(np.clip(delta, -MAX_STEP_PROGRESS, MAX_STEP_PROGRESS))
        if far or self.off_steps > 0:                  # no credit off the road, nor for the jump back onto it
            delta = 0.0
        self.off_steps = self.off_steps + 1 if far else 0
        self.last_p, self.last_xy = p, xy
        self.total += delta
        self.steps += 1
        if self.total > self.best + 0.05:
            self.best, self.since_best = self.total, 0
        else:
            self.since_best += 1
        lap_done = self.total >= self.target
        reward = delta * 0.1 - 0.01 + (10.0 if lap_done else 0.0)
        lost = self.off_steps >= MAX_OFFROAD_STEPS
        reward -= 1.0 if lost else 0.0
        done = bool(done or lap_done or lost or self.steps >= MAX_AGENT_STEPS or self.since_best >= self.stuck_steps)
        on_road = bool(self.road[min(max(int(round(xy[1])), 0), MAP_ROW - 1), min(max(int(round(xy[0])), 0), 255)])
        info = dict(info, progress=self.total / self.length, lap_done=int(lap_done), steps=self.steps, on_road=on_road,
                    x=xy[0], y=xy[1])
        if self.keep_frame:
            info['raw_frame'] = frame
        return self._view(frame), float(reward), done, info

