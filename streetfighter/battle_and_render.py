"""Pit two trained agents against each other (2-player V.S.) and render a 9:16 Instagram Reel (.mp4).

Examples (run from this folder, or from anywhere - paths are relative to this folder)
    python battle_and_render.py                                   # newest PPO (P1) vs newest DQN (P2) -> reels\\ppo_vs_dqn.mp4
    python battle_and_render.py --p1_model models/ppo_sf2_final.zip --p2_model models/dqn_sf2_final.zip --output reels/final.mp4

Both fighters are Ryu: P1 on the left (white gi), P2 on the right (alternate colours). Both agents were trained as
the left-hand fighter, so for P2 the screen is flipped horizontally before its network sees it and LEFT/RIGHT are
swapped in the predicted buttons. Each player keeps its own frame stack.
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import os
import warnings

import cv2
import numpy as np

warnings.filterwarnings("ignore")
from stable_baselines3 import DQN

from wrappers import (EMULATOR_FPS, MAX_HP, ROUNDS_TO_WIN, STATE_2P, FrameStacker, expand_action,
                      latest_checkpoint, load_for_play, preprocess_frame, read_state, retro_make)

REEL_W, REEL_H = 1080, 1920                  # 9:16 vertical canvas
GAME_W = REEL_W                              # gameplay window fills the width, keeping the game's 256:200 shape
GAME_H = round(GAME_W * 200 / 256)           # 844
GAME_TOP = (REEL_H - GAME_H) // 2

WHITE = (255, 255, 255)                      # all colours are RGB: frames are kept in RGB until the writer
RED = (255, 50, 50)
CYAN = (0, 230, 255)
GREY = (60, 60, 60)


# --------------------------------------------------------------------------------------
# One fighter controlled by a trained model
# --------------------------------------------------------------------------------------
class Player:
    """Owns a model, its own frame stack and a queue of pending per-frame button presses."""

    def __init__(self, model, buttons, mirror, deterministic):
        self.model = model
        self.buttons = buttons
        self.mirror = mirror
        self.deterministic = deterministic
        self.stacker = FrameStacker()
        self.queue = np.zeros((0, len(buttons)), dtype=np.uint8)

    def next_buttons(self, rgb_frame):
        """Buttons for the next emulator frame; asks the model for a new action when the queue is empty."""
        if len(self.queue) == 0:
            view = rgb_frame[:, ::-1, :] if self.mirror else rgb_frame   # P2 sees a mirrored screen
            self.stacker.push(preprocess_frame(np.ascontiguousarray(view)))
            action, _ = self.model.predict(self.stacker.model_input(),
                                           deterministic=self.deterministic or isinstance(self.model, DQN))
            # mirror=True swaps LEFT/RIGHT in the predicted buttons (P2 faces left)
            self.queue = expand_action(int(np.asarray(action).item()), self.buttons, mirror=self.mirror)
        row, self.queue = self.queue[0], self.queue[1:]
        return row


def infer_algo(path):
    return "dqn" if "dqn" in os.path.basename(path).lower() else "ppo"


def load_model(path, algo=None):
    return load_for_play(path, algo or infer_algo(path))


def default_model(algo, folder="models"):
    """Newest checkpoint of `algo`, else its final model, else None."""
    final = os.path.join(folder, f"{algo}_sf2_final.zip")
    return latest_checkpoint(folder, algo) or (final if os.path.exists(final) else None)


def play_vs_match(p1_model, p2_model, state=STATE_2P, deterministic=False, max_seconds=180, on_frame=None):
    """Play one 2-player match (first to two rounds). Returns a result dict.

    on_frame(rgb_frame, hp1, hp2, wins1, wins2) is called for the first frame and after every emulator frame.
    winner: 1 (P1), 2 (P2) or 0 (draw); on a time-out the fighter with more rounds, then more health, wins.
    """
    env = retro_make(state, players=2)
    buttons = list(env.unwrapped.buttons)
    players = [Player(p1_model, buttons, False, deterministic), Player(p2_model, buttons, True, deterministic)]
    frame = env.reset()
    hp1 = hp2 = MAX_HP
    wins1 = wins2 = frames = 0
    if on_frame:
        on_frame(frame, hp1, hp2, wins1, wins2)
    for _ in range(int(max_seconds * EMULATOR_FPS)):
        # [action_p1, action_p2]: two 12-button rows concatenated into one 24-button action
        action = np.concatenate([pl.next_buttons(frame) for pl in players])
        frame, _, done, info = env.step(action)
        hp1, hp2, wins1, wins2 = read_state(info)   # health = P1, enemy_health = P2 in V.S. mode
        frames += 1
        if on_frame:
            on_frame(frame, hp1, hp2, wins1, wins2)
        if wins1 >= ROUNDS_TO_WIN or wins2 >= ROUNDS_TO_WIN or done:
            break
    env.close()
    winner = 1 if (wins1, hp1) > (wins2, hp2) else 2 if (wins2, hp2) > (wins1, hp1) else 0
    return dict(winner=winner, hp1=hp1, hp2=hp2, wins1=wins1, wins2=wins2, frames=frames)


# --------------------------------------------------------------------------------------
# Reel rendering
# --------------------------------------------------------------------------------------
def fit_scale(text, font, thickness, max_width, start=2.0):
    """Largest font scale (<= start) at which `text` fits in max_width pixels."""
    scale = start
    while scale > 0.3 and cv2.getTextSize(text, font, scale, thickness)[0][0] > max_width:
        scale -= 0.05
    return scale


def put_text(img, text, x, y, color, scale, thickness, anchor="left"):
    """Draw text with a dark outline; anchor is left / center / right relative to x."""
    font = cv2.FONT_HERSHEY_DUPLEX
    width = cv2.getTextSize(text, font, scale, thickness)[0][0]
    x0 = {"left": x, "center": x - width // 2, "right": x - width}[anchor]
    cv2.putText(img, text, (x0, y), font, scale, (0, 0, 0), thickness + 4, cv2.LINE_AA)
    cv2.putText(img, text, (x0, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_hp_bar(img, hp, x, y, width, height, color, align_right):
    cv2.rectangle(img, (x, y), (x + width, y + height), GREY, -1)
    filled = int(width * hp / MAX_HP)
    if align_right:
        cv2.rectangle(img, (x + width - filled, y), (x + width, y + height), color, -1)
    else:
        cv2.rectangle(img, (x, y), (x + filled, y + height), color, -1)
    cv2.rectangle(img, (x, y), (x + width, y + height), WHITE, 2)


def compose_reel_frame(game_rgb, hp1, hp2, wins1, wins2, name1, name2, banner=None):
    """Build one 1080x1920 RGB frame: header, labels, gameplay window, HP bars and readouts."""
    canvas = np.zeros((REEL_H, REEL_W, 3), dtype=np.uint8)               # solid black background
    canvas[GAME_TOP:GAME_TOP + GAME_H] = cv2.resize(game_rgb, (GAME_W, GAME_H), interpolation=cv2.INTER_CUBIC)

    header = f"AI FIGHT CLUB: {name1} vs. {name2}"
    scale = fit_scale(header, cv2.FONT_HERSHEY_DUPLEX, 4, REEL_W - 80)
    put_text(canvas, header, REEL_W // 2, GAME_TOP - 190, WHITE, scale, 4, "center")

    put_text(canvas, f"P1: {name1}", 30, GAME_TOP - 25, RED, 1.6, 4, "left")
    put_text(canvas, f"P2: {name2}", REEL_W - 30, GAME_TOP - 25, CYAN, 1.6, 4, "right")

    bar_y = GAME_TOP + GAME_H + 40
    draw_hp_bar(canvas, hp1, 30, bar_y, 480, 44, RED, align_right=False)
    draw_hp_bar(canvas, hp2, REEL_W - 30 - 480, bar_y, 480, 44, CYAN, align_right=True)
    put_text(canvas, f"HP {hp1}/{MAX_HP}", 30, bar_y + 110, RED, 1.4, 3, "left")
    put_text(canvas, f"HP {hp2}/{MAX_HP}", REEL_W - 30, bar_y + 110, CYAN, 1.4, 3, "right")
    put_text(canvas, f"Rounds: {wins1}", 30, bar_y + 190, WHITE, 1.1, 2, "left")
    put_text(canvas, f"Rounds: {wins2}", REEL_W - 30, bar_y + 190, WHITE, 1.1, 2, "right")

    if banner:
        put_text(canvas, banner, REEL_W // 2, GAME_TOP + GAME_H // 2, WHITE,
                 fit_scale(banner, cv2.FONT_HERSHEY_DUPLEX, 6, 960, 3.0), 6, "center")
    return canvas


class VideoWriter:
    """H.264 / yuv420p / faststart mp4 (what Instagram expects) through imageio-ffmpeg; OpenCV mp4v as a fallback."""

    def __init__(self, path, fps):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.cv_writer = None
        try:
            import imageio

            self.writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, pixelformat="yuv420p",
                                             macro_block_size=None, ffmpeg_params=["-movflags", "+faststart"])
            self.kind = "H.264 (imageio-ffmpeg)"
        except Exception as exc:  # imageio-ffmpeg missing or broken
            print(f"imageio-ffmpeg unavailable ({exc}); falling back to OpenCV mp4v - run: pip install imageio-ffmpeg", flush=True)
            self.writer = None
            self.cv_writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (REEL_W, REEL_H))
            self.kind = "mp4v (OpenCV)"

    def write(self, rgb):
        if self.writer is not None:
            self.writer.append_data(rgb)
        else:
            self.cv_writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.writer is not None:
            self.writer.close()
        else:
            self.cv_writer.release()


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--p1_model", default=None, help="default: newest PPO model in models\\")
    p.add_argument("--p2_model", default=None, help="default: newest DQN model in models\\")
    p.add_argument("--state", default=STATE_2P, help="2-player V.S. start state (default: Ryu vs Ryu)")
    p.add_argument("--output", default=os.path.join("reels", "ppo_vs_dqn.mp4"))
    p.add_argument("--p1_algo", choices=["ppo", "dqn"], default=None, help="default: guessed from the file name")
    p.add_argument("--p2_algo", choices=["ppo", "dqn"], default=None)
    p.add_argument("--deterministic", action="store_true", help="always take each model's best action")
    p.add_argument("--max_seconds", type=int, default=180, help="hard cap on match length (game time)")
    p.add_argument("--fps", type=int, default=25, help="video frame rate (the game runs at ~50 Hz, so 25 = every 2nd frame, real-time)")
    args = p.parse_args()

    algo1 = args.p1_algo or (infer_algo(args.p1_model) if args.p1_model else "ppo")
    algo2 = args.p2_algo or (infer_algo(args.p2_model) if args.p2_model else "dqn")
    path1 = args.p1_model or default_model(algo1)
    path2 = args.p2_model or default_model(algo2)
    if not path1 or not path2:
        raise SystemExit("Need two trained models: train a PPO and a DQN agent first (see README) or pass --p1_model / --p2_model.")
    name1, name2 = algo1.upper(), algo2.upper()
    print(f"P1 {name1}: {path1}\nP2 {name2}: {path2}", flush=True)

    writer = VideoWriter(args.output, args.fps)
    keep_every = max(1, round(EMULATOR_FPS / args.fps))
    state = {"n": 0, "last": None}

    def on_frame(frame, hp1, hp2, wins1, wins2):
        if state["n"] % keep_every == 0:
            writer.write(compose_reel_frame(frame, hp1, hp2, wins1, wins2, name1, name2))
        state["n"] += 1
        state["last"] = (frame.copy(), hp1, hp2, wins1, wins2)

    result = play_vs_match(load_model(path1, algo1), load_model(path2, algo2), args.state, args.deterministic,
                           args.max_seconds, on_frame)

    banner = {1: f"{name1} WINS!", 2: f"{name2} WINS!", 0: "DRAW"}[result["winner"]]
    frame, hp1, hp2, wins1, wins2 = state["last"]
    end_frame = compose_reel_frame(frame, hp1, hp2, wins1, wins2, name1, name2, banner=banner)
    for _ in range(3 * args.fps):          # hold the final frame for 3 seconds with a winner banner
        writer.write(end_frame)
    writer.close()
    print(f"{banner}  ({name1} rounds {wins1} - {wins2} {name2} rounds, HP {hp1} - {hp2}, "
          f"{result['frames'] / EMULATOR_FPS:.0f} s of game time)  ->  {args.output}  [{writer.kind}]")


if __name__ == "__main__":
    main()
