"""Developer tool: drive Super Mario Kart from a cold boot (or a saved state) with a tiny script and save screenshots.

    python mk_tool.py "w300 tSTART w60 sA"
Script words (frames are emulator frames, 60 per second):
    wN        wait N frames          tB      tap button B (4 frames down, 8 up)      hB:N  hold button B for N frames
    sNAME     save screenshot NAME.png into shots\\                                     pNAME save the emulator state as NAME.state
    Several buttons at once: tA+RIGHT, hA+RIGHT:30
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import gzip
import os
import warnings

import numpy as np

GAME = "SuperMarioKart-Snes"
INTEGRATION_DIR = os.path.join(_HERE, "integration")


def make_env(state=None, **kw):
    import retro
    import retro.data

    retro.data.add_custom_integration(INTEGRATION_DIR)
    return retro.make(GAME, state=state or retro.State.NONE, inttype=retro.data.Integrations.CUSTOM,
                      use_restricted_actions=retro.Actions.ALL, **kw)


def run(script, state=None, out="shots"):
    import imageio

    env = make_env(state)
    env.reset()
    buttons = list(env.unwrapped.buttons)
    idx = {b: i for i, b in enumerate(buttons)}
    os.makedirs(out, exist_ok=True)
    obs = None

    def step(held, n):
        nonlocal obs
        a = np.zeros(len(buttons), dtype=np.uint8)
        for b in held:
            a[idx[b]] = 1
        for _ in range(n):
            obs, _, _, _ = env.step(a)

    for w in script.split():
        if w[0] == "w":
            step((), int(w[1:]))
        elif w[0] == "t":
            step(w[1:].split("+"), 4)
            step((), 8)
        elif w[0] == "h":
            b, n = w[1:].split(":")
            step(b.split("+"), int(n))
        elif w[0] == "s":
            imageio.imwrite(os.path.join(out, w[1:] + ".png"), obs)
        elif w[0] == "p":
            with gzip.open(os.path.join(_HERE, "integration", GAME, w[1:] + ".state"), "wb") as fh:
                fh.write(env.unwrapped.em.get_state())
        else:
            raise SystemExit(f"bad word {w!r}")
    env.close()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    os.chdir(_HERE)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script")
    ap.add_argument("--state", default=None)
    ap.add_argument("--out", default="shots")
    a = ap.parse_args()
    run(a.script, a.state, a.out)
