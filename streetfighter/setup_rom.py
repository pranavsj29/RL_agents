"""One-time setup: import YOUR OWN Street Fighter II' Special Champion Edition ROM (Sega Genesis / Mega Drive).

    python setup_rom.py                         # looks inside rom\ for a .zip / .md / .bin / .gen file
    python setup_rom.py --rom "rom\Street Fighter II' - Special Champion Edition (Europe).zip"
    python setup_rom.py --force-states          # rebuild the start states even if they exist

gym-retro only accepts the exact ROM dump (SHA-1) the stock integration was written for. Other regional
dumps (e.g. the Europe one) have the same RAM layout but a different hash, and the stock start states crash
on them. So this script builds a small *custom integration* in  integration\\StreetFighterII...-Genesis\\ :

    rom.md                        your ROM, copied here (never leaves your PC)
    data.json                     RAM addresses: health, enemy_health, round wins, ...
    scenario.json, metadata.json  stock reward / done rules and the default start states
    Champion.Level1.RyuVsGuile.state   1-player start state: round 1, Ryu vs Guile, fight is live
    VS.RyuVsRyu.state                  2-player V.S. start state: round 1, Ryu (P1) vs Ryu (P2)

The two states are recorded automatically by pressing the menu buttons from a cold boot.
Only Genesis dumps work. The arcade (MAME / CPS-1) romset - files like s92_01.bin, sf2ce.22 - does not.
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import gzip
import hashlib
import json
import os
import sys
import warnings
import zipfile

import numpy as np

GAME = "StreetFighterIISpecialChampionEdition-Genesis"
INTEGRATION_DIR = os.path.join(_HERE, "integration")
GAME_DIR = os.path.join(INTEGRATION_DIR, GAME)
STOCK_SHA1 = "a5aad1d108046d9388e33247610dafb4c6516e0b"   # the dump the stock gym-retro integration knows
STATE_1P = "Champion.Level1.RyuVsGuile"
STATE_2P = "VS.RyuVsRyu"
ROM_EXTENSIONS = (".md", ".bin", ".gen")                    # .smd (interleaved) dumps are not supported
ROM_SIZE = 3 * 1024 * 1024

DATA_JSON = {
    "info": {
        "continuetimer": {"address": 16744917, "type": "|u1"},
        "enemy_health": {"address": 16745154, "type": ">i2"},
        # the stock file reads this as a misaligned 4-byte value; the real counter is the single byte at +0x280 from matches_won
        "enemy_matches_won": {"address": 16745562, "type": "|u1"},
        "health": {"address": 16744514, "type": ">i2"},
        "matches_won": {"address": 16744922, "type": "|u1"},
        "score": {"address": 16744936, "type": ">d4"},
    }
}
SCENARIO_JSON = {
    "done": {"variables": {"continuetimer": {"op": "equal", "reference": 10}}},
    "reward": {"variables": {"score": {"reward": 1.0}}},
    "crop": [0, 16, 256, 200],
}
METADATA_JSON = {"default_state": STATE_1P, "default_player_state": [STATE_1P, STATE_2P]}


# --------------------------------------------------------------------------------------------------
# Finding and validating the ROM
# --------------------------------------------------------------------------------------------------
def looks_like_sf2_sce(data):
    """True for a 3 MiB Genesis cartridge whose header says Street Fighter II' Special Champion Edition."""
    header = data[0x100:0x1A0]
    return len(data) == ROM_SIZE and header.startswith(b"SEGA") and b"STREET FIGHTER" in header and b"CHAMPION EDITION" in header


def iter_candidates(path):
    """Yield (description, bytes) for every plausible ROM file at `path` (a file or a folder), looking inside zips."""
    files = [path] if os.path.isfile(path) else sorted(
        os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs
    )
    for f in files:
        ext = os.path.splitext(f)[1].lower()
        if ext == ".zip":
            try:
                with zipfile.ZipFile(f) as zf:
                    for info in zf.infolist():
                        if info.file_size <= 16 * 1024 * 1024 and info.filename.lower().endswith(ROM_EXTENSIONS):
                            with zf.open(info) as fh:
                                yield f"{f} -> {info.filename}", fh.read()
            except zipfile.BadZipFile:
                continue
        elif ext in ROM_EXTENSIONS and os.path.getsize(f) <= 16 * 1024 * 1024:
            with open(f, "rb") as fh:
                yield f, fh.read()


def find_rom(path):
    scanned = 0
    for desc, data in iter_candidates(path):
        scanned += 1
        if looks_like_sf2_sce(data):
            return desc, data
    names = ", ".join(sorted(os.listdir(path))[:8]) if os.path.isdir(path) else path
    raise SystemExit(
        f"No Street Fighter II' Special Champion Edition Genesis ROM found in {path} ({scanned} ROM-like file(s) checked).\n"
        f"Found: {names}\n"
        "You need the Sega Genesis / Mega Drive dump (one ~3 MB .md/.bin/.gen file, possibly inside a .zip).\n"
        "The arcade MAME romset (s92_*.bin, sf2ce.22 ...) is a different machine and cannot be used with gym-retro."
    )


# --------------------------------------------------------------------------------------------------
# Building the integration folder
# --------------------------------------------------------------------------------------------------
def write_integration(rom_bytes):
    os.makedirs(GAME_DIR, exist_ok=True)
    with open(os.path.join(GAME_DIR, "rom.md"), "wb") as fh:
        fh.write(rom_bytes)
    sha = hashlib.sha1(rom_bytes).hexdigest()
    with open(os.path.join(GAME_DIR, "rom.sha"), "w") as fh:
        fh.write("\n".join(dict.fromkeys([STOCK_SHA1, sha])) + "\n")
    for name, content in (("data.json", DATA_JSON), ("scenario.json", SCENARIO_JSON), ("metadata.json", METADATA_JSON)):
        with open(os.path.join(GAME_DIR, name), "w") as fh:
            json.dump(content, fh, indent=2)
    return sha


# --------------------------------------------------------------------------------------------------
# Recording the start states by driving the menus from a cold boot
# --------------------------------------------------------------------------------------------------
def wait(n):
    return ((), (), n)


def tap(button, player=1):
    """Hold a button for 4 frames, release for 8."""
    held = (button,)
    return [(held, (), 4) if player == 1 else ((), held, 4), wait(8)]


def _flatten(items):
    out = []
    for it in items:
        out.extend(it if isinstance(it, list) else [it])
    return out


# title -> CHAMPION -> GAME START -> pick Ryu (cursor starts on him) -> "Ryu vs Guile" -> round 1 is live
SCRIPT_1P = _flatten([
    wait(800), tap("START"), wait(30), tap("START"), wait(30), wait(200), tap("START"), wait(30), wait(200),
    tap("START"), wait(60), wait(200), tap("X"), wait(680),
])
# title -> CHAMPION -> V.S. BATTLE -> P1 keeps Ryu, P2 moves from Ken up to Ryu -> START -> round 1 is live
SCRIPT_2P = _flatten([
    wait(800), tap("START"), wait(30), tap("START"), wait(30), wait(200), tap("START"), wait(30), wait(200),
    tap("DOWN"), wait(20), tap("START"), wait(300), tap("UP", 2), wait(20), tap("X"), wait(10), tap("X", 2), wait(200),
    tap("START"), wait(264),
])


def record_state(make_env, players, script, path):
    env = make_env(players)
    env.reset()
    buttons = list(env.unwrapped.buttons)
    idx = {b: i for i, b in enumerate(buttons)}
    info = {}
    for p1, p2, frames in script:
        action = np.zeros(len(buttons) * players, dtype=np.uint8)
        for b in p1:
            action[idx[b]] = 1
        for b in p2:
            action[len(buttons) + idx[b]] = 1
        for _ in range(frames):
            _, _, _, info = env.step(action)
    ok = info.get("health") == 176 and info.get("enemy_health") == 176
    if ok:
        with gzip.open(path, "wb") as fh:
            fh.write(env.unwrapped.em.get_state())
    env.close()
    return ok, info


def build_states(force):
    import retro
    import retro.data

    retro.data.add_custom_integration(INTEGRATION_DIR)

    def make_env(players):
        return retro.make(GAME, state=retro.State.NONE, inttype=retro.data.Integrations.CUSTOM,
                          use_restricted_actions=retro.Actions.ALL, players=players)

    for name, players, script in ((STATE_1P, 1, SCRIPT_1P), (STATE_2P, 2, SCRIPT_2P)):
        path = os.path.join(GAME_DIR, name + ".state")
        if os.path.exists(path) and not force:
            print(f"  {name}.state already exists (use --force-states to rebuild)")
            continue
        print(f"  recording {name}.state ({len(script)} menu inputs, ~{sum(s[2] for s in script)} frames) ...", flush=True)
        ok, info = record_state(make_env, players, script, path)
        if not ok:
            if os.path.exists(path):
                os.remove(path)
            raise SystemExit(
                f"Could not reach a live fight while recording {name} (final reading: {info}).\n"
                "This ROM's menus probably differ from the Europe dump the script was written for; "
                "see the README section 'Recording your own start state'."
            )
        print(f"  saved {path}")


def verify():
    import retro
    import retro.data

    retro.data.add_custom_integration(INTEGRATION_DIR)
    for name, players in ((STATE_1P, 1), (STATE_2P, 2)):
        env = retro.make(GAME, state=name, inttype=retro.data.Integrations.CUSTOM,
                         use_restricted_actions=retro.Actions.ALL, players=players)
        env.reset()
        zero = np.zeros(env.action_space.shape, dtype=np.uint8)
        for _ in range(30):
            _, _, _, info = env.step(zero)
        print(f"  {name}: players={players} health={info['health']} enemy_health={info['enemy_health']} "
              f"rounds={info['matches_won']}-{info['enemy_matches_won']}")
        env.close()


def main():
    os.chdir(_HERE)
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rom", default="rom", help="ROM file, .zip or folder to scan (default: rom\\)")
    p.add_argument("--force-states", action="store_true", help="re-record the start states")
    args = p.parse_args()

    desc, data = find_rom(args.rom)
    print(f"Found ROM: {desc}")
    printable = lambda raw: " ".join("".join(chr(c) if 32 <= c < 127 else " " for c in raw).split())
    print(f"  size {len(data):,} bytes, header: {printable(data[0x150:0x180])!r}, region {printable(data[0x1F0:0x1F3])!r}")
    sha = write_integration(data)
    print(f"Custom integration written to {GAME_DIR}\n  rom SHA-1 {sha}")
    print("Start states:")
    build_states(args.force_states)
    print("Checking the states:")
    verify()
    print("Setup complete. Next: python train.py --algo ppo --envs 4 --steps 1000000")


if __name__ == "__main__":
    main()
