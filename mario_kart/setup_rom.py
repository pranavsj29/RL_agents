"""One-time setup for Super Mario Kart (SNES): import YOUR OWN ROM, record the start state, build the track file.

    python setup_rom.py                          # looks inside rom\ for a .zip / .sfc / .smc file
    python setup_rom.py --rom "rom\Super Mario Kart.zip"

What it does
  1. writes the custom gym-retro integration  integration\SuperMarioKart-Snes\  (rom.sfc, rom.sha, data.json, scenario.json, metadata.json)
  2. presses the menu buttons from a cold boot  (1P game -> Time Trial -> Mario -> Mushroom Cup -> Mario Circuit 1)  and saves the
     state "TimeTrial.MarioCircuit1" once the race is live
  3. runs build_track.py  ->  track_mc1.npz  (kart-free minimap + distance-along-the-road field)
The ROM, the state and track_mc1.npz are never committed to git (see .gitignore): they are rebuilt here from your own ROM.
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

import argparse
import hashlib
import json
import os
import warnings
import zipfile

ROM_EXTENSIONS = (".sfc", ".smc")
ROM_SIZE = 512 * 1024
GAME = "SuperMarioKart-Snes"
# cold boot -> title -> 1P GAME -> TIME TRIAL -> OK -> Mario -> cup -> course -> confirmations -> countdown -> race is live
MENU_SCRIPT = ("w400 tSTART w60 tB w120 tDOWN w30 tSTART w120 tB w200 tB w200 tB w200 tB w200 tB w200 w200 "
               "pTimeTrial.MarioCircuit1")


def find_rom(path):
    files = [path] if os.path.isfile(path) else sorted(os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs)
    for f in files:
        ext = os.path.splitext(f)[1].lower()
        if ext == ".zip":
            with zipfile.ZipFile(f) as zf:
                for info in zf.infolist():
                    if info.filename.lower().endswith(ROM_EXTENSIONS) and info.file_size in (ROM_SIZE, ROM_SIZE + 512):
                        return f"{f} -> {info.filename}", zf.read(info)
        elif ext in ROM_EXTENSIONS and os.path.getsize(f) in (ROM_SIZE, ROM_SIZE + 512):
            with open(f, "rb") as fh:
                return f, fh.read()
    raise SystemExit(f"No Super Mario Kart ROM (.sfc / .smc, 512 KB, possibly inside a .zip) found in {path}")


def write_integration(data):
    if len(data) == ROM_SIZE + 512:           # strip a copier header
        data = data[512:]
    game_dir = os.path.join(_HERE, "integration", GAME)
    os.makedirs(game_dir, exist_ok=True)
    with open(os.path.join(game_dir, "rom.sfc"), "wb") as fh:
        fh.write(data)
    sha = hashlib.sha1(data).hexdigest()
    with open(os.path.join(game_dir, "rom.sha"), "w") as fh:
        fh.write(sha + "\n")
    for name, content in (("data.json", {"info": {}}), ("scenario.json", {"done": {"variables": {}}, "reward": {"variables": {}}}),
                          ("metadata.json", {"default_state": "TimeTrial.MarioCircuit1"})):
        with open(os.path.join(game_dir, name), "w") as fh:
            json.dump(content, fh)
    return sha


def main():
    os.chdir(_HERE)
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rom", default="rom")
    p.add_argument("--force", action="store_true", help="record the start state / track file again")
    args = p.parse_args()

    desc, data = find_rom(args.rom)
    print(f"Found ROM: {desc} ({len(data):,} bytes)")
    print(f"Integration written, rom SHA-1 {write_integration(data)}")
    state = os.path.join(_HERE, "integration", GAME, "TimeTrial.MarioCircuit1.state")
    if args.force or not os.path.exists(state):
        import mk_tool

        print("Recording the start state by pressing the menu buttons (about 30 seconds) ...", flush=True)
        mk_tool.run(MENU_SCRIPT, out=os.path.join(_HERE, "shots"))
        print(f"  saved {state}")
    else:
        print("  start state already exists (use --force to record it again)")
    import kart_env

    if args.force or not os.path.exists(kart_env.TRACK_FILE):
        import build_track

        build_track.main()
    print("Setup complete. Next: python train.py --algo ppo --envs 4 --steps 1000000 --until_clear")


if __name__ == "__main__":
    main()
