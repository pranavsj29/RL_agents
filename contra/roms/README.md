# ROM folder (Contra)

**No ROM is included in this repository and none ever will be.** Put your own copy, dumped from a cartridge you own, in this folder.

| | |
|---|---|
| Game | Contra (USA), NES |
| File | a single iNES file, e.g. `contra.nes` |
| Size / SHA-1 of the dump used for the published results | 131,088 bytes · `c9ea66bb7cb30ad5343f1721b1d4d3219859319b` |

Then import it once from the repo root:

```powershell
.\.venv\Scripts\python.exe contra\train.py --rom contra\roms --steps 1000
```

Everything in this folder except this README is git-ignored.
