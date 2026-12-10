# ROM folder (Street Fighter II)

**No ROM is included in this repository and none ever will be.** Put your own copy, dumped from a cartridge you own, in this folder.

| | |
|---|---|
| Game | Street Fighter II' – Special Champion Edition, **Sega Genesis / Mega Drive** |
| File | one `.md` / `.bin` / `.gen` file (3 MB), or a `.zip` containing it |
| Dump used for the published results | Europe release · 3,145,728 bytes · SHA-1 `2a406e2e4743de98785c85322f858abfb8221ae0` |

The arcade (MAME) romset does **not** work — it is a different machine. Other regional Genesis dumps have the same memory layout
but a different checksum; `setup_rom.py` builds a custom integration so they work too.

Then, once, from the repo root:

```powershell
.\.venv\Scripts\python.exe streetfighter\setup_rom.py
```

Everything in this folder except this README is git-ignored.
