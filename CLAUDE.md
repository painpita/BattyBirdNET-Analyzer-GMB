# CLAUDE.md

## Naming

The app is **Bat-Signal** everywhere. The main script is `bat_signal.py`, the
PyInstaller spec is `bat-signal.spec`, the built app / exe is `bat-signal`, and
the build folder + zip are `bat-signal-build{,.zip}`. Do not reintroduce the old
`sort_pipistrellus` / `sort-pipistrellus` naming. (`Pipistrellus` on its own is a
bat genus — the match-mode `--species` default — and is fine to keep.)

## Keeping the build folder and zip in sync

`bat_signal.py` (and the other packaged source files) exist in three places
that must stay identical:

1. This repo: `bat_signal.py`
2. The build folder: `../bat-signal-build/bat_signal.py`
3. The distributable zip: `../bat-signal-build.zip` (contains a copy of the
   whole `bat-signal-build/` folder)

**Whenever a packaged source file changes, update all three — do not stop at the
repo copy.** After editing here:

1. Copy the changed file into `../bat-signal-build/`.
2. Rebuild `../bat-signal-build.zip` from that folder.

`zip` is not installed in this environment; rebuild the archive with Python's
`zipfile` (keep `bat-signal-build/` as the top-level folder inside the
archive), then verify the changed file inside the zip matches the source before
finishing.

## installation.bat must be CRLF + ASCII

`installation.bat` (the Windows build script, formerly `build_windows.bat`) is
run by Windows `cmd.exe`, which requires **CRLF** line
endings and misbehaves on non-ASCII bytes. The Edit/Write tools save files with
**LF** endings, so **every time this file is edited it silently reverts to LF**
and cmd then executes the `REM`/comment lines as commands (`'Build' is not
recognized …`). After any edit to `installation.bat`, re-convert it before
syncing:

```python
p = "installation.bat"
t = open(p, encoding="utf-8").read().replace("—", "-")  # strip non-ASCII (e.g. em dash)
t = t.replace("\r\n", "\n").replace("\n", "\r\n")        # normalize to CRLF
open(p, "wb").write(t.encode("ascii"))                    # ASCII, no BOM
```

Verify with `file installation.bat` → "with CRLF line terminators", then copy to
the build folder and rebuild the zip as above. Keep the `.bat` pure ASCII (use
`-` not `—`, plain quotes, etc.).
