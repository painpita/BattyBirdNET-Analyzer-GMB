# Packaging Bat-Signal for Windows

Builds `bat_signal.py` (which runs `bat_ident.py` in-process, then sorts
the recordings + their CSVs in place, under a `tri/` folder inside the folder
the user picks) into a one-folder Windows app named **Bat-Signal**.

## Why it must be built on Windows

PyInstaller does **not** cross-compile. A Windows `.exe` has to be produced on
Windows — a real machine, a Windows VM, or a `windows-latest` CI runner. You
cannot build it from Linux/WSL.

## Build steps (on Windows)

1. Install 64-bit **Python 3.9–3.11** (TensorFlow has no wheels for 3.12+ in the
   pinned range).
2. Copy this repo (including `checkpoints/`, ~178 MB of models) to the machine.
3. From the repo root, run:

   ```bat
   installation.bat
   ```

   It creates a clean venv, installs `requirements-build.txt`, and runs
   PyInstaller with `bat-signal.spec` (`--distpath .` so the app lands in
   `bat-signal\` with no `dist\` wrapper).
4. **On success the folder cleans itself up**: every build input (source `.py`
   files, `checkpoints\`, the venv, the spec, `build_log.txt`, and the build
   script itself) is deleted, leaving **only `bat-signal\`**. Zip that folder —
   that's the deliverable. To build again, re-extract the build zip.
   (On failure nothing is deleted, so `build_log.txt` stays for diagnosis.)

## What the end user does

1. Unzip anywhere.
2. Run `bat-signal.exe` and pick a folder of recordings in the window (or drop
   audio into `put-your-files-here\bat-samples\` next to the `.exe` for the
   headless default).
3. Results are sorted **in place**, inside the chosen folder:
   `<chosen folder>\tri\<species>\` (plus `tri\indéterminé\` for anything below
   the threshold; the intermediate `tri\résultats\` CSV staging folder is removed
   once it is emptied).

Flags still work: `bat-signal.exe --i C:\recordings --threshold 0.9 --species Nyctalus`.
Override the destination with `--dest`, or the CSV folder with `--o`.

## How the packaging pieces fit together

- **`contents_directory='.'`** (in the spec) keeps bundled data next to the
  `.exe`. The code locates models via `os.path.dirname(sys.argv[0])`, so data
  must sit beside the executable, not in PyInstaller's default `_internal\`.
- **`collect_all('tensorflow' / 'librosa' / 'numba' / 'llvmlite')`** — these are
  imported lazily (inside functions / `try/except`), so PyInstaller's static
  analysis misses them without an explicit collect.
- **`bat_signal.py` resolves `BASE_DIR`** to the `.exe` directory when
  frozen (`sys.frozen`), so `put-your-files-here\` and the output folder are
  beside the app, not inside the bundle.
- **`custom_models/` is bundled beside the `.exe`.** The GUI discovers each
  `.tflite` model that has a matching `_Labels.txt` file and offers it in the
  model selector; choosing one disables the regional-model selector.
- **`bat_ident.main(argv)`** is called in-process (no `subprocess`), because a
  frozen `sys.executable` is the app itself, not a Python interpreter.
- **`console=False` (windowed)** so no cmd window appears next to the GUI. A
  windowed build has `sys.stdout`/`stderr = None`, which would make every
  `print()` crash — including those in the analysis worker processes — so
  `bat_signal._ensure_stdio()` runs at import (in the main process *and* the
  spawned workers) and swaps in a null sink. The main process additionally
  redirects its output to `bat-signal.log` next to the exe (`_redirect_output_to_logfile()`),
  so headless/CLI runs remain inspectable and the GUI gets a persistent log.

## Known limitations

- The bundle is large: TensorFlow (~hundreds of MB) plus `checkpoints/`
  (~178 MB). Expect a multi-hundred-MB zip. This is inherent to shipping TF.
- `bat_ident.py --segment` / `--spectrum` still shell out to `python3` and
  `sox`; those modes will **not** work when frozen. The bat-sorting flow never
  uses them.
- First build is slow and may surface a missing hidden import — add it to the
  `hiddenimports` list in `bat-signal.spec` and rebuild.

## Shrinking the bundle later (optional)

TensorFlow is the bulk. If you only ever run `.tflite` models (you do — the bat
classifiers are all `.tflite`), you can drop full TensorFlow in favour of the
lighter **`tflite-runtime`** / **`ai-edge-litert`** and adjust `model.py`'s
import. That cuts the bundle dramatically but needs testing.
