"""Run bat_ident.py, then sort the analyzed recordings into folders.

By default the recordings are reorganized *in place*: everything lands under a
``tri/`` folder inside the folder being analyzed (override with --dest / --o).
The folder names are French (``tri/``, ``indéterminé/``, staging ``résultats/``).

Two modes:

* ``top-species`` (default) - for every recording, pick the single detection
  with the highest confidence (that still clears the threshold), and move the
  recording and its CSV into ``<input>/tri/<species>/``. Every species is
  sorted this way; recordings with no detection clearing the threshold go into
  ``<input>/tri/indéterminé/``.
* ``match`` - for every result CSV, if it contains the target species
  (default: the genus "Pipistrellus") at or above the confidence threshold, the
  matching audio file and its result CSV are *moved* into
  ``<input>/tri/<species>/``.

Moving removes the originals.

Run with no arguments (or by double-clicking the packaged .exe) to open a small
control window: pick a folder, click "Start analysis", watch the log, and see
success.gif when it finishes. Pass --i (or --no-ui) to skip the window and run
straight from the command line.

Usage:
    python bat_signal.py                       # opens the GUI
    python bat_signal.py --i put-your-files-here/bat-samples --species Nyctalus
    python bat_signal.py --mode top-species --granularity genus
    python bat_signal.py --skip-analysis --dry-run
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
from pathlib import Path

# Audio extensions bat_ident.py accepts (see config.ALLOWED_FILETYPES).
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
RESULT_SUFFIX = ".bat.results.csv"

# User-facing folder names for the in-place sorted output (French).
# SORTED_DIR is the wrapper created inside the analyzed folder; RESULTS_DIR is
# the staging folder bat_ident writes CSVs into (pruned when it ends up empty,
# e.g. in top-species mode where every CSV is moved out); UNSORTED_DIR holds
# recordings with no detection clearing the threshold.
SORTED_DIR = "tri"
RESULTS_DIR = "résultats"
UNSORTED_DIR = "indéterminé"

# bat_ident.py prints this (from the parent process) once it knows how many
# audio files it will analyze. The GUI parses it to size a real progress bar.
FOUND_FILES_RE = re.compile(r"Found (\d+) files to analyze")

# Resolve the app root: next to the .exe in a frozen build (where the user's
# put-your-files-here/ and output folders live), else the source directory.
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent

CUSTOM_MODEL_DIR = BASE_DIR / "custom_models"
REGIONAL_MODEL_LABEL = "Régional (selon la région)"

# Regional bat classifiers. Maps the analyzer's `--area` value to the model-file
# basename bat_ident.py loads for it (checkpoints/bats/v1.0/<basename>.tflite).
# Insertion order = display order in the GUI region dropdown. This mirrors the
# `args.area == ...` chain in bat_ident.py; the GUI only offers the areas whose
# .tflite is actually bundled (available_areas()), so a region whose model was
# trimmed from the build never shows up. bat_ident stays authoritative — we only
# forward the chosen name as `--area`.
BAT_CLASSIFIER_DIR = BASE_DIR / "checkpoints" / "bats" / "v1.0"
AREA_MODELS = {
    "Bavaria": "BattyBirdNET-Bavaria-256kHz",
    "EU": "BattyBirdNET-EU-256kHz",
    "Sweden": "BattyBirdNET-Sweden-256kHz",
    "Scotland": "BattyBirdNET-Scotland-256kHz",
    "South-Wales": "BattyBirdNET-SouthWales-256kHz",
    "UK": "BattyBirdNET-UK-256kHz",
    "USA": "BattyBirdNET-USA-256kHz",
    "USA-EAST": "BattyBirdNET-USA-EAST-256kHz",
    "USA-WEST": "BattyBirdNET-USA-WEST-256kHz",
    "MarinCounty": "BattyBirdNET-MarinCounty-256kHz",
}
DEFAULT_AREA = "Bavaria"


def available_areas() -> list[str]:
    """Region names whose standard classifier .tflite is bundled on disk.

    Falls back to just the default so the dropdown is never empty (e.g. when run
    from source with a different checkpoints layout, the CLI still governs).
    """
    found = [area for area, base in AREA_MODELS.items()
             if (BAT_CLASSIFIER_DIR / f"{base}.tflite").is_file()]
    return found or [DEFAULT_AREA]


def available_custom_models() -> dict[str, str]:
    """Return GUI labels mapped to usable custom-classifier paths.

    bat_ident derives the labels filename from the model path, so only expose a
    ``.tflite`` file when its matching ``*_Labels.txt`` file is also present.
    Keeping discovery directory-based makes newly bundled custom models appear
    in the UI without another code change.
    """
    choices: dict[str, str] = {}
    if not CUSTOM_MODEL_DIR.is_dir():
        return choices
    for model_path in sorted(CUSTOM_MODEL_DIR.glob("*.tflite")):
        labels_path = model_path.with_name(model_path.stem + "_Labels.txt")
        if not labels_path.is_file():
            continue
        name = model_path.stem.replace("_", " ").replace("-", " ").title()
        choices[f"{name} (personnalisé)"] = str(model_path.resolve())
    return choices


def extra_opt_value(extra: list[str], name: str) -> str | None:
    """Return the value passed for `--name` in `extra`, or None.

    Handles both the `--name value` and `--name=value` forms so a region set on
    the CLI can seed the GUI dropdown.
    """
    for i, tok in enumerate(extra):
        if tok == name and i + 1 < len(extra):
            return extra[i + 1]
        if tok.startswith(name + "="):
            return tok.split("=", 1)[1]
    return None


def strip_extra_opt(extra: list[str], name: str) -> list[str]:
    """Return a copy of `extra` with every `--name value` / `--name=value` gone.

    Used before appending GUI-owned analyzer options, so re-running from the
    control window cannot pile up duplicate flags.
    """
    out: list[str] = []
    skip = False
    for tok in extra:
        if skip:
            skip = False
            continue
        if tok == name:
            skip = True  # also drop the value token that follows
            continue
        if tok.startswith(name + "="):
            continue
        out.append(tok)
    return out


def replace_analysis_model_args(extra: list[str], area: str,
                                classifier: str | None) -> list[str]:
    """Replace forwarded model options with the current GUI selection."""
    updated = strip_extra_opt(strip_extra_opt(extra, "--area"), "--classifier")
    if classifier is not None:
        return [*updated, "--classifier", classifier]
    return [*updated, "--area", area]


class _NullWriter:
    """Discards writes; a stand-in for a missing stdout/stderr stream."""

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass


def _ensure_stdio() -> None:
    """Guarantee sys.stdout/stderr are writable so `print()` never crashes.

    The app is packaged windowed (no console) so no cmd window pops up next to
    the GUI. In a windowed frozen build PyInstaller sets sys.stdout/stderr to
    None, and *any* print() then raises — including the per-file prints inside
    bat_ident's multiprocessing workers, which would kill the analysis. This
    runs at import time, so it also protects those spawned worker processes
    (they re-import this module before doing any work).
    """
    if sys.stdout is None:
        sys.stdout = _NullWriter()
    if sys.stderr is None:
        sys.stderr = _NullWriter()


_ensure_stdio()


def _redirect_output_to_logfile() -> None:
    """Send the main process's output to bat-signal.log next to the exe.

    Only meaningful for the windowed frozen build (where `_ensure_stdio` swapped
    in a `_NullWriter` because there's no console): a headless/CLI run would
    otherwise produce no visible output at all. The GUI additionally mirrors
    output into its on-screen log, so this also gives it a persistent log file.
    Spawned workers never reach here (freeze_support intercepts them before
    main()), so they keep the null sink and don't fight over the file.
    """
    if not getattr(sys, "frozen", False):
        return  # running from source: keep the real console
    if not isinstance(sys.stdout, _NullWriter):
        return  # a real console is attached (console build); leave it alone
    try:
        f = open(BASE_DIR / "bat-signal.log", "w", encoding="utf-8", buffering=1)
    except Exception:
        return  # not writable (e.g. Program Files): keep the null sink
    sys.stdout = f
    sys.stderr = f


def run_analysis(input_dir: Path, results_dir: Path, extra_args: list[str]) -> None:
    """Run bat_ident on input_dir, writing CSVs to results_dir.

    Imported and called in-process (not via subprocess) so this works in a
    frozen PyInstaller build, where sys.executable is the packaged .exe rather
    than a Python interpreter that could run bat_ident.py as a script.
    """
    import bat_ident

    argv = ["--i", str(input_dir), "--o", str(results_dir), *extra_args]
    print("Analyzing:", " ".join(argv))
    bat_ident.main(argv)


def find_audio_for(base_name: str, input_dir: Path,
                   skip_root: Path | None = None) -> Path | None:
    """Find the audio file whose name (without extension) equals base_name.

    Files under `skip_root` (the sorted-output tree, which now lives inside the
    source folder) are ignored, so re-running never re-matches a recording that
    a previous run already sorted into `tri/`.
    """
    for path in input_dir.rglob("*"):
        if not path.is_file():
            continue
        if skip_root is not None and skip_root in path.parents:
            continue
        if path.suffix.lower() in AUDIO_EXTS and path.stem == base_name:
            return path
    return None


def csv_matches_species(csv_path: Path, species: str, threshold: float) -> bool:
    """True if the CSV has a detection of `species` with confidence >= threshold.

    bat_ident.py CSVs have columns:
        Start (s),End (s),Scientific name,Common name,Confidence
    """
    needle = species.lower()
    with csv_path.open(encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("Scientific name") or "").lower()
            if needle not in name:
                continue
            try:
                confidence = float(row.get("Confidence", ""))
            except (TypeError, ValueError):
                continue
            if confidence >= threshold:
                return True
    return False


def top_species_in_csv(csv_path: Path, threshold: float, granularity: str) -> str | None:
    """Return the best-scoring species/genus label in the CSV, or None.

    Scans every row, keeps the one with the highest Confidence that still
    clears `threshold`, and returns its "Scientific name". With
    granularity="genus" only the first word (the genus) is returned.
    """
    best_name: str | None = None
    best_conf = threshold
    first_seen = True
    with csv_path.open(encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("Scientific name") or "").strip()
            if not name:
                continue
            try:
                confidence = float(row.get("Confidence", ""))
            except (TypeError, ValueError):
                continue
            # Use > for a real best, but >= threshold on the first candidate so a
            # single detection sitting exactly on the threshold still qualifies.
            if confidence > best_conf or (first_seen and confidence >= threshold):
                best_conf = confidence
                best_name = name
                first_seen = False
    if best_name is None:
        return None
    if granularity == "genus":
        return best_name.split()[0]
    return best_name


def sanitize_folder_name(name: str) -> str:
    """Turn a species/common name into a filesystem-safe folder name."""
    # Collapse anything that isn't alphanumeric, space, dash or underscore.
    cleaned = re.sub(r"[^\w\s-]", "", name, flags=re.UNICODE).strip()
    # Spaces -> underscores so paths stay tidy on every OS.
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned or "unknown"


def _has_display() -> bool:
    """Best-effort check for whether a GUI can be shown (headless-safe)."""
    if os.name == "nt" or sys.platform == "darwin":
        return True
    # X11 / Wayland on Linux; without either, tkinter can't open a window.
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


# Show success.gif at this multiple of its native size (200x146 -> 600x438).
GIF_SCALE = 3


def _center(win, w: int, h: int) -> None:
    """Size `win` to w x h and center it on the screen."""
    x = max((win.winfo_screenwidth() - w) // 2, 0)
    y = max((win.winfo_screenheight() - h) // 2, 0)
    win.geometry(f"{w}x{h}+{x}+{y}")


def _animate_gif(win, gif: Path, scale: int = GIF_SCALE, on_close=None) -> bool:
    """Play `gif` inside `win`, scaled `scale`x, at its real frame speed.

    Plays the whole clip through once, then closes the window (a click closes it
    early). Frames are decoded lazily — one at a time, on each `after` tick — so
    opening the window never blocks the UI. The previous version preloaded all
    334 frames up front (re-decoding the 4 MB file once per frame), which froze
    the control window for several seconds right as the analysis finished and
    looked like a crash.

    Prefers Pillow: it composites partial/disposal frames correctly (Tk's raw
    ``gif -index`` reader shows each sub-frame uncomposited, which made the clip
    look corrupted) and resamples smoothly when scaling. Falls back to a Tk-only
    player when Pillow is unavailable. Returns True if playback started, False if
    the GIF was unreadable (caller should destroy the now-empty window). Shared
    by the standalone popup (`show_success_gif`) and the in-app celebration
    (`_show_gif_toplevel`).
    """
    import tkinter as tk

    label = tk.Label(win, borderwidth=0, background="black")
    label.pack()

    state = {"after_id": None, "closed": False}

    def close(_event=None) -> None:
        if state["closed"]:
            return
        state["closed"] = True
        if state["after_id"] is not None:
            try:
                win.after_cancel(state["after_id"])
            except Exception:
                pass
        try:
            win.destroy()
        except Exception:
            pass
        if on_close is not None:
            on_close()

    win.bind("<Button-1>", close)

    # --- Preferred path: Pillow (correct compositing + smooth scaling) ----
    try:
        from PIL import Image, ImageTk
    except Exception:
        Image = None

    if Image is not None:
        try:
            im = Image.open(str(gif))
            n_frames = getattr(im, "n_frames", 1)
        except Exception:
            im = None
        if im is not None:
            w, h = im.size
            size = (w * scale, h * scale)
            resample = getattr(Image, "Resampling", Image).LANCZOS

            def show(i: int) -> None:
                if state["closed"] or not win.winfo_exists():
                    return
                try:
                    im.seek(i)
                    # convert('RGBA') composites the frame over the prior ones,
                    # honoring the GIF's disposal method — the fix for the
                    # "corrupted" look on the 122 partial frames.
                    frame = im.convert("RGBA").resize(size, resample)
                    photo = ImageTk.PhotoImage(frame, master=win)
                except Exception:
                    close()
                    return
                label.configure(image=photo)
                label.image = photo  # keep a ref so Tk doesn't GC it
                delay = max(int(im.info.get("duration") or 80), 20)
                nxt = i + 1
                if nxt >= n_frames:
                    state["after_id"] = win.after(delay, close)  # done -> close
                else:
                    state["after_id"] = win.after(delay, show, nxt)

            _center(win, *size)
            state["after_id"] = win.after(0, show, 0)
            return True

    # --- Fallback: Tk-only (integer zoom, no partial-frame compositing) ---
    try:
        first = tk.PhotoImage(file=str(gif), format="gif -index 0", master=win)
    except tk.TclError:
        return False
    if scale > 1:
        first = first.zoom(int(scale))
    label.configure(image=first)
    label.image = first
    _center(win, first.width(), first.height())

    def show_tk(i: int) -> None:
        if state["closed"] or not win.winfo_exists():
            return
        try:
            img = tk.PhotoImage(file=str(gif), format=f"gif -index {i}", master=win)
        except tk.TclError:
            close()  # seeked past the last frame -> clip finished
            return
        if scale > 1:
            img = img.zoom(int(scale))
        label.configure(image=img)
        label.image = img
        state["after_id"] = win.after(80, show_tk, i + 1)

    state["after_id"] = win.after(80, show_tk, 1)
    return True


def show_success_gif(scale: int = GIF_SCALE) -> None:
    """Play success.gif in a standalone, centered popup that closes when done.

    success.gif sits next to this script (source) or next to the .exe (frozen,
    via the spec's datas). Everything here is non-fatal and headless-safe: any
    error (no display, no Tk, unreadable GIF) is swallowed so it never interrupts
    the run. Used by the CLI/headless path; the GUI uses `_show_gif_toplevel` on
    its own root.
    """
    gif = BASE_DIR / "success.gif"
    if not gif.is_file():
        print("  (success.gif not found; skipping celebration)")
        return
    if not _has_display():
        print("  (no display; skipping success.gif popup)")
        return
    try:
        import tkinter as tk
    except Exception:
        return
    try:
        root = tk.Tk()
        root.title("Réussi !")
        root.configure(background="black")
        root.resizable(False, False)
        root.attributes("-topmost", True)
        if not _animate_gif(root, gif, scale):
            root.destroy()
            print("  (could not read success.gif frames; skipping popup)")
            return
        root.mainloop()
    except Exception as exc:  # never let the celebration crash the run
        print(f"  (could not show success.gif: {exc})")


def _show_gif_toplevel(root, scale: int = GIF_SCALE) -> None:
    """Play success.gif as a Toplevel child of the running GUI's root.

    Unlike `show_success_gif`, this must NOT create a second Tk() (the GUI
    already owns the main loop) — it hangs a Toplevel off `root` instead.
    Non-fatal: any failure is swallowed.
    """
    gif = BASE_DIR / "success.gif"
    if not gif.is_file() or not _has_display():
        return
    try:
        import tkinter as tk

        top = tk.Toplevel(root)
        top.title("Réussi !")
        top.configure(background="black")
        top.resizable(False, False)
        top.attributes("-topmost", True)
        top.after(600, lambda: top.winfo_exists() and top.attributes("-topmost", False))
        if not _animate_gif(top, gif, scale):
            top.destroy()
    except Exception as exc:
        print(f"  (could not show success.gif: {exc})")


def count_result_csvs(root: Path) -> int:
    """Count ``*.bat.results.csv`` files anywhere under `root` (0 if absent).

    Drives the GUI progress bar: bat_ident writes one result CSV per analyzed
    recording into ``tri/résultats/``, and sorting later moves each one into its
    species folder — but both live under `root` (the ``tri/`` tree), so this
    count only ever grows during a run and equals the number of files processed.
    """
    if not root.is_dir():
        return 0
    return sum(1 for _ in root.rglob("*" + RESULT_SUFFIX))


def prune_empty_dirs(root: Path) -> None:
    """Remove `root` and every empty subdirectory under it (bottom-up).

    Used to clear the results staging folder after sorting: bat_ident can create
    nested subdirs there mirroring the input layout, so we walk deepest-first and
    rmdir anything empty, then rmdir `root` itself. A directory that still holds
    files (e.g. unmatched CSVs left behind in match mode) is simply skipped.
    """
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()  # only succeeds when empty
            except OSError:
                pass
    try:
        root.rmdir()
    except OSError:
        pass


def move_into(path: Path, dest_dir: Path, dry_run: bool) -> None:
    """Move path into dest_dir, skipping if a same-named file already exists."""
    target = dest_dir / path.name
    if target.exists():
        print(f"  ! skip (already in destination): {path.name}")
        return
    print(f"  -> move {path.name} to {dest_dir.name}/")
    if not dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))


def sort_match_mode(results_dir: Path, input_dir: Path, dest_dir: Path,
                    species: str, threshold: float, dry_run: bool,
                    skip_root: Path | None = None) -> int:
    """Move recordings whose CSV contains `species` into a single folder."""
    matched = 0
    for csv_path in sorted(results_dir.rglob(f"*{RESULT_SUFFIX}")):
        base_name = csv_path.name[: -len(RESULT_SUFFIX)]
        if not csv_matches_species(csv_path, species, threshold):
            continue
        matched += 1
        print(f"[{species}] {base_name}")
        audio_path = find_audio_for(base_name, input_dir, skip_root)
        if audio_path is None:
            print(f"  ! audio file not found in {input_dir} for '{base_name}'")
        else:
            move_into(audio_path, dest_dir, dry_run)
        move_into(csv_path, dest_dir, dry_run)
    return matched


def sort_top_species_mode(results_dir: Path, input_dir: Path, dest_dir: Path,
                          threshold: float, granularity: str, dry_run: bool,
                          skip_root: Path | None = None) -> int:
    """Bin each recording into a folder named after its top-scoring species."""
    sorted_count = 0
    for csv_path in sorted(results_dir.rglob(f"*{RESULT_SUFFIX}")):
        base_name = csv_path.name[: -len(RESULT_SUFFIX)]
        top = top_species_in_csv(csv_path, threshold, granularity)
        if top is None:
            folder_name = UNSORTED_DIR
            print(f"[{UNSORTED_DIR}] {base_name} (nothing clears {threshold})")
        else:
            folder_name = sanitize_folder_name(top)
            sorted_count += 1
            print(f"[{top}] {base_name}")
        target_dir = dest_dir / folder_name
        audio_path = find_audio_for(base_name, input_dir, skip_root)
        if audio_path is None:
            print(f"  ! audio file not found in {input_dir} for '{base_name}'")
        else:
            move_into(audio_path, target_dir, dry_run)
        move_into(csv_path, target_dir, dry_run)
    return sorted_count


def resolve_output_dirs(input_dir: Path, args) -> tuple[Path, Path]:
    """Decide where result CSVs and sorted files go for the chosen input folder.

    By default everything is reorganized *in place*, under an ``<input>/tri/``
    wrapper — so picking a folder in the window sorts its recordings into itself
    rather than into a fixed location next to the app. `--o` overrides the CSV
    folder and `--dest` the sorted destination.

    * match mode      -> ``<input>/tri/<species>/``
    * top-species     -> ``<input>/tri/`` (per-species subfolders inside)
    * result CSVs     -> ``<input>/tri/résultats/`` (pruned if left empty)
    """
    sorted_root = input_dir / SORTED_DIR
    results_dir = (Path(args.results_dir) if args.results_dir is not None
                   else sorted_root / RESULTS_DIR)
    if args.dest_dir is not None:
        dest_dir = Path(args.dest_dir)
    elif args.mode == "top-species":
        dest_dir = sorted_root
    else:
        dest_dir = sorted_root / sanitize_folder_name(args.species)
    return results_dir.resolve(), dest_dir.resolve()


def analyze_and_sort(input_dir: Path, results_dir: Path, dest_dir: Path,
                     args, extra: list[str]) -> int:
    """Run the analysis (unless skipped) then sort, returning the matched count.

    Shared by the CLI/headless path and the GUI's worker thread. Prints its
    progress with plain `print()` so the same output shows on the console and,
    in the GUI, in the on-screen log (stdout is tee'd there during the run).
    Raises FileNotFoundError if the results folder is missing.
    """
    if not args.skip_analysis:
        run_analysis(input_dir, results_dir, extra)

    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results folder not found: {results_dir}")

    # The sorted-output tree lives inside the source folder, so exclude it from
    # the audio search — otherwise a re-run would re-match already-sorted files.
    skip_root = input_dir / SORTED_DIR

    if args.mode == "top-species":
        count = sort_top_species_mode(results_dir, input_dir, dest_dir,
                                      args.threshold, args.granularity,
                                      args.dry_run, skip_root)
        print(f"\nDone. {count} recording(s) binned by top species "
              f"(confidence >= {args.threshold}, granularity={args.granularity})"
              f"{' (dry run, nothing moved)' if args.dry_run else ''}.")
    else:
        count = sort_match_mode(results_dir, input_dir, dest_dir,
                                args.species, args.threshold, args.dry_run,
                                skip_root)
        print(f"\nDone. {count} recording(s) matched '{args.species}' "
              f"at confidence >= {args.threshold}"
              f"{' (dry run, nothing moved)' if args.dry_run else ''}.")

    # The results folder is only a staging area: every result CSV is moved next
    # to its recording during sorting (in top-species mode that empties it
    # completely). Remove it and any empty subdirs bat_ident left behind so the
    # sorted tree isn't cluttered with a dead "résultats" folder.
    if not args.dry_run:
        prune_empty_dirs(results_dir)
    return count


class _QueueWriter:
    """A minimal file-like object that forwards written text onto a queue."""

    def __init__(self, q):
        self._q = q

    def write(self, text: str) -> int:
        if text:
            self._q.put(("log", text))
        return len(text)

    def flush(self) -> None:
        pass


class _Tee:
    """Fan writes out to several streams; each is guarded so a dead/None stream
    (e.g. no console in a --windowed frozen build) can't break the others."""

    def __init__(self, *streams):
        self._streams = [s for s in streams if s is not None]

    def write(self, text: str) -> int:
        for s in self._streams:
            try:
                s.write(text)
            except Exception:
                pass
        return len(text)

    def flush(self) -> None:
        for s in self._streams:
            try:
                s.flush()
            except Exception:
                pass


def run_gui(args, extra: list[str], default_input: Path) -> int:
    """Show the friendly control window: pick a folder, start, watch, celebrate.

    Reached from main() when launched with no explicit --i, without --no-ui, and
    a display is available (the typical double-click case). The heavy work runs
    on a background thread; the Tk main loop stays responsive and receives
    progress/log lines and the final result over a queue.
    """
    import queue
    import threading
    import traceback
    import tkinter as tk
    from tkinter import filedialog, ttk

    msg_q: "queue.Queue" = queue.Queue()
    start = default_input if default_input.is_dir() else BASE_DIR
    state = {"running": False, "total": None, "linebuf": "",
             "progress_root": None}

    root = tk.Tk()
    root.title("Bat-Signal — Trieur d'enregistrements de chauves-souris")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    root.after(600, lambda: root.attributes("-topmost", False))

    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)

    ttk.Label(frame, text="Bat-Signal",
              font=("", 14, "bold")).pack(anchor="w")
    ttk.Label(frame,
              text="1) Choisissez un dossier d'enregistrements.   "
                   "2) Lancez l'analyse."
              ).pack(anchor="w", pady=(2, 12))

    # --- folder row -------------------------------------------------------
    folder_var = tk.StringVar(value=str(start))
    row = ttk.Frame(frame)
    row.pack(fill="x")
    entry = ttk.Entry(row, textvariable=folder_var, width=56, state="readonly")
    entry.pack(side="left", fill="x", expand=True)
    select_btn = ttk.Button(row, text="Choisir un dossier…")
    select_btn.pack(side="left", padx=(8, 0))

    # --- options: model + region + confidence threshold -------------------
    # Model selection. Regional classifiers use the area dropdown below;
    # custom models are discovered from custom_models/*.tflite. Honour a
    # --classifier supplied on the CLI, including a model outside that folder.
    custom_models = available_custom_models()
    model_classifiers: dict[str, str] = dict(custom_models)
    model_choices = [REGIONAL_MODEL_LABEL, *custom_models]
    cli_classifier = extra_opt_value(extra, "--classifier")
    initial_model = REGIONAL_MODEL_LABEL
    if cli_classifier is not None:
        cli_resolved = str(Path(cli_classifier).resolve())
        initial_model = next(
            (label for label, path in custom_models.items()
             if str(Path(path).resolve()) == cli_resolved),
            "",
        )
        if not initial_model:
            cli_name = (Path(cli_classifier).stem.replace("_", " ")
                        .replace("-", " ").title())
            initial_model = f"{cli_name} (ligne de commande)"
            model_choices.append(initial_model)
            model_classifiers[initial_model] = cli_classifier

    model_row = ttk.Frame(frame)
    model_row.pack(fill="x", pady=(12, 0))
    ttk.Label(model_row, text="Modèle :", width=24).pack(side="left")
    model_var = tk.StringVar(value=initial_model)
    model_combo = ttk.Combobox(model_row, textvariable=model_var,
                               values=model_choices, state="readonly")
    model_combo.pack(side="left", fill="x", expand=True, padx=(8, 0))

    # Region / species list. The dropdown is filtered to the models actually
    # bundled; the initial value honours any --area already on the CLI.
    areas = available_areas()
    init_area = extra_opt_value(extra, "--area") or DEFAULT_AREA
    if init_area not in areas:
        areas = [init_area, *areas]  # keep a CLI-passed region selectable
    area_row = ttk.Frame(frame)
    area_row.pack(fill="x", pady=(12, 0))
    ttk.Label(area_row, text="Région / liste d'espèces :",
              width=24).pack(side="left")
    area_var = tk.StringVar(value=init_area)
    area_combo = ttk.Combobox(area_row, textvariable=area_var, values=areas,
                              state="readonly")
    area_combo.pack(side="left", fill="x", expand=True, padx=(8, 0))

    def update_area_state(_evt=None) -> None:
        use_custom_model = model_var.get() in model_classifiers
        area_combo.config(
            state="disabled" if state["running"] or use_custom_model else "readonly")

    model_combo.bind("<<ComboboxSelected>>", update_area_state)
    update_area_state()

    # Confidence threshold. A slider can't be left blank, so no entry validation
    # is needed; the live label shows the value as a percentage (French UI).
    thr_row = ttk.Frame(frame)
    thr_row.pack(fill="x", pady=(8, 0))
    thr_label_var = tk.StringVar()
    ttk.Label(thr_row, textvariable=thr_label_var,
              width=24).pack(side="left")
    threshold_var = tk.DoubleVar(value=float(args.threshold))

    def on_threshold(_evt=None) -> None:
        thr_label_var.set(
            f"Confiance minimale : {round(threshold_var.get() * 100)} %")

    thr_scale = ttk.Scale(thr_row, from_=0.0, to=1.0, orient="horizontal",
                          variable=threshold_var, command=on_threshold)
    thr_scale.pack(side="left", fill="x", expand=True, padx=(8, 0))
    on_threshold()

    # --- action + progress ------------------------------------------------
    start_btn = ttk.Button(frame, text="Lancer l'analyse")
    start_btn.pack(fill="x", pady=(12, 6))
    progress = ttk.Progressbar(frame, mode="indeterminate")
    progress.pack(fill="x")
    status_var = tk.StringVar(value="Prêt.")
    ttk.Label(frame, textvariable=status_var).pack(anchor="w", pady=(6, 6))

    # --- log --------------------------------------------------------------
    log_wrap = ttk.Frame(frame)
    log_wrap.pack(fill="both", expand=True)
    log_text = tk.Text(log_wrap, height=12, width=72, wrap="word", state="disabled")
    log_text.pack(side="left", fill="both", expand=True)
    scroll = ttk.Scrollbar(log_wrap, command=log_text.yview)
    scroll.pack(side="right", fill="y")
    log_text.configure(yscrollcommand=scroll.set)

    def append_log(text: str) -> None:
        log_text.configure(state="normal")
        log_text.insert("end", text)
        log_text.see("end")
        log_text.configure(state="disabled")

    def set_busy(busy: bool) -> None:
        state["running"] = busy
        widget_state = "disabled" if busy else "normal"
        start_btn.config(state=widget_state)
        select_btn.config(state=widget_state)
        thr_scale.config(state=widget_state)
        # readonly (not normal) keeps the comboboxes non-editable when idle.
        model_combo.config(state="disabled" if busy else "readonly")
        update_area_state()

    def on_select() -> None:
        if state["running"]:
            return
        chosen = filedialog.askdirectory(
            title="Sélectionnez le dossier d'enregistrements de chauves-souris à analyser",
            initialdir=folder_var.get() or str(BASE_DIR))
        if chosen:
            folder_var.set(chosen)
            status_var.set("Dossier sélectionné. Cliquez sur « Lancer l'analyse ».")

    def worker(input_dir: Path, results_dir: Path, dest_dir: Path,
               run_extra: list[str]) -> None:
        old_stdout = sys.stdout
        sys.stdout = _Tee(old_stdout, _QueueWriter(msg_q))
        try:
            count = analyze_and_sort(input_dir, results_dir, dest_dir, args,
                                     run_extra)
            msg_q.put(("done", count))
        except Exception:
            msg_q.put(("error", traceback.format_exc()))
        finally:
            sys.stdout = old_stdout

    def on_start() -> None:
        if state["running"]:
            return
        input_dir = Path(folder_var.get()).resolve()
        if not input_dir.is_dir():
            status_var.set("Ce dossier n'existe pas — choisissez-en un autre.")
            return
        # Push the UI-chosen options into this run. The threshold is a
        # bat_signal arg the sorter reads off `args`; model/region are bat_ident
        # flags, so they ride in `extra`. Strip both first so switching models
        # never leaves a stale --classifier or --area in a later run.
        args.threshold = round(float(threshold_var.get()), 2)
        selected_classifier = model_classifiers.get(model_var.get())
        run_extra = replace_analysis_model_args(
            extra, area_var.get(), selected_classifier)
        # Derive the output folders from the folder just picked, so the sort
        # happens in place (under <input>/tri/), not next to the app.
        results_dir, dest_dir = resolve_output_dirs(input_dir, args)
        set_busy(True)
        status_var.set("Analyse en cours… cela peut prendre un moment.")
        # Reset progress state for this run. Start indeterminate (a moving bar
        # while bat_ident loads models / counts files); poll() flips it to a real
        # determinate bar once it sees "Found N files to analyze" in the log.
        state["total"] = None
        state["linebuf"] = ""
        state["progress_root"] = input_dir / SORTED_DIR
        progress.config(mode="indeterminate", value=0)
        progress.start(12)
        threading.Thread(
            target=worker,
            args=(input_dir, results_dir, dest_dir, run_extra),
            daemon=True).start()

    def switch_to_determinate(total: int) -> None:
        """Turn the moving bar into a real 0..total bar once the count is known."""
        state["total"] = total
        if total > 0:
            progress.stop()
            progress.config(mode="determinate", maximum=total, value=0)

    def scan_for_total(payload: str) -> None:
        """Buffer log output and, on a complete line, look for bat_ident's count.

        print() emits the message and its newline as separate writes, so a chunk
        off the queue may be a partial line; accumulate until we have full lines.
        """
        state["linebuf"] += payload
        while "\n" in state["linebuf"]:
            line, state["linebuf"] = state["linebuf"].split("\n", 1)
            if state.get("total") is None:
                m = FOUND_FILES_RE.search(line)
                if m:
                    switch_to_determinate(int(m.group(1)))

    def update_progress() -> None:
        """Advance the determinate bar from the number of result CSVs on disk."""
        total = state.get("total")
        if not total:
            return
        done = min(count_result_csvs(state["progress_root"]), total)
        progress["value"] = done
        status_var.set(f"Analyse en cours… {done}/{total} fichiers traités.")

    def poll() -> None:
        try:
            while True:
                kind, payload = msg_q.get_nowait()
                if kind == "log":
                    append_log(payload)
                    scan_for_total(payload)
                elif kind == "done":
                    progress.stop()
                    if state.get("total"):
                        progress["value"] = progress["maximum"]  # fill to 100%
                    set_busy(False)
                    status_var.set(f"Terminé. {payload} enregistrement(s) trié(s). "
                                   "Sélectionnez un autre dossier pour recommencer.")
                    if payload and not args.no_gif:
                        _show_gif_toplevel(root, args.gif_scale)
                elif kind == "error":
                    progress.stop()
                    set_busy(False)
                    status_var.set("Erreur pendant l'analyse — consultez le journal ci-dessous.")
                    append_log("\n" + payload)
        except queue.Empty:
            pass
        # While a run is in progress and we know the total, reflect real work
        # done (files analyzed) on the bar each tick.
        if state.get("running"):
            update_progress()
        root.after(100, poll)

    select_btn.config(command=on_select)
    start_btn.config(command=on_start)
    root.after(100, poll)
    root.mainloop()
    return 0


def main() -> int:
    # Windowed build has no console; capture the main process's output to a log
    # file so headless/CLI runs stay inspectable (no-op when run from source).
    _redirect_output_to_logfile()

    parser = argparse.ArgumentParser(
        description="Bat-Signal : lance bat_ident.py puis trie les enregistrements "
                    "analysés dans des dossiers."
    )
    parser.add_argument("--i", dest="input_dir", default=None,
                        help="Dossier contenant les fichiers audio à analyser. "
                             "Si omis, la fenêtre de contrôle s'ouvre (sauf avec "
                             "--no-ui ou en l'absence d'affichage) pour choisir le "
                             "dossier et lancer l'analyse. Repli sans interface : "
                             "put-your-files-here/bat-samples.")
    parser.add_argument("--o", dest="results_dir", default=None,
                        help="Dossier où bat_ident.py écrit les CSV de résultats. "
                             "Par défaut <dossier source>/tri/résultats.")
    parser.add_argument("--dest", dest="dest_dir", default=None,
                        help="Où déplacer les fichiers triés. Par défaut, le tri se "
                             "fait sur place sous <dossier source>/tri/. En mode "
                             "match, c'est le dossier cible unique ; en mode "
                             "top-species, c'est le dossier parent dans lequel sont "
                             "créés les sous-dossiers par espèce.")
    parser.add_argument("--mode", choices=("match", "top-species"), default="top-species",
                        help='"top-species" : classe chaque enregistrement selon sa '
                             'détection la plus fiable (chaque espèce est triée). '
                             '"match" : déplace dans un seul dossier les '
                             'enregistrements contenant --species. Par défaut '
                             '"top-species".')
    parser.add_argument("--species", default="Pipistrellus",
                        help='(mode match) Nom d\'espèce/de genre à rechercher dans '
                             'le CSV. Par défaut "Pipistrellus".')
    parser.add_argument("--granularity", choices=("species", "genus"),
                        default="species",
                        help='(mode top-species) Granularité des dossiers : espèce '
                             'complète ("Pipistrellus pipistrellus") ou genre '
                             '("Pipistrellus"). Par défaut "species".')
    parser.add_argument("--threshold", type=float, default=0.8,
                        help="Confiance minimale pour qu'une détection compte. "
                             "Par défaut 0.8.")
    parser.add_argument("--skip-analysis", action="store_true",
                        help="Ne pas lancer bat_ident.py ; trier seulement les CSV "
                             "de résultats existants.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Montrer ce qui serait déplacé sans toucher aux fichiers.")
    parser.add_argument("--no-ui", action="store_true",
                        help="Ne jamais afficher les fenêtres (sélecteur de "
                             "dossier) ; utiliser les valeurs par défaut/la ligne "
                             "de commande uniquement.")
    parser.add_argument("--no-gif", action="store_true",
                        help="Ne pas afficher success.gif quand un tri a lieu.")
    parser.add_argument("--gif-scale", type=int, default=GIF_SCALE,
                        help="Facteur d'agrandissement de la fenêtre success.gif "
                             "(joue le clip entier une fois, puis se ferme). "
                             "Par défaut %d." % GIF_SCALE)
    # Anything unrecognized is forwarded verbatim to bat_ident.py.
    args, extra = parser.parse_known_args()

    default_input = BASE_DIR / "put-your-files-here" / "bat-samples"

    # Friendly GUI: the default double-click experience. Only when no folder was
    # given on the CLI, the UI isn't disabled, and a display exists. The output
    # folders are derived from whatever the user picks, inside run_gui.
    if args.input_dir is None and not args.no_ui and _has_display():
        return run_gui(args, extra, default_input)

    # ---- CLI / headless path ----
    # Resolve the input folder: CLI flag > bundled default (headless can't pick).
    if args.input_dir is not None:
        input_dir = Path(args.input_dir).resolve()
    else:
        input_dir = default_input.resolve()
        print(f"No folder given; using default: {input_dir}")

    # Sort in place under <input>/tri/ unless --o/--dest override.
    results_dir, dest_dir = resolve_output_dirs(input_dir, args)

    try:
        count = analyze_and_sort(input_dir, results_dir, dest_dir, args, extra)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    if count and not args.no_gif:
        show_success_gif(args.gif_scale)
    return 0


if __name__ == "__main__":
    # MUST come before anything else. On Windows (and frozen builds generally)
    # multiprocessing uses "spawn", which re-launches this .exe for every Pool
    # worker in bat_ident.main(). freeze_support() intercepts those re-launched
    # processes immediately and runs them as workers; without it here, each
    # worker replays bat_signal.main() first (folder picker, argparse,
    # "Analyzing: ...") before the misplaced freeze_support() inside
    # bat_ident.main() finally stops it -- which is the duplicate folder-select
    # and analysis output seen in the logs.
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
