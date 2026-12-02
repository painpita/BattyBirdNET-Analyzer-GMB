# Planned improvements

Backlog for the Windows-packaged Bat-Signal bat-call sorter. Key files:
`bat_signal.py`, `bat_ident.py` (has importable `main(argv)`),
`bat-signal.spec`, `installation.bat`. Build folder + zip live at
`/root/code/perso/bat-signal-build{,.zip}`.

## Status (2026-07-08)

All four items below are **implemented**; items 2–4 are tested end-to-end on
Linux (dry-run + real moves, headless), item 1 is code-complete and needs a
Windows rebuild to measure the actual saving. Details inline per item.

## 1. Trim the project / bundle size  ✅ (rebuild to verify size)

The frozen one-folder build is ~3 GB. Almost all of it is **TensorFlow**, which
is bundled in full even though inference only ever uses `tflite.Interpreter`
(all bat models are `.tflite`; the keras/training paths in `model.py` are never
hit during analysis).

- **Can we drop TF on Windows?** VERIFIED 2026-07-08 via the PyPI JSON API:
  **neither `ai-edge-litert` (2.1.6) nor `tflite-runtime` (2.14.0) ship any
  `win_amd64`/`win32` wheels** — only manylinux + macOS. So there is no
  standalone tflite interpreter for Windows and **TF must stay bundled**. The
  ~300–500 MB "big win" is not achievable on Windows without building a wheel
  ourselves. `model.py` already prefers `tflite_runtime` when importable and
  falls back to `from tensorflow import lite` — no code change needed.
- **TF stays, so the spec now trims it** (done in `bat-signal.spec`;
  expected ~1.2–1.6 GB, rebuild to confirm):
  - ✅ Removed the redundant `collect_submodules('tensorflow')` (and its unused
    import) — `collect_all` already covers submodules.
  - ✅ Added `_is_cruft`/`_drop_from_datas` post-Analysis filter that drops
    `tensorflow/**/include/` (C++ headers) and any `*/testdata/` + `*/test_data/`
    from `a.datas` — pure build-time cruft, safe for inference.
  - ✅ Added `tensorboard` to `excludes`.
  - ✅ Thinned `checkpoints/` via the same filter: drops the ~56 MB protobuf
    `BirdNET_GLOBAL_6K_V2.4_Model/` saved_model dir, the 40 MB `*_Model_INT8`
    and the 25 MB `*_Model_FP16` main-net variants. **Kept** the FP32 main net
    (`MODEL_PATH`) and the `*_MData_Model_FP16` metadata net (`MDATA_MODEL_PATH`)
    — both are loaded by `config.py`. The match is anchored on the exact
    `_V2.4_Model_*` filename so the MData net isn't caught. ~121 MB saved.

## 2. Show success.gif in a fixed-size UI window (not the file explorer)  ✅

Done: `show_success_gif(scale)` builds a `tkinter` popup instead of
`os.startfile()`. Rewritten 2026-07-08 to fix three defects with the real
success.gif (334 frames, 200x146, 28s, 122 partial/disposal frames):
- **Corruption:** Tk's `gif -index N` reader returns each raw sub-frame with no
  compositing/disposal, so partial frames looked garbled. Now `_animate_gif`
  prefers Pillow (`im.seek(i)` + `convert('RGBA')`), which composites correctly.
  Verified every frame renders as a full, fully-opaque canvas. Falls back to the
  old Tk-only reader (integer `.zoom()`) when Pillow is missing.
- **Brief "crash" on finish:** the old code preloaded all 334 frames up front
  (re-decoding the 4 MB file once per frame, O(n²)) on the UI thread, freezing
  the control window for seconds. Frames are now decoded lazily, one per `after`
  tick — opening the window no longer blocks.
- **Too small / cut off early:** window is now `GIF_SCALE`x (=3, 600x438), plays
  at the GIF's real per-frame durations, and runs the whole clip once before
  auto-closing (was capped at `--gif-seconds`=4s). `--gif-seconds` → `--gif-scale`.
- Pillow added to `requirements-build.txt` and the spec (`PIL`, `PIL.ImageTk`,
  `PIL._tkinter_finder` hiddenimports).
- Headless-safe: `_has_display()` gate + try/except so it silently skips when
  there's no `DISPLAY`/`WAYLAND_DISPLAY` (Linux) or Tk is missing. The Tk
  windowing path itself needs a Windows/desktop session to eyeball.

## 3. Data-directory picker UI on launch  ✅

Done: `--i` now defaults to `None`. When it's omitted (and `--no-ui` isn't set
and a display exists), `pick_input_directory()` pops
`tkinter.filedialog.askdirectory` (topmost, initialdir = bundled
`put-your-files-here/bat-samples`). On cancel or no-GUI it falls back to that
bundled folder and prints which folder it's using.
- CLI stays authoritative: passing `--i` skips the dialog entirely.
- `--no-ui` escape hatch forces defaults/CLI only (also used by tests/headless).
- Not done: persisting the *last-used* folder across runs, and defaulting
  results/dest relative to the chosen dir — results/dest still default under
  `put-your-files-here/`. Easy follow-ups if wanted.

## 4. Sort by top species, not just Pipistrellus  ✅

Done via a `--mode` flag:
- `--mode top-species` (default) = `sort_top_species_mode()`: for each recording,
  `top_species_in_csv()` picks the max-`Confidence` row that clears
  `--threshold`, and the recording + CSV are moved into a folder named after it.
  Recordings where nothing clears the threshold go to `indéterminé/`.
- `--mode match` = old behaviour: `--species` filter into one folder (still
  available; top-species is now the default so the packaged exe sorts everything).
- `--granularity species|genus` (default `species`) controls the folder name:
  full `Pipistrellus pipistrellus` vs just the genus `Pipistrellus`.
- `sanitize_folder_name()` strips non-`\w\s-` chars and turns spaces into
  underscores for a cross-OS-safe folder name.
- `--dest` is the parent for the per-species subfolders in this mode; its
  default is `<input>/tri/` (match mode still defaults to
  `<input>/tri/Pipistrellus/`).

Verified on Linux with synthetic CSVs: species mode →
`Pipistrellus_pipistrellus/`, `Nyctalus_noctula/`, `indéterminé/`; genus mode →
`Pipistrellus/`, `Nyctalus/`, `indéterminé/`; real moves land files correctly and
empty the source dirs (the staging `résultats/` folder is pruned when emptied).

## New backlog (2026-07-16)

Requested changes. Items 5, 6 and 7 are all code-only and are **implemented**
(2026-07-17); item 5 and 7's GUI additions need a Windows/desktop session to
eyeball (no Tk/display in the dev sandbox), but the non-GUI paths and helpers
are verified on Linux. (The "add a new species" item was moved to
`improvements-v2.md` on 2026-07-17 — it needs training data / a model decision,
so it's deferred out of this sprint.)

### 5. Make the prediction threshold a setting in the UI  ✅

Done: `run_gui` now has a `ttk.Scale` (0.0–1.0) between the folder row and the
"Lancer l'analyse" button, seeded from `args.threshold` (so the `0.8` default /
any CLI value is the initial position). A live label shows the value as a
percentage ("Confiance minimale : 80 %"). `on_start` writes `round(value, 2)`
back to `args.threshold` before `analyze_and_sort` reads it. A slider can't be
blank, so no entry validation is needed. `set_busy` disables it during a run.
CLI stays authoritative headless (the widget never renders). Persisting the
last-used value is still a follow-up (item 3).

Original plan follows.

Today the confidence threshold is CLI-only: `--threshold` (`type=float`,
default `0.8`, `bat_signal.py:824`). The Tk control window (`run_gui`) never
exposes it, so double-click users are stuck on `0.8`. It flows through to
`top_species_in_csv()` / `csv_matches_species()` via `args.threshold`.

Plan:
- Add a threshold control to `run_gui` between the folder row and the
  "Lancer l'analyse" button — a `ttk.Scale` (0.0–1.0) with a live numeric
  label, or a `ttk.Spinbox` (increment 0.05). Seed it from `args.threshold` so
  the CLI value (and its `0.8` default) is the initial position.
- On start (`on_start`), write the widget's value back to `args.threshold`
  before `analyze_and_sort` reads it — the worker already passes `args` straight
  through, so no plumbing past that point is needed.
- Keep the CLI authoritative when `--no-ui`/headless (the widget simply never
  renders); the label wiring in `bat_ident.py` is unaffected.
- Nice-to-have: show the value as a percentage ("Confiance minimale : 80 %") to
  match the French UI, and clamp/validate so a blank or out-of-range Spinbox
  entry can't crash the run.
- Consider persisting the last-used threshold alongside the last-used folder
  follow-up noted in item 3.

### 6. Rename the build script to `installation.bat`  ✅

Done: `build_windows.bat` → `installation.bat` (friendlier for non-technical
end users double-clicking to install/build).
- Renamed in the repo; its self-referencing `REM` comment updated.
- Updated every reference: `IMPROVEMENTS.md` (the "Key files" line + context
  notes), `PACKAGING.md`, and `CLAUDE.md` (the "must be CRLF + ASCII" section,
  now titled for `installation.bat`).
- Re-applied the CRLF + ASCII conversion after the rename; `file
  installation.bat` → "with CRLF line terminators" verified.
- Synced to `../bat-signal-build/` (old `build_windows.bat` deleted there) and
  rebuilt `../bat-signal-build.zip` so no stale copy ships.

### 7. Make the region / species list a setting in the UI  ✅

Done: `run_gui` now has a `ttk.Combobox` (`state="readonly"`, label "Région /
liste d'espèces") in an options block below the folder row. `AREA_MODELS`
(`bat_signal.py`) maps each `--area` value to its model-file basename; the
dropdown is filtered by `available_areas()` to the regions whose `.tflite` is
actually bundled (so `MarinCounty`, which ships no model, never appears). The
initial value honours any `--area` already on the CLI (`extra_opt_value`), else
`Bavaria`. `on_start` rebuilds the forwarded args with
`strip_extra_opt(extra, "--area") + ["--area", <chosen>]` so re-runs never pile
up duplicate flags; the region rides in `extra` into `bat_ident.main`, no
plumbing past that. `set_busy` disables the combobox during a run. CLI stays
authoritative headless.

Deviations from the original plan:
- **No "Haute précision" (`--no_noise on`) checkbox.** Only `Bavaria` and
  `USA-EAST` ship a `-high` variant on disk; wiring the checkbox globally would
  point every other region at a non-existent `*-high.tflite` and crash the load.
  Left CLI-only (`--no_noise on`) until per-region `-high` availability is wired
  into the dropdown. Verified via `ls checkpoints/bats/v1.0/*-high.tflite`.
- **`bat_ident.py` `--area` help text left as-is.** Editing it would force
  another packaged-file sync for a cosmetic string; deferred (the GUI dropdown
  is now the source of truth for end users). Noted here so it isn't lost.

Original plan follows.

Today the classifier (and therefore the species list it can predict) is chosen
by the analyzer's `--area` flag (`bat_ident.py:498`, `type=str`, default
`"Bavaria"`), with `--no_noise on|off` (`bat_ident.py:502`, default `"off"`)
picking the noise-filtered `-high` variant. Each area maps to a
`.tflite` + `*_Labels.txt` pair in `checkpoints/bats/v1.0/` (the `args.area ==`
chain, `bat_ident.py:366-466`). Neither flag is a known arg of `bat_signal.py`,
so they ride through `parse_known_args`' `extra` list
(`bat_signal.py:843`) straight into `bat_ident.main(argv)`
(`run_analysis`, `bat_signal.py:127`). Double-click / GUI users never pass
`extra`, so they are silently stuck on the default **Bavaria** standard model
and can't sort recordings from other regions (EU, UK, Sweden, USA, …).

Available areas (from the `args.area ==` branches): `Bavaria` (default), `EU`,
`Sweden`, `Scotland`, `South-Wales`, `UK`, `USA`, `USA-EAST`, `USA-WEST`,
`MarinCounty`. (Note the argparse `--area` help text at `bat_ident.py:500` is
stale — it lists only a subset. Fix it while here.)

Plan:
- Add a region control to `run_gui` (near the threshold control from item 5) —
  a `ttk.Combobox` (`state="readonly"`) listing the areas above, French label
  e.g. "Région / liste d'espèces". Seed the initial selection from any `--area`
  already present in `extra` (else `Bavaria`). Optionally add a "Haute précision
  (calls déjà segmentés)" checkbox wired to `--no_noise on/off`.
- In `on_start`, rewrite `extra` before `analyze_and_sort` reads it: strip any
  existing `--area <v>` / `--no_noise <v>` pair from `extra` (so re-runs don't
  accumulate duplicates — argparse takes the last, but keep it clean), then
  append the widget's `--area <value>` (and `--no_noise on` if checked). `extra`
  flows unchanged into `bat_ident.main`, so no plumbing past that point.
- Keep the CLI authoritative under `--no-ui`/headless (widget never renders;
  whatever the user passed in `extra` wins).
- Only offer areas whose model files are actually bundled — the spec must ship
  the chosen `.tflite`/`_Labels.txt` pairs (cf. `improvements-v2.md` item 1
  step 4); if some regions
  are trimmed from the frozen build to save size, filter the dropdown to what's
  present on disk (glob `checkpoints/bats/v1.0/BattyBirdNET-*-256kHz.tflite`)
  rather than hard-coding the full list.
- Nice-to-have: persist the last-used region alongside the last-used folder /
  threshold follow-ups (items 3 and 5).

## Model improvements backlog (2026-12-02)

### 8. Data augmentation for the custom models (not started)

Not implemented or tested yet. The gain estimates below are unmeasured.

**Current setup.** `scripts/train_muscardin_compilation.py` uses a **frozen
BirdNET embedding plus a linear classifier**. Each training file goes through
`audio.cropCenter` and becomes one 0.5625 s window, whose embedding is cached
in `custom_models/muscardin-multiclass-v3_run/embedding_cache/`. The repo has
no augmentation, mixup, oversampling or class weighting. Because the embedding
is frozen, augmentation must change the **audio before the embedding is
extracted**, giving N cached embeddings per fitting file. Extraction cost
scales by N, but classifier training stays cheap.

**v3 validation baseline** (`metrics.json`, `validation_predictions.csv`):
- Muscardinus scores 278/289 at threshold 0.5 with 0/466 false positives.
- Overall top-1 is 694/755.
- The weakest classes are the small ones: Natterer's 5/8, Plecotus 6/9,
  Bechstein's 4/5, N. leisleri 20/26 and N. noctula 28/35. Each has only
  60–90 training files.
- `insect` scores 0/9, but that is not a real failure. Insect is trained as
  background, so it can never be the top class. Exclude it from accuracy
  figures.

**Step 0: fix the evaluation first.** Without these fixes, augmentation gains
can't be measured:
- Build a **session-independent held-out test set**. Other classes are
  currently split by file hash, not by recording session, so near-duplicate
  calls can appear on both sides and the accuracies are optimistic.
- Bring the unused external 41-file test set through the same preprocessing
  and add it.
- Stop using the reported validation set as a test. Validation loss chose
  the epoch.
- Augment **only the fitting set**. Keep every augmented copy on its source
  file's side of the split.

**Augmentations likely to help, in priority order:**
1. **Random crop offset (nearly free).** Crops are 1 s and burst-centred, but
   only the 0.5625 s centre is used. Take several random offsets per crop.
   This adds real variety and matches inference, where calls are not centred.
2. **Real background noise at varied SNR.** Sources: `training_data/insect/`,
   call-free sections of raw recordings, and the mic profiles in
   `checkpoints/bats/mic-noise/`. Likely the biggest gain for field recordings
   and cross-site generalisation.
3. **Gain and recorder/distance effects.** Random volume, a random low-pass
   at 80–96 kHz (192 kHz recorders cap at 96 kHz), and gentle high-frequency
   roll-off to imitate distance.
4. **Mixup on cached embeddings.** Needs no re-extraction. Try it together
   with oversampling or class weights for the small classes.

**Avoid or keep very small:**
- **Pitch shift.** Peak frequency often separates species (*P. pipistrellus*
  ~45 kHz vs *P. pygmaeus* ~55 kHz; kuhlii vs nathusii is closer still).
  The 256 kHz audio is reinterpreted at the BirdNET rate, so any shift moves
  the feature the classifier relies on. Keep within ±2% or skip.
- **Time stretch.** Call duration and pulse interval are diagnostic. Use
  small stretches only.
- **Synthetic Muscardinus calls.** With 1,098 crops this class doesn't need
  more data. Its 11 misses look like a site or recording-condition gap,
  which noise mixing (item 2) addresses better.

**Plan:**
- Write a separate v4 runner (e.g. `scripts/train_v4_augmented.py`) and leave
  v3 and its run directory unchanged. The existing runner already refuses to
  overwrite v3.
- Cache augmented embeddings keyed by (content hash, augmentation params,
  seed) so runs are reproducible and resumable.
- Compare v4 (random offsets + noise mixing) against v3 on the
  session-independent test set. Check small-class recall and Muscardinus
  false positives, not just overall accuracy.
- Ship v4 only if it beats v3 on that test set. Keep the 24-label set
  identical so the app's custom-model discovery keeps working.

---
Context notes for whoever resumes:
- `bat_ident.main(argv)` is called in-process (not via subprocess) so it works
  frozen; `BASE_DIR` resolves to the exe dir when `sys.frozen`.
- Build must happen ON Windows (no cross-compile). Target Python 3.11 64-bit;
  `installation.bat` forces `py -3.11` and wipes/recreates `.build-venv`.
- Fast rebuild after code-only changes: activate `.build-venv` and run
  `pyinstaller --clean --noconfirm bat-signal.spec` (skips dep reinstall).
