# The Muscardinus Signal Trail

_A Bat-Signal project journal and resumption guide_

Date: 2026-08-18

This document summarizes the repository investigation and changes made during
the current session so work can resume later without reconstructing the
conversation.

## Bat-Signal classifier behavior

- `bat_signal.py` forwards arguments it does not recognize to `bat_ident.py`.
- `--no_noise` is defined by `bat_ident.py` and defaults to `off`.
- Despite the confusing name:
  - `--no_noise off` selects the ordinary noise-aware regional classifier.
  - `--no_noise on` selects a high-accuracy classifier intended for recordings
    already known to contain bat calls.
- When `--classifier PATH` is supplied, `--area` and `--no_noise` do not decide
  which classifier is loaded. The custom classifier takes precedence.
- A custom model must have a companion labels file beside it. For a model named
  `model.tflite`, Bat-Signal expects `model_Labels.txt`.

## Python environment

- The project uses standard `venv` and `pip`, not Conda or Poetry.
- The intended packaged-build environment is Python 3.11 because the project
  pins TensorFlow below 2.16.
- A Python 3.11 virtual environment exists at `.venv/` and reported Python
  3.11.11 during this session.
- Activate it with:

  ```bash
  source .venv/bin/activate
  ```

- The dependency list is `requirements-build.txt`.
- Core runtime dependencies include TensorFlow/TensorFlow Lite, NumPy, librosa,
  SoundFile, resampy, Pillow, and Tkinter.

## Dataset split completed

The original 204 WAV files were split by moving a deterministic hash-selected
20% into `test_data/`, while preserving the class directory:

```text
training_data/
└── Muscardinus avellanarius_Muscardin/   # 163 files

test_data/
└── Muscardinus avellanarius_Muscardin/   # 41 files
```

The resulting ratio is 79.9% training and 20.1% test. No files were duplicated
between the two directories.

Important: this file-level split is not suitable as a final ML evaluation
split. Many recordings are adjacent or overlapping parts of the same recording
session. It should eventually be replaced with a grouped split by recorder,
site, night, or source session.

## Custom model

The current model files are:

```text
custom_models/muscardin.tflite
custom_models/muscardin_Labels.txt
```

The labels file contains one output label:

```text
Muscardinus avellanarius_Muscardin
```

Before the UI work, the custom classifier could be used from the command line
with:

```bash
python bat_signal.py \
  --i /path/to/recordings \
  --classifier "$PWD/custom_models/muscardin.tflite"
```

`bat_signal.py` moves recordings into classification directories unless
`--dry-run` is used.

## Model selector added to the Bat-Signal UI

The earlier idea of producing a separate build that always used the Muscardin
model was cancelled. Instead, the normal UI now has an explicit **Modèle**
selector.

Implemented behavior:

- Default remains `Régional (selon la région)`.
- `Muscardin (personnalisé)` appears as a selectable custom model.
- Selecting a custom model disables the regional selector.
- Returning to the regional model re-enables the regional selector.
- Switching models removes stale `--classifier` and `--area` arguments before
  starting analysis.
- Custom `.tflite` files in `custom_models/` are discovered automatically when
  their matching `_Labels.txt` file exists.
- A classifier supplied on the command line is also represented correctly in
  the GUI.

Relevant implementation points in `bat_signal.py`:

- `CUSTOM_MODEL_DIR`
- `available_custom_models()`
- `replace_analysis_model_args()`
- The model and region comboboxes in `run_gui()`

Packaging was updated as required by `CLAUDE.md`:

- Repository source updated: `bat_signal.py`
- Build source synchronized: `../bat-signal-build/bat_signal.py`
- `../bat-signal-build/bat-signal.spec` now bundles `custom_models/`
- Muscardin model and labels copied to
  `../bat-signal-build/custom_models/`
- Packaging documentation updated and synchronized.
- `../bat-signal-build.zip` rebuilt with the original top-level
  `bat-signal-build/` layout.

Verification completed:

- Python syntax checks passed.
- Model-selection argument tests passed.
- Repository, build folder, and ZIP copies were byte-checked.
- ZIP CRC/integrity test passed.
- The archive has 95 entries and was 150,129,495 bytes when verified.
- `installation.bat` remains ASCII with CRLF line endings.

The ZIP is a Windows source-build package, not a prebuilt Windows executable.
Run `installation.bat` on Windows with Python 3.11 to produce the executable.

## Why the current Muscardinus model predicts Muscardinus for everything

The current dataset contains only the positive Muscardinus directory. In
`train.py`, every one of those samples receives a target value of `1`. With no
negative examples, binary cross-entropy is minimized by predicting Muscardinus
for every input.

Additional training issues discovered:

1. There are no background or noise examples.
2. `train.py` loads one centre crop from each long recording rather than the
   actual annotated event.
3. The nominal training crop is only 0.5625 seconds at the current 256 kHz
   configuration.
4. The internal validation split leaks into training. `model.py` creates
   `x_val` from the last 20% of the shuffled array, but then passes the entire
   `x_train` array, including those validation rows, to `classifier.fit()`.
5. The current `Precision(top_k=1)` metric is not useful for an all-positive,
   single-output training set.
6. The existing external 80/20 split has severe session leakage:
   - All seven recording dates occur in both sets.
   - Three major recorder/pass/zone groups occur in both sets.
   - For 26 of 40 comparable test files, a training filename starts within five
     seconds in the same recorder/day group.
   - Most files are about 50 seconds long, so adjacent files may contain highly
     overlapping acoustic context.
7. Of all 204 recordings, 192 come from recorder `Car221404`, and 176 come from
   the `Car221404-2023-Pass3-Z2` group. More sites, devices, and nights are
   needed for robust generalization.

## Metadata findings

The original archive is:

```text
GMB-SequencesUsMuscardin-Quelfenec2023.zip
```

It contains 204 WAV files and two Excel workbooks:

```text
Premières analyses sommaires.xlsx
Resultats_AcoustiqueMuscardin_Quelfenec.xlsx
```

The `ID Muscardin` column specifically describes confidence in the
**Muscardinus avellanarius** identification. It is not a generic certainty
column.

Annotation counts:

- `certaine`: 188 recordings
- `probable`: 16 recordings

Other columns such as BTO/Tadarida IDs, `noise`, bat species, and `No ID` are
outputs from separate automated analyses and do not replace the human
Muscardinus annotation.

Neither workbook contains the within-file start and end time of the relevant
Muscardinus burst. `Heure` is the recording clock time, not a burst offset.
Duration and frequency columns are outputs from other acoustic analyses and do
not provide the missing onset.

## Apparent 10x time expansion

The recordings strongly appear to be 10x time-expanded:

- WAV headers report 25,000 Hz.
- Most WAVs appear to last about 49.9917 seconds.
- Many filenames advance in five-second increments.
- The acoustic spreadsheet reports features around 15-28 kHz, which would be
  above a true 25 kHz file's 12.5 kHz Nyquist frequency.

This suggests each nominal 50-second WAV represents roughly five seconds of
original 250 kHz recording, slowed by a factor of ten.

This must be confirmed before changing data. If correct, the current loader is
not restoring the original timing: `librosa.load(..., sr=256000)` performs
ordinary resampling and preserves the apparent 50-second duration. Correct
restoration would reinterpret the PCM at approximately 250 kHz, then optionally
resample slightly to 256 kHz.

## Frequency-burst inspection

The following metadata-`certaine` recording was inspected:

```text
training_data/Muscardinus avellanarius_Muscardin/
Car221404-2023-Pass3-Z2-20230829_220556_064.wav
```

Its spectrogram has a clear rising, harmonic frequency event:

- Main visible event: approximately 29-36 seconds in stored/slowed time.
- Strongest three-second band-energy window: approximately 31.2-34.2 seconds.
- Stored-audio fundamental rises from roughly 1.3 to 2.2 kHz.
- Matching harmonics rise through approximately 4, 6, 8, and 11 kHz.
- A second partial event begins near 46.5 seconds.
- With a 10x expansion factor, the fundamental corresponds to about 13-22 kHz,
  consistent with the spreadsheet values for that file.
- A 1.2-3 kHz sliding three-second band-energy score selected the main event at
  roughly 317 times the median band energy in that sample.

This demonstrates that frequency-based automatic candidate detection is
feasible. However, an amplitude-only detector is insufficient: across the
dataset, maximum three-second RMS contrast ranged from about 1.07x to 18x the
median, and some probable events are visually weak.

## Recommended preprocessing workflow

Do not overwrite the original audio. Create a reproducible preprocessing stage
with an annotation manifest.

Recommended sequence:

1. Confirm the time-expansion factor with the dataset provider or recording
   configuration.
2. Start with the 188 `certaine` files; manually review the 16 `probable` files.
3. Compute an STFT/spectrogram in the stored 25 kHz representation.
4. Detect candidate bursts using frequency-band energy, local median/MAD SNR,
   spectral change, and the expected rising harmonic structure.
5. Initially present the top one to three candidates for human confirmation.
6. Save annotations such as:

   ```csv
   filename,burst_start_seconds,burst_end_seconds,confidence
   ```

7. If the 10x expansion is confirmed, reinterpret the PCM at about 250 kHz and
   resample to the training rate rather than conventionally upsampling from the
   declared 25 kHz rate.
8. Create positive windows centred on the verified burst.
9. Create background negatives from verified non-burst portions, with a safety
   margin around the positive event.
10. Group all crops derived from one source/session into the same train,
    validation, or test partition.

For the current stored/time-expanded representation, a promising initial search
band is approximately 1.2-3 kHz plus aligned harmonics. This should be calibrated
against several manually verified examples rather than treated as final.

A simple high-pass filter can remove low-frequency background, but localization
should use a spectrogram-based score. Bats, insects, and electronic tones can
occupy similar bands, so harmonic/sweep shape and human verification are
important.

## Recommended training improvements

1. Add representative negatives from the same equipment and environments:
   quiet background, rain, wind, insects, birds, mechanical/electronic sounds,
   and hard false positives.
2. Treat `background`/`noise` folders as negative, all-zero examples for a
   Muscardinus presence detector. The current trainer does not produce a useful
   explicit background output class from those folders.
3. Replace centre cropping with verified burst-centred windows.
4. Add explicit train, validation, and test dataset arguments.
5. Fix the validation leak in `model.py`.
6. Split by source session/site/night before creating derived windows.
7. Compare the current bat-style 256 kHz/0.5625-second representation against a
   correctly restored time-expanded representation. If the burst is genuinely
   three seconds in real time rather than three seconds in slowed time, test a
   48 kHz/3-second BirdNET configuration and retrain consistently.
8. Evaluate precision, recall, PR-AUC, and false positives per hour on independent
   negative recordings. Do not rely on training precision alone.
9. Calibrate both Bat-Signal's sorting `--threshold` and `bat_ident.py`'s
   `--min_conf` from validation data.
10. Run the model over long background recordings, collect false positives as
    hard negatives, and retrain iteratively.

## Preprocessing pipeline implemented

`prepare_muscardin_data.py` now provides the non-destructive cleanup stage. It:

- recursively discovers WAV/FLAC/OGG sources;
- proposes frequency-band burst candidates in the stored 25 kHz representation;
- accepts multiple human-reviewed onset/offset annotations per source;
- restores the configurable time-expansion factor by reinterpreting the PCM at
  its effective rate before resampling to 256 kHz;
- applies a configurable zero-phase band-pass filter;
- writes fixed-length, faded positive crops without changing source audio;
- optionally renders a labeled PNG spectrogram for every generated crop;
- emits `candidates.csv` and a crop `manifest.csv` with stored/restored time
  coordinates, processing parameters, review status, and source session group;
- can assign complete session groups to deterministic train/validation/test
  manifest splits.

The reference recording's top automatic proposal is 31.176-34.176 seconds and
is refined to 29.645-35.707 stored seconds, consistent with manual inspection.
Its generated output is one second at 256 kHz, centered on the restored burst.

See `MUSCARDINUS_PREPROCESSING.md` for the reviewed two-pass workflow. Automatic
background crops are intentionally not generated: files can contain additional
partial events, so negative intervals require complete human review and a
safety margin.

## Suggested next tasks

1. Confirm the 10x expansion factor with the provider or recorder configuration.
2. Review the candidate manifest and create verified burst annotations.
3. Connect the certainty metadata from the Excel workbook to the crop manifest.
4. Add reviewed background/negative recordings and intervals.
5. Update `train.py`/`model.py` to accept explicit grouped validation data and
   fix the validation leakage before retraining the custom model.
