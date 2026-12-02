# Muscardinus preprocessing pipeline

`prepare_muscardin_data.py` provides a non-destructive path from the original
time-expanded recordings to reviewable, model-ready WAV crops.

The default settings encode the current working hypothesis from
`THE_MUSCARDINUS_SIGNAL_TRAIL.md`:

- the WAV header says 25 kHz;
- the recording was expanded 10 times, so its effective original rate is
  approximately 250 kHz;
- the restored signal is resampled slightly from 250 kHz to the model's 256 kHz;
- candidate detection uses the 1.2-3 kHz band in the stored/slowed recording;
- output is filtered to 10-120 kHz after restoration, retaining the observed
  fundamental and harmonic ladder while rejecting low-frequency background;
- each detected event is placed at the center of a one-second crop.

The factor of 10 still needs confirmation from the dataset provider or recorder
configuration. Keep the original recordings unchanged and retain the generated
manifests so the output can be reproduced if that assumption changes.

## Recommended reviewed workflow

First generate three proposals per source without writing crops:

```bash
source .venv/bin/activate
python prepare_muscardin_data.py training_data \
  --output generated_muscardin_data \
  --detect-only
```

Review `generated_muscardin_data/candidates.csv` and create an annotation CSV
using stored/slowed time coordinates:

```csv
filename,burst_start_seconds,burst_end_seconds,confidence
Car221404-2023-Pass3-Z2-20230829_220556_064.wav,29.65,35.71,certaine
```

More than one row may be provided for a source with multiple verified events.
Then generate only human-reviewed crops:

```bash
python prepare_muscardin_data.py training_data \
  --output generated_muscardin_data \
  --annotations reviewed_bursts.csv \
  --require-annotations \
  --spectrograms \
  --overwrite
```

For exploration, omitting `--annotations` writes a crop around the strongest
automatic proposal. Such rows have `review_status=needs_review` in
`manifest.csv` and should not be treated as ground truth.

## Outputs

The command writes:

```text
generated_muscardin_data/
├── candidates.csv
├── manifest.csv
├── clips/
│   └── Muscardinus avellanarius_Muscardin/
│       └── recording-name.wav
└── spectrograms/
    └── Muscardinus avellanarius_Muscardin/
        └── recording-name.png
```

`candidates.csv` contains proposal positions, band-energy SNR, a robust score,
and an estimated frequency-sweep slope. These are review diagnostics, not
calibrated confidence probabilities.

`manifest.csv` links every crop to its source, time factor, stored and restored
burst coordinates, filter settings, session group, and review status. The
session group removes the individual file start time from known filenames so
that adjacent/overlapping recordings can remain in the same data partition.

Use `--assign-splits` to add a deterministic group-level train/validation/test
assignment to both manifests. The present dataset is dominated by one recorder
and session, so the resulting counts will be highly imbalanced; this option
prevents leakage but cannot create missing independent sessions.

## Useful adjustments

- `--time-factor`: change the assumed expansion factor after confirmation.
- `--detection-band LOW HIGH`: tune candidate detection in stored-audio Hz.
- `--low-cut` / `--high-cut`: adjust the restored-audio band-pass. Set
  `--high-cut 0` to use only the high-pass.
- `--crop-duration`: fixed restored duration. The current 256 kHz model consumes
  0.5625-second windows, but the one-second default preserves localization
  tolerance for review and later window generation.
- `--normalize-dbfs -3`: optional peak normalization. It is disabled by default
  so relative recording levels are retained.
- `--spectrograms`: render a labeled PNG spectrogram for each crop and record
  its path in `manifest.csv`. `--spectrogram-size` and
  `--spectrogram-dynamic-range` control the presentation.
- `--auto-events N`: crop more than the strongest automatic candidate. This can
  add false positives and is best used only for review.

Do not automatically label the remaining audio as background yet. The analyzed
example has a second partial event near the end, demonstrating that unreviewed
"non-burst" regions can contain additional positives. Negative crops should be
created only after all events in a source have been reviewed and excluded with
a safety margin.
