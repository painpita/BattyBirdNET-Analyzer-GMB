# Muscardinus compilation training — 2026-09-09

The user confirmed that every recording in `Compil_US_MuscardinPourDimitri.zip`
is to be treated as Muscardinus. Species confirmation and automatic crop
localization are recorded separately.

## Import and preprocessing

Compared decoded PCM SHA-256 hashes against the original
`GMB-SequencesUsMuscardin-Quelfenec2023.zip` and within the compilation:

- 971 WAV archive entries;
- 28 entries match the original dataset;
- 8 additional entries repeat audio within the compilation;
- 935 new distinct sources, extracted under `raw_muscardinus_compilation/`.

Original archives and existing raw recordings are preserved. The per-entry
audit is `raw_muscardinus_compilation/archive_audit.json`. Exact deduplication
does not remove partially overlapping recordings.

```bash
.venv/bin/python prepare_muscardin_data.py raw_muscardinus_compilation \
  --output generated_muscardin_compilation \
  --expected-input-rate 0 --time-factor 10 --target-rate 256000 \
  --spectrograms
```

The existing detector searches the stored 1.2–3 kHz band, selects its strongest
candidate, restores time expansion, resamples to 256 kHz, filters 10–120 kHz,
and writes a one-second burst-centered crop. All four header rates are read
individually: 19,200 / 25,000 / 31,250 / 38,400 Hz. The archive explicitly
records TE=10 in 940 files; the same factor is assumed for 31 files without
that metadata. Source recordings at 192 kHz cannot contribute frequencies
above 96 kHz after upsampling.

New crops are added to `training_data/Muscardinus avellanarius_Muscardin/`.
The original 163 crops are retained. The external 41-file test set is untouched.

## Training

```bash
TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 \
  .venv/bin/python scripts/train_muscardin_compilation.py
```

The runner uses the existing BirdNET embedding extractor, linear classifier,
and TFLite export. It preserves the v2 model's 24 labels, treating insect
examples as background in the same way as `train.py`. Maximum 100 epochs,
batch size 32, initial learning rate 0.01 with cosine decay, and early stopping
after five epochs without validation-loss improvement. Seed: 42.

It avoids `model.trainLinearClassifier()` because that function currently
includes validation rows in its fitting inputs. Instead, Corbiere 2025 is held
out for Muscardinus validation; other classes use a deterministic approximately
20% content-hash split. Identical copies within a class are used once. Files
with identical bytes but conflicting class labels are excluded from this run,
without deleting them from the collection.

The merged directory contains 3,548 WAVs, including 1,098 Muscardinus crops.
This run excludes 102 repeated older copies and 10 files belonging to five
conflicting-label pairs. The remaining 3,436 examples split into 2,681 fitting
examples and 755 validation examples (289 Muscardinus and 466 other examples).
No identical file hashes cross the fitting/validation boundary.

Corbiere is an independent site from the Muscardinus training sources. Other
class splits are not session-independent, so their validation results should
not be interpreted as independent field performance. No external test score
is reported: the original test split has known session overlap and its raw
audio needs matching preprocessing.

## Artifacts

- `custom_models/muscardin-multiclass-v3.tflite` and companion labels.
- `custom_models/muscardin-multiclass-v3_run/`: merged source provenance,
  archive audit, fitting/validation split, excluded duplicates, embeddings,
  training history, metrics, and validation predictions.
- `generated_muscardin_compilation/`: crops, spectrograms, candidate scores,
  and exact burst/crop coordinates.

Older models are preserved. The runner refuses to overwrite an existing v3.

## Preprocessing verification

All eight existing preprocessing tests passed. Synthetic tones at each of the
four input rates restored a stored 2 kHz tone to 20 kHz and one stored second
to 0.1 seconds. All 935 new crops are finite, non-silent, mono, 256 kHz, and
exactly one second long. Four source recordings are shorter than one restored
second and therefore require padding. Twenty-four crops have more than 1%
full-scale samples; all 24 original sources also reach full scale. These
user-confirmed positives are retained, with details in
`full_scale_audio_diagnostics.json` in the run directory.

## Completed training results

Training completed after 14 epochs; early stopping restored epoch 9, which
had the lowest validation loss. The exported TFLite model passed a numerical
comparison against the trained Keras model's probabilities. Its 24 companion
labels match v2 exactly.

At Muscardinus probability threshold 0.5:

| Validation result | v3 | Previous v2 |
| --- | ---: | ---: |
| Corbiere Muscardinus detected | 278 / 289 (96.2%) | 109 / 289 (37.7%) |
| Corbiere Muscardinus missed | 11 | 180 |
| Muscardinus false positives on other examples | 0 / 466 | 0 / 466 |

These are validation results, not an independent final test: validation loss
selected the epoch. The Corbiere comparison is on newly supplied recordings;
the older non-Muscardinus examples may have appeared in v2 training.

The model is `custom_models/muscardin-multiclass-v3.tflite`. The existing
application discovers custom models in that directory. Select v3 explicitly;
the older models remain available.
