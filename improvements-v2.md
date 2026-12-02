# Planned improvements — v2 (deferred / larger scope)

Backlog items that need more than a code change (new training data, new model
files, retraining) and are deferred out of the main `IMPROVEMENTS.md` sprint.
Key files: `bat_signal.py`, `bat_ident.py` (has importable `main(argv)`),
`bat-signal.spec`, `installation.bat`. Build folder + zip live at
`/root/code/perso/bat-signal-build{,.zip}`.

## 1. Add a new species (rough plan)

*(Moved here from `IMPROVEMENTS.md` item 6 on 2026-07-17 — deferred: needs a
decision on target species/region and, for Case B, training audio.)*

How species work today: each regional bat classifier is a `.tflite` with a
fixed output layer sized to its `*_Labels.txt` (e.g.
`checkpoints/bats/v1.0/BattyBirdNET-EU-256kHz_Labels.txt`, lines like
`Barbastella barbastellus_Western barbastelle`). `cfg.LABELS` is read from that
file; predictions are matched positionally against it, and the "Scientific name"
half is what the sorter turns into a folder. So what "add a species" means
depends on the case:

- **Case A — species is already an output of the model but isn't surfacing.**
  No retraining. Confirm the scientific name is present in the active
  `*_Labels.txt`; if the issue is just that it's being filtered, check
  `cfg.SPECIES_LIST` (the `not cfg.SPECIES_LIST or c[0] in cfg.SPECIES_LIST`
  guards in `bat_ident.py`) and the `--threshold`. If it's a
  translation/display gap, add the matching `TRANSLATED_LABELS` entry
  (`config.py`, `TRANSLATED_LABELS_PATH = 'labels/V2.4'`) so the name renders.
  Cheap; mostly a data/config change.

- **Case B — species the model cannot currently predict.** The output layer has
  no neuron for it, so it must be trained in. This is the custom-classifier path
  that already exists but is unused by the packaged app (`--classifier` /
  `set_custom_classifier()` in `bat_ident.py`, which sets `cfg.CUSTOM_CLASSIFIER`
  + `cfg.LABELS_FILE`). Rough steps:
  1. Gather labelled 256 kHz reference calls for the new species (this is the
     real cost — need enough clean recordings).
  2. Fine-tune / retrain a BirdNET-style classifier that includes the new label
     (upstream BattyBirdNET tooling), producing a new `<name>.tflite` +
     `<name>_Labels.txt` pair.
  3. Drop the pair into `checkpoints/bats/…`, wire a `--classifier`/location
     option (or extend the existing region branches) to select it, and add its
     `TRANSLATED_LABELS`.
  4. Add the `.tflite`/`_Labels.txt` to the PyInstaller spec's bundled data so
     the frozen build ships them, then sync build folder + zip per CLAUDE.md.
  5. Verify end-to-end: a known recording of the new species sorts into its own
     `<Scientific_name>/` folder.

- **Decision needed before coding:** which species, which region model, and
  whether we have training audio (Case B) or it's already a model output
  (Case A). Fill this in when the target is chosen.
