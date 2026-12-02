"""Train the merged collection, holding out Corbiere and 20% of other classes.

Run from the repository root with .venv/bin/python. Uses existing BirdNET
embeddings and classifier export, but keeps validation out of classifier.fit.
Other-class validation groups identical file contents; independent recording
sessions are not available for those classes. The external test set is unused.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import tensorflow as tf
import audio
import config as cfg
import model

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'custom_models/muscardin-multiclass-v3_run'
OUTPUT = ROOT / 'custom_models/muscardin-multiclass-v3.tflite'
MUSCARDIN = 'Muscardinus avellanarius_Muscardin'


def embedding(path, digest):
    cache = RUN / 'embedding_cache'
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / (digest + '.npy')
    if target.exists():
        return np.load(target)
    sig, rate = audio.openAudioFile(str(path), sample_rate=cfg.SAMPLE_RATE)
    sig = audio.cropCenter(sig, rate, cfg.SIG_LENGTH)
    result = model.embeddings([sig])[0]
    np.save(target, result)
    return result


def precache(new_only=False):
    files = sorted((ROOT / 'training_data').glob('*/*.wav'))
    if new_only:
        files = sorted((ROOT / 'generated_muscardin_compilation/clips' / MUSCARDIN).glob('*.wav'))
    for count, p in enumerate(files, 1):
        embedding(p, hashlib.sha256(p.read_bytes()).hexdigest())
        if count % 100 == 0:
            print(f'Cached {count} files', flush=True)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Refusing to overwrite {OUTPUT}')
    RUN.mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(cfg.RANDOM_SEED)
    labels = sorted(p.name for p in (ROOT / 'training_data').iterdir() if p.is_dir())
    # Enforce the same class mapping as the previous multiclass model.
    assert labels == (ROOT / 'custom_models/muscardin-multiclass-v2_Labels.txt').read_text().splitlines()
    origins = {}
    for manifest in ['generated_muscardin_data/manifest.csv', 'generated_muscardin_compilation/manifest.csv']:
        for row in csv.DictReader((ROOT / manifest).open()):
            name = Path(row['output_file']).name
            assert name not in origins
            origins[name] = row['relative_source']

    records, features, targets, duplicates = [], [], [], []
    owners = {}
    for p in (ROOT / 'training_data').glob('*/*.wav'):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        owners.setdefault(digest, set()).add(p.parent.name)
    conflicts = {digest for digest, classes in owners.items() if len(classes) > 1}
    for label_index, label in enumerate(labels):
        files = sorted(p for p in (ROOT / 'training_data' / label).iterdir()
                       if p.is_file() and not p.name.startswith('.')
                       and p.suffix.lower().lstrip('.') in cfg.ALLOWED_FILETYPES)
        hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        unique_hashes = sorted(set(hashes.values()))
        val_hashes = set(unique_hashes[:max(1, round(len(unique_hashes) * .2))])
        seen = {}
        for p in files:
            if hashes[p] in conflicts:
                duplicates.append(dict(file=str(p.relative_to(ROOT)),
                                       reason='identical audio assigned conflicting class labels'))
                continue
            if hashes[p] in seen:
                duplicates.append(dict(file=str(p.relative_to(ROOT)), duplicate_of=seen[hashes[p]]))
                continue
            seen[hashes[p]] = str(p.relative_to(ROOT))
            source = origins[p.name] if label == MUSCARDIN else str(p.relative_to(ROOT))
            validation = ('Corbiere2025/' in source) if label == MUSCARDIN else hashes[p] in val_hashes
            features.append(embedding(p, hashes[p]))
            target = np.zeros(len(labels), dtype=np.float32)
            if label != 'insect':
                target[label_index] = 1
            targets.append(target)
            records.append(dict(file=str(p.relative_to(ROOT)), source=source, label=label,
                                sha256=hashes[p], split='validation' if validation else 'train'))
            if len(records) % 100 == 0:
                print(f'Embedded {len(records)} files', flush=True)
    x, y = np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32)
    (RUN / 'excluded_existing_duplicates.json').write_text(json.dumps(duplicates, indent=2))
    val = np.array([r['split'] == 'validation' for r in records])
    assert not ({r['sha256'] for r in records if r['split'] == 'train'} &
                {r['sha256'] for r in records if r['split'] == 'validation'})
    assert sum(r['label'] == MUSCARDIN and r['split'] == 'validation' for r in records) == 289
    with (RUN / 'split.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    np.savez_compressed(RUN / 'embeddings.npz', x=x, y=y, validation=val)
    print(f'Fitting {sum(~val)} samples; validating {sum(val)}; {len(labels)} labels', flush=True)
    classifier = model.buildLinearClassifier(len(labels), x.shape[1], 0)
    classifier.compile(
        optimizer=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(.01, 100 * sum(~val) / 32)),
        loss='binary_crossentropy', metrics=[tf.keras.metrics.Precision(top_k=1, name='prec')])
    history = classifier.fit(x[~val], y[~val], validation_data=(x[val], y[val]),
                             epochs=100, batch_size=32, verbose=2,
                             callbacks=[tf.keras.callbacks.EarlyStopping(
                                 monitor='val_loss', patience=5, restore_best_weights=True)])
    probabilities = classifier.predict(x[val], verbose=0)
    m = labels.index(MUSCARDIN)
    positive, predicted = y[val, m] == 1, probabilities[:, m] >= .5
    previous = tf.lite.Interpreter(model_path=str(ROOT / 'custom_models/muscardin-multiclass-v2.tflite'))
    previous.allocate_tensors()
    old_scores = []
    for feature in x[val]:
        previous.set_tensor(previous.get_input_details()[0]['index'], feature[None, :])
        previous.invoke()
        logits = previous.get_tensor(previous.get_output_details()[0]['index'])[0]
        old_scores.append(float(1 / (1 + np.exp(-np.clip(logits[m], -80, 80)))))
    old_predicted = np.asarray(old_scores) >= .5
    metrics = dict(train_samples=int(sum(~val)), validation_samples=int(sum(val)),
                   labels=labels, sample_rate=cfg.SAMPLE_RATE, window_seconds=cfg.SIG_LENGTH,
                   epochs_completed=len(history.history['loss']),
                   best_epoch=int(np.argmin(history.history['val_loss']) + 1),
                   muscardin_threshold=.5,
                   muscardin_true_positive=int(sum(positive & predicted)),
                   muscardin_false_negative=int(sum(positive & ~predicted)),
                   muscardin_false_positive=int(sum(~positive & predicted)),
                   muscardin_true_negative=int(sum(~positive & ~predicted)),
                   previous_v2_on_same_validation=dict(
                       true_positive=int(sum(positive & old_predicted)),
                       false_negative=int(sum(positive & ~old_predicted)),
                       false_positive=int(sum(~positive & old_predicted)),
                       true_negative=int(sum(~positive & ~old_predicted)),
                       note='Old bat validation files may have been used to train v2; Corbiere is new.'),
                   time_expansion_factor=10,
                   limitations=['31 archive files lack explicit time-expansion metadata.',
                                'Crop positions are automatic; species labels supplied by user.',
                                'Other-class validation is by file hash, not recording session.',
                                'External 41-file test set is unused.'])
    model.saveLinearClassifier(classifier, str(OUTPUT), labels)
    interpreter = tf.lite.Interpreter(model_path=str(OUTPUT))
    interpreter.allocate_tensors()
    interpreter.set_tensor(interpreter.get_input_details()[0]['index'], x[val][:1])
    interpreter.invoke()
    logits = interpreter.get_tensor(interpreter.get_output_details()[0]['index'])
    np.testing.assert_allclose(1 / (1 + np.exp(-logits)), probabilities[:1], atol=1e-5)
    metrics['export_smoke_test'] = 'passed'
    (RUN / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    (RUN / 'history.json').write_text(json.dumps(history.history, indent=2))
    with (RUN / 'validation_predictions.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['file', 'label', 'muscardin_score_v3', 'muscardin_score_v2', 'top_class_v3'])
        for record, score, old_score in zip([r for r in records if r['split'] == 'validation'], probabilities, old_scores):
            writer.writerow([record['file'], record['label'], float(score[m]), old_score, labels[int(np.argmax(score))]])
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    if '--precache-new' in sys.argv:
        precache(new_only=True)
    elif '--precache' in sys.argv:
        precache()
    else:
        main()
