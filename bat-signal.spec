# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for Bat-Signal, the bat-call sorter (one-folder Windows build).
#
# Build on Windows:  pyinstaller bat-signal.spec
# Output:            bat-signal\bat-signal.exe  (+ bundled files)
#                    (build_windows.bat passes --distpath . so there is no dist\ wrapper)
#
# Notes:
#  - contents_directory='.' keeps bundled data next to the .exe, matching the
#    code's os.path.dirname(sys.argv[0]) assumption for locating checkpoints/.
#  - tensorflow and librosa are imported lazily (inside functions / try-except)
#    in model.py and audio.py, so PyInstaller's static analysis misses them;
#    collect_all pulls in their modules, binaries, and data files explicitly.

import os
from PyInstaller.utils.hooks import collect_all

datas = [
    ('eBird_taxonomy_codes_2021E.json', '.'),
    ('checkpoints', 'checkpoints'),
    ('custom_models', 'custom_models'),
    ('labels', 'labels'),
]
# Bundle success.gif next to the .exe if the user has provided one.
if os.path.exists('success.gif'):
    datas.append(('success.gif', '.'))

# Ship a ready-made put-your-files-here\bat-samples\ folder (with a short
# instructions file) so users don't have to create the input folder by hand.
_readme = 'put-your-files-here/bat-samples/READ_ME_put_audio_here.txt'
if os.path.exists(_readme):
    datas.append((_readme, 'put-your-files-here/bat-samples'))
binaries = []
hiddenimports = [
    # Lazily-imported project deps that static analysis may not follow.
    'soundfile', 'audioread', 'resampy',
    'scipy', 'scipy.special',
    # Pillow powers the success.gif popup; ImageTk pulls _tkinter_finder, which
    # PyInstaller misses because PIL is imported lazily inside _animate_gif.
    'PIL', 'PIL.Image', 'PIL.ImageTk', 'PIL._tkinter_finder',
]

# Heavy libraries with deferred imports: bundle everything they need.
# collect_all() already pulls tensorflow's submodules, binaries and data, so a
# separate collect_submodules('tensorflow') is redundant (and would force-pull
# tensorboard etc.). tensorboard is excluded below.
for pkg in ('tensorflow', 'librosa', 'numba', 'llvmlite'):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h


a = Analysis(
    ['bat_signal.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=['extra-hooks'],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['gradio', 'matplotlib', 'tensorboard'],  # not used by the sorter; keep the bundle smaller
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    noarchive=False,
)

# --- Post-Analysis data trimming (inference-only build) -------------------
# collect_all('tensorflow') and the checkpoints/ tree drag in a lot of pure
# build-time cruft and unused model weights. None of the following are touched
# by tflite inference, so dropping them from the bundle is safe and shaves off
# well over 100 MB. Source files on disk are untouched; we only filter the list
# of things PyInstaller copies into the output folder.
def _drop_from_datas(datas, predicate):
    kept = [entry for entry in datas if not predicate(entry[0])]
    removed = len(datas) - len(kept)
    print(f"[spec] trimmed {removed} data ent(ies) from the bundle")
    return kept

def _is_cruft(dest):
    d = dest.replace('\\', '/')
    # TensorFlow C++ headers and any test fixtures are never used at runtime.
    if '/include/' in d and d.startswith('tensorflow'):
        return True
    if '/testdata/' in d or '/test_data/' in d:
        return True
    # Unused model weights: config loads only *_Model_FP32.tflite (main net)
    # and *_MData_Model_FP16.tflite (metadata net). Drop the protobuf
    # saved_model/ dir and the INT8 / plain FP16 variants of the main net.
    if d.startswith('checkpoints/'):
        if '/BirdNET_GLOBAL_6K_V2.4_Model/' in d:      # protobuf saved_model dir
            return True
        # Main-net variants only. Match the exact filename so the metadata net
        # (..._MData_Model_FP16.tflite, still loaded by config) is NOT dropped.
        if d.endswith('_V2.4_Model_INT8.tflite'):
            return True
        if d.endswith('_V2.4_Model_FP16.tflite'):
            return True
    return False

a.datas = _drop_from_datas(a.datas, _is_cruft)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='bat-signal',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,          # UPX often corrupts TensorFlow DLLs; leave off.
    console=False,      # windowed: no cmd window pops up alongside the GUI.
                        # bat_signal._ensure_stdio() guards the now-None stdout
                        # so print() (incl. in the analysis workers) never crashes.
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    contents_directory='.',
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='bat-signal',
)
