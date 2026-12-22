# Maresono

*Mare + Suono — The Sound of the Sea*

A digital synthesizer for ocean waves that learns from real ocean drum recordings
and generates infinite, non-looping wave audio using spectral resynthesis.

[Open Maresono in your browser](https://bassimatte.github.io/maresono/)

## Features

- **Spectral learning**: Learns the timbre from real recordings (any WAV file)
- **FIR-based synthesis**: Smooth, artifact-free sound (no frame boundaries)
- **Multi-layer envelope**: Slow swells + individual waves for natural rhythm
- **Spectral sweep**: Waves get brighter on approach, darker on recede
- **Receding wash**: Different spectral character for wave decay phase
- **Stereo field**: Subtle spatial movement
- **Micro-texture**: Simulates individual sphere grain contacts
- **Continuous synthesis state**: Wave timing, filter tails, undertow, shore wash,
  and stereo movement persist across web playback chunks
- **Browser player** with animated waves and local WAV export
- **Python CLI** with WAV, FLAC, and OGG export
- **Real-time preview** via sounddevice

## Browser player

GitHub Pages serves `docs/`. Live playback and WAV export use the same
browser synthesis engine and the four learned models. A Web Worker continuously
generates the stereo signal and an AudioWorklet plays it on HTTPS or localhost.
Exports render a new take in a separate worker at 44.1 kHz, stereo, 16-bit PCM.
The 30-, 60-, and 120-minute exports use temporary browser storage to keep
memory use bounded. If a browser limits storage in a private window, use a
regular window for long exports.
The public player downloads static assets and has no Railway dependency.

To run the static player locally and check the browser audio engine:

```bash
python -m http.server 8432 --directory docs
node --test tests/browser-audio.test.mjs
```

Open `http://localhost:8432` for the local player. The Python CLI and the
self-hosted FastAPI GUI are available separately.

## Python usage

```bash
python main.py                              # process all presets
python main.py --list                       # list available presets
python main.py --preset presets/calm.yaml   # single preset
python main.py --name "Storm"              # find preset by name
python main.py --duration 300              # 5 minutes
python main.py --format flac              # export as FLAC
python main.py --preview --name "Calm"    # real-time to speakers
python main.py --gui                      # launch web UI in browser
```

## Install

```bash
pip install -r requirements.txt
```

## Pre-computed Models

Maresono now loads pre-computed spectral models from `models/*.npz` at runtime.
The original WAV reference recordings are only needed during the training step.

To add or refresh models:

```bash
python train.py
python train.py --input ../reference_recordings --output models
```

Workflow:
1. Place a new reference WAV in `../reference_recordings/`
2. Run `python train.py`
3. Run `python build_browser_models.py` to refresh the GitHub Pages manifest and FIR coefficients.
4. Commit the generated `.npz` model and the corresponding assets in `docs/audio/models/`.

The Python engine loads the `.npz` models. The static player uses FIR coefficients
and timing statistics derived from those same models. Set `MARESONO_MODELS_DIR`
to override the model directory for the FastAPI GUI.

## Freesound release render

Render the four current spectral models as reproducible, upload-ready 5-minute
48 kHz/24-bit WAV files without loading an entire long render into memory:

```bash
python render_freesound.py
```

The files, checksums, descriptions and suggested tags are written to
`exports/freesound/maresono-release/`. The release metadata uses the Creative
Commons 0 (CC0) license and the pack name “Ocean and Sea Waves Generative
Soundscapes by MARESONO”.

## How It Works

Maresono uses an analysis-resynthesis approach:
1. Learns the spectral envelope (frequency shape) from a reference recording
2. Pre-computes and saves the learned spectral statistics as a compact `.npz` model
3. Loads the `.npz` model at runtime
4. Generates new audio by shaping noise with FIR filters matched to the learned spectrum
5. Applies multi-layer amplitude modulation for natural wave dynamics
6. Crossfades between quiet/bright/wash spectra based on wave phase

## Proposed software license (under review)

A [draft Bassimat Software License](LICENSE) is proposed for Matteo Bassi's original software code. It would allow free personal and professional use, sharing and modification under the stated conditions, and commercial use of original creative output; commercial redistribution or incorporation of the software into a commercial software product or service would require written permission. This draft is not effective until adopted by the copyright holder. Existing rights and separately licensed components are unaffected.

This proposal does not change rights in source recordings, trained models or separately licensed assets. The release recordings already published under CC0 retain those terms.
