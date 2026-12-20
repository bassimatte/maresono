"""Generate the static player assets from the learned Maresono models."""

import json
from pathlib import Path

import numpy as np
from scipy.signal import butter

from engine.spectral_model import SpectralModel, SpectralSynthesizer

ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 44_100
FIR_TAPS = 2047


def build_models(source=ROOT / "models", destination=ROOT / "docs/audio/models"):
    destination.mkdir(parents=True, exist_ok=True)
    records = {}
    for path in sorted(source.glob("*.npz"), key=lambda path: path.name.lower()):
        model = SpectralModel.load(path)
        synth = SpectralSynthesizer(model)
        filters = []
        for name in ("quiet_spectrum", "bright_spectrum"):
            spectrum = model.spectral_flux.get(name)
            if spectrum is None:
                spectrum = model.avg_spectrum
            filters.append(synth._build_fir(spectrum, SAMPLE_RATE, FIR_TAPS))
        filters.append(synth._build_wash_fir(SAMPLE_RATE, FIR_TAPS))

        asset = path.with_suffix(".f32").name
        np.concatenate(filters).astype("<f4").tofile(destination / asset)
        records[path.name] = {
            "file": asset,
            "periodScale": synth._model_period_scale(),
            **{name: model.amp_stats[name] for name in ("min", "max", "mean", "std")},
        }

    if not records:
        raise ValueError(f"No spectral models found in {source}")

    bands = {
        "rumble": butter(3, [max(20, SAMPLE_RATE / 2000), 80], fs=SAMPLE_RATE,
                         btype="bandpass", output="sos"),
        "shore": butter(3, [800, 8000], fs=SAMPLE_RATE, btype="bandpass", output="sos"),
        "grain": butter(2, [5, 20], fs=SAMPLE_RATE, btype="bandpass", output="sos"),
    }
    manifest = {
        "sampleRate": SAMPLE_RATE,
        "firTaps": FIR_TAPS,
        "bands": {name: coeffs.tolist() for name, coeffs in bands.items()},
        "models": records,
    }
    (destination / "index.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    build_models()
