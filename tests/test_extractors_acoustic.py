"""Tests for the `acoustic` extractor: layout, known values on a sine, and the
MFCC block being exactly the `mfcc` extractor's vector.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from musicsim.config import Config, ConfigError
from musicsim.extractors.acoustic import FEATURE_NAMES, AcousticExtractor
from musicsim.extractors.mfcc import MfccExtractor

#: base.yaml's rate and frame settings; spectral contrast's default octave
#: bands need a Nyquist above 6400 Hz, which rules out the toy rates of the
#: MFCC tests.
_SR = 22050
#: Long enough for chroma_cqt's lowest octave (n_fft 1024 after 6 halvings).
_SECONDS = 4.0
_SINE_HZ = 440.0
_AMPLITUDE = 0.5


def _config(**extractor_overrides: object) -> Config:
    extractor: dict = {
        "name": "acoustic",
        "n_mfcc": 20,
        "drop_c0": True,
        "delta_width": 9,
        "dim": 141,
    }
    extractor.update(extractor_overrides)
    return Config(
        data={
            "dataset": {"directory": "toy"},
            "audio": {
                "sample_rate": _SR,
                "clip_seconds": _SECONDS,
                "clip_samples": int(_SR * _SECONDS),
                "min_seconds": 0.1,
                "mono": True,
            },
            "spectrogram": {
                "n_fft": 2048,
                "hop_length": 512,
                "n_mels": 128,
                "fmin": 0,
                "fmax": _SR / 2,
            },
            "extractor": extractor,
            "runtime": {"cache": False},
        }
    )


def _write(path: Path, y: np.ndarray) -> Path:
    sf.write(str(path), y.astype(np.float32), _SR)
    return path


@pytest.fixture
def sine_path(tmp_path: Path) -> Path:
    t = np.arange(int(_SR * _SECONDS)) / _SR
    return _write(tmp_path / "sine.wav", _AMPLITUDE * np.sin(2 * np.pi * _SINE_HZ * t))


@pytest.fixture
def noise_path(tmp_path: Path, rng: np.random.Generator) -> Path:
    return _write(tmp_path / "noise.wav", 0.1 * rng.standard_normal(int(_SR * _SECONDS)))


def test_feature_names_have_the_documented_layout() -> None:
    assert len(FEATURE_NAMES) == 141
    assert len(set(FEATURE_NAMES)) == 141
    assert FEATURE_NAMES[0] == "mfcc_mean_01"
    assert FEATURE_NAMES[79] == "mfcc_delta_std_20"
    assert FEATURE_NAMES[80] == "chroma_mean_C"
    assert FEATURE_NAMES[104] == "contrast_mean_band0"
    assert FEATURE_NAMES[118] == "spectral_mean_centroid"
    assert FEATURE_NAMES[128] == "tonnetz_mean_fifth_x"
    assert FEATURE_NAMES[-1] == "tempo"


def test_noise_gives_a_finite_vector_of_dim_141(
    noise_path: Path, isolated_roots: dict[str, Path]
) -> None:
    vector = AcousticExtractor(_config()).extract_one(1, str(noise_path))
    assert vector.shape == (141,)
    assert vector.dtype == np.float32
    assert np.isfinite(vector).all()


def test_sine_values_land_in_their_named_columns(
    sine_path: Path, isolated_roots: dict[str, Path]
) -> None:
    """A 440 Hz sine: chroma peaks at A, centroid near 440 Hz, ZCR near
    2 * 440 / sr crossings per sample and RMS near A / sqrt(2). The tolerances
    absorb window leakage and the two zero-padded edge frames.
    """
    vector = AcousticExtractor(_config()).extract_one(1, str(sine_path))
    value = dict(zip(FEATURE_NAMES, vector.tolist(), strict=True))

    chroma_means = [
        value[f"chroma_mean_{p}"]
        for p in ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    ]
    assert int(np.argmax(chroma_means)) == 9  # A
    assert value["chroma_mean_A"] == pytest.approx(1.0)
    assert value["spectral_mean_centroid"] == pytest.approx(_SINE_HZ, rel=0.05)
    assert value["spectral_mean_zcr"] == pytest.approx(2 * _SINE_HZ / _SR, rel=0.05)
    assert value["spectral_mean_rms"] == pytest.approx(_AMPLITUDE / np.sqrt(2), rel=0.05)


def test_mfcc_block_is_exactly_the_mfcc_extractor_vector(
    noise_path: Path, isolated_roots: dict[str, Path]
) -> None:
    config = _config()
    acoustic_vector = AcousticExtractor(config).extract_one(1, str(noise_path))
    mfcc_vector = MfccExtractor(config).extract_one(1, str(noise_path))
    assert np.array_equal(acoustic_vector[:80], mfcc_vector)


def test_extraction_is_deterministic(noise_path: Path, isolated_roots: dict[str, Path]) -> None:
    extractor = AcousticExtractor(_config())
    first = extractor.extract_one(1, str(noise_path))
    second = extractor.extract_one(1, str(noise_path))
    assert np.array_equal(first, second)


def test_cache_disabled_writes_nothing(noise_path: Path, isolated_roots: dict[str, Path]) -> None:
    AcousticExtractor(_config()).extract_one(1, str(noise_path))
    assert list(isolated_roots["output"].rglob("*")) == []
    assert list(isolated_roots["data"].rglob("*")) == []


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"dim": 140}, "extractor.dim=140, expected 141"),
        ({"n_mfcc": 13}, "extractor.n_mfcc=13"),
        ({"drop_c0": False}, "extractor.drop_c0=False"),
    ],
)
def test_config_that_breaks_the_column_layout_is_rejected(
    overrides: dict[str, object], match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        AcousticExtractor(_config(**overrides))
