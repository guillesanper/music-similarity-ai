"""Classical acoustic descriptors: MFCC, chroma, contrast, spectral shape, tonnetz, tempo.

The descriptor set of Tzanetakis and Cook (``Tzanetakis2002``), pooled as mean
and standard deviation over frames into a fixed 141-dimensional vector whose
column order is :data:`FEATURE_NAMES`. It is the hand-crafted input of the
classical classifiers and of the siamese network trained on descriptors.

Decisions and why:

* **The MFCC block is the** ``mfcc`` **extractor itself.** The first 80 columns
  are computed by delegating to :class:`~musicsim.extractors.mfcc.MfccExtractor`
  with this extractor's own configuration, so they come from the same cached
  log-mel spectrogram and are bit-for-bit the ``mfcc`` vector rather than a
  second implementation that could drift from it. The cost is that, on a
  log-mel cache miss (or with ``runtime.cache: false``), the clip is decoded
  twice: once for the log-mel and once for the waveform the other descriptors
  need. On FMA the log-mel cache already exists, so in practice it is decoded
  once. Because :data:`FEATURE_NAMES` fixes the width, the configuration may
  not change the number of coefficients: :class:`AcousticExtractor` checks it.
* **One STFT for every spectral descriptor.** Chroma, spectral contrast,
  centroid, bandwidth and rolloff are all computed from the same STFT, with
  the ``n_fft`` and ``hop_length`` of the ``spectrogram`` section, so every
  frame-level descriptor shares the MFCC frame grid. Chroma takes the power
  spectrogram, the others the magnitude, as each librosa function expects.
  Zero-crossing rate and RMS use the same frame length and hop on the
  waveform; RMS from the waveform is the plain amplitude RMS, whereas
  librosa's RMS from a Hann-windowed STFT is scaled down by the window.
* **Tonnetz on the harmonic component.** Percussive energy smears the chroma
  that tonnetz is projected from, so it is computed on
  :func:`librosa.effects.harmonic` of the clip, as librosa's own documentation
  does (own choice; ``Tzanetakis2002`` predates tonnetz).
* **Tempo from** :func:`librosa.feature.tempo`. librosa 1.0 removed
  ``librosa.beat.tempo``; this is the same estimator in its new module. It is
  one global value (BPM), not pooled; its scale differs from the other columns,
  which the embedding stage's standardisation (fitted on training) takes care
  of.
* **No cache of its own.** Only the shared log-mel cache is used, and it
  already honours ``runtime.cache``; with ``cache: false`` nothing is read from
  or written to disk.
"""

from __future__ import annotations

import librosa
import numpy as np

from musicsim import audio
from musicsim.config import Config, ConfigError
from musicsim.extractors.base import Extractor
from musicsim.extractors.mfcc import MfccExtractor
from musicsim.registry import register_extractor

__all__ = ["FEATURE_NAMES", "AcousticExtractor"]

#: MFCCs kept after dropping c0; fixed because FEATURE_NAMES fixes the width.
N_MFCC = 20
#: librosa's default number of contrast octave bands; it yields N + 1 rows
#: (the bands plus the residual top band).
N_CONTRAST_BANDS = 6
#: Chroma row labels in librosa's order (row 0 is C).
PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
#: Tonnetz row labels in librosa's order.
TONNETZ_AXES = ("fifth_x", "fifth_y", "minor3_x", "minor3_y", "major3_x", "major3_y")
#: Single-row spectral-shape descriptors, in the order they are stacked.
SPECTRAL_SHAPE = ("centroid", "bandwidth", "rolloff", "zcr", "rms")
#: Pooling statistics, in column order within each group.
_STATS = ("mean", "std")


def _pooled_names(group: str, rows: tuple[str, ...]) -> list[str]:
    """``group_mean_<row>`` for every row, then ``group_std_<row>`` for every row."""
    return [f"{group}_{stat}_{row}" for stat in _STATS for row in rows]


def _feature_names() -> tuple[str, ...]:
    mfcc_rows = tuple(f"{i:02d}" for i in range(1, N_MFCC + 1))
    contrast_rows = tuple(f"band{i}" for i in range(N_CONTRAST_BANDS + 1))
    return (
        *_pooled_names("mfcc", mfcc_rows),
        *_pooled_names("mfcc_delta", mfcc_rows),
        *_pooled_names("chroma", PITCH_CLASSES),
        *_pooled_names("contrast", contrast_rows),
        *_pooled_names("spectral", SPECTRAL_SHAPE),
        *_pooled_names("tonnetz", TONNETZ_AXES),
        "tempo",
    )


#: Column names of the 141-dimensional vector, in order.
FEATURE_NAMES: tuple[str, ...] = _feature_names()


def _mean_std(frames: np.ndarray) -> np.ndarray:
    """``(rows, n_frames)`` -> ``(2 * rows,)``: every row's mean, then every row's std."""
    return np.concatenate([frames.mean(axis=1), frames.std(axis=1)])


def _frame_descriptors(y: np.ndarray, *, sr: int, n_fft: int, hop_length: int) -> np.ndarray:
    """Every non-MFCC column of :data:`FEATURE_NAMES` for waveform ``y``, ``(61,)``."""
    magnitude = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    power = magnitude**2

    grid = {"sr": sr, "n_fft": n_fft, "hop_length": hop_length}

    chroma = librosa.feature.chroma_stft(S=power, **grid)
    contrast = librosa.feature.spectral_contrast(S=magnitude, n_bands=N_CONTRAST_BANDS, **grid)
    shape = np.vstack(
        [
            librosa.feature.spectral_centroid(S=magnitude, **grid),
            librosa.feature.spectral_bandwidth(S=magnitude, **grid),
            librosa.feature.spectral_rolloff(S=magnitude, **grid),
            librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop_length),
            librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length),
        ]
    )
    harmonic = librosa.effects.harmonic(y, n_fft=n_fft, hop_length=hop_length)
    tonnetz = librosa.feature.tonnetz(y=harmonic, sr=sr, hop_length=hop_length)
    tempo = librosa.feature.tempo(y=y, sr=sr, hop_length=hop_length)

    return np.concatenate(
        [_mean_std(chroma), _mean_std(contrast), _mean_std(shape), _mean_std(tonnetz), tempo]
    )


@register_extractor("acoustic")
class AcousticExtractor(Extractor):
    """The Tzanetakis-Cook descriptor set, mean/std pooled -> 141 dims."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        n_mfcc = int(config.require("extractor.n_mfcc"))
        drop_c0 = bool(config.get("extractor.drop_c0", True))
        if n_mfcc != N_MFCC or not drop_c0:
            raise ConfigError(
                f"acoustic: extractor.n_mfcc={n_mfcc}, extractor.drop_c0={drop_c0}; "
                f"FEATURE_NAMES fixes n_mfcc={N_MFCC} with drop_c0=true"
            )
        if self.dim != len(FEATURE_NAMES):
            raise ConfigError(
                f"acoustic: extractor.dim={self.dim}, expected {len(FEATURE_NAMES)} "
                "(the length of FEATURE_NAMES)"
            )
        self._mfcc = MfccExtractor(config)

    def extract_one(self, item_id: int, path: str) -> np.ndarray:
        mfcc_block = self._mfcc.extract_one(item_id, path)
        y = audio.load_clip(path, self.config)
        rest = _frame_descriptors(
            y,
            sr=int(self.config.require("audio.sample_rate")),
            n_fft=int(self.config.require("spectrogram.n_fft")),
            hop_length=int(self.config.require("spectrogram.hop_length")),
        )
        return np.concatenate([mfcc_block, rest]).astype(np.float32, copy=False)
