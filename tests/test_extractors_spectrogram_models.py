"""Tests for the models trained on log-mel spectrograms: ``cnn``, ``siamese_mel``, ``triplet_mel``.

No audio is decoded: the toy spectrograms are written straight into the log-mel
cache the extractors read, so the whole path runs for real (scan and band
statistics, training with early stopping, checkpoints, summary and inference
over non-overlapping crops). The toy corpus has 4 genres x (16 training tracks
by 4 artists, 6 validation and 2 test tracks); a genre lights up its own block
of 8 of the 32 mel bands, so the models can learn it from any crop. At a sample
rate of 1000 Hz with hop 50, a 1.6 s crop is ``1 + 1600 // 50 = 33`` frames and a
100-frame clip holds three of them. One PxK batch of 4 x 16 is the whole
training split, so an epoch is one step. The training corpus
(``vector_siamese.TRAINING_CORPUS``) is pointed at the toy corpus for every
test. Skipped as a whole without the optional deep-learning extra.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from musicsim import paths  # noqa: E402 (after the torch skip)
from musicsim.audio import melspec_cache_dir  # noqa: E402
from musicsim.config import Config, ConfigError, load_config  # noqa: E402
from musicsim.experiments import extract_stage  # noqa: E402
from musicsim.extractors import cnn, vector_siamese  # noqa: E402
from musicsim.extractors.cnn import (  # noqa: E402
    ClassificationTask,
    CnnExtractor,
    SpectrogramScan,
    StandardizedSpectrograms,
    clip_crops,
    embed_clips,
    scan_spectrograms,
)
from musicsim.extractors.metric_learning import (  # noqa: E402
    ContrastiveTask,
    SiameseMelExtractor,
    TripletMelExtractor,
    TripletTask,
)
from musicsim.extractors.vector_siamese import RESOLVED_CONFIG, TRAINING_SUMMARY  # noqa: E402
from musicsim.registry import EXTRACTORS, load_plugins  # noqa: E402
from musicsim.training import train as train_module  # noqa: E402
from musicsim.training.data import MelCropDataset, contrastive_pairs  # noqa: E402
from musicsim.training.losses import (  # noqa: E402
    contrastive_loss,
    cross_entropy_loss,
    triplet_semihard_loss,
)
from musicsim.training.models import CnnBackbone, count_parameters  # noqa: E402
from musicsim.training.train import BEST_CHECKPOINT, CURVE_FILE  # noqa: E402

SEED = 7
DATASET = "toy"

#: The three extractors, by name.
CLASSES = {
    "cnn": CnnExtractor,
    "siamese_mel": SiameseMelExtractor,
    "triplet_mel": TripletMelExtractor,
}

#: Toy corpus: 4 genres; per genre 16 training tracks (4 artists x 4), 6
#: validation tracks and 2 test tracks.
N_GENRES = 4
TRAINING_PER_GENRE = 16
TRACKS_PER_ARTIST = 4
VALIDATION_PER_GENRE = 6
TEST_PER_GENRE = 2
N_TRAINING = N_GENRES * TRAINING_PER_GENRE
N_VALIDATION = N_GENRES * VALIDATION_PER_GENRE
N_ITEMS = N_GENRES * (TRAINING_PER_GENRE + VALIDATION_PER_GENRE + TEST_PER_GENRE)

#: Toy spectrograms: 32 bands x 100 frames; genre g adds GENRE_LEVEL to bands
#: [8g, 8g + 8) over unit normal noise.
N_MELS = 32
N_FRAMES = 100
BANDS_PER_GENRE = N_MELS // N_GENRES
GENRE_LEVEL = 4.0

#: Audio and spectrogram settings of the toy corpus: a 1.6 s crop is 33 frames.
SAMPLE_RATE = 1000
HOP_LENGTH = 50
CROP_SECONDS = 1.6
CROP_FRAMES = 33
DIM = 128

#: The other corpus: 12 clips without genres, the first 6 in its training split.
OTHER_DATASET = "toy_other"
OTHER_IDS = list(range(501, 513))
OTHER_TRAINING = 6

#: Trainable parameters of the backbone, by hand: five 3x3 convolutions without
#: bias (1->32->64->128->256->256), BatchNorm scale and shift of each, and
#: Linear(256->128) with bias.
BACKBONE_PARAMETERS = (
    9 * (1 * 32 + 32 * 64 + 64 * 128 + 128 * 256 + 256 * 256)
    + 2 * (32 + 64 + 128 + 256 + 256)
    + 256 * 128
    + 128
)
#: The classifier adds Linear(128->4) with bias.
CLASSIFIER_PARAMETERS = BACKBONE_PARAMETERS + 128 * N_GENRES + N_GENRES

#: Mean epoch loss each model must reach on its own training tracks.
OVERFIT_LOSS = 1e-2

#: Margins of the overfitting test, wide enough for the first epoch's loss to sit
#: well above OVERFIT_LOSS (the configured ones start too close to it).
OVERFIT_MARGINS = {"siamese_mel": {"margin": 1.0}, "triplet_mel": {"margin": 0.5}}


# --- fixtures and helpers --------------------------------------------------------
@pytest.fixture(autouse=True)
def training_corpus(tmp_path, monkeypatch):
    """The models are trained on the toy corpus, as they are on FMA small for real."""
    path = tmp_path / "toy.yaml"
    path.write_text(f"dataset:\n  directory: {DATASET}\n", encoding="utf-8")
    monkeypatch.setattr(vector_siamese, "TRAINING_CORPUS", path)
    return path


def _config(
    name: str = "cnn",
    *,
    seed: int = SEED,
    dataset: str = DATASET,
    hop_length: int = HOP_LENGTH,
    dim: int = DIM,
    fit_on: str | None = None,
    **training: object,
) -> Config:
    settings: dict[str, object] = {
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "p": N_GENRES,
        "k": TRAINING_PER_GENRE,
        "max_epochs": 2,
        "patience": 10,
    }
    if name != "cnn":
        settings["margin"] = 0.5 if name == "siamese_mel" else 0.1
    settings.update(training)
    data: dict[str, object] = {
        "seed": seed,
        "dataset": {"directory": dataset},
        # clip_* and min_seconds are read only when a clip has to be decoded.
        "audio": {
            "sample_rate": SAMPLE_RATE,
            "clip_seconds": 5.0,
            "clip_samples": 5 * SAMPLE_RATE,
            "min_seconds": 1.0,
        },
        "spectrogram": {"hop_length": hop_length, "n_mels": N_MELS},
        "runtime": {"n_jobs": 1, "progress": False, "cache": True},
        "extractor": {
            "name": name,
            "crop_seconds": CROP_SECONDS,
            "dim": dim,
            "training": settings,
        },
    }
    if fit_on is not None:
        data["embedding"] = {"fit_on": fit_on}
    return Config(data=data)


def _write_spectrogram(config: Config, item_id: int, spectrogram: np.ndarray) -> None:
    dataset = config.require("dataset.directory")
    cache = melspec_cache_dir(dataset, config, create=True)
    np.save(cache / f"{item_id:06d}.npy", np.asarray(spectrogram, dtype=np.float16))


def _toy_index() -> pd.DataFrame:
    rows = []
    item_id = 1
    for genre in range(N_GENRES):
        for split, n_tracks in (
            ("training", TRAINING_PER_GENRE),
            ("validation", VALIDATION_PER_GENRE),
            ("test", TEST_PER_GENRE),
        ):
            for track in range(n_tracks):
                if split == "training":
                    artist = 1000 * genre + track // TRACKS_PER_ARTIST
                else:
                    artist = 100_000 + item_id
                rows.append(
                    {
                        "item_id": item_id,
                        "path": f"unused/{item_id}.mp3",
                        "split": split,
                        "artist_id": artist,
                        "genre_top": f"genre{genre}",
                    }
                )
                item_id += 1
    return pd.DataFrame(rows)


def _genre_spectrogram(genre: int, rng: np.random.Generator) -> np.ndarray:
    spectrogram = rng.normal(size=(N_MELS, N_FRAMES))
    spectrogram[BANDS_PER_GENRE * genre : BANDS_PER_GENRE * (genre + 1)] += GENRE_LEVEL
    return spectrogram


def _write_index(index: pd.DataFrame, *, spectrograms: bool = True) -> pd.DataFrame:
    path = paths.dataset_index(DATASET)
    path.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(path, index=False)
    if spectrograms:
        rng = np.random.default_rng(0)
        config = _config()
        for item_id, genre in zip(index["item_id"], index["genre_top"], strict=True):
            _write_spectrogram(config, int(item_id), _genre_spectrogram(int(genre[-1]), rng))
    return pd.read_csv(path)


@pytest.fixture
def index(isolated_roots) -> pd.DataFrame:
    return _write_index(_toy_index())


def _other_index(*, with_split: bool = True) -> pd.DataFrame:
    index = pd.DataFrame(
        {
            "item_id": OTHER_IDS,
            "path": [f"unused/{item_id}.mp3" for item_id in OTHER_IDS],
            "split": ["training"] * OTHER_TRAINING + ["test"] * (len(OTHER_IDS) - OTHER_TRAINING),
        }
    )
    if not with_split:
        index = index.drop(columns="split")
    path = paths.dataset_index(OTHER_DATASET)
    path.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(path, index=False)
    rng = np.random.default_rng(1)
    config = _config(dataset=OTHER_DATASET)
    for item_id in OTHER_IDS:
        # Shifted and scaled away from the toy corpus, so its own statistics matter.
        _write_spectrogram(config, item_id, 3.0 * rng.normal(size=(N_MELS, N_FRAMES)) - 20.0)
    return pd.read_csv(path)


def _extract(config: Config, index: pd.DataFrame):
    return CLASSES[config.require("extractor.name")](config).extract_all(index, progress=False)


def _summary(extractor) -> dict:
    return json.loads((extractor.checkpoint_dir() / TRAINING_SUMMARY).read_text(encoding="utf-8"))


def _no_training(*args, **kwargs):
    raise AssertionError("the model was trained again")


# --- registration and pipeline ------------------------------------------------------
@pytest.mark.parametrize(("name", "cls"), list(CLASSES.items()))
def test_each_name_is_registered(name: str, cls: type) -> None:
    load_plugins()
    assert EXTRACTORS.get(name) is cls


@pytest.mark.parametrize("name", list(CLASSES))
def test_extract_stage_caches_one_unit_vector_per_item(index, name: str) -> None:
    result = extract_stage(_config(name))

    X = np.load(result.cache_dir / "features.npy")
    ids = np.load(result.cache_dir / "ids.npy")
    assert X.shape == (N_ITEMS, DIM)
    assert X.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-6)
    assert ids.tolist() == index["item_id"].tolist()
    assert result.n_failed == 0


def test_extract_one_refuses_to_embed_a_single_item() -> None:
    with pytest.raises(NotImplementedError, match="extract_all"):
        CnnExtractor(_config()).extract_one(1, "unused.mp3")


def test_dim_must_be_the_backbone_output(index) -> None:
    with pytest.raises(ConfigError, match="must be the backbone's output size 128, got 64"):
        _extract(_config(dim=64), index)


# --- training ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(CLASSES))
def test_overfits_the_training_tracks(index, name: str) -> None:
    config = _config(name, max_epochs=60, patience=60, **OVERFIT_MARGINS.get(name, {}))
    _extract(config, index)

    curve = pd.read_csv(CLASSES[name](config).checkpoint_dir() / CURVE_FILE)
    assert len(curve) == 60
    # Starts well above the target, so reaching it is learning, not luck.
    assert curve["train_loss"].iloc[0] > 5 * OVERFIT_LOSS
    assert curve["train_loss"].iloc[-1] < OVERFIT_LOSS


@pytest.mark.parametrize(
    ("name", "n_parameters"),
    [
        ("cnn", CLASSIFIER_PARAMETERS),
        ("siamese_mel", BACKBONE_PARAMETERS),
        ("triplet_mel", BACKBONE_PARAMETERS),
    ],
)
def test_summary_and_resolved_config_sit_next_to_the_checkpoint(
    index, name: str, n_parameters: int
) -> None:
    config = _config(name)
    _extract(config, index)
    extractor = CLASSES[name](config)
    summary = _summary(extractor)
    curve = pd.read_csv(extractor.checkpoint_dir() / CURVE_FILE)

    assert summary["n_parameters"] == n_parameters
    assert summary["epochs"] == 2
    assert summary["stopped_early"] is False
    assert summary["best_recall_at_10"] == curve["val_recall_at_10"].max()
    assert summary["best_epoch"] == curve["val_recall_at_10"].idxmax() + 1
    assert summary["n_training_items"] == N_TRAINING
    assert summary["n_validation_items"] == N_VALIDATION
    assert summary["crop_frames"] == CROP_FRAMES
    assert summary["spectrograms"] == melspec_cache_dir(DATASET, config).name
    assert set(summary) >= {"validation_effective_rank", "validation_mean_cosine", "collapsed"}
    resolved = (extractor.checkpoint_dir() / RESOLVED_CONFIG).read_text(encoding="utf-8")
    assert resolved == config.to_yaml()


def test_a_trained_model_is_loaded_not_retrained(index, monkeypatch) -> None:
    config = _config("siamese_mel")
    first, _, _ = _extract(config, index)

    monkeypatch.setattr(train_module, "train", _no_training)
    second, _, _ = _extract(config, index)
    np.testing.assert_array_equal(second, first)


def test_an_interrupted_run_is_resumed(index, monkeypatch) -> None:
    config = _config("triplet_mel")
    first, _, _ = _extract(config, index)
    extractor = TripletMelExtractor(config)
    best_epoch = _summary(extractor)["best_epoch"]
    (extractor.checkpoint_dir() / TRAINING_SUMMARY).unlink()

    calls: list[bool] = []
    real_train = train_module.train

    def recording_train(*args, resume: bool, **kwargs):
        calls.append(resume)
        return real_train(*args, resume=resume, **kwargs)

    monkeypatch.setattr(train_module, "train", recording_train)
    second, _, _ = _extract(config, index)

    assert calls == [True]
    np.testing.assert_allclose(second, first, rtol=0, atol=1e-6)
    assert _summary(extractor)["best_epoch"] == best_epoch


def test_checkpoint_directory_follows_section_seed_and_spectrograms() -> None:
    reference = SiameseMelExtractor(_config("siamese_mel")).checkpoint_dir()

    assert reference.parent == paths.checkpoints_dir("x").parent
    assert re.fullmatch(r"siamese_mel-[0-9a-f]{8}", reference.name)
    assert SiameseMelExtractor(_config("siamese_mel")).checkpoint_dir() == reference
    assert SiameseMelExtractor(_config("siamese_mel", seed=SEED + 1)).checkpoint_dir() != reference
    assert SiameseMelExtractor(_config("siamese_mel", margin=0.25)).checkpoint_dir() != reference
    changed_spectrograms = _config("siamese_mel", hop_length=HOP_LENGTH + 1)
    assert SiameseMelExtractor(changed_spectrograms).checkpoint_dir() != reference


def test_crop_frames_follow_rate_hop_and_seconds() -> None:
    assert CnnExtractor(_config()).crop_frames() == CROP_FRAMES
    # 1 + 1600 // 40 = 41
    assert CnnExtractor(_config(hop_length=40)).crop_frames() == 41


# --- index errors ---------------------------------------------------------------------
def test_needs_validation_items(isolated_roots) -> None:
    toy = _toy_index()
    toy.loc[toy["split"] == "validation", "split"] = "test"
    index = _write_index(toy)

    with pytest.raises(ValueError, match="no 'validation' item"):
        _extract(_config(), index)


def test_needs_training_items(isolated_roots) -> None:
    toy = _toy_index()
    toy.loc[toy["split"] == "training", "split"] = "test"
    index = _write_index(toy)

    with pytest.raises(ValueError, match="no fit item"):
        _extract(_config(), index)


def test_needs_the_artist_column(isolated_roots) -> None:
    index = _write_index(_toy_index().drop(columns="artist_id"))

    with pytest.raises(ValueError, match=r"missing \['artist_id'\]"):
        _extract(_config(), index)


def test_items_without_a_spectrogram_are_failures(index) -> None:
    missing_id = int(index["item_id"].iloc[-1])
    (melspec_cache_dir(DATASET, _config()) / f"{missing_id:06d}.npy").unlink()

    X, ids, failures = _extract(_config(), index)

    # Not cached, so its (missing) audio is decoded, which fails.
    assert [item_id for item_id, _ in failures] == [missing_id]
    assert failures[0][1].startswith("AudioError: could not decode")
    assert missing_id not in ids
    assert X.shape == (N_ITEMS - 1, DIM)


# --- another corpus ---------------------------------------------------------------------
def test_training_config_is_this_one_on_the_training_corpus() -> None:
    config = _config()
    assert CnnExtractor(config).training_config() is config


def test_training_config_swaps_only_the_dataset_on_another_corpus() -> None:
    config = _config(dataset=OTHER_DATASET)
    training = CnnExtractor(config).training_config().to_dict()

    expected = config.to_dict()
    expected["dataset"] = {"directory": DATASET}
    assert training == expected


def test_the_checkpoint_is_the_same_on_every_corpus() -> None:
    assert (
        CnnExtractor(_config(dataset=OTHER_DATASET)).checkpoint_dir()
        == CnnExtractor(_config()).checkpoint_dir()
    )


def _expected_other(config: Config, fit_rows: np.ndarray) -> np.ndarray:
    """The trained classifier's backbone applied by hand to the other corpus."""
    cache = melspec_cache_dir(OTHER_DATASET, config)
    spectrograms = np.stack(
        [np.load(cache / f"{item_id:06d}.npy").astype(np.float64) for item_id in OTHER_IDS]
    )
    fitted = spectrograms[fit_rows]
    mean = fitted.mean(axis=(0, 2))[:, None]
    std = fitted.std(axis=(0, 2))[:, None]

    model = CnnExtractor(config).build_model(N_GENRES, torch.Generator().manual_seed(0))
    model.load_state_dict(
        torch.load(CnnExtractor(config).checkpoint_dir() / BEST_CHECKPOINT, weights_only=True)
    )
    model.eval()
    expected = []
    for spectrogram in spectrograms:
        standardised = ((spectrogram - mean) / std).astype(np.float32)
        crops = np.stack(
            [standardised[:, c * CROP_FRAMES : (c + 1) * CROP_FRAMES] for c in range(3)]
        )
        with torch.no_grad():
            vector = model.backbone(torch.from_numpy(crops)).numpy().mean(axis=0)
        expected.append(vector / np.linalg.norm(vector))
    return np.stack(expected)


def test_another_corpus_reuses_the_model_trained_on_the_training_corpus(index, monkeypatch) -> None:
    _extract(_config(), index)
    other = _other_index()

    monkeypatch.setattr(train_module, "train", _no_training)
    config = _config(dataset=OTHER_DATASET, fit_on="all")
    X, ids, failures = _extract(config, other)

    assert ids.tolist() == OTHER_IDS
    assert failures == []
    np.testing.assert_allclose(
        X, _expected_other(config, np.ones(len(OTHER_IDS), dtype=bool)), rtol=0, atol=1e-5
    )


def test_another_corpus_trains_the_model_on_the_training_corpus(index, monkeypatch) -> None:
    config = _config(dataset=OTHER_DATASET, fit_on="all")
    _extract(config, _other_index())
    extractor = CnnExtractor(config)

    summary = _summary(extractor)
    assert summary["n_training_items"] == N_TRAINING
    resolved = (extractor.checkpoint_dir() / RESOLVED_CONFIG).read_text(encoding="utf-8")
    assert resolved == extractor.training_config().to_yaml()

    monkeypatch.setattr(train_module, "train", _no_training)
    X, _, _ = _extract(_config(), index)
    assert X.shape == (N_ITEMS, DIM)


def test_another_corpus_is_standardised_on_its_fit_on_split(index) -> None:
    other = _other_index()
    by_all, _, _ = _extract(_config(dataset=OTHER_DATASET, fit_on="all"), other)
    by_training, _, _ = _extract(_config(dataset=OTHER_DATASET), other)

    training_rows = np.arange(len(OTHER_IDS)) < OTHER_TRAINING
    np.testing.assert_allclose(
        by_training, _expected_other(_config(dataset=OTHER_DATASET), training_rows), atol=1e-5
    )
    assert np.abs(by_training - by_all).max() > 1e-3


def test_another_corpus_needs_a_split_column_unless_fitted_on_all(index) -> None:
    other = _other_index(with_split=False)

    with pytest.raises(ValueError, match="no 'split' column"):
        _extract(_config(dataset=OTHER_DATASET, fit_on="training"), other)
    X, _, _ = _extract(_config(dataset=OTHER_DATASET, fit_on="all"), other)
    assert X.shape == (len(OTHER_IDS), DIM)


# --- crops, scan and embedding ------------------------------------------------------------
def test_clip_crops_are_consecutive_and_drop_the_tail() -> None:
    spectrogram = np.arange(14).reshape(2, 7)

    crops = clip_crops(spectrogram, 3)

    assert crops.shape == (2, 2, 3)
    np.testing.assert_array_equal(crops[0], [[0, 1, 2], [7, 8, 9]])
    np.testing.assert_array_equal(crops[1], [[3, 4, 5], [10, 11, 12]])


@pytest.mark.parametrize(
    ("spectrogram", "crop_frames", "message"),
    [
        (np.zeros(7), 3, r"got shape \(7,\)"),
        (np.zeros((2, 7)), 0, "at least 1, got 0"),
        (np.zeros((2, 2)), 3, "2 frames are shorter than one 3-frame crop"),
    ],
)
def test_clip_crops_rejects_bad_input(spectrogram, crop_frames: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        clip_crops(spectrogram, crop_frames)


def _scan_index(isolated_roots, spectrograms: dict[int, np.ndarray]) -> pd.DataFrame:
    config = _config()
    for item_id, spectrogram in spectrograms.items():
        _write_spectrogram(config, item_id, spectrogram)
    ids = [*spectrograms, 99]  # item 99 has no spectrogram and no audio
    return pd.DataFrame({"item_id": ids, "path": [f"unused/{i}.mp3" for i in ids]})


def test_scan_band_statistics_and_summaries_by_hand(isolated_roots) -> None:
    index = _scan_index(
        isolated_roots,
        {
            1: np.array([[1.0, 3.0], [2.0, 2.0]]),
            2: np.array([[2.0], [2.0]]),
            3: np.array([[10.0, 10.0], [4.0, 6.0]]),
        },
    )

    scan = scan_spectrograms(_config(), index, np.array([True, True, False, True]))

    # Fit frames: band 0 holds 1, 3, 2 (mean 2, variance 2/3); band 1 holds
    # 2, 2, 2 (mean 2, constant, so its scale stays one).
    np.testing.assert_allclose(scan.mean, [2.0, 2.0])
    np.testing.assert_allclose(scan.std, [np.sqrt(2 / 3), 1.0])
    assert scan.ids.tolist() == [1, 2, 3]
    assert [item_id for item_id, _ in scan.failures] == [99]
    # Item 3: band means (10, 5) and stds (0, 1), standardised.
    np.testing.assert_allclose(scan.summary[2], [8.0 / np.sqrt(2 / 3), 3.0, 0.0, 1.0], rtol=1e-6)


def test_scan_needs_a_fit_item(isolated_roots) -> None:
    index = _scan_index(isolated_roots, {1: np.ones((2, 3))})

    with pytest.raises(ValueError, match="no fit item"):
        scan_spectrograms(_config(), index, np.array([False, True]))


def test_scan_rejects_a_misaligned_fit_mask(isolated_roots) -> None:
    index = _scan_index(isolated_roots, {1: np.ones((2, 3))})

    with pytest.raises(ValueError, match=r"one entry per index row \(2\), got \(3,\)"):
        scan_spectrograms(_config(), index, np.ones(3, dtype=bool))


def test_scan_rejects_spectrograms_of_different_bands(isolated_roots) -> None:
    index = _scan_index(isolated_roots, {1: np.ones((2, 3)), 2: np.ones((3, 3))})

    with pytest.raises(ValueError, match=r"item 2: .* got shape \(3, 3\)"):
        scan_spectrograms(_config(), index, np.ones(3, dtype=bool))


def test_standardized_spectrograms_use_the_scan_statistics(isolated_roots) -> None:
    config = _config()
    _write_spectrogram(config, 1, np.array([[1.0, 3.0], [4.0, 8.0]]))
    scan = SpectrogramScan(
        ids=np.array([1]),
        paths=np.array(["unused/1.mp3"], dtype=object),
        failures=[],
        mean=np.array([1.0, 2.0]),
        std=np.array([2.0, 4.0]),
        summary=np.zeros((1, 4), dtype=np.float32),
    )

    spectrograms = StandardizedSpectrograms(config, scan)

    assert len(spectrograms) == 1
    np.testing.assert_array_equal(spectrograms(0), [[0.0, 1.0], [0.5, 1.5]])
    assert spectrograms(0).dtype == np.float32


class _FirstCells(torch.nn.Module):
    """The first two frames of the first band of every crop."""

    def forward(self, x):
        return x[:, 0, :2]


def test_embed_clips_averages_each_clip_over_its_own_crops() -> None:
    # Ten clips (more than one forward of ITEMS_PER_FORWARD), item i with
    # S[0, t] = 100 i + t and 7 frames (two 3-frame crops) when even, 10 (three)
    # when odd. Crop c starts at 100 i + 3c, so the mean of n crops starts at
    # 100 i + 3 (n - 1) / 2.
    n_items = 10
    assert n_items > cnn.ITEMS_PER_FORWARD

    def load(position: int) -> np.ndarray:
        n_frames = 7 if position % 2 == 0 else 10
        spectrogram = np.zeros((2, n_frames), dtype=np.float32)
        spectrogram[0] = 100 * position + np.arange(n_frames)
        return spectrogram

    embedded = embed_clips(_FirstCells(), load, np.arange(n_items), 3)

    n_crops = np.where(np.arange(n_items) % 2 == 0, 2, 3)
    start = 100 * np.arange(n_items) + 3 * (n_crops - 1) / 2
    np.testing.assert_allclose(embedded, np.stack([start, start + 1], axis=1))
    assert embedded.dtype == np.float32


# --- the training tasks ----------------------------------------------------------------
def _task(cls: type, isolated_roots, *, n_labels: int = N_TRAINING, **kwargs):
    index = _write_index(_toy_index())
    config = _config()
    rows = np.flatnonzero(index["split"] == "training")
    scan = SpectrogramScan(
        ids=index["item_id"].to_numpy(),
        paths=index["path"].to_numpy(dtype=object),
        failures=[],
        mean=np.zeros(N_MELS),
        std=np.ones(N_MELS),
        summary=np.zeros((len(index), 2 * N_MELS), dtype=np.float32),
    )
    spectrograms = StandardizedSpectrograms(config, scan)
    labels = np.repeat(np.arange(N_GENRES), TRAINING_PER_GENRE)[:n_labels]
    artists = index["artist_id"].to_numpy()[rows][:n_labels]
    task = cls(
        spectrograms,
        rows,
        labels,
        artists,
        np.flatnonzero(index["split"] == "validation"),
        crop_frames=CROP_FRAMES,
        p=N_GENRES,
        k=TRAINING_PER_GENRE,
        backbone=lambda model: model,
        **kwargs,
    )
    return task, spectrograms, rows, labels, artists


def _crops(spectrograms, rows, batch, rng) -> torch.Tensor:
    dataset = MelCropDataset(
        lambda position: spectrograms(int(rows[position])),
        len(rows),
        crop_frames=CROP_FRAMES,
        generator=rng,
    )
    return torch.from_numpy(dataset[batch])


def _backbone() -> torch.nn.Module:
    model = CnnBackbone(generator=torch.Generator().manual_seed(0))
    model.eval()
    return model


def test_contrastive_task_loss_is_that_of_its_crops_and_pairs(isolated_roots) -> None:
    task, spectrograms, rows, labels, artists = _task(ContrastiveTask, isolated_roots, margin=0.5)
    batch = next(iter(task.batches(np.random.default_rng(3))))
    model = _backbone()

    loss = task.loss(model, batch, np.random.default_rng(5))

    rng = np.random.default_rng(5)
    embeddings = model(_crops(spectrograms, rows, batch, rng))
    first, second, positive = contrastive_pairs(labels[batch], artists[batch], generator=rng)
    expected = contrastive_loss(embeddings, first, second, positive, margin=0.5)
    assert float(loss) == pytest.approx(float(expected), abs=1e-6)


def test_triplet_task_loss_is_that_of_its_crops(isolated_roots) -> None:
    task, spectrograms, rows, labels, artists = _task(TripletTask, isolated_roots, margin=0.1)
    batch = next(iter(task.batches(np.random.default_rng(3))))
    model = _backbone()

    loss = task.loss(model, batch, np.random.default_rng(5))

    embeddings = model(_crops(spectrograms, rows, batch, np.random.default_rng(5)))
    expected = triplet_semihard_loss(embeddings, labels[batch], artists[batch], margin=0.1)
    assert float(loss) == pytest.approx(float(expected), abs=1e-6)


def test_classification_task_loss_is_the_cross_entropy_of_its_crops(isolated_roots) -> None:
    task, spectrograms, rows, labels, _ = _task(ClassificationTask, isolated_roots)
    batch = next(iter(task.batches(np.random.default_rng(3))))
    model = CnnExtractor(_config()).build_model(N_GENRES, torch.Generator().manual_seed(0))
    model.eval()

    loss = task.loss(model, batch, np.random.default_rng(5))

    logits = model(_crops(spectrograms, rows, batch, np.random.default_rng(5)))
    expected = cross_entropy_loss(logits, torch.from_numpy(labels[batch].astype(np.int64)))
    assert float(loss) == pytest.approx(float(expected), abs=1e-6)


def test_task_draws_one_batch_holding_every_training_item(isolated_roots) -> None:
    task, *_ = _task(ClassificationTask, isolated_roots)

    batches = list(task.batches(np.random.default_rng(1)))

    assert len(batches) == 1
    assert sorted(batches[0].tolist()) == list(range(N_TRAINING))


def test_task_rejects_labels_not_aligned_with_the_items(isolated_roots) -> None:
    with pytest.raises(ValueError, match="aligned with the 64 training items"):
        _task(ClassificationTask, isolated_roots, n_labels=N_TRAINING - 1)


# --- the three configured models -------------------------------------------------------
#: The real configuration files.
CONFIGS = paths.REPO_ROOT / "configs"


def _experiment(tmp_path, extractor: str) -> Config:
    """``base`` + FMA small + ``configs/extractors/<extractor>.yaml``, as an experiment would."""
    path = tmp_path / f"{extractor}_experiment.yaml"
    defaults = [
        CONFIGS / "base.yaml",
        CONFIGS / "datasets" / "fma_small.yaml",
        CONFIGS / "extractors" / f"{extractor}.yaml",
    ]
    lines = ["defaults:", *(f"  - {default.as_posix()}" for default in defaults)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_config(path)


def test_the_three_models_share_everything_but_the_loss(tmp_path) -> None:
    sections = {name: _experiment(tmp_path, name).to_dict()["extractor"] for name in CLASSES}

    assert sections["siamese_mel"]["training"]["margin"] == 0.5
    assert sections["triplet_mel"]["training"]["margin"] == 0.1
    assert "margin" not in sections["cnn"]["training"]
    for name, section in sections.items():
        assert section.pop("name") == name
        section["training"].pop("margin", None)
    assert sections["cnn"] == sections["siamese_mel"] == sections["triplet_mel"]


@pytest.mark.parametrize("name", list(CLASSES))
def test_configured_crops_are_three_seconds_of_130_frames(tmp_path, name: str) -> None:
    extractor = CLASSES[name](_experiment(tmp_path, name))

    assert extractor.config.require("extractor.crop_seconds") == 3.0
    assert extractor.crop_frames() == 130
    assert extractor.dim == DIM
    assert re.fullmatch(rf"{name}-[0-9a-f]{{8}}", extractor.checkpoint_dir().name)


def test_configured_classifier_has_the_expected_parameters(tmp_path) -> None:
    model = CnnExtractor(_experiment(tmp_path, "cnn")).build_model(
        8, torch.Generator().manual_seed(0)
    )

    # FMA small has 8 genres: the classifier adds Linear(128 -> 8) to the backbone.
    assert count_parameters(model) == BACKBONE_PARAMETERS + 128 * 8 + 8
