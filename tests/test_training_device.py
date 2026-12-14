"""Tests for ``runtime.training_device``, the device the trainable extractors use.

The setting is an execution choice, so it must not reach any checkpoint hash: the
six trainable extractors, built from their real configuration files, keep the
same checkpoint directory whatever it says. On the CPU, naming it changes
nothing in what a training run writes or returns; asking for CUDA without CUDA
is a clear error. The ``gpu`` test trains a small head on CUDA, resumes it and
reads its checkpoint back on the CPU; it is skipped where torch sees no GPU.

The toy run is the one of ``tests/test_extractors_vector_siamese.py``: a
``random`` input of 16 numbers per item, 4 genres of 16 training tracks (4 per
artist), 6 validation and 2 test tracks each, one PxK batch per epoch.
Skipped as a whole without the optional deep-learning extra.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from musicsim import paths  # noqa: E402 (after the torch skip)
from musicsim.config import Config, ConfigError, load_config  # noqa: E402
from musicsim.extractors import human_siamese, vector_siamese  # noqa: E402
from musicsim.extractors.vector_siamese import (  # noqa: E402
    TRAINING_SUMMARY,
    VectorSiameseExtractor,
    module_device,
    training_device,
)
from musicsim.registry import EXTRACTORS, load_plugins  # noqa: E402
from musicsim.training.models import MlpHead  # noqa: E402
from musicsim.training.train import BEST_CHECKPOINT, LAST_CHECKPOINT  # noqa: E402

CONFIGS = paths.REPO_ROOT / "configs"

#: The trainable extractors trained on FMA small, by their configuration file.
FMA_TRAINED = ("siamese_emb", "siamese_desc", "cnn", "siamese_mel", "triplet_mel")

#: Values of ``runtime.training_device`` that must leave every hash alone; none
#: is resolved by computing a checkpoint directory, so CUDA ones work anywhere.
DEVICE_VALUES = ("cpu", "auto", "cuda", "cuda:1")

SEED = 7
DATASET = "toy"
N_GENRES = 4
TRAINING_PER_GENRE = 16
TRACKS_PER_ARTIST = 4
VALIDATION_PER_GENRE = 6
TEST_PER_GENRE = 2
N_ITEMS = N_GENRES * (TRAINING_PER_GENRE + VALIDATION_PER_GENRE + TEST_PER_GENRE)
D_IN = 16
HIDDEN = 32
DIM = 8

#: Largest difference allowed between a CUDA projection and a CPU one of the
#: same weights; the two do not agree bit for bit.
CROSS_DEVICE_ATOL = 1e-5


# --- helpers ---------------------------------------------------------------------
def _with_device(config: Config, value: str | None) -> Config:
    """``config`` with ``runtime.training_device`` set to ``value`` (absent for ``None``)."""
    data = config.to_dict()
    runtime = data.setdefault("runtime", {})
    runtime.pop("training_device", None)
    if value is not None:
        runtime["training_device"] = value
    return Config(data=data, source=config.source)


def _experiment(tmp_path, dataset: str, extractor: str) -> Config:
    """``base`` + the dataset + ``configs/extractors/<extractor>.yaml``, as an experiment would."""
    path = tmp_path / f"{extractor}_experiment.yaml"
    defaults = [
        CONFIGS / "base.yaml",
        CONFIGS / "datasets" / f"{dataset}.yaml",
        CONFIGS / "extractors" / f"{extractor}.yaml",
    ]
    lines = ["defaults:", *(f"  - {default.as_posix()}" for default in defaults)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_config(path)


def _checkpoint_dir(name: str, config: Config):
    load_plugins()
    extractor = EXTRACTORS.get(name)(config)
    if name == "human_siamese":
        return extractor.checkpoint_dir(extractor.mtt_config())
    return extractor.checkpoint_dir()


@pytest.fixture
def training_corpus(tmp_path, monkeypatch):
    """The toy head is trained on the toy dataset, as it is on FMA small for real."""
    path = tmp_path / "toy.yaml"
    path.write_text(f"dataset:\n  directory: {DATASET}\n", encoding="utf-8")
    monkeypatch.setattr(vector_siamese, "TRAINING_CORPUS", path)
    return path


@pytest.fixture
def index(isolated_roots, training_corpus) -> pd.DataFrame:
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
    path = paths.dataset_index(DATASET)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return pd.read_csv(path)


def _toy_config(device: str | None = None, *, max_epochs: int = 3) -> Config:
    config = Config(
        data={
            "seed": SEED,
            "dataset": {"directory": DATASET},
            "runtime": {"n_jobs": 1, "progress": False, "cache": True},
            "extractor": {
                "name": "siamese_emb",
                "input": {"extractor": "random", "overrides": {"dim": D_IN}},
                "hidden": [HIDDEN],
                "dropout": 0.0,
                "dim": DIM,
                "training": {
                    "margin": 0.5,
                    "lr": 1e-2,
                    "weight_decay": 1e-4,
                    "p": N_GENRES,
                    "k": TRAINING_PER_GENRE,
                    "max_epochs": max_epochs,
                    "patience": 10,
                },
            },
        }
    )
    return _with_device(config, device)


def _summary(config: Config) -> dict:
    path = VectorSiameseExtractor(config).checkpoint_dir() / TRAINING_SUMMARY
    return json.loads(path.read_text(encoding="utf-8"))


def _best_weights(config: Config) -> dict[str, torch.Tensor]:
    path = VectorSiameseExtractor(config).checkpoint_dir() / BEST_CHECKPOINT
    return torch.load(path, weights_only=True)


# --- the setting never reaches a checkpoint hash -----------------------------------
@pytest.mark.parametrize("name", FMA_TRAINED)
def test_fma_trained_checkpoints_ignore_the_training_device(tmp_path, name: str) -> None:
    config = _experiment(tmp_path, "fma_small", name)
    assert config.get(vector_siamese.TRAINING_DEVICE_KEY) is None
    reference = _checkpoint_dir(name, config)

    for value in DEVICE_VALUES:
        assert _checkpoint_dir(name, _with_device(config, value)) == reference
    assert reference.name.startswith(f"{name}-")


@pytest.mark.parametrize("dataset", ["mtt", "fma_small"])
def test_human_siamese_checkpoints_ignore_the_training_device(tmp_path, dataset: str) -> None:
    config = _experiment(tmp_path, dataset, "human_siamese")
    reference = _checkpoint_dir("human_siamese", config)

    for value in DEVICE_VALUES:
        assert _checkpoint_dir("human_siamese", _with_device(config, value)) == reference
    assert reference.name.startswith("human_siamese-")
    assert human_siamese.MTT_CONFIG.is_file()


# --- reading the setting -------------------------------------------------------------
def test_an_absent_training_device_is_the_cpu() -> None:
    assert training_device(Config(data={})) == "cpu"
    assert training_device(_with_device(Config(data={}), "CPU")) == "cpu"


def test_an_unknown_training_device_names_the_setting() -> None:
    with pytest.raises(ConfigError, match=r"runtime\.training_device.*'tpu'"):
        training_device(_with_device(Config(data={}), "tpu"))


def test_module_device_falls_back_to_buffers_and_then_the_cpu() -> None:
    head = MlpHead(D_IN, [HIDDEN], DIM, dropout=0.0, generator=torch.Generator().manual_seed(0))
    buffered = torch.nn.Module()
    buffered.register_buffer("vector", torch.zeros(3))

    assert module_device(head) == torch.device("cpu")
    assert module_device(buffered) == torch.device("cpu")
    assert module_device(torch.nn.Identity()) == torch.device("cpu")


# --- on the CPU, naming the device changes nothing -----------------------------------
def test_training_on_the_named_cpu_matches_the_default(index) -> None:
    default = _toy_config()
    X_default, ids_default, _ = VectorSiameseExtractor(default).extract_all(index)
    weights_default = _best_weights(default)
    summary_default = _summary(default)
    shutil.rmtree(VectorSiameseExtractor(default).checkpoint_dir())

    named = _toy_config("cpu")
    X_named, ids_named, _ = VectorSiameseExtractor(named).extract_all(index)

    assert VectorSiameseExtractor(named).checkpoint_dir().name == (
        VectorSiameseExtractor(default).checkpoint_dir().name
    )
    assert np.array_equal(X_named, X_default)
    assert np.array_equal(ids_named, ids_default)
    weights_named = _best_weights(named)
    assert weights_named.keys() == weights_default.keys()
    assert all(torch.equal(weights_named[key], weights_default[key]) for key in weights_default)
    assert _summary(named) == summary_default
    assert summary_default["device"] == "cpu"


def test_cuda_without_cuda_is_a_clear_error_before_training(index, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = _toy_config("cuda")

    with pytest.raises(ConfigError, match=r"runtime\.training_device='cuda'.*no CUDA device"):
        VectorSiameseExtractor(config).extract_all(index)
    assert not (VectorSiameseExtractor(config).checkpoint_dir() / LAST_CHECKPOINT).exists()


# --- on CUDA -------------------------------------------------------------------------
@pytest.mark.gpu
def test_a_head_trained_on_cuda_resumes_and_loads_on_the_cpu(index) -> None:
    config = _toy_config("cuda", max_epochs=2)
    out_dir = VectorSiameseExtractor(config).checkpoint_dir()
    X_cuda, ids, _ = VectorSiameseExtractor(config).extract_all(index)

    summary = _summary(config)
    assert summary["device"].startswith("cuda")
    assert summary["epochs"] == 2
    assert isinstance(X_cuda, np.ndarray) and X_cuda.dtype == np.float32
    assert X_cuda.shape == (N_ITEMS, DIM)
    weights = _best_weights(config)
    assert all(tensor.device.type == "cpu" for tensor in weights.values())

    # Without the summary the run is resumed from its CPU checkpoint, on CUDA.
    (out_dir / TRAINING_SUMMARY).unlink()
    X_resumed, _, _ = VectorSiameseExtractor(config).extract_all(index)
    assert _summary(config)["epochs"] == 2
    assert np.array_equal(X_resumed, X_cuda)

    # The finished head loads on the CPU and projects to nearly the same vectors.
    X_cpu, ids_cpu, _ = VectorSiameseExtractor(_with_device(config, "cpu")).extract_all(index)
    assert np.array_equal(ids_cpu, ids)
    np.testing.assert_allclose(X_cpu, X_cuda, atol=CROSS_DEVICE_ATOL)
