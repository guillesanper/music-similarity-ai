"""Tests for ``musicsim train``: one learned representation, trained ahead of a run.

The command builds a representation's configuration as ``run`` does (by label,
or an extractor by name), applies the ``-o`` overrides on top of it and extracts
it, which trains the model the first time. The toy head is the one of
``tests/test_extractors_vector_siamese.py``: a ``random`` input of 16 numbers per
item, 4 genres of 16 training tracks, 6 validation and 2 test tracks each, one
PxK batch per epoch. ``human_siamese`` reports its scores from the summaries it
writes; those are written by hand here, with known values, since its training
has tests of its own. Skipped as a whole without the optional deep-learning extra.
"""

from __future__ import annotations

import json
import os

import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")

from musicsim import paths
from musicsim.cli import main
from musicsim.config import Config, ConfigError, apply_overrides, compose
from musicsim.devices import CUBLAS_WORKSPACE_CONFIG, CUBLAS_WORKSPACE_VARIABLE
from musicsim.extractors import human_siamese, vector_siamese
from musicsim.extractors.base import TrainingOutcome
from musicsim.extractors.human_siamese import (
    CROSS_VALIDATION_SUMMARY,
    FINAL_DIR,
    FINAL_SUMMARY,
    HumanSiameseExtractor,
)
from musicsim.extractors.vector_siamese import RESOLVED_CONFIG, TRAINING_SUMMARY
from musicsim.registry import EXTRACTORS, load_plugins
from musicsim.training.constraints import SELECTION_FILE, VAL_AGREEMENT

#: Every extractor that trains a model, and only those.
TRAINABLE = {"cnn", "human_siamese", "siamese_desc", "siamese_emb", "siamese_mel", "triplet_mel"}

DATASET = "toy"
N_GENRES = 4
TRAINING_PER_GENRE = 16
TRACKS_PER_ARTIST = 4
VALIDATION_PER_GENRE = 6
TEST_PER_GENRE = 2
N_ITEMS = N_GENRES * (TRAINING_PER_GENRE + VALIDATION_PER_GENRE + TEST_PER_GENRE)
D_IN = 16

#: The toy head, as one experiment's main extractor.
TOY_EXTRACTOR = {
    "name": "siamese_emb",
    "input": {"extractor": "random", "overrides": {"dim": D_IN}},
    "hidden": [32],
    "dropout": 0.0,
    "dim": 8,
    "training": {
        "margin": 0.5,
        "lr": 1.0e-2,
        "weight_decay": 1.0e-4,
        "p": N_GENRES,
        "k": TRAINING_PER_GENRE,
        "max_epochs": 2,
        "patience": 10,
    },
}

#: ``-o`` overrides turning ``configs/extractors/siamese_emb.yaml`` into a toy head.
TOY_OVERRIDES = [
    f"extractor.input={{extractor: random, overrides: {{dim: {D_IN}}}}}",
    "extractor.hidden=[32]",
    "extractor.dropout=0.0",
    "extractor.dim=8",
    f"extractor.training.p={N_GENRES}",
    f"extractor.training.k={TRAINING_PER_GENRE}",
    "extractor.training.lr=1.0e-2",
    "extractor.training.max_epochs=1",
]


# --- fixtures and helpers --------------------------------------------------------
@pytest.fixture(autouse=True)
def no_cublas_variable(monkeypatch):
    """``musicsim train`` sets the cuBLAS variable; start without it and restore it after."""
    monkeypatch.delenv(CUBLAS_WORKSPACE_VARIABLE, raising=False)


@pytest.fixture
def index(isolated_roots, tmp_path, monkeypatch) -> pd.DataFrame:
    """The toy corpus, which the toy head is trained on as it is on FMA small for real."""
    corpus = tmp_path / "toy.yaml"
    corpus.write_text(f"dataset:\n  directory: {DATASET}\n", encoding="utf-8")
    monkeypatch.setattr(vector_siamese, "TRAINING_CORPUS", corpus)

    rows = []
    for genre in range(N_GENRES):
        for split, n_tracks in (
            ("training", TRAINING_PER_GENRE),
            ("validation", VALIDATION_PER_GENRE),
            ("test", TEST_PER_GENRE),
        ):
            for track in range(n_tracks):
                item_id = len(rows) + 1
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
    path = paths.dataset_index(DATASET)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return pd.read_csv(path)


@pytest.fixture
def experiment(index, tmp_path):
    """An experiment with two seeds of the toy head and an untrained baseline."""
    path = tmp_path / "experiment.yaml"
    data = {
        "seed": 42,
        "dataset": {"name": DATASET, "directory": DATASET},
        "runtime": {"n_jobs": 1, "progress": False, "cache": True},
        "extractor": TOY_EXTRACTOR,
        "representations": [
            {"label": "toy_s0", "extractor": "siamese_emb", "overrides": {"seed": 0}},
            {"label": "toy_s1", "extractor": "siamese_emb", "overrides": {"seed": 1}},
            "mfcc",
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _printed(out: str) -> dict[str, str]:
    """The ``checkpoint`` and ``score`` lines of the command's output."""
    lines = out.splitlines()
    return {
        "checkpoint": lines[0].split(": checkpoint ", 1)[1],
        "score": lines[1].removeprefix("best validation score: "),
        "features": lines[2],
    }


def _checkpoint(printed: dict[str, str]):
    return paths.REPO_ROOT / printed["checkpoint"]


def _json(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --- which extractors train ------------------------------------------------------
def test_only_the_extractors_that_train_are_trainable() -> None:
    load_plugins()
    trainable = {name for name in EXTRACTORS.names() if EXTRACTORS.get(name).trainable}
    assert trainable == TRAINABLE


# --- by label -------------------------------------------------------------------
def test_a_label_trains_that_representation_with_its_overrides(experiment, capsys) -> None:
    assert main(["train", str(experiment), "toy_s1"]) == 0

    printed = _printed(capsys.readouterr().out)
    checkpoint = _checkpoint(printed)
    summary = _json(checkpoint / TRAINING_SUMMARY)
    resolved = yaml.safe_load((checkpoint / RESOLVED_CONFIG).read_text(encoding="utf-8"))
    assert resolved["seed"] == 1
    assert resolved["extractor"] == TOY_EXTRACTOR
    assert summary["epochs"] == TOY_EXTRACTOR["training"]["max_epochs"]
    assert printed["score"] == f"{summary['best_recall_at_10']:.4f} (best_recall_at_10)"
    assert printed["features"].endswith("(extracted)")
    assert checkpoint.name.startswith("siamese_emb-")


def test_overrides_go_on_top_of_the_representation(experiment, capsys) -> None:
    argv = ["train", str(experiment), "toy_s0", "-o", "extractor.training.max_epochs=1"]
    assert main(argv) == 0

    checkpoint = _checkpoint(_printed(capsys.readouterr().out))
    resolved = yaml.safe_load((checkpoint / RESOLVED_CONFIG).read_text(encoding="utf-8"))
    assert resolved["seed"] == 0  # the representation's own override survives
    assert resolved["extractor"]["training"]["max_epochs"] == 1
    assert _json(checkpoint / TRAINING_SUMMARY)["epochs"] == 1


def test_a_second_call_reuses_the_trained_model(experiment, capsys) -> None:
    assert main(["train", str(experiment), "toy_s0"]) == 0
    first = _printed(capsys.readouterr().out)
    assert main(["train", str(experiment), "toy_s0"]) == 0
    second = _printed(capsys.readouterr().out)

    assert second["checkpoint"] == first["checkpoint"]
    assert second["score"] == first["score"]
    assert second["features"].endswith("(cached)")


def test_training_prepares_deterministic_cublas(experiment) -> None:
    assert main(["train", str(experiment), "toy_s0"]) == 0
    assert os.environ[CUBLAS_WORKSPACE_VARIABLE] == CUBLAS_WORKSPACE_CONFIG


# --- by extractor ---------------------------------------------------------------
def test_an_extractor_trains_its_file_with_the_overrides(experiment, capsys) -> None:
    argv = ["train", str(experiment), "--extractor", "siamese_desc", "-o", "seed=5"]
    for override in TOY_OVERRIDES:
        argv += ["-o", override]
    assert main(argv) == 0

    checkpoint = _checkpoint(_printed(capsys.readouterr().out))
    resolved = yaml.safe_load((checkpoint / RESOLVED_CONFIG).read_text(encoding="utf-8"))
    from_file = compose(paths.REPO_ROOT / "configs" / "extractors" / "siamese_desc.yaml")
    assert checkpoint.name.startswith("siamese_desc-")
    assert resolved["seed"] == 5
    assert resolved["extractor"] == apply_overrides(from_file, TOY_OVERRIDES)["extractor"]
    assert _json(checkpoint / TRAINING_SUMMARY)["epochs"] == 1


def test_the_main_extractor_keeps_the_experiment_section_as_in_a_run(experiment, capsys) -> None:
    argv = ["train", str(experiment), "--extractor", "siamese_emb", "-o", "seed=3"]
    assert main(argv) == 0

    checkpoint = _checkpoint(_printed(capsys.readouterr().out))
    resolved = yaml.safe_load((checkpoint / RESOLVED_CONFIG).read_text(encoding="utf-8"))
    assert resolved["seed"] == 3
    assert resolved["extractor"] == TOY_EXTRACTOR


# --- usage errors ---------------------------------------------------------------
def test_an_unknown_label_lists_the_labels(experiment, capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["train", str(experiment), "toy_s9"])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "'toy_s9'" in err
    assert "toy_s0, toy_s1, mfcc" in err


@pytest.mark.parametrize(
    "selection",
    [["mfcc"], ["--extractor", "random"]],
    ids=["label", "extractor"],
)
def test_an_extractor_that_trains_nothing_is_refused(experiment, capsys, selection) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["train", str(experiment), *selection])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "trains no model" in err
    assert ", ".join(sorted(TRAINABLE)) in err


def test_a_label_and_an_extractor_together_are_refused(experiment, capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["train", str(experiment), "toy_s0", "--extractor", "siamese_emb"])
    assert excinfo.value.code == 2
    assert "not both" in capsys.readouterr().err


def test_a_label_or_an_extractor_is_required(experiment, capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["train", str(experiment)])
    assert excinfo.value.code == 2
    assert "LABEL or --extractor" in capsys.readouterr().err


def test_an_unfinished_training_is_a_clear_error(isolated_roots) -> None:
    config = Config(data={"seed": 0, "dataset": {"directory": DATASET}, "extractor": TOY_EXTRACTOR})
    extractor = vector_siamese.VectorSiameseExtractor(config)
    with pytest.raises(ConfigError, match="has not finished training"):
        extractor.training_outcome()


# --- human_siamese: scores read from its summaries --------------------------------
FOLDS = {"n_folds": 2, "max_imbalance": 0.1}


def _human_config(directory: str) -> Config:
    data = {
        "seed": 0,
        "dataset": {"name": directory, "directory": directory},
        "extractor": {
            "name": "human_siamese",
            "input": {"extractor": "random", "overrides": {"dim": D_IN}},
            "hidden": [8],
            "dropout": 0.0,
            "dim": 4,
            "folds": FOLDS,
        },
    }
    if directory == "mtt":
        data["folds"] = FOLDS
    return Config(data=data)


def _selection(values: list[float], chosen: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "point": [f"p{position}" for position in range(len(values))],
            VAL_AGREEMENT: values,
            "chosen": [position == chosen for position in range(len(values))],
        }
    )


def test_on_mtt_the_score_is_the_mean_chosen_agreement_of_the_folds(isolated_roots) -> None:
    extractor = HumanSiameseExtractor(_human_config("mtt"))
    out_dir = extractor.checkpoint_dir(extractor.mtt_config())
    out_dir.mkdir(parents=True)
    (out_dir / CROSS_VALIDATION_SUMMARY).write_text(json.dumps(FOLDS), encoding="utf-8")
    for fold, (values, chosen) in enumerate((([0.6, 0.7], 1), ([0.8, 0.5], 0))):
        (out_dir / f"fold_{fold}").mkdir()
        _selection(values, chosen).to_csv(out_dir / f"fold_{fold}" / SELECTION_FILE, index=False)

    outcome = extractor.training_outcome()

    # (0.7 + 0.8) / 2: the chosen point of each fold, not the best mean point.
    assert outcome.checkpoint_dir == out_dir
    assert outcome.score == pytest.approx(0.75)
    assert outcome.score_name == f"mean {VAL_AGREEMENT} over 2 folds"


def test_on_another_corpus_the_score_is_the_final_held_out_agreement(
    isolated_roots, tmp_path, monkeypatch
) -> None:
    corpus = tmp_path / "mtt.yaml"
    corpus.write_text(
        json.dumps({"dataset": {"name": "mtt", "directory": "mtt"}, "folds": FOLDS}),
        encoding="utf-8",
    )
    monkeypatch.setattr(human_siamese, "MTT_CONFIG", corpus)
    extractor = HumanSiameseExtractor(_human_config(DATASET))
    out_dir = extractor.checkpoint_dir(extractor.mtt_config())
    (out_dir / FINAL_DIR).mkdir(parents=True)
    (out_dir / FINAL_DIR / FINAL_SUMMARY).write_text(
        json.dumps({"held_out_agreement": 0.625}), encoding="utf-8"
    )

    outcome = extractor.training_outcome()

    assert outcome == TrainingOutcome(out_dir, 0.625, "held_out_agreement")


def test_an_unfinished_cross_validation_is_a_clear_error(isolated_roots) -> None:
    with pytest.raises(ConfigError, match="have not finished training"):
        HumanSiameseExtractor(_human_config("mtt")).training_outcome()
