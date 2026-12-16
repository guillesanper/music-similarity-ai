"""Tests for musicsim.representations: parsing, validation and aligned loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import musicsim.extractors  # noqa: F401  (registers "random")
from musicsim import paths
from musicsim.config import Config, ConfigError
from musicsim.extractors.base import Extractor
from musicsim.registry import register_extractor
from musicsim.representations import (
    RepresentationSpec,
    load_aligned_representations,
    parse_representations,
    spec_config,
    stage_representations,
)

_N = 10


def _config(representations: object = None) -> Config:
    data: dict = {
        "seed": 3,
        "dataset": {"directory": "toy_rep"},
        "extractor": {"name": "toy_rep_main", "dim": 4},
        "embedding": {
            "fit_on": "training",
            "standardize": False,
            "l2_normalize": True,
            "pca": {"enabled": False, "n_components": None},
        },
        "runtime": {"n_jobs": 1, "progress": False, "cache": True},
    }
    if representations is not None:
        data["representations"] = representations
    return Config(data=data)


# --- parsing -------------------------------------------------------------------
def test_without_the_key_the_only_representation_is_the_main_extractor() -> None:
    assert parse_representations(_config()) == [
        RepresentationSpec(label="toy_rep_main", extractor="toy_rep_main", overrides={})
    ]


def test_entries_by_name_and_by_mapping_are_accepted() -> None:
    specs = parse_representations(
        _config(
            [
                "random",
                {"label": "random_s1", "extractor": "random", "overrides": {"seed": 1}},
                {"label": "plain", "extractor": "random"},
            ]
        )
    )
    assert [s.label for s in specs] == ["random", "random_s1", "plain"]
    assert specs[1].overrides == {"seed": 1}
    assert specs[2].overrides == {}


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        (["random", "random"], "unique"),
        ([{"label": "Bad-Label", "extractor": "random"}], "match"),
        (
            [{"label": "x", "extractor": "random", "overrides": {"dataset.directory": "z"}}],
            "dataset",
        ),
        ([{"label": "x", "extractor": "random", "overrides": {"representations": []}}], "list"),
        ([{"label": "x"}], "extractor"),
        ([], "empty"),
    ],
)
def test_invalid_specifications_are_rejected(entries: list, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_representations(_config(entries))


def test_spec_config_applies_nested_overrides_on_top_of_the_swapped_extractor() -> None:
    spec = RepresentationSpec(
        "r", "random", {"seed": 9, "embedding.pca.enabled": True, "embedding.pca.n_components": 5}
    )
    out = spec_config(_config(), spec)
    assert out.require("extractor.name") == "random"
    assert out.require("seed") == 9
    assert out.require("embedding.pca.n_components") == 5
    assert out.require("dataset.directory") == "toy_rep"


# --- the representations of an evaluator ---------------------------------------
def test_stage_representations_without_the_key_is_main_plus_baselines() -> None:
    specs = stage_representations(
        _config(), {"baselines": ["random", "toy_rep_main"]}, "toy_rep_main", "retrieval"
    )
    assert [s.label for s in specs] == ["toy_rep_main", "random"]
    assert all(s.overrides == {} for s in specs)


def test_stage_representations_uses_the_listed_representations() -> None:
    specs = stage_representations(
        _config(["toy_rep_main", "random"]), {}, "toy_rep_main", "structure"
    )
    assert [s.label for s in specs] == ["toy_rep_main", "random"]


def test_stage_representations_rejects_both_ways_of_listing() -> None:
    config = _config(["toy_rep_main", "random"])
    with pytest.raises(ConfigError, match=r"'evaluation\.structure\.baselines' are both set"):
        stage_representations(config, {"baselines": ["random"]}, "toy_rep_main", "structure")


def test_stage_representations_requires_the_main_representation_in_the_list() -> None:
    with pytest.raises(ConfigError, match="main representation 'toy_rep_main'"):
        stage_representations(_config(["random"]), {}, "toy_rep_main", "retrieval")


# --- aligned loading -----------------------------------------------------------
@register_extractor("toy_rep_main")
class _Main(Extractor):
    """Fails on the last item, so the other representations have one more id."""

    def extract_one(self, item_id: int, path: str) -> np.ndarray:
        if item_id == _N:
            raise RuntimeError("planted failure")
        return np.array([1.0, item_id, item_id**2 % 7, 2.0], dtype=np.float32)


@pytest.fixture
def toy_index(isolated_roots: dict[str, Path]) -> pd.DataFrame:
    paths.dataset_dir("toy_rep").mkdir(parents=True, exist_ok=True)
    ids = list(range(1, _N + 1))
    index = pd.DataFrame(
        {
            "item_id": ids,
            "path": [f"s/{i}.wav" for i in ids],
            "split": ["training"] * _N,
            "artist_id": ids,
            "group_id": ids,
            "genre_top": ["A"] * _N,
            "genres_all": ["[]"] * _N,
        }
    )
    index.to_csv(paths.dataset_index("toy_rep"), index=False)
    return index


def test_two_seeds_of_random_differ_and_report_their_seeds(toy_index: pd.DataFrame) -> None:
    config = _config(
        [
            {"label": "random_s1", "extractor": "random", "overrides": {"seed": 1}},
            {"label": "random_s2", "extractor": "random", "overrides": {"seed": 2}},
        ]
    )
    aligned = load_aligned_representations(config, toy_index, parse_representations(config))
    assert aligned.seeds == {"random_s1": 1, "random_s2": 2}
    assert not np.allclose(aligned.X["random_s1"], aligned.X["random_s2"])
    assert aligned.ids.tolist() == list(range(1, _N + 1))
    assert aligned.index.index.tolist() == aligned.ids.tolist()


def test_ids_are_the_intersection_and_rows_stay_aligned_by_id(toy_index: pd.DataFrame) -> None:
    config = _config(["toy_rep_main", "random"])
    aligned = load_aligned_representations(config, toy_index, parse_representations(config))
    assert aligned.ids.tolist() == list(range(1, _N))  # the main extractor lost the last item
    assert all(len(X) == _N - 1 for X in aligned.X.values())
    assert aligned.index.index.tolist() == aligned.ids.tolist()

    raw = np.array([1.0, 4, 16 % 7, 2.0])
    row = int(np.flatnonzero(aligned.ids == 4)[0])
    np.testing.assert_allclose(aligned.X["toy_rep_main"][row], raw / np.linalg.norm(raw), rtol=1e-6)


# --- out-of-fold representations ---------------------------------------------------
@register_extractor("toy_rep_out_of_fold")
class _OutOfFold(Extractor):
    """Declares the toy corpus out of fold, as human_siamese declares MTT."""

    out_of_fold_on = frozenset({"toy_rep"})

    def extract_one(self, item_id: int, path: str) -> np.ndarray:
        return np.array([float(item_id), 1.0, 0.0, 2.0], dtype=np.float32)


def _out_of_fold_config() -> Config:
    """The out-of-fold toy extractor as the main representation, random next to it."""
    config = _config(["toy_rep_out_of_fold", "random"]).to_dict()
    config["extractor"]["name"] = "toy_rep_out_of_fold"
    return Config(data=config)


def test_an_out_of_fold_representation_is_refused_before_any_extraction(
    toy_index: pd.DataFrame, isolated_roots: dict[str, Path]
) -> None:
    config = _out_of_fold_config()
    with pytest.raises(
        ConfigError, match=r"\['toy_rep_out_of_fold'\] are out of fold on 'toy_rep'.*Only the"
    ):
        load_aligned_representations(config, toy_index, parse_representations(config))
    # Not even the representation that is allowed was extracted.
    assert not (isolated_roots["output"] / "cache").exists()


def test_the_triplet_evaluation_may_read_out_of_fold_representations(
    toy_index: pd.DataFrame,
) -> None:
    config = _out_of_fold_config()
    aligned = load_aligned_representations(
        config, toy_index, parse_representations(config), allow_out_of_fold=True
    )
    assert set(aligned.X) == {"toy_rep_out_of_fold", "random"}
    assert aligned.ids.tolist() == list(range(1, _N + 1))


def test_human_siamese_is_out_of_fold_on_mtt_only() -> None:
    from musicsim.extractors.human_siamese import HumanSiameseExtractor

    assert HumanSiameseExtractor.out_of_fold_on == frozenset({"mtt"})
    assert _Main.out_of_fold_on == frozenset()


def test_human_siamese_on_another_corpus_is_not_refused(
    toy_index: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On FMA (here the toy corpus) human_siamese is its final model, one space:
    # the loader goes on to extract it. The stages are stubbed, so nothing trains.
    import musicsim.embeddings
    import musicsim.experiments

    extracted: list[str] = []
    monkeypatch.setattr(
        musicsim.experiments,
        "extract_stage",
        lambda rep_config: extracted.append(rep_config.require("extractor.name")),
    )
    monkeypatch.setattr(musicsim.experiments, "embed_stage", lambda rep_config: None)
    ids = np.arange(1, _N + 1)
    monkeypatch.setattr(
        musicsim.embeddings,
        "load_embeddings",
        lambda rep_config: (np.ones((_N, 4), dtype=np.float32), ids),
    )
    config = _config(["toy_rep_main", {"label": "human", "extractor": "human_siamese"}])

    aligned = load_aligned_representations(config, toy_index, parse_representations(config))

    assert extracted == ["toy_rep_main", "human_siamese"]
    assert set(aligned.X) == {"toy_rep_main", "human"}


def _mtt_config(evaluator: str) -> Config:
    """random as the main representation and human_siamese next to it, on MTT."""
    return Config(
        data={
            "seed": 0,
            "dataset": {"name": "mtt", "directory": "mtt"},
            "extractor": {"name": "random", "dim": 4},
            "representations": ["random", {"label": "human", "extractor": "human_siamese"}],
            "evaluation": {
                evaluator: {"enabled": True},
                "robustness": {"enabled": True, "conditions": [{"condition": "identity"}]},
            },
            "runtime": {"n_jobs": 1, "progress": False, "cache": True},
        }
    )


def _mtt_index() -> pd.DataFrame:
    ids = [1, 2, 3]
    return pd.DataFrame(
        {
            "item_id": ids,
            "path": [f"unused/{i}.mp3" for i in ids],
            "split": "training",
            "artist_id": ids,
            "group_id": ids,
            "genre_top": pd.NA,
            "genres_all": pd.NA,
            "in_triplets": True,
        }
    )


@pytest.mark.parametrize("evaluator", ["structure", "variants", "robustness", "retrieval"])
def test_evaluators_other_than_triplets_refuse_human_siamese_on_mtt(
    evaluator: str, isolated_roots: dict[str, Path]
) -> None:
    from musicsim.registry import EVALUATORS, load_plugins

    load_plugins()
    config = _mtt_config(evaluator)
    with pytest.raises(ConfigError, match=r"\['human'\] are out of fold on 'mtt'"):
        EVALUATORS.get(evaluator)(config).evaluate(_mtt_index(), run=None)
    assert not (isolated_roots["output"] / "cache").exists()  # nothing extracted or trained


def test_the_triplet_evaluator_asks_for_out_of_fold_representations(
    isolated_roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import musicsim.evaluation.triplets as triplets
    from musicsim.registry import EVALUATORS, load_plugins

    class _Reached(Exception):
        pass

    asked: dict = {}

    def _spy(config, index, specs, **kwargs):
        asked.update(kwargs)
        raise _Reached

    load_plugins()
    paths.dataset_dir("mtt").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [(1, 2, 3, 1, 0)], columns=["anchor", "pos", "neg", "margin", "triplet_id"]
    ).to_csv(paths.dataset_dir("mtt") / "triplet_constraints.csv", index=False)
    monkeypatch.setattr(triplets, "load_aligned_representations", _spy)

    with pytest.raises(_Reached):
        EVALUATORS.get("triplets")(_mtt_config("triplets")).evaluate(_mtt_index(), run=None)
    assert asked == {"allow_out_of_fold": True}
