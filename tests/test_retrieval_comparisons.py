"""Tests for ``evaluation.retrieval.comparisons``: the paired differences that
``musicsim run`` writes to ``metrics/retrieval_deltas.csv``.

The groups are parsed and checked before anything is extracted; each group is
one :func:`musicsim.evaluation.deltas.paired_deltas` call with the experiment's
seed and bootstrap settings; Holm runs over every row of one gallery, variant
and query mode. The published ``mert - mfcc`` difference on FMA came from
``paired_deltas(per_query, artist, candidates=["mert"], reference="mfcc",
gallery="fma_test")`` with every other argument at its default (seed 42,
10 000 resamples): with those values in the config, the evaluator must make the
same call.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import musicsim.evaluation
import musicsim.evaluation.retrieval as retrieval_module
import musicsim.graphs
import musicsim.relevance  # noqa: F401  (registers the "label_match" relevance function)
from musicsim import paths
from musicsim.config import Config, ConfigError
from musicsim.evaluation.bootstrap import holm_correction
from musicsim.evaluation.deltas import paired_deltas
from musicsim.evaluation.retrieval import ComparisonGroup, parse_comparisons, retrieval_deltas
from musicsim.experiments import run_experiment
from musicsim.extractors.base import Extractor
from musicsim.registry import register_extractor
from musicsim.representations import RepresentationSpec
from musicsim.seeding import generator

_DELTA_COLUMNS = [
    "gallery", "variant", "queries", "candidate", "reference", "metric", "k",
    "mean_candidate", "mean_reference", "delta", "ci_low", "ci_high", "p_value",
    "p_holm", "reject", "n_queries", "n_artists", "p_holm_family", "reject_family",
]  # fmt: skip

# --- parse_comparisons -----------------------------------------------------------

_SPECS = [
    RepresentationSpec("mert", "mert", {}),
    RepresentationSpec("mfcc", "mfcc", {}),
    RepresentationSpec("random_s0", "random", {"seed": 0}),
    RepresentationSpec("emb_s0", "siamese_emb", {"seed": 0}),
    RepresentationSpec("human_s0", "human_siamese", {"seed": 0}),
]


def test_parse_comparisons_reads_every_group_in_order() -> None:
    groups = parse_comparisons(
        [
            {"reference": "mert", "candidates": ["emb_s0", "human_s0"]},
            {"reference": "emb_s0", "candidates": ["human_s0"]},
        ],
        _SPECS,
    )
    assert groups == [
        ComparisonGroup("mert", ("emb_s0", "human_s0")),
        ComparisonGroup("emb_s0", ("human_s0",)),
    ]


def test_parse_comparisons_takes_one_mapping_as_one_group_and_none_as_no_group() -> None:
    one = parse_comparisons({"reference": "mfcc", "candidates": ["mert"]}, _SPECS)
    assert one == [ComparisonGroup("mfcc", ("mert",))]
    assert parse_comparisons(None, _SPECS) == []


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ([{"reference": "mert", "candidates": ["nope"]}], "does not evaluate"),
        ([{"reference": "nope", "candidates": ["mfcc"]}], "does not evaluate"),
        ([{"reference": "mert", "candidates": ["mfcc", "random_s0"]}], "negative control"),
        ([{"reference": "random_s0", "candidates": ["mfcc"]}], "negative control"),
        ([{"reference": "mert", "candidates": ["mert", "mfcc"]}], "also a candidate"),
        ([{"reference": "mert", "candidates": ["mfcc", "mfcc"]}], "repeated"),
        ([{"reference": "mert", "candidates": []}], "non-empty list"),
        ([{"reference": ["mert"], "candidates": ["mfcc"]}], "one label"),
        ([{"reference": "mert", "candidates": ["mfcc"], "alpha": 0.1}], "exactly the keys"),
        ([], "non-empty list"),
        ("mert", "non-empty list"),
        (
            [
                {"reference": "mert", "candidates": ["mfcc", "emb_s0"]},
                {"reference": "mert", "candidates": ["emb_s0"]},
            ],
            "already in an earlier group",
        ),
    ],
)
def test_parse_comparisons_rejects_a_wrong_family(raw: object, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_comparisons(raw, _SPECS)


def test_a_control_is_recognised_by_its_extractor_not_its_label() -> None:
    specs = [*_SPECS, RepresentationSpec("chance", "random", {})]
    with pytest.raises(ConfigError, match="'chance' \\(extractor 'random'\\)"):
        parse_comparisons({"reference": "mert", "candidates": ["chance"]}, specs)


# --- retrieval_deltas on a hand-made per_query -------------------------------------

_N_QUERIES = 40


def _per_query(variants: tuple[str, ...] = ("dedup",)) -> tuple[pd.DataFrame, pd.Series]:
    """Three representations over 40 queries by 20 artists, headline metrics only.

    ``b`` is ``a`` plus exactly 0.1 on every query and metric; ``c`` is noise.
    """
    rng = generator(0, "test_retrieval_comparisons")
    ids = np.arange(_N_QUERIES)
    base = rng.uniform(0.2, 0.6, size=_N_QUERIES)
    values = {"a": base, "b": base + 0.1, "c": rng.uniform(0.2, 0.6, size=_N_QUERIES)}
    frames = [
        pd.DataFrame(
            {
                "item_id": ids,
                "metric": metric,
                "k": k,
                "value": value,
                "representation": name,
                "gallery": "fma_test",
                "variant": variant,
                "queries": "all",
                "seed": 0,
            }
        )
        for variant in variants
        for metric, k in (("R", 10), ("MAP", 0), ("nDCG", 10))
        for name, value in values.items()
    ]
    artist_by_id = pd.Series(100 + ids // 2, index=ids)
    return pd.concat(frames, ignore_index=True), artist_by_id


def test_retrieval_deltas_has_paired_deltas_columns_then_the_family_columns() -> None:
    per_query, artist = _per_query()
    table = retrieval_deltas(
        per_query, artist, [ComparisonGroup("a", ("b",))], seed=0, n_resamples=200,
        confidence=0.95,
    )  # fmt: skip
    assert list(table.columns) == _DELTA_COLUMNS
    # b - a is exactly 0.1 on every query, so every resample's mean is too.
    assert table["delta"].to_numpy() == pytest.approx(0.1)
    assert table["ci_low"].to_numpy() == pytest.approx(0.1)
    assert table["ci_high"].to_numpy() == pytest.approx(0.1)
    assert set(table["n_artists"]) == {_N_QUERIES // 2}


def test_each_group_is_one_paired_deltas_call_and_holm_runs_over_the_whole_family() -> None:
    per_query, artist = _per_query()
    groups = [ComparisonGroup("a", ("b", "c")), ComparisonGroup("c", ("b",))]
    table = retrieval_deltas(per_query, artist, groups, seed=7, n_resamples=300, confidence=0.9)

    expected = pd.concat(
        [
            paired_deltas(
                per_query,
                artist,
                candidates=list(g.candidates),
                reference=g.reference,
                gallery="fma_test",
                n_resamples=300,
                confidence=0.9,
                seed=7,
            )
            for g in groups
        ],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(table[expected.columns], expected)
    family = holm_correction(expected["p_value"].to_numpy())
    assert table["p_holm_family"].to_numpy() == pytest.approx(family.adjusted_pvalues)
    assert table["reject_family"].tolist() == family.reject.tolist()
    # Over the larger family, Holm is at least as strict as within each group.
    assert (table["p_holm_family"] >= table["p_holm"] - 1e-12).all()


def test_with_one_group_the_family_correction_is_paired_deltas_own() -> None:
    per_query, artist = _per_query()
    table = retrieval_deltas(
        per_query, artist, [ComparisonGroup("a", ("b", "c"))], seed=1, n_resamples=200,
        confidence=0.95,
    )  # fmt: skip
    assert table["p_holm_family"].tolist() == table["p_holm"].tolist()
    assert table["reject_family"].tolist() == table["reject"].tolist()


def test_every_variant_is_its_own_family() -> None:
    per_query, artist = _per_query(variants=("dedup", "raw"))
    groups = [ComparisonGroup("a", ("b", "c"))]
    table = retrieval_deltas(per_query, artist, groups, seed=3, n_resamples=200, confidence=0.95)

    assert table["variant"].tolist() == ["dedup"] * 6 + ["raw"] * 6
    for variant in ("dedup", "raw"):
        alone = retrieval_deltas(
            per_query[per_query["variant"] == variant], artist, groups, seed=3,
            n_resamples=200, confidence=0.95,
        )  # fmt: skip
        rows = table[table["variant"] == variant].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows, alone)


def test_retrieval_deltas_needs_a_group() -> None:
    per_query, artist = _per_query()
    with pytest.raises(ValueError, match="groups is empty"):
        retrieval_deltas(per_query, artist, [], seed=0, n_resamples=10, confidence=0.95)


# --- through musicsim run ----------------------------------------------------------

_N_ITEMS = 30
_N_GENRES = 3
_CENTRES = generator(0, "toy_comparisons", "centres").normal(size=(_N_GENRES, 8))


@register_extractor("toy_comparisons")
class _ToyComparisonsExtractor(Extractor):
    """Genre centre plus noise; ``extractor.noise`` sets its scale, so overrides differ."""

    def extract_one(self, item_id: int, path: str) -> np.ndarray:
        scale = float(self.config.get("extractor.noise", 0.4))
        noise = generator(0, "toy_comparisons", "noise", item_id).normal(size=8)
        return (_CENTRES[item_id % _N_GENRES] + scale * noise).astype(np.float32)


def _config(comparisons: object = None, *, seed: int = 0, n_resamples: int = 200) -> Config:
    ids = list(range(_N_ITEMS))
    paths.dataset_dir("toy_comparisons").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "item_id": ids,
            "path": [f"synthetic/{i}.wav" for i in ids],
            "split": ["test"] * _N_ITEMS,
            "artist_id": [100 + i // 2 for i in ids],
            "group_id": ids,
            "genre_top": [f"g{i % _N_GENRES}" for i in ids],
            "genres_all": ["[]"] * _N_ITEMS,
        }
    ).to_csv(paths.dataset_index("toy_comparisons"), index=False)
    retrieval: dict = {"enabled": True, "galleries": ["fma_test"], "queries": "all"}
    if comparisons is not None:
        retrieval["comparisons"] = comparisons
    return Config(
        data={
            "experiment": "e00_toy_comparisons",
            "seed": seed,
            "dataset": {"directory": "toy_comparisons"},
            "extractor": {"name": "toy_comparisons", "dim": 8},
            "embedding": {
                "fit_on": "test",
                "standardize": False,
                "l2_normalize": True,
                "pca": {"enabled": False, "n_components": None},
            },
            "retrieval": {
                "gallery": "fma_test",
                "relevance": "label_match",
                "ks": [10],
                "variants": ["dedup"],
            },
            "bootstrap": {"n_resamples": n_resamples, "confidence": 0.95},
            "representations": [
                {"label": "toy_comparisons", "extractor": "toy_comparisons"},
                {
                    "label": "toy_noisy",
                    "extractor": "toy_comparisons",
                    "overrides": {"extractor.noise": 1.5},
                },
                {"label": "random_s0", "extractor": "random", "overrides": {"seed": 0}},
            ],
            "evaluation": {"retrieval": retrieval},
            "runtime": {"n_jobs": 1, "progress": False, "cache": True},
            "stages": ["extract", "embed", "evaluate"],
        }
    )


def test_run_writes_retrieval_deltas_csv(isolated_roots: dict[str, Path]) -> None:
    run = run_experiment(_config({"reference": "toy_comparisons", "candidates": ["toy_noisy"]}))
    table = pd.read_csv(run.metrics_dir / "retrieval_deltas.csv")
    assert list(table.columns) == _DELTA_COLUMNS
    assert table[["candidate", "reference", "metric", "k"]].values.tolist() == [
        ["toy_noisy", "toy_comparisons", "R", 10],
        ["toy_noisy", "toy_comparisons", "MAP", 0],
        ["toy_noisy", "toy_comparisons", "nDCG", 10],
    ]
    assert set(table["n_queries"]) == {_N_ITEMS}
    # More noise, worse genre retrieval: the override really is another representation.
    assert (table["delta"] < 0).all()


def test_run_without_comparisons_writes_no_deltas(isolated_roots: dict[str, Path]) -> None:
    run = run_experiment(_config())
    assert (run.metrics_dir / "per_query.csv").is_file()
    assert not (run.metrics_dir / "retrieval_deltas.csv").exists()


def test_run_refuses_a_control_in_the_family_before_extracting_the_baselines(
    isolated_roots: dict[str, Path],
) -> None:
    config = _config({"reference": "toy_comparisons", "candidates": ["toy_noisy", "random_s0"]})
    with pytest.raises(ConfigError, match="negative control"):
        run_experiment(config)
    # The extract stage has cached the main representation; the evaluator, which
    # extracts the others, stopped before reaching them.
    cached = [path.name for path in (paths.output_root() / "cache").rglob("*") if path.is_dir()]
    assert any(name.startswith("toy_comparisons") for name in cached), cached
    assert not any(name.startswith("random") for name in cached), cached


def test_run_calls_paired_deltas_as_the_published_mert_minus_mfcc_difference(
    isolated_roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[inspect.BoundArguments] = []
    signature = inspect.signature(paired_deltas)

    def recording(*args: object, **kwargs: object) -> pd.DataFrame:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        calls.append(bound)
        return paired_deltas(*args, **kwargs)

    monkeypatch.setattr(retrieval_module, "paired_deltas", recording)
    config = _config(
        {"reference": "toy_noisy", "candidates": ["toy_comparisons"]},
        seed=42,
        n_resamples=10_000,
    )
    run_experiment(config)

    # The published call, with the toy labels in place of mfcc (reference) and mert.
    published = signature.bind(
        None, None, candidates=["toy_comparisons"], reference="toy_noisy", gallery="fma_test"
    )
    published.apply_defaults()
    (call,) = calls
    skip = {"per_query", "artist_by_id"}
    actual = {name: value for name, value in call.arguments.items() if name not in skip}
    expected = {name: value for name, value in published.arguments.items() if name not in skip}
    assert actual == expected
