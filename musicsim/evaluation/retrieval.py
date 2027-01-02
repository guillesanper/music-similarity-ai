"""Retrieval evaluation: Recall@K, MAP, nDCG@K and P@K, per query, with the
significance protocol of C.8 layered on top.

Gallery
-------
``retrieval.gallery`` decides which items can be queries *or* candidates,
independently of ``retrieval.queries`` (which of those items act as queries):

``fma_test`` (default)
    only the test split (~800 items, artists no model has been fitted on).
    This is the main evaluation gallery: consultas y candidatos del split
    test, nunca de training o validation.
``fma_all``
    every common item (7994), no restriction. A secondary analysis and the
    only gallery under which ``queries: test`` reproduces the archived
    pipeline's regression figure (P@10 dedup 0.306) — that combination is a
    check, not a headline report row.

Relevance, near-duplicate detection and the ``artist_filter`` variant are all
computed *inside* the selected gallery, so a query's neighbours, its relevant
set and its excluded group never reach outside it.

Ranking and relevance
----------------------
For a query, the gallery is ranked by cosine similarity to every other item in
that same gallery (not just the ``k`` neighbours the "graph" stage persists —
MAP needs the whole ranking, see below). A candidate is relevant when it
shares its ``genre_top`` with the query (:mod:`musicsim.relevance.label_match`,
the family-A proxy of C.10bis).

Cosine is the default, not a requirement: ``score_block`` replaces it with any
other score, and everything below (exclusion, metrics) is unchanged. A ranking
with a main score and a tie-breaker is built with :func:`lexicographic_scores`.
It compares ranks instead of adding a multiple of one score to the other, which
would only be right for a known range of values.
:mod:`musicsim.evaluation.graph_retrieval` keeps its own rule: its main order is
the sparse neighbour slots of a graph, its tie-breaker always a cosine.

Variants (which candidates are removed from *both* the ranking and the
relevant set, alongside the query itself):

``dedup``
    the query's near-duplicate group (:mod:`musicsim.graphs.duplicates`).
    Headline variant: without it, the near-duplicate partner of a query is
    the trivial best "neighbour" and inflates every number.
``raw``
    nothing beyond the query itself.
``artist_filter``
    every track by the query's artist — an early look at the artist-disjoint
    split later phases evaluate on properly.

Full-depth metrics
------------------
Every query's *entire* gallery ranking is computed (not truncated to
``max(ks)``), which is what lets **MAP** be a true full-ranking average
precision (C.7) rather than a ``MAP@k`` approximation: with the exclusion
group forced to the bottom of the ranking (similarity ``-inf``), a fixed
``AP = sum_i precision_at_i * rel_i / n_relevant`` summed over the whole
gallery is exactly equal to summing only over the query's real candidates,
because every excluded or irrelevant position contributes zero to the sum.
**P@k**, **R@k** and **nDCG@k** then read off the same ranking's first ``k``
entries — one ranking, every metric, no separate depth bookkeeping.

Paired comparisons
------------------
``evaluation.retrieval.comparisons`` declares the confirmatory family of paired
differences, written to ``metrics/retrieval_deltas.csv``; without it the file is
not written. It is a list of groups, each a ``reference`` label and the
``candidates`` labels compared against it (a single mapping is one group)::

    comparisons:
      - reference: mert
        candidates: [siamese_emb_s0, siamese_emb_s1, siamese_emb_s2]
      - reference: siamese_emb_s0
        candidates: [human_mlp_s0]

Each group is one call to :func:`musicsim.evaluation.deltas.paired_deltas`, with
the experiment's ``seed``, ``bootstrap.n_resamples`` and ``bootstrap.confidence``
passed explicitly, and the call is repeated for every gallery, variant and query
mode the evaluator scored. Why groups rather than one reference: a family can
compare against more than one reference (e12 compares the human-trained heads
with ``mert`` and with the genre head of the same seed), and Holm has to run
over the whole family at once. So the file keeps ``paired_deltas``' own
``p_holm``/``reject`` (Holm within the group) and adds ``p_holm_family``/
``reject_family``: Holm over every row of the same gallery, variant and query
mode, which is the declared family and the one the significance rule reads.
The unadjusted ``p_value`` does not depend on the grouping, since every call
draws the same artist resamples.

Negative controls (extractor ``random``) are rejected in ``comparisons`` with a
``ConfigError`` rather than a warning: a control in the family makes Holm
stricter for every real comparison, and a logged warning would leave the CSV
written with the wrong correction.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from musicsim.config import ConfigError
from musicsim.evaluation.base import Evaluator
from musicsim.evaluation.bootstrap import holm_correction
from musicsim.evaluation.deltas import paired_deltas
from musicsim.galleries import GALLERIES, gallery_mask
from musicsim.graphs.knn import checked_scores
from musicsim.registry import register_evaluator
from musicsim.representations import (
    RepresentationSpec,
    load_aligned_representations,
    stage_representations,
)
from musicsim.runlog import RunLog

__all__ = [
    "DEFAULT_KS",
    "GALLERIES",
    "ComparisonGroup",
    "RetrievalEvaluator",
    "compute_per_query_metrics",
    "gallery_mask",
    "lexicographic_scores",
    "metrics_from_order",
    "parse_comparisons",
    "query_rows",
    "retrieval_deltas",
]

#: k = 10 is the headline neighbourhood size (R@10, nDCG@10); the rest are
#: secondary, kept for continuity with the archived pipeline's P@k figures.
DEFAULT_KS: tuple[int, ...] = (1, 5, 10, 20)

#: Query rows processed per block: memory is O(block_rows * gallery), not
#: O(gallery**2).
_DEFAULT_BLOCK_ROWS = 512


def query_rows(ids: np.ndarray, index_common: pd.DataFrame, queries: str) -> np.ndarray:
    """Row positions (into ``ids``) that act as queries within the gallery ``ids`` already is."""
    if queries == "all":
        return np.arange(len(ids))
    if queries == "test":
        return np.flatnonzero(index_common["split"].to_numpy() == "test")
    raise ValueError(f"retrieval.queries must be 'all' or 'test', got {queries!r}")


def compute_per_query_metrics(
    X: np.ndarray,
    ids: np.ndarray,
    rows: np.ndarray,
    group: np.ndarray,
    genre: np.ndarray,
    ks: Sequence[int],
    *,
    block_rows: int = _DEFAULT_BLOCK_ROWS,
    score_block: Callable[[np.ndarray], np.ndarray] | None = None,
) -> pd.DataFrame:
    """Long-format per-query metrics: columns ``item_id, metric, k, value``.

    ``X`` (L2-normalised, ``(N, d)``), ``ids``, ``group`` (exclusion group of
    each gallery row) and ``genre`` (relevance label code of each gallery row)
    are row-aligned over the whole gallery; ``rows`` selects which of them act
    as queries. ``MAP`` is reported once per query with ``k=0`` (a sentinel
    for "the full ranking", since it is not tied to a cutoff); ``P``, ``R``
    and ``nDCG`` are reported once per ``(query, k)`` pair.

    ``score_block(block)``, if given, returns the ``(len(block), N)`` finite
    scores that rank the gallery for the queries in ``block`` (row positions),
    higher meaning more similar; ``X`` then only sets ``N``. Without it the
    score is the cosine similarity.
    """
    ks = sorted({int(k) for k in ks})
    n = X.shape[0]
    if max(ks) >= n:
        raise ValueError(f"k={max(ks)} does not fit a gallery of {n} items")

    group = np.asarray(group)

    blocks: list[pd.DataFrame] = []
    for start in range(0, len(rows), block_rows):
        block = rows[start : start + block_rows]
        if score_block is None:
            S = X[block] @ X.T
        else:
            S = checked_scores(score_block(block), (len(block), n))
        same_group = group[block][:, None] == group[None, :]
        S = np.where(same_group, -np.inf, S)
        order = np.argsort(-S, axis=1, kind="stable")
        blocks.append(metrics_from_order(order, block, ids, group, genre, ks))

    return pd.concat(blocks, ignore_index=True)


def lexicographic_scores(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """Scores ordering each row by ``primary``, then ``secondary``, both descending.

    Both are ``(rows, N)``. The result, of the same shape, holds the ranks
    ``N`` (first) to ``1`` (last) of each row as float64, so no two items tie;
    items equal in both scores keep their column order, the lower one first.
    ``-inf`` is allowed and sorts last; NaN has no order and is rejected.
    """
    primary = np.asarray(primary, dtype=np.float64)
    secondary = np.asarray(secondary, dtype=np.float64)
    if primary.ndim != 2 or primary.shape != secondary.shape:
        raise ValueError(
            f"primary has shape {primary.shape} and secondary {secondary.shape}; "
            "expected two (rows, N) arrays of the same shape"
        )
    for name, scores in (("primary", primary), ("secondary", secondary)):
        if np.isnan(scores).any():
            raise ValueError(f"{name} holds NaN; expected comparable scores")

    # lexsort is stable and reads its last key first.
    order = np.lexsort((-secondary, -primary), axis=-1)
    n = primary.shape[1]
    ranks = np.empty_like(primary)
    np.put_along_axis(ranks, order, np.arange(n, 0, -1, dtype=np.float64)[None, :], axis=1)
    return ranks


def metrics_from_order(
    order: np.ndarray,
    block: np.ndarray,
    ids: np.ndarray,
    group: np.ndarray,
    genre: np.ndarray,
    ks: Sequence[int],
) -> pd.DataFrame:
    """The per-query metrics of :func:`compute_per_query_metrics` from given rankings.

    ``order`` is ``(len(block), N)``: row ``r`` is the full ranking of the
    gallery for query ``block[r]``, best first, with the query's exclusion
    group (itself included) in the last ``group_size`` positions. How the
    ranking was obtained (cosine, a graph completed by cosine) is the caller's
    business; the definition of P, R, nDCG and MAP lives only here, so every way
    of ranking is scored by the same code.
    """
    ks = sorted({int(k) for k in ks})
    n = order.shape[1]
    group_sizes = np.bincount(group, minlength=int(group.max()) + 1)
    disc = 1.0 / np.log2(np.arange(2, max(ks) + 2))
    cum_disc = np.cumsum(disc)
    positions = np.arange(n)

    rel_full = genre[order] == genre[block][:, None]
    valid_len = n - group_sizes[group[block]]
    rel = rel_full & (positions[None, :] < valid_len[:, None])
    n_rel = rel.sum(axis=1)
    if (n_rel < 1).any():
        bad = ids[block[n_rel < 1]]
        raise ValueError(
            f"{len(bad)} quer{'y has' if len(bad) == 1 else 'ies have'} no relevant "
            f"candidate outside their own exclusion group, e.g. {bad[:3].tolist()}"
        )

    item_ids = ids[block]
    out: dict[str, list] = {"item_id": [], "metric": [], "k": [], "value": []}

    for k in ks:
        rel_k = rel[:, :k]
        _append(out, item_ids, "P", k, rel_k.mean(axis=1))
        _append(out, item_ids, "R", k, rel_k.sum(axis=1) / n_rel)
        dcg = (rel_k.astype(np.float64) * disc[:k][None, :]).sum(axis=1)
        idcg = cum_disc[np.minimum(k, n_rel) - 1]
        _append(out, item_ids, "nDCG", k, dcg / idcg)

    cum_rel = np.cumsum(rel, axis=1).astype(np.float64)
    precision_curve = cum_rel / np.arange(1, n + 1)
    average_precision = (precision_curve * rel).sum(axis=1) / n_rel
    _append(out, item_ids, "MAP", 0, average_precision)

    return pd.DataFrame(out)


def _append(
    out: dict[str, list], item_ids: np.ndarray, metric: str, k: int, values: np.ndarray
) -> None:
    out["item_id"].extend(item_ids.tolist())
    out["metric"].extend([metric] * len(values))
    out["k"].extend([k] * len(values))
    out["value"].extend(values.tolist())


@register_evaluator("retrieval")
class RetrievalEvaluator(Evaluator):
    """Retrieval evaluation for the configured extractor plus its baselines.

    Reads ``evaluation.retrieval`` (``enabled``, ``galleries``, ``queries``,
    ``baselines``) and the shared defaults under ``retrieval`` (``gallery``,
    ``ks``, ``variants``, ``relevance``). As an alternative to ``baselines``,
    the top-level ``representations`` list (see :mod:`musicsim.representations`)
    names every representation to evaluate, the main one included.
    Near-duplicates are detected on the main representation either way, and
    the ``seed`` column of ``per_query.csv`` is each representation's own seed
    (the bootstrap keeps the experiment's). Every representation (the main one
    and every baseline) is extracted, embedded and ranked through the exact
    same code path, so a negative control like ``random`` is "just another
    representation" rather than a special case. Every ``(gallery,
    queries_mode)`` combination is evaluated and written with its own
    ``gallery``/``queries`` columns, never mixed into the same row.
    """

    default_enabled = True

    def evaluate(self, index: pd.DataFrame, run: RunLog) -> None:
        # Deferred imports: musicsim.experiments orchestrates the stages
        # (including this evaluator, via the registry), so importing it at
        # module load time would be circular.
        from musicsim import seeding
        from musicsim.evaluation.bootstrap import bootstrap_ci
        from musicsim.graphs.duplicates import duplicate_groups, near_duplicate_pairs
        from musicsim.registry import RELEVANCES
        from musicsim.relevance.base import label_codes

        stage_cfg = self.config.section("evaluation").get("retrieval", {})
        if not stage_cfg.get("enabled", True):
            return

        main_name = self.config.require("extractor.name")
        specs = stage_representations(self.config, stage_cfg, main_name, "retrieval")
        names = [spec.label for spec in specs]
        # Checked before anything is extracted, so a wrong family fails at once.
        comparisons = parse_comparisons(stage_cfg.get("comparisons"), specs)

        loaded = load_aligned_representations(self.config, index, specs)
        common_ids = loaded.ids
        index_common = loaded.index
        aligned = loaded.X

        threshold = float(self.config.get("graph.near_duplicate_threshold", 0.9999))

        relevance_name = self.config.get("retrieval.relevance", "label_match")
        relevance = RELEVANCES.get(relevance_name)(self.config)

        ks = sorted({int(k) for k in self.config.get("retrieval.ks", DEFAULT_KS)})

        galleries = stage_cfg.get("galleries", self.config.get("retrieval.gallery", "fma_test"))
        if isinstance(galleries, str):
            galleries = [galleries]

        queries_modes = stage_cfg.get("queries", self.config.get("retrieval.queries", "all"))
        if isinstance(queries_modes, str):
            queries_modes = [queries_modes]

        frames = []
        n_dup_pairs = 0
        for gallery_name in galleries:
            mask = gallery_mask(index_common, gallery_name)
            gallery_ids = common_ids[mask]
            if len(gallery_ids) == 0:
                raise ValueError(
                    f"gallery {gallery_name!r} selects no item out of {len(common_ids)}"
                )
            gallery_index = index_common.loc[gallery_ids]
            gallery_aligned = {name: X[mask] for name, X in aligned.items()}

            # Near-duplicate detection, relevance and the artist filter are all
            # computed inside the gallery, so nothing outside it can be a
            # neighbour, a relevant candidate, or the reason a query is excluded.
            dup_pairs = near_duplicate_pairs(
                gallery_aligned[main_name], gallery_ids, threshold=threshold
            )
            dup_groups = duplicate_groups(gallery_ids, dup_pairs)
            n_dup_pairs += len(dup_pairs)
            genre_codes = relevance.label_codes(index, gallery_ids)

            variant_groups = {
                "dedup": dup_groups,
                "raw": np.arange(len(gallery_ids), dtype=np.int64),
                "artist_filter": label_codes(gallery_index["artist_id"]),
            }
            variants = [
                name
                for name in self.config.get("retrieval.variants", list(variant_groups))
                if name in variant_groups
            ]

            for queries_mode in queries_modes:
                rows = query_rows(gallery_ids, gallery_index, queries_mode)
                for name in names:
                    X = gallery_aligned[name]
                    for variant in variants:
                        frame = compute_per_query_metrics(
                            X, gallery_ids, rows, variant_groups[variant], genre_codes, ks
                        )
                        frame["representation"] = name
                        frame["gallery"] = gallery_name
                        frame["variant"] = variant
                        frame["queries"] = queries_mode
                        frame["seed"] = loaded.seeds[name]
                        frames.append(frame)
        per_query = pd.concat(frames, ignore_index=True)
        per_query.to_csv(run.metrics_dir / "per_query.csv", index=False)

        summary = _summarize(per_query, index_common, self.config, bootstrap_ci, seeding)
        summary.to_csv(run.metrics_dir / "retrieval.csv", index=False)

        per_genre = _summarize_per_genre(per_query, index_common, main_name)
        per_genre.to_csv(run.metrics_dir / "retrieval_per_genre.csv", index=False)

        if comparisons:
            deltas = retrieval_deltas(
                per_query,
                index_common["artist_id"],
                comparisons,
                seed=int(self.config.require("seed")),
                n_resamples=int(self.config.get("bootstrap.n_resamples", 1000)),
                confidence=float(self.config.get("bootstrap.confidence", 0.95)),
            )
            deltas.to_csv(run.metrics_dir / "retrieval_deltas.csv", index=False)
            run.logger.info(
                "retrieval: %d paired comparison(s) in %d group(s), %d row(s) of "
                "retrieval_deltas.csv",
                sum(len(group.candidates) for group in comparisons),
                len(comparisons),
                len(deltas),
            )

        run.logger.info(
            "retrieval: %d representation(s), %d galler(y/ies), %d near-duplicate pair(s), "
            "%d row(s) of per_query.csv",
            len(names),
            len(galleries),
            n_dup_pairs,
            len(per_query),
        )


_SUMMARY_COLUMNS = (
    "representation",
    "gallery",
    "variant",
    "queries",
    "genre",
    "metric",
    "k",
    "value",
    "ci_low",
    "ci_high",
    "ci_low_artist",
    "ci_high_artist",
)


def _summarize(per_query, index_common, config, bootstrap_ci, seeding) -> pd.DataFrame:
    """One row per ``(representation, gallery, variant, queries, metric, k)``, with two CIs.

    ``ci_low``/``ci_high`` resample queries; ``ci_low_artist``/``ci_high_artist``
    resample artists (with all of their queries together), which is the
    honest interval given that tracks by the same artist are not independent
    (C.8.1) — and, since the artists are looked up from the group's own
    ``item_id``s, only the artists of that gallery are ever resampled. Both
    use the same resample indices across every group sharing a ``(gallery,
    queries, metric, k)`` quadruple only incidentally — a real cross-model
    comparison is :func:`musicsim.evaluation.bootstrap.paired_bootstrap_ci`.
    """
    n_resamples = int(config.get("bootstrap.n_resamples", 1000))
    confidence = float(config.get("bootstrap.confidence", 0.95))
    seed = int(config.require("seed"))
    artist_by_id = index_common["artist_id"]

    records = []
    group_cols = ["representation", "gallery", "variant", "queries", "metric", "k"]
    for key, group_df in per_query.groupby(group_cols, sort=False):
        representation, gallery_name, variant, queries_mode, metric, k = key
        values = group_df["value"].to_numpy()
        artists = artist_by_id.loc[group_df["item_id"].to_numpy()].to_numpy()
        stream = ("retrieval", representation, gallery_name, variant, queries_mode, metric, k)

        by_query = bootstrap_ci(
            values,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seeding.derive_seed(seed, *stream, "query"),
        )
        by_artist = bootstrap_ci(
            values,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seeding.derive_seed(seed, *stream, "artist"),
            groups=artists,
        )
        records.append(
            {
                "representation": representation,
                "gallery": gallery_name,
                "variant": variant,
                "queries": queries_mode,
                "genre": "all",
                "metric": metric,
                "k": k,
                "value": by_query.mean,
                "ci_low": by_query.ci_low,
                "ci_high": by_query.ci_high,
                "ci_low_artist": by_artist.ci_low,
                "ci_high_artist": by_artist.ci_high,
            }
        )
    return pd.DataFrame.from_records(records, columns=list(_SUMMARY_COLUMNS))


def _summarize_per_genre(
    per_query: pd.DataFrame,
    index_common: pd.DataFrame,
    main_name: str,
    *,
    headline_k: int = 10,
    headline_variant: str = "dedup",
) -> pd.DataFrame:
    """``P@10`` of the main representation (``dedup``), broken down by gallery and genre."""
    mask = (
        (per_query["representation"] == main_name)
        & (per_query["metric"] == "P")
        & (per_query["k"] == headline_k)
        & (per_query["variant"] == headline_variant)
    )
    sub = per_query.loc[mask, ["gallery", "queries", "item_id", "value"]].copy()
    sub["genre"] = index_common["genre_top"].loc[sub["item_id"].to_numpy()].to_numpy()
    return (
        sub.groupby(["gallery", "queries", "genre"], as_index=False)["value"]
        .mean()
        .rename(columns={"value": f"P@{headline_k}"})
    )


#: Significance level of every Holm decision in ``retrieval_deltas.csv``.
_ALPHA = 0.05

#: Negative controls: never part of the confirmatory family (see the module docstring).
_CONTROL_EXTRACTORS = frozenset({"random"})


@dataclass(frozen=True)
class ComparisonGroup:
    """One ``reference`` and the ``candidates`` compared against it: one ``paired_deltas`` call."""

    reference: str
    candidates: tuple[str, ...]


def parse_comparisons(raw: object, specs: Sequence[RepresentationSpec]) -> list[ComparisonGroup]:
    """The groups of ``evaluation.retrieval.comparisons``, checked against the evaluated ``specs``.

    ``None`` means no comparisons. Every label must be one of the representations
    the evaluator scores; a pair may appear only once in the whole family, since
    Holm would otherwise count it twice; controls are refused (module docstring).
    """
    if raw is None:
        return []
    groups_raw = [raw] if isinstance(raw, Mapping) else raw
    # Config freezes YAML lists into tuples.
    if not isinstance(groups_raw, list | tuple) or not groups_raw:
        raise ConfigError(
            "evaluation.retrieval.comparisons must be a non-empty list of "
            f"{{reference, candidates}} mappings (or one mapping), got {raw!r}"
        )
    extractor_of = {spec.label: spec.extractor for spec in specs}
    groups: list[ComparisonGroup] = []
    seen_pairs: set[tuple[str, str]] = set()
    for position, entry in enumerate(groups_raw):
        where = f"evaluation.retrieval.comparisons[{position}]"
        if not isinstance(entry, Mapping) or set(entry) != {"reference", "candidates"}:
            raise ConfigError(
                f"{where} must be a mapping with exactly the keys 'reference' and "
                f"'candidates', got {entry!r}"
            )
        reference, candidates = entry["reference"], entry["candidates"]
        if not isinstance(reference, str):
            raise ConfigError(f"{where}.reference must be one label, got {reference!r}")
        if not isinstance(candidates, list | tuple) or not candidates:
            raise ConfigError(
                f"{where}.candidates must be a non-empty list of labels, got {candidates!r}"
            )
        for label in [reference, *candidates]:
            if label not in extractor_of:
                raise ConfigError(
                    f"{where} names {label!r}, which retrieval does not evaluate; "
                    f"expected one of {list(extractor_of)}"
                )
            if extractor_of[label] in _CONTROL_EXTRACTORS:
                raise ConfigError(
                    f"{where} names {label!r} (extractor {extractor_of[label]!r}), a negative "
                    "control; expected only confirmatory representations, since a control "
                    "in the family makes Holm stricter for every real comparison"
                )
        if reference in candidates:
            raise ConfigError(
                f"{where}: reference {reference!r} is also a candidate; expected it apart"
            )
        if len(set(candidates)) != len(candidates):
            raise ConfigError(f"{where}.candidates has repeated labels: {candidates}")
        for candidate in candidates:
            if (candidate, reference) in seen_pairs:
                raise ConfigError(
                    f"{where}: the pair {candidate!r} - {reference!r} is already in an "
                    "earlier group; expected each pair once in the family"
                )
            seen_pairs.add((candidate, reference))
        groups.append(ComparisonGroup(reference=reference, candidates=tuple(candidates)))
    return groups


def retrieval_deltas(
    per_query: pd.DataFrame,
    artist_by_id: pd.Series,
    groups: Sequence[ComparisonGroup],
    *,
    seed: int,
    n_resamples: int,
    confidence: float,
) -> pd.DataFrame:
    """``paired_deltas`` per group and per ``(gallery, variant, queries)``, with Holm per family.

    Columns: those of :func:`musicsim.evaluation.deltas.paired_deltas`, then
    ``p_holm_family`` and ``reject_family``, Holm over every row that shares the
    gallery, variant and query mode (the declared family). Rows follow the
    order of ``per_query``'s combinations, then of ``groups``.
    """
    if not groups:
        raise ValueError("groups is empty; expected at least one comparison group")
    combos = per_query[["gallery", "variant", "queries"]].drop_duplicates()
    families: list[pd.DataFrame] = []
    for gallery_name, variant, queries_mode in combos.itertuples(index=False):
        family = pd.concat(
            [
                paired_deltas(
                    per_query,
                    artist_by_id,
                    candidates=list(group.candidates),
                    reference=group.reference,
                    gallery=gallery_name,
                    variant=variant,
                    queries=queries_mode,
                    n_resamples=n_resamples,
                    confidence=confidence,
                    alpha=_ALPHA,
                    seed=seed,
                )
                for group in groups
            ],
            ignore_index=True,
        )
        holm = holm_correction(family["p_value"].to_numpy(), alpha=_ALPHA)
        family["p_holm_family"] = holm.adjusted_pvalues
        family["reject_family"] = family["p_holm_family"] < _ALPHA
        families.append(family)
    return pd.concat(families, ignore_index=True)
