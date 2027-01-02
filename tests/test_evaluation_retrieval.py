"""Tests for :mod:`musicsim.evaluation.retrieval`'s pure metric functions,
checked against a case worked out by hand (see the module docstring for the
full-ranking MAP argument this relies on).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from musicsim.evaluation.retrieval import (
    compute_per_query_metrics,
    lexicographic_scores,
    query_rows,
)


def _unit_row(angle_degrees: float) -> tuple[float, float]:
    angle = np.radians(angle_degrees)
    return (float(np.cos(angle)), float(np.sin(angle)))


@pytest.fixture
def hand_worked_case() -> dict:
    # Item 0 (query, genre A) at angle 0; items 1..5 at increasing angles, so
    # similarity to item 0 strictly decreases in that order: 1 > 2 > 3 > 4 > 5.
    X = np.asarray([_unit_row(a) for a in (0, 10, 20, 30, 40, 50)], dtype=np.float32)
    ids = np.arange(6)
    genre = np.array([0, 0, 1, 0, 1, 1])  # A, A, B, A, B, B
    group = np.arange(6)  # "raw" variant: only the query itself is excluded
    return {"X": X, "ids": ids, "genre": genre, "group": group}


def test_compute_per_query_metrics_matches_the_hand_worked_case(hand_worked_case: dict) -> None:
    df = compute_per_query_metrics(
        hand_worked_case["X"],
        hand_worked_case["ids"],
        rows=np.array([0]),
        group=hand_worked_case["group"],
        genre=hand_worked_case["genre"],
        ks=[1, 3],
    )
    value = {(row.metric, row.k): row.value for row in df.itertuples()}

    # Ranking (by decreasing similarity): 1(A), 2(B), 3(A), 4(B), 5(B).
    # rel@3 = [1, 0, 1]; n_relevant = 2 (items 1 and 3, item 0's own genre A).
    assert value[("P", 1)] == pytest.approx(1.0)
    assert value[("P", 3)] == pytest.approx(2 / 3)
    assert value[("R", 1)] == pytest.approx(0.5)
    assert value[("R", 3)] == pytest.approx(1.0)
    assert value[("MAP", 0)] == pytest.approx(5 / 6)  # (1/1 + 2/3) / 2

    disc = 1.0 / np.log2(np.arange(2, 5))  # ranks 1, 2, 3
    expected_ndcg3 = (disc[0] + disc[2]) / (disc[0] + disc[1])
    assert value[("nDCG", 3)] == pytest.approx(expected_ndcg3)


def test_every_query_gets_every_metric_and_k(hand_worked_case: dict) -> None:
    rows = np.array([0, 1])
    df = compute_per_query_metrics(
        hand_worked_case["X"],
        hand_worked_case["ids"],
        rows=rows,
        group=hand_worked_case["group"],
        genre=hand_worked_case["genre"],
        ks=[1, 3],
    )
    # 2 queries * (3 metrics * 2 ks + 1 MAP row) = 14 rows.
    assert len(df) == 2 * (3 * 2 + 1)
    assert set(df["item_id"]) == {0, 1}


def test_compute_per_query_metrics_excludes_the_whole_group() -> None:
    # Items 0 and 1 are near-duplicates (same group); item 1 must vanish from
    # both the ranking and the relevant count for query 0.
    X = np.asarray([_unit_row(a) for a in (0, 0, 20, 30)], dtype=np.float32)
    ids = np.arange(4)
    genre = np.array([0, 0, 0, 1])  # items 0, 1, 2 share a genre with the query
    group = np.array([0, 0, 1, 2])  # 0 and 1 share a duplicate group

    df = compute_per_query_metrics(X, ids, rows=np.array([0]), group=group, genre=genre, ks=[1])
    p_at_1 = df.loc[(df["metric"] == "P") & (df["k"] == 1), "value"].iloc[0]
    # With item 1 excluded, item 2 (same genre) is the top real candidate.
    assert p_at_1 == pytest.approx(1.0)


def test_compute_per_query_metrics_rejects_a_query_with_no_relevant_candidate() -> None:
    X = np.asarray([_unit_row(a) for a in (0, 20, 40)], dtype=np.float32)
    ids = np.arange(3)
    genre = np.array([0, 1, 1])  # query's genre (0) appears nowhere else
    group = np.arange(3)

    with pytest.raises(ValueError, match="no relevant"):
        compute_per_query_metrics(X, ids, rows=np.array([0]), group=group, genre=genre, ks=[1])


def test_query_rows_all_returns_every_row() -> None:
    index = pd.DataFrame({"split": ["training", "test", "test"]})
    rows = query_rows(np.array([1, 2, 3]), index, "all")
    np.testing.assert_array_equal(rows, [0, 1, 2])


def test_query_rows_test_filters_by_split() -> None:
    index = pd.DataFrame({"split": ["training", "test", "test"]})
    rows = query_rows(np.array([1, 2, 3]), index, "test")
    np.testing.assert_array_equal(rows, [1, 2])


def test_query_rows_rejects_an_unknown_mode() -> None:
    index = pd.DataFrame({"split": ["training"]})
    with pytest.raises(ValueError, match="'all' or 'test'"):
        query_rows(np.array([1]), index, "validation")


def _random_gallery(rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    X = rng.normal(size=(30, 4)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    ids = np.arange(100, 130)
    group = np.arange(30) // 2  # pairs of near-duplicates, excluded together
    genre = np.arange(30) % 3
    return X, ids, group, genre


def test_score_block_with_cosine_gives_the_identical_frame(rng: np.random.Generator) -> None:
    X, ids, group, genre = _random_gallery(rng)
    rows = np.array([0, 3, 7, 11, 29])
    ks = [1, 5, 10]

    default = compute_per_query_metrics(X, ids, rows, group, genre, ks, block_rows=2)
    scored = compute_per_query_metrics(
        X, ids, rows, group, genre, ks, block_rows=2, score_block=lambda r: X[r] @ X.T
    )
    pd.testing.assert_frame_equal(scored, default, check_exact=True)


def test_constant_primary_score_leaves_the_secondary_ranking(rng: np.random.Generator) -> None:
    X, ids, group, genre = _random_gallery(rng)
    rows = np.arange(30)

    def scores(block: np.ndarray) -> np.ndarray:
        cosine = X[block] @ X.T
        return lexicographic_scores(np.zeros_like(cosine), cosine)

    default = compute_per_query_metrics(X, ids, rows, group, genre, [1, 5, 10])
    scored = compute_per_query_metrics(X, ids, rows, group, genre, [1, 5, 10], score_block=scores)
    pd.testing.assert_frame_equal(scored, default, check_exact=True)


def test_score_block_decides_the_ranking_but_not_the_exclusion() -> None:
    # Item 1 is the closest to the query by cosine; the score puts the excluded
    # item 3 first, then item 2, the only other one of the query's genre.
    X = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    ids = np.arange(4)
    group = np.array([0, 1, 2, 0])
    genre = np.array([0, 1, 0, 0])

    df = compute_per_query_metrics(
        X,
        ids,
        np.array([0]),
        group,
        genre,
        [1],
        score_block=lambda block: np.array([[9.0, 1.0, 2.0, 3.0]]),
    )
    values = dict(zip(df["metric"], df["value"], strict=True))
    assert values == {"P": 1.0, "R": 1.0, "nDCG": 1.0, "MAP": 1.0}


@pytest.mark.parametrize(
    ("scores", "message"),
    [
        (np.zeros((1, 3)), r"shape \(1, 3\); expected \(1, 4\)"),
        (np.zeros(4), r"shape \(4,\)"),
        (np.array([[0.0, np.nan, 0.0, 0.0]]), "nan in 1 position"),
        (np.array([[0.0, -np.inf, 0.0, 0.0]]), "-inf in 1 position"),
    ],
)
def test_score_block_output_is_validated(scores: np.ndarray, message: str) -> None:
    X = np.eye(4, dtype=np.float32)
    with pytest.raises(ValueError, match=message):
        compute_per_query_metrics(
            X,
            np.arange(4),
            np.array([0]),
            np.arange(4),
            np.zeros(4, dtype=int),
            [1],
            score_block=lambda block: scores,
        )


def test_lexicographic_scores_break_primary_ties_with_the_secondary() -> None:
    primary = np.array([[1.0, 2.0, 1.0, 2.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    # In the second row everything ties in both: columns keep their order.
    secondary = np.array([[0.5, -3.0, 0.9, 7.0, 0.5], [4.0, 4.0, 4.0, 4.0, 4.0]])

    ranks = lexicographic_scores(primary, secondary)

    # Row 0, best first: columns 3, 1, 2, 0, 4.
    np.testing.assert_array_equal(ranks, [[2, 4, 3, 5, 1], [5, 4, 3, 2, 1]])


def test_lexicographic_scores_sort_minus_infinity_last() -> None:
    ranks = lexicographic_scores(np.array([[-np.inf, 0.0, 0.0]]), np.array([[9.0, -np.inf, 1.0]]))
    np.testing.assert_array_equal(ranks, [[1, 2, 3]])


@pytest.mark.parametrize(
    ("primary", "secondary", "message"),
    [
        (np.zeros((2, 3)), np.zeros((2, 4)), r"\(2, 3\) and secondary \(2, 4\)"),
        (np.zeros(3), np.zeros(3), "same shape"),
        (np.array([[np.nan, 0.0]]), np.zeros((1, 2)), "primary holds NaN"),
        (np.zeros((1, 2)), np.array([[0.0, np.nan]]), "secondary holds NaN"),
    ],
)
def test_lexicographic_scores_reject_bad_input(
    primary: np.ndarray, secondary: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        lexicographic_scores(primary, secondary)
