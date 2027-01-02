"""Tests for :mod:`musicsim.graphs.knn` and the ``Graph`` container."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from musicsim.graphs.base import PADDING, Graph, build_graph
from musicsim.graphs.knn import KnnGraphBuilder, top_k_by_cosine, top_k_by_score


def _unit(vectors: list[tuple[float, float]]) -> np.ndarray:
    X = np.asarray(vectors, dtype=np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_top_k_recovers_known_neighbors_by_angle() -> None:
    # Five unit vectors at increasing angles from item 0: similarity to item 0
    # strictly decreases with the angle, so the neighbour order is known.
    angles = np.radians([0, 10, 20, 30, 40])
    X = _unit(list(zip(np.cos(angles), np.sin(angles), strict=True)))

    neighbors, weights = top_k_by_cosine(X, k=2)

    assert neighbors[0].tolist() == [1, 2]  # item 0's closest, then next closest
    assert weights[0, 0] > weights[0, 1] > 0
    np.testing.assert_allclose(weights[0, 0], np.cos(angles[1]), atol=1e-5)


def test_self_is_excluded_by_index_even_with_a_duplicate_vector() -> None:
    # Item 0 and item 1 are identical (similarity 1 both ways); a value-based
    # exclusion rule could drop item 1 instead of item 0 for row 0.
    X = _unit([(1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.7, 0.3)])
    neighbors, weights = top_k_by_cosine(X, k=1)

    assert neighbors[0, 0] == 1  # row 0 never lists itself
    assert neighbors[1, 0] == 0  # row 1 never lists itself
    np.testing.assert_allclose(weights[0, 0], 1.0, atol=1e-6)


def test_without_exclude_self_row_i_may_list_itself() -> None:
    X = _unit([(1.0, 0.0), (0.9, 0.1), (0.0, 1.0)])
    neighbors, _ = top_k_by_cosine(X, k=1, exclude_self=False)
    assert neighbors[0, 0] == 0  # item 0 is its own best match


def test_k_out_of_range_is_rejected() -> None:
    X = _unit([(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)])
    with pytest.raises(ValueError, match=r"\[1, 2\]"):
        top_k_by_cosine(X, k=3)  # only 2 other rows to exclude self


def test_block_rows_does_not_change_the_result() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(37, 5)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)

    whole = top_k_by_cosine(X, k=4, block_rows=1000)
    blocked = top_k_by_cosine(X, k=4, block_rows=3)
    np.testing.assert_array_equal(whole[0], blocked[0])
    np.testing.assert_allclose(whole[1], blocked[1], atol=1e-6)


def test_knn_graph_builder_matches_top_k_by_cosine() -> None:
    X = _unit([(1.0, 0.0), (0.9, 0.1), (0.0, 1.0), (0.1, 0.9)])
    ids = np.array([10, 20, 30, 40])
    graph = KnnGraphBuilder({"k": 2, "exclude_self": True}).build(X, ids)

    expected_neighbors, expected_weights = top_k_by_cosine(X, k=2)
    np.testing.assert_array_equal(graph.neighbors, expected_neighbors)
    np.testing.assert_allclose(graph.weights, expected_weights)
    np.testing.assert_array_equal(graph.ids, ids)


def test_build_graph_dispatches_through_the_registry() -> None:
    X = _unit([(1.0, 0.0), (0.9, 0.1), (0.0, 1.0)])
    ids = np.array([1, 2, 3])
    graph = build_graph(X, ids, {"builder": "knn", "k": 1})
    assert graph.k == 1
    assert graph.n_nodes == 3


def test_graph_to_edges_frame_has_the_b1_8_columns() -> None:
    graph = Graph(
        neighbors=np.array([[1], [0]], dtype=np.int32),
        weights=np.array([[0.9], [0.8]], dtype=np.float32),
        ids=np.array([100, 200]),
    )
    edges = graph.to_edges_frame()
    assert list(edges.columns) == ["src_id", "dst_id", "weight", "rank"]
    assert edges["src_id"].tolist() == [100, 200]
    assert edges["dst_id"].tolist() == [200, 100]
    assert edges["rank"].tolist() == [1, 1]


def test_graph_write_and_read_round_trip(tmp_path: Path) -> None:
    graph = Graph(
        neighbors=np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int32),
        weights=np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3]], dtype=np.float32),
        ids=np.array([10, 20, 30]),
    )
    directory = tmp_path / "graph"
    graph.write(directory)

    assert (directory / "neighbors.npz").is_file()
    assert (directory / "edges.csv").is_file()

    loaded = Graph.read(directory)
    np.testing.assert_array_equal(loaded.neighbors, graph.neighbors)
    np.testing.assert_allclose(loaded.weights, graph.weights)
    np.testing.assert_array_equal(loaded.ids, graph.ids)


def test_graph_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="disagree"):
        Graph(
            neighbors=np.zeros((3, 2), dtype=np.int32),
            weights=np.zeros((3, 1), dtype=np.float32),
            ids=np.arange(3),
        )


def _padded_graph() -> Graph:
    # Degrees 2, 1, 0 over three nodes with k = 2.
    return Graph(
        neighbors=np.array([[1, 2], [0, PADDING], [PADDING, PADDING]], dtype=np.int32),
        weights=np.array([[0.9, 0.5], [0.8, 0.0], [0.0, 0.0]], dtype=np.float32),
        ids=np.array([10, 20, 30]),
    )


def test_padding_in_the_middle_of_a_row_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"row 1.*suffix"):
        Graph(
            neighbors=np.array([[1, 2], [PADDING, 0], [0, 1]], dtype=np.int32),
            weights=np.array([[0.9, 0.5], [0.0, 0.8], [0.7, 0.3]], dtype=np.float32),
            ids=np.arange(3),
        )


def test_nonzero_weight_in_a_padding_slot_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"row 0.*padding slot"):
        Graph(
            neighbors=np.array([[1, PADDING], [0, 2], [0, 1]], dtype=np.int32),
            weights=np.array([[0.9, 0.5], [0.8, 0.2], [0.7, 0.3]], dtype=np.float32),
            ids=np.arange(3),
        )


@pytest.mark.parametrize("bad", [3, -2])
def test_neighbor_outside_the_node_range_is_rejected(bad: int) -> None:
    with pytest.raises(ValueError, match=rf"row 1.*{bad}"):
        Graph(
            neighbors=np.array([[1], [bad], [0]], dtype=np.int32),
            weights=np.zeros((3, 1), dtype=np.float32),
            ids=np.arange(3),
        )


def test_degree_counts_real_neighbors_per_row() -> None:
    degree = _padded_graph().degree
    assert degree.dtype == np.int64
    assert degree.tolist() == [2, 1, 0]


def test_degree_of_a_graph_without_padding_is_k_everywhere() -> None:
    graph = Graph(
        neighbors=np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int32),
        weights=np.full((3, 2), 0.5, dtype=np.float32),
        ids=np.arange(3),
    )
    assert graph.degree.tolist() == [2, 2, 2]


def test_edges_frame_drops_padding_and_keeps_one_based_ranks() -> None:
    graph = _padded_graph()
    edges = graph.to_edges_frame()
    assert len(edges) == int(graph.degree.sum()) == 3
    assert edges["src_id"].tolist() == [10, 10, 20]
    assert edges["dst_id"].tolist() == [20, 30, 10]
    assert edges["rank"].tolist() == [1, 2, 1]
    np.testing.assert_allclose(edges["weight"], [0.9, 0.5, 0.8])


def test_graph_with_padding_survives_write_and_read(tmp_path: Path) -> None:
    graph = _padded_graph()
    graph.write(tmp_path / "graph")

    loaded = Graph.read(tmp_path / "graph")
    np.testing.assert_array_equal(loaded.neighbors, graph.neighbors)
    np.testing.assert_allclose(loaded.weights, graph.weights)
    np.testing.assert_array_equal(loaded.ids, graph.ids)
    assert loaded.degree.tolist() == [2, 1, 0]


@pytest.mark.parametrize("exclude_self", [True, False])
@pytest.mark.parametrize("with_ties", [False, True])
def test_top_k_by_score_with_cosine_matches_top_k_by_cosine(
    rng: np.random.Generator, exclude_self: bool, with_ties: bool
) -> None:
    X = rng.normal(size=(60, 5)).astype(np.float32)
    if with_ties:
        X = X[rng.integers(0, 6, size=60)]  # many identical rows, ties at the k-th place
    X /= np.linalg.norm(X, axis=1, keepdims=True)

    neighbors, weights = top_k_by_score(
        lambda rows: X[rows] @ X.T, 60, 7, exclude_self=exclude_self, block_rows=11
    )
    expected_neighbors, expected_weights = top_k_by_cosine(
        X, 7, exclude_self=exclude_self, block_rows=11
    )

    np.testing.assert_array_equal(neighbors, expected_neighbors)
    np.testing.assert_allclose(weights, expected_weights, atol=1e-6)
    assert neighbors.dtype == np.int32
    assert weights.dtype == np.float64


def test_top_k_by_score_keeps_the_scores_and_does_not_modify_them() -> None:
    # Integer scores far outside [-1, 1], served from one stored matrix.
    scores = np.array([[50, 10, 30], [10, 50, 20], [30, 20, 50]])
    original = scores.copy()

    neighbors, weights = top_k_by_score(lambda rows: scores[rows], 3, 2)

    np.testing.assert_array_equal(neighbors, [[2, 1], [2, 0], [0, 1]])
    np.testing.assert_array_equal(weights, [[30.0, 10.0], [20.0, 10.0], [30.0, 20.0]])
    np.testing.assert_array_equal(scores, original)


@pytest.mark.parametrize(
    ("scores", "k", "block_rows", "message"),
    [
        (np.zeros((3, 3)), 3, 512, r"\[1, 2\]"),
        (np.zeros((3, 3)), 0, 512, r"\[1, 2\]"),
        (np.zeros((3, 3)), 1, 0, "block_rows"),
        (np.zeros((3, 2)), 1, 512, r"shape \(3, 2\); expected \(3, 3\)"),
        (np.full((3, 3), np.nan), 1, 512, "finite"),
    ],
)
def test_top_k_by_score_rejects_bad_input(
    scores: np.ndarray, k: int, block_rows: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        top_k_by_score(lambda rows: scores, 3, k, block_rows=block_rows)
