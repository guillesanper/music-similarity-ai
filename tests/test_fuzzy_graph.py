"""Tests for the fuzzy graph: local memberships and the ``fuzzy_knn`` builder."""

from __future__ import annotations

import numpy as np
import pytest

import musicsim.fuzzy  # noqa: F401  (registers "fuzzy_knn" before the registry fixture snapshots)
from musicsim.config import ConfigError
from musicsim.fuzzy.graph import (
    alpha_cut_graph,
    dense_membership_block,
    edge_matching_alpha,
    local_memberships,
    symmetric_memberships,
)
from musicsim.fuzzy.operators import T_CONORMS
from musicsim.graphs.adjacency import to_csr
from musicsim.graphs.base import PADDING, Graph, build_graph
from musicsim.registry import GRAPH_BUILDERS, PLUGIN_MODULES


def _sorted_distances(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    return np.sort(rng.uniform(0.05, 1.5, size=(n, k)), axis=1)


@pytest.mark.parametrize("k", [3, 5, 10, 30])
def test_rows_sum_to_log2_k(rng: np.random.Generator, k: int) -> None:
    mu, _, sigma = local_memberships(_sorted_distances(rng, 40, k))
    np.testing.assert_allclose(mu.sum(axis=1), np.log2(k), atol=1e-4)
    assert (sigma > 0).all()


def test_nearest_neighbour_has_membership_one_and_rows_do_not_increase(
    rng: np.random.Generator,
) -> None:
    d = _sorted_distances(rng, 40, 10)
    mu, rho, _ = local_memberships(d)
    np.testing.assert_array_equal(mu[:, 0], 1.0)
    np.testing.assert_array_equal(rho, d[:, 0])
    assert (np.diff(mu, axis=1) <= 0).all()
    assert (mu >= 0).all()
    assert (mu <= 1).all()


def test_closed_form_row() -> None:
    # k = 4, shifted distances (0, s, s, s): 1 + 3 exp(-s/sigma) = 2  =>  sigma = s / ln 3
    mu, rho, sigma = local_memberships(np.array([[0.1, 0.3, 0.3, 0.3]]), tolerance=1e-12)
    np.testing.assert_allclose(sigma, 0.2 / np.log(3.0), rtol=1e-9)
    np.testing.assert_allclose(mu[0], [1.0, 1 / 3, 1 / 3, 1 / 3], rtol=1e-9)
    assert rho[0] == 0.1


def test_scale_invariance() -> None:
    d = np.array([[0.2, 0.3, 0.45, 0.7, 0.9]])
    mu_a, _, sigma_a = local_memberships(d, tolerance=1e-12)
    mu_b, _, sigma_b = local_memberships(d * 1e-6, tolerance=1e-12)
    np.testing.assert_allclose(mu_a, mu_b, rtol=1e-8)
    np.testing.assert_allclose(sigma_a * 1e-6, sigma_b, rtol=1e-8)


def test_ties_below_target_still_solvable() -> None:
    # k = 8, target 3: two neighbours tied at rho contribute 2 < 3
    d = np.array([[0.2, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]])
    mu, _, sigma = local_memberships(d)
    assert np.isfinite(sigma).all()
    np.testing.assert_allclose(mu.sum(), 3.0, atol=1e-4)
    assert mu[0, 0] == mu[0, 1] == 1.0


def test_row_with_all_distances_equal_has_no_sigma() -> None:
    d = np.vstack([np.full(5, 0.4), np.linspace(0.1, 0.9, 5)])
    mu, _, sigma = local_memberships(d)
    assert np.isnan(sigma[0])
    assert np.isfinite(sigma[1])
    np.testing.assert_array_equal(mu[0], 1.0)
    np.testing.assert_allclose(mu[1].sum(), np.log2(5), atol=1e-4)


def test_ties_exactly_at_target_have_no_sigma() -> None:
    # k = 4, target 2: two tied neighbours already reach it at sigma -> 0
    mu, _, sigma = local_memberships(np.array([[0.1, 0.1, 0.5, 0.9]]))
    assert np.isnan(sigma[0])
    np.testing.assert_array_equal(mu[0], [1.0, 1.0, 0.0, 0.0])


def test_empty_input_and_determinism(rng: np.random.Generator) -> None:
    mu, rho, sigma = local_memberships(np.empty((0, 5)))
    assert mu.shape == (0, 5)
    assert rho.shape == sigma.shape == (0,)
    d = _sorted_distances(rng, 20, 6)
    first, second = local_memberships(d), local_memberships(d)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4, 2)),  # k < 3
        np.zeros(5),  # not 2-D
        np.array([[0.1, 0.3, 0.2]]),  # not ascending
        np.array([[0.1, 0.2, np.nan]]),
        np.array([[-0.1, 0.2, 0.3]]),
    ],
)
def test_invalid_distances_raise(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match=r"distances|k must"):
        local_memberships(bad)


def test_invalid_search_parameters_raise() -> None:
    d = np.array([[0.1, 0.2, 0.3]])
    with pytest.raises(ValueError, match="tolerance"):
        local_memberships(d, tolerance=0.0)
    with pytest.raises(ValueError, match="max_iterations"):
        local_memberships(d, max_iterations=0)


# --- the fuzzy_knn builder ----------------------------------------------------
def test_builder_is_registered_through_the_plugin_list() -> None:
    assert "musicsim.fuzzy" in PLUGIN_MODULES
    assert "fuzzy_knn" in GRAPH_BUILDERS


def test_ordering_by_membership_equals_ordering_by_cosine(
    synthetic_embeddings: tuple[np.ndarray, np.ndarray],
) -> None:
    X, ids = synthetic_embeddings
    graph = build_graph(X, ids, {"builder": "fuzzy_knn", "k": 8})
    X64 = X.astype(np.float64)
    cos = np.einsum("id,ikd->ik", X64, X64[graph.neighbors])
    by_mu = np.argsort(-graph.weights, axis=1, kind="stable")
    by_cos = np.argsort(-cos, axis=1, kind="stable")
    np.testing.assert_array_equal(by_mu, by_cos)
    assert (np.diff(cos, axis=1) <= 0).all()


def test_builder_weights_are_the_local_memberships_of_the_cosine_distance(
    synthetic_embeddings: tuple[np.ndarray, np.ndarray],
) -> None:
    X, ids = synthetic_embeddings
    graph = build_graph(X, ids, {"builder": "fuzzy_knn", "k": 6})
    X64 = X.astype(np.float64)
    cos = np.einsum("id,ikd->ik", X64, X64[graph.neighbors])
    expected, _, _ = local_memberships(np.maximum(0.0, 1.0 - cos))
    np.testing.assert_array_equal(graph.weights, expected)
    assert graph.weights.dtype == np.float64
    assert graph.k == 6
    np.testing.assert_array_equal(graph.weights[:, 0], 1.0)
    assert (graph.degree == 6).all()
    assert (graph.neighbors != np.arange(len(ids))[:, None]).all()


def test_builder_same_neighbours_as_the_crisp_knn(
    synthetic_embeddings: tuple[np.ndarray, np.ndarray],
) -> None:
    X, ids = synthetic_embeddings
    fuzzy = build_graph(X, ids, {"builder": "fuzzy_knn", "k": 5})
    crisp = build_graph(X, ids, {"builder": "knn", "k": 5})
    assert (np.sort(fuzzy.neighbors, axis=1) == np.sort(crisp.neighbors, axis=1)).all()


def test_builder_config_errors(synthetic_embeddings: tuple[np.ndarray, np.ndarray]) -> None:
    X, ids = synthetic_embeddings
    with pytest.raises(ConfigError, match=r"graph\.k"):
        build_graph(X, ids, {"builder": "fuzzy_knn"})
    with pytest.raises(ConfigError, match="exclude_self"):
        build_graph(X, ids, {"builder": "fuzzy_knn", "k": 5, "exclude_self": False})
    with pytest.raises(ValueError, match="k must be >= 3"):
        build_graph(X, ids, {"builder": "fuzzy_knn", "k": 2})
    with pytest.raises(ValueError, match="k must be in"):
        build_graph(X, ids, {"builder": "fuzzy_knn", "k": len(ids)})


# --- symmetrisation and alpha-cuts -------------------------------------------
def _hand_graph() -> Graph:
    # 0 -> 1 (0.8), 0 -> 2 (0.5); 1 -> 0 (0.4), 1 -> 2 (0.9); 2 -> 3 (0.6), 2 -> PAD; 3 -> 2 (0.2)
    neighbors = np.array([[1, 2], [0, 2], [3, PADDING], [2, PADDING]])
    weights = np.array([[0.8, 0.5], [0.4, 0.9], [0.6, 0.0], [0.2, 0.0]])
    return Graph(neighbors=neighbors, weights=weights, ids=np.arange(4))


def test_symmetric_memberships_by_hand() -> None:
    graph = _hand_graph()
    pairs = {(0, 1): (0.8, 0.4), (0, 2): (0.5, 0.0), (1, 2): (0.9, 0.0), (2, 3): (0.6, 0.2)}
    for name, expected in {
        "maximum": lambda a, b: max(a, b),
        "probabilistic_sum": lambda a, b: a + b - a * b,
        "lukasiewicz": lambda a, b: min(1.0, a + b),
    }.items():
        m = symmetric_memberships(graph, name)
        for (i, j), (a, b) in pairs.items():
            np.testing.assert_allclose(m[i, j], expected(a, b), rtol=1e-12)
            assert m[i, j] == m[j, i]
        assert m.nnz == 8


def test_symmetric_memberships_ordering_and_range(
    synthetic_embeddings: tuple[np.ndarray, np.ndarray],
) -> None:
    X, ids = synthetic_embeddings
    graph = build_graph(X, ids, {"builder": "fuzzy_knn", "k": 8})
    mats = {name: symmetric_memberships(graph, name) for name in T_CONORMS}
    for m in mats.values():
        assert (m != m.T).nnz == 0
        assert m.data.min() > 0
        assert m.data.max() <= 1.0
    low, mid, high = (mats[n].toarray() for n in ("maximum", "probabilistic_sum", "lukasiewicz"))
    assert (low <= mid + 1e-15).all()
    assert (mid <= high + 1e-15).all()


def test_alpha_to_zero_is_the_union_of_the_knn(
    synthetic_embeddings: tuple[np.ndarray, np.ndarray],
) -> None:
    X, ids = synthetic_embeddings
    k = 7
    graph = build_graph(X, ids, {"builder": "fuzzy_knn", "k": k})
    crisp = to_csr(build_graph(X, ids, {"builder": "knn", "k": k}), symmetrize="union")
    for name in T_CONORMS:
        cut = alpha_cut_graph(symmetric_memberships(graph, name), 0.0)
        assert (cut != crisp).nnz == 0


def test_alpha_cut_graph_by_hand_and_monotone() -> None:
    m = symmetric_memberships(_hand_graph(), "maximum")  # 0-1 .8, 0-2 .5, 1-2 .9, 2-3 .6
    cut = alpha_cut_graph(m, 0.6)
    np.testing.assert_array_equal(
        cut.toarray(), [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]
    )
    assert alpha_cut_graph(m, 1.0).nnz == 0
    counts = [alpha_cut_graph(m, a).nnz for a in (0.0, 0.3, 0.55, 0.7, 0.95)]
    assert counts == sorted(counts, reverse=True)


def test_edge_matching_alpha_gives_requested_edge_count(rng: np.random.Generator) -> None:
    # distinct weights: the real fuzzy_knn graph has ties (every nearest neighbour has mu = 1)
    n, k = 60, 5
    neighbors = np.array(
        [rng.choice(np.delete(np.arange(n), i), k, replace=False) for i in range(n)]
    )
    weights = rng.permutation(np.linspace(0.01, 0.99, n * k)).reshape(n, k)
    m = symmetric_memberships(Graph(neighbors, weights, np.arange(n)), "maximum")
    undirected = m.nnz // 2
    for n_edges in (1, 10, undirected):
        alpha = edge_matching_alpha(m, n_edges)
        assert alpha_cut_graph(m, alpha).nnz == 2 * n_edges


def test_edge_matching_alpha_with_ties_keeps_at_least_the_requested_edges(
    synthetic_embeddings: tuple[np.ndarray, np.ndarray],
) -> None:
    X, ids = synthetic_embeddings
    m = symmetric_memberships(build_graph(X, ids, {"builder": "fuzzy_knn", "k": 8}), "maximum")
    alpha = edge_matching_alpha(m, 50)
    assert alpha == 1.0  # more than 50 edges have membership exactly 1
    assert alpha_cut_graph(m, alpha).nnz // 2 >= 50


def test_edge_matching_alpha_by_hand_and_errors() -> None:
    m = symmetric_memberships(_hand_graph(), "maximum")
    assert edge_matching_alpha(m, 1) == 0.9
    assert edge_matching_alpha(m, 3) == 0.6
    assert edge_matching_alpha(m, 4) == 0.5
    with pytest.raises(ValueError, match="n_edges"):
        edge_matching_alpha(m, 5)
    with pytest.raises(ValueError, match="n_edges"):
        edge_matching_alpha(m, 0)


def test_dense_membership_block() -> None:
    m = symmetric_memberships(_hand_graph(), "maximum")
    block = dense_membership_block(m, np.array([2, 0]))
    np.testing.assert_array_equal(block, [[0.5, 0.9, 0.0, 0.6], [0.0, 0.8, 0.5, 0.0]])
    assert block.dtype == np.float64
    assert dense_membership_block(m, np.array([], dtype=np.int64)).shape == (0, 4)


def test_symmetric_edge_cases_raise() -> None:
    graph = _hand_graph()
    with pytest.raises(ValueError, match="conorm"):
        symmetric_memberships(graph, "nope")
    m = symmetric_memberships(graph, "maximum")
    with pytest.raises(ValueError, match="alpha"):
        alpha_cut_graph(m, 1.5)
    directed = to_csr(graph, weights="weight")
    with pytest.raises(ValueError, match="symmetric"):
        alpha_cut_graph(directed, 0.5)
    with pytest.raises(ValueError, match="symmetric"):
        edge_matching_alpha(directed, 1)
    with pytest.raises(ValueError, match="rows must lie"):
        dense_membership_block(m, np.array([4]))
    with pytest.raises(ValueError, match="integer"):
        dense_membership_block(m, np.array([0.0]))


def test_zero_membership_edges_fail_loudly() -> None:
    # a row with sigma = nan has memberships that underflow to 0 for non-tied neighbours
    mu, _, sigma = local_memberships(np.array([[0.1, 0.1, 0.5, 0.9]]))
    assert np.isnan(sigma[0])
    graph = Graph(
        neighbors=np.array([[1, 2, 3, 4], [0, 2, 3, 4], [0, 1, 3, 4], [0, 1, 2, 4], [0, 1, 2, 3]]),
        weights=np.vstack([mu, np.full((4, 4), 0.5)]),
        ids=np.arange(5),
    )
    with pytest.raises(ValueError, match="positive finite"):
        symmetric_memberships(graph, "maximum")
