"""Tests for the fuzzy graph: local memberships and the ``fuzzy_knn`` builder."""

from __future__ import annotations

import numpy as np
import pytest

import musicsim.fuzzy  # noqa: F401  (registers "fuzzy_knn" before the registry fixture snapshots)
from musicsim.config import ConfigError
from musicsim.fuzzy.graph import local_memberships
from musicsim.graphs.base import build_graph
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
