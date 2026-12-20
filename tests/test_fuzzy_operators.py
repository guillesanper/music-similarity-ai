"""Tests for the fuzzy operators, over a grid where the algebra can be checked
exhaustively."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from musicsim.fuzzy.operators import T_CONORMS, T_NORMS, alpha_cut

GRID = np.linspace(0.0, 1.0, 11)
A, B, C = (x.ravel() for x in np.meshgrid(GRID, GRID, GRID, indexing="ij"))
ATOL = 1e-12


@pytest.mark.parametrize("name", sorted(T_NORMS))
def test_t_norm_axioms(name: str) -> None:
    t = T_NORMS[name]
    np.testing.assert_allclose(t(A, B), t(B, A), atol=ATOL)  # commutative
    np.testing.assert_allclose(t(t(A, B), C), t(A, t(B, C)), atol=ATOL)  # associative
    np.testing.assert_allclose(t(A, np.ones_like(A)), A, atol=ATOL)  # neutral element 1
    # monotone: raising one argument cannot lower the result
    assert np.all(t(np.minimum(A, B), C) <= t(np.maximum(A, B), C) + ATOL)


@pytest.mark.parametrize("name", sorted(T_CONORMS))
def test_t_conorm_axioms(name: str) -> None:
    s = T_CONORMS[name]
    np.testing.assert_allclose(s(A, B), s(B, A), atol=ATOL)
    np.testing.assert_allclose(s(s(A, B), C), s(A, s(B, C)), atol=ATOL)
    np.testing.assert_allclose(s(A, np.zeros_like(A)), A, atol=ATOL)  # neutral element 0
    assert np.all(s(np.minimum(A, B), C) <= s(np.maximum(A, B), C) + ATOL)


@pytest.mark.parametrize("name", sorted(T_NORMS))
def test_de_morgan_duality(name: str) -> None:
    # The conorm paired with each t-norm shares its name, except the pairs
    # (minimum, maximum) and (product, probabilistic_sum).
    dual = {"minimum": "maximum", "product": "probabilistic_sum", "lukasiewicz": "lukasiewicz"}
    t, s = T_NORMS[name], T_CONORMS[dual[name]]
    np.testing.assert_allclose(s(A, B), 1.0 - t(1.0 - A, 1.0 - B), atol=ATOL)


def test_known_values() -> None:
    a, b = np.array([0.7]), np.array([0.6])
    np.testing.assert_allclose(T_NORMS["minimum"](a, b), [0.6])
    np.testing.assert_allclose(T_NORMS["product"](a, b), [0.42])
    np.testing.assert_allclose(T_NORMS["lukasiewicz"](a, b), [0.3])
    np.testing.assert_allclose(T_CONORMS["maximum"](a, b), [0.7])
    np.testing.assert_allclose(T_CONORMS["probabilistic_sum"](a, b), [0.88])
    np.testing.assert_allclose(T_CONORMS["lukasiewicz"](a, b), [1.0])


def test_conorm_ordering() -> None:
    m, p, lk = (T_CONORMS[n](A, B) for n in ("maximum", "probabilistic_sum", "lukasiewicz"))
    assert np.all(m <= p + ATOL)
    assert np.all(p <= lk + ATOL)


def test_broadcasting_and_empty() -> None:
    out = T_CONORMS["maximum"](np.array([[0.1], [0.9]]), np.array([0.2, 0.5]))
    np.testing.assert_allclose(out, [[0.2, 0.5], [0.9, 0.9]])
    assert T_NORMS["product"](np.array([]), np.array([])).shape == (0,)


@pytest.mark.parametrize(
    ("table", "name"),
    [
        *itertools.product([T_NORMS], sorted(T_NORMS)),
        *itertools.product([T_CONORMS], sorted(T_CONORMS)),
    ],
)
@pytest.mark.parametrize("bad", [-0.1, 1.1, np.nan])
def test_out_of_range_raises(table: dict, name: str, bad: float) -> None:
    with pytest.raises(ValueError, match="must lie in"):
        table[name](np.array([bad]), np.array([0.5]))
    with pytest.raises(ValueError, match="must lie in"):
        table[name](np.array([0.5]), np.array([bad]))


def test_alpha_cut() -> None:
    mu = np.array([0.0, 0.2, 0.5, 1.0])
    assert alpha_cut(mu, 0.0).all()
    np.testing.assert_array_equal(alpha_cut(mu, 0.5), [False, False, True, True])
    np.testing.assert_array_equal(alpha_cut(mu, 1.0), [False, False, False, True])
    assert alpha_cut(mu, 0.5).dtype == bool


def test_alpha_cut_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="alpha"):
        alpha_cut(np.array([0.5]), 1.5)
    with pytest.raises(ValueError, match="mu"):
        alpha_cut(np.array([1.5]), 0.5)
