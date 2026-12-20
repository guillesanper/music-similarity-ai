"""Fuzzy-set operators: t-norms, t-conorms and alpha-cuts.

These are the elementary operations the rest of the fuzzy block is built from.
A t-conorm combines the two directed memberships ``(mu_ij, mu_ji)`` of an edge
into one symmetric membership, and an alpha-cut turns a graded graph back into
a crisp one.

Decisions worth knowing:

* Every operator checks that its inputs lie in ``[0, 1]`` (NaN included) and
  raises ``ValueError`` otherwise. Outside that range the algebraic properties
  (monotonicity, neutral element, De Morgan duality) no longer hold, and a
  membership degree outside it is a bug upstream that should surface here and
  not as a quiet clip.
* Only three t-norm/t-conorm pairs are offered: the three that are dual under
  the standard complement ``1 - a``. ``maximum <= probabilistic_sum <=
  lukasiewicz`` holds elementwise, so they span the useful range from the
  most conservative union to the most generous one.
* Operators work elementwise and broadcast like numpy ufuncs; they never build
  anything larger than their inputs.
* Max-min composition of fuzzy relations is deliberately absent: nothing in
  the project uses it, and unused code is not tested code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

__all__ = ["T_CONORMS", "T_NORMS", "alpha_cut"]


def _checked(name: str, values: np.ndarray) -> np.ndarray:
    """``values`` as a float array, or ``ValueError`` if any is outside [0, 1]."""
    arr = np.asarray(values, dtype=np.float64)
    # `not (0 <= v <= 1)` is also true for NaN, which must be rejected too.
    if not np.all((arr >= 0.0) & (arr <= 1.0)):
        bad = arr[~((arr >= 0.0) & (arr <= 1.0))].ravel()[0]
        raise ValueError(f"{name} must lie in [0, 1], got {bad!r}")
    return arr


def _minimum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.minimum(_checked("a", a), _checked("b", b))


def _product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _checked("a", a) * _checked("b", b)


def _lukasiewicz_norm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, _checked("a", a) + _checked("b", b) - 1.0)


def _maximum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum(_checked("a", a), _checked("b", b))


def _probabilistic_sum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = _checked("a", a), _checked("b", b)
    return a + b - a * b


def _lukasiewicz_conorm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, _checked("a", a) + _checked("b", b))


T_NORMS: Mapping[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "minimum": _minimum,
    "product": _product,
    "lukasiewicz": _lukasiewicz_norm,
}

T_CONORMS: Mapping[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "maximum": _maximum,
    "probabilistic_sum": _probabilistic_sum,
    "lukasiewicz": _lukasiewicz_conorm,
}


def alpha_cut(mu: np.ndarray, alpha: float) -> np.ndarray:
    """Boolean mask of the elements with membership ``mu >= alpha``.

    ``alpha`` must lie in ``[0, 1]``; ``alpha = 0`` selects everything.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha!r}")
    return _checked("mu", mu) >= alpha
