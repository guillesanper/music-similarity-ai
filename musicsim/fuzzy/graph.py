"""Fuzzy similarity graph: a graded membership for every directed kNN edge.

The membership of the edge ``i -> j`` is the UMAP construction (McInnes et al.
2018, "local fuzzy simplicial set")::

    mu_ij = exp(-max(0, d_ij - rho_i) / sigma_i)

``rho_i`` is the distance from ``i`` to its nearest neighbour, so the closest
neighbour always has membership 1 whatever the local density, and ``sigma_i``
is found by bisection so that ``sum_j mu_ij = log2(k)``. The target is the
same for every row: a track in a dense region and one in a sparse region both
end up with the same total membership mass, and ``sigma_i`` absorbs the
difference in scale.

Decisions worth knowing:

* The directed membership is a decreasing function of the distance inside a
  row, so **it cannot change the ranking of a row's neighbours**: sorting by
  ``mu`` is sorting by cosine. Any gain over the crisp kNN has to come from
  combining ``(mu_ij, mu_ji)`` into a symmetric membership, never from the
  directed values alone.
* Distance is ``max(0, 1 - cos)`` on L2-normalised rows. The ``max`` removes
  the tiny negative values that float rounding gives for duplicates.
* A row may have no ``sigma``: if more neighbours than ``log2(k)`` sit exactly
  at ``rho_i`` (duplicated tracks), the sum is already above the target at
  ``sigma -> 0`` and no positive ``sigma`` reaches it. Such rows are flagged
  with ``sigma = nan`` and their memberships are computed with the smallest
  ``sigma`` the search uses (:data:`_SIGMA_FLOOR`), the limit where the tied
  neighbours keep membership 1 and every other one drops to 0. Count them with
  ``np.isnan(sigma).sum()``.
* The graph builder stores float64 weights, and recomputes the cosine of the
  chosen neighbours in float64. The shared kNN primitive returns float32
  similarities, and a membership built from them would differ in the seventh
  digit from one computed again later from the embeddings.
* Symmetrisation goes through :func:`musicsim.graphs.adjacency.to_csr` with a
  t-conorm as the rule, so a missing direction counts as membership 0 and the
  result is symmetric with values in ``[0, 1]``. ``to_csr`` rejects non-positive
  weights on real edges; a row whose memberships underflow to 0 (the rows with
  ``sigma = nan``) therefore makes :func:`symmetric_memberships` fail loudly
  instead of silently dropping edges.
* Alpha-cuts act on the *stored* entries of the sparse matrix: an absent pair
  has membership 0 and is never an edge, not even at ``alpha = 0``. With the
  support ``k`` and ``alpha -> 0`` the cut is therefore exactly the union of
  the kNN edges.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, triu

from musicsim.config import ConfigError
from musicsim.fuzzy.operators import T_CONORMS, alpha_cut
from musicsim.graphs.adjacency import to_csr
from musicsim.graphs.base import Graph, GraphBuilder
from musicsim.graphs.knn import top_k_by_cosine
from musicsim.registry import register_graph_builder

__all__ = [
    "FuzzyKnnGraphBuilder",
    "alpha_cut_graph",
    "dense_membership_block",
    "edge_matching_alpha",
    "local_memberships",
    "symmetric_memberships",
]

#: ``sigma`` used for the memberships of rows where no positive ``sigma``
#: reaches the target (see the module docstring). Distances lie in ``[0, 2]``,
#: so any shifted distance that is not zero is far above it and gets membership 0.
_SIGMA_FLOOR = 1e-12

#: Rows processed per block when the float64 cosine is recomputed.
_BLOCK_ROWS = 512


def local_memberships(
    distances: np.ndarray, *, tolerance: float = 1e-5, max_iterations: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(mu (N, k), rho (N,), sigma (N,))`` from each row's ascending neighbour distances.

    ``distances`` is ``(N, k)``, every row sorted ascending, finite and
    non-negative. ``sigma_i`` is the bisection root of ``sum_j mu_ij = log2(k)``,
    stopped when the sum is within ``tolerance`` of the target or after
    ``max_iterations`` halvings (which, from a bracket of the scale of the
    row's distances, reaches float precision long before).

    Rows where no ``sigma`` exists (more neighbours tied at ``rho_i`` than
    ``log2(k)``) come back with ``sigma = nan``; their ``mu`` is computed with
    a tiny floor ``sigma`` instead, so ``mu`` itself is always finite. ``k < 3``
    is rejected: ``log2(k) <= 1`` is already met by the nearest neighbour alone.
    """
    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError(f"distances must be 2-D (N, k), got shape {d.shape}")
    n, k = d.shape
    if k < 3:
        raise ValueError(f"k must be >= 3 for the membership calibration, got {k}")
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError(
            f"tolerance must be > 0 and max_iterations >= 1, got {tolerance} and {max_iterations}"
        )
    if not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("distances must be finite and non-negative")
    if (np.diff(d, axis=1) < 0).any():
        raise ValueError("each row of distances must be sorted ascending")

    rho = d[:, 0].copy()
    shifted = np.maximum(0.0, d - rho[:, None])
    target = np.log2(k)

    # f(sigma) rises from the number of neighbours tied at rho (sigma -> 0) to k
    # (sigma -> inf), so a root exists exactly when that number is below target.
    solvable = (shifted == 0.0).sum(axis=1) < target
    sigma = np.full(n, np.nan)

    if solvable.any():
        s = shifted[solvable]
        lo = np.zeros(s.shape[0])
        hi = s.max(axis=1)  # > 0: a solvable row has a neighbour above rho
        while True:  # double until the target is bracketed; f(hi) -> k > target
            short = _membership_sum(s, hi) < target
            if not short.any():
                break
            hi = np.where(short, hi * 2.0, hi)
        result = hi
        pending = np.ones(s.shape[0], dtype=bool)
        for _ in range(max_iterations):
            mid = 0.5 * (lo + hi)
            gap = _membership_sum(s, mid) - target
            result = np.where(pending, mid, result)  # rows already within tolerance keep theirs
            pending &= np.abs(gap) >= tolerance
            if not pending.any():
                break
            hi = np.where(gap > 0, mid, hi)
            lo = np.where(gap > 0, lo, mid)
        sigma[solvable] = result

    used = np.where(solvable, sigma, _SIGMA_FLOOR)
    mu = np.exp(-shifted / used[:, None])
    return mu, rho, sigma


def _membership_sum(shifted: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return np.exp(-shifted / sigma[:, None]).sum(axis=1)


@register_graph_builder("fuzzy_knn")
class FuzzyKnnGraphBuilder(GraphBuilder):
    """Cosine kNN whose edge weights are the local memberships (``graph.k`` is the support).

    Neighbours are the canonical cosine kNN; the weight of ``i -> j`` is
    ``mu_ij`` of :func:`local_memberships` over ``d = max(0, 1 - cos)``. Rows
    are never padded, since the kNN always has ``k`` neighbours. Self-exclusion
    is mandatory: a self-neighbour at distance 0 would become ``rho_i`` and
    zero out the calibration.
    """

    def build(self, X: np.ndarray, ids: np.ndarray) -> Graph:
        if "k" not in self.graph_cfg:
            raise ConfigError("graph.k is missing; the 'fuzzy_knn' builder expects it")
        if not bool(self.graph_cfg.get("exclude_self", True)):
            raise ConfigError(
                "the 'fuzzy_knn' builder needs graph.exclude_self: true, got false; "
                "a self-neighbour at distance 0 would become the row's rho"
            )
        k = int(self.graph_cfg["k"])
        if k < 3:
            raise ValueError(f"k must be >= 3 for the membership calibration, got {k}")
        neighbors, _ = top_k_by_cosine(X, k)

        # Exact cosine of the chosen neighbours, then re-sorted: float32 ties in
        # the primitive may hide a different order in float64.
        cos = np.empty(neighbors.shape, dtype=np.float64)
        for start in range(0, X.shape[0], _BLOCK_ROWS):
            stop = min(start + _BLOCK_ROWS, X.shape[0])
            rows = X[start:stop].astype(np.float64)
            cos[start:stop] = np.einsum("id,ikd->ik", rows, X[neighbors[start:stop]])
        order = np.argsort(-cos, axis=1, kind="stable")
        neighbors = np.take_along_axis(neighbors, order, axis=1)
        cos = np.take_along_axis(cos, order, axis=1)

        mu, _, _ = local_memberships(np.maximum(0.0, 1.0 - cos))
        return Graph(neighbors=neighbors, weights=mu, ids=np.asarray(ids))


def symmetric_memberships(graph: Graph, conorm: str) -> csr_matrix:
    """Symmetric ``(N, N)`` membership matrix: ``T*(mu_ij, mu_ji)`` for every edge.

    ``conorm`` is a key of :data:`~musicsim.fuzzy.operators.T_CONORMS`. A pair
    present in one direction only is combined with 0, so ``maximum`` gives the
    directed value and the other two give a value at least as large.
    """
    if conorm not in T_CONORMS:
        raise ValueError(f"conorm is {conorm!r}; expected one of {sorted(T_CONORMS)}")
    return to_csr(graph, symmetrize=T_CONORMS[conorm], weights="weight")


def _check_symmetric(memberships: csr_matrix) -> None:
    if memberships.shape[0] != memberships.shape[1]:
        raise ValueError(f"memberships must be square, got shape {memberships.shape}")
    if (memberships != memberships.T).nnz:
        raise ValueError("memberships must be symmetric; build them with symmetric_memberships")


def alpha_cut_graph(memberships: csr_matrix, alpha: float) -> csr_matrix:
    """Binary symmetric adjacency of the edges with membership ``>= alpha``."""
    _check_symmetric(memberships)
    keep = alpha_cut(memberships.data, alpha)  # validates alpha and the [0, 1] range
    cut = memberships.copy()
    cut.data = keep.astype(np.float64)
    cut.eliminate_zeros()
    return cut


def edge_matching_alpha(memberships: csr_matrix, n_edges: int) -> float:
    """Largest ``alpha`` whose cut has at least ``n_edges`` undirected edges.

    It is the ``n_edges``-th largest membership among the undirected edges, so
    the cut has exactly ``n_edges`` edges when there are no ties at that value
    and more when there are.
    """
    _check_symmetric(memberships)
    upper = np.sort(triu(memberships, k=1).data)[::-1]
    if n_edges < 1 or n_edges > upper.size:
        raise ValueError(
            f"n_edges is {n_edges}; expected between 1 and the {upper.size} undirected edges"
        )
    return float(upper[n_edges - 1])


def dense_membership_block(memberships: csr_matrix, rows: np.ndarray) -> np.ndarray:
    """Dense ``(len(rows), N)`` float64 rows of the membership matrix.

    Meant as the primary score of a lexicographic ranking, so the caller picks
    the row blocks and memory stays bounded by ``len(rows) * N``.
    """
    rows = np.asarray(rows)
    n = memberships.shape[0]
    if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError(
            f"rows must be a 1-D integer array, got dtype {rows.dtype} shape {rows.shape}"
        )
    if rows.size and (rows.min() < 0 or rows.max() >= n):
        raise ValueError(f"rows must lie in [0, {n}), got range [{rows.min()}, {rows.max()}]")
    return memberships[rows].toarray()
