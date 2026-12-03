"""Figures for the graph-structure and sensitivity evaluations.

Every function builds a :class:`matplotlib.figure.Figure` through the object-oriented
API (``Figure`` plus an Agg canvas) and never touches ``pyplot``: there is no global
figure registry to leak from, no current-figure state to depend on, and no display
backend to choose, so the same code runs in a test, in a batch job on a server and
inside a notebook. The price is that nothing is shown interactively; the figures are
meant to be written to disk with :func:`save_figure`.

The look is defined once, in :data:`STYLE` and :data:`PALETTE`, and applied to each
figure with :func:`matplotlib.rc_context`, so the process-wide matplotlib settings
are left as found. The palette is the Okabe-Ito one, chosen because its colours
stay distinguishable under the common forms of colour blindness; lines also differ
in marker so a greyscale print still tells them apart.

The two sensitivity figures read the evaluators' CSV frames as they are written
(``variants_deltas.csv`` and ``robustness.csv``) instead of taking arrays, so a
figure can be redrawn from a finished run without rerunning anything. They check
the frame they get and refuse an incomplete one: a missing cell of the sign
matrix drawn as "inconclusive", or a robustness panel without its ``identity``
baseline, would be read as a result.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

__all__ = [
    "PALETTE",
    "STYLE",
    "plot_community_genre_matrix",
    "plot_community_sizes",
    "plot_k_occurrence",
    "plot_robustness_curves",
    "plot_sign_matrix",
    "save_figure",
]

#: Okabe-Ito colours, in the order lines are assigned to representations.
PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#000000",
)

_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")

#: The matplotlib settings every figure of this module is drawn with.
STYLE: dict[str, object] = {
    "figure.figsize": (6.4, 4.4),
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
}


#: Graph variant every other one is compared with in the sign matrix.
_CANONICAL_GRAPH = "knn10"

#: Sign -> (legend label, colour): Okabe-Ito vermillion and blue around a neutral grey.
_SIGN_STATES: dict[int, tuple[str, str]] = {
    -1: ("Negative (CI below 0)", "#D55E00"),
    0: ("Inconclusive (CI contains 0)", "#DDDDDD"),
    1: ("Positive (CI above 0)", "#0072B2"),
}

#: x-axis label of each perturbation, in the unit its ``level`` is written in.
_LEVEL_LABELS: dict[str, str] = {
    "noise": "SNR (dB)",
    "gain": "Gain (dB)",
    "pitch": "Pitch shift (semitones)",
    "tempo": "Tempo factor",
    "crop": "Seconds kept",
}

_IDENTITY = "identity"
_PANELS_PER_ROW = 3


def _canvas_figure(figsize: tuple[float, float] | None = None) -> Figure:
    """An empty figure with an Agg canvas attached (call inside ``rc_context``)."""
    figure = Figure(figsize=figsize)
    FigureCanvasAgg(figure)
    return figure


def _new_figure() -> tuple[Figure, matplotlib.axes.Axes]:
    """A figure with one axes and an Agg canvas attached (call inside ``rc_context``)."""
    figure = _canvas_figure()
    return figure, figure.add_subplot(1, 1, 1)


def _single_value(frame: pd.DataFrame, column: str, what: str) -> object:
    values = frame[column].unique()
    if len(values) != 1:
        raise ValueError(f"{what} must hold a single {column}, got {sorted(map(str, values))}")
    return values[0]


def _metric_label(metric: str, k: int) -> str:
    """``R@10``, ``nDCG@10``; MAP carries the sentinel k = 0 and no suffix."""
    return f"{metric}@{k}" if k else metric


def _style_of(position: int) -> dict[str, object]:
    """Colour and marker of the ``position``-th line; both wrap around when exhausted."""
    return {
        "color": PALETTE[position % len(PALETTE)],
        "marker": _MARKERS[position % len(_MARKERS)],
    }


def _require_series(series_by_label: Mapping[str, np.ndarray], name: str) -> None:
    if not series_by_label:
        raise ValueError(f"{name} is empty; expected at least one representation to draw")


def plot_k_occurrence(n_k_by_label: Mapping[str, np.ndarray], k: int) -> Figure:
    """Complementary distribution of the k-occurrence, log-log, one line per label.

    For each value ``x >= 1`` the line gives the fraction of nodes whose k-occurrence
    is at least ``x``. A heavy right tail is hubness. Nodes with k-occurrence 0
    (anti-hubs) cannot sit on a log axis and are left out of the plot, though they
    still count in the denominator, so the line starts at one minus their fraction.
    The dotted vertical line is the mean k-occurrence, which is ``k`` in any k-NN
    graph without padding.
    """
    _require_series(n_k_by_label, "n_k_by_label")
    with matplotlib.rc_context(STYLE):
        figure, ax = _new_figure()
        for position, (label, n_k) in enumerate(n_k_by_label.items()):
            n_k = np.asarray(n_k)
            values, counts = np.unique(n_k[n_k >= 1], return_counts=True)
            # counts of nodes with N_k >= value: reverse cumulative sum over sorted values.
            survival = counts[::-1].cumsum()[::-1] / len(n_k)
            ax.plot(
                values,
                survival,
                label=label,
                linestyle="-",
                linewidth=1.2,
                markersize=3,
                **_style_of(position),
            )
        ax.axvline(k, color="grey", linestyle=":", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("k-occurrence $N_k$")
        ax.set_ylabel("Fraction of nodes with k-occurrence $\\geq N_k$")
        ax.set_title(f"k-occurrence distribution (k = {k})")
        ax.legend()
        figure.tight_layout()
    return figure


def plot_community_sizes(sizes_by_label: Mapping[str, np.ndarray]) -> Figure:
    """Community sizes in decreasing order (rank-size plot), one line per label.

    The x axis is the rank of the community and the y axis its number of nodes, both
    logarithmic: a graph that fragments into many small communities falls steeply, a
    graph dominated by a giant community starts high and drops at once.
    """
    _require_series(sizes_by_label, "sizes_by_label")
    with matplotlib.rc_context(STYLE):
        figure, ax = _new_figure()
        for position, (label, sizes) in enumerate(sizes_by_label.items()):
            ordered = np.sort(np.asarray(sizes))[::-1]
            ax.plot(
                np.arange(1, len(ordered) + 1),
                ordered,
                label=label,
                linestyle="-",
                linewidth=1.2,
                markersize=3,
                **_style_of(position),
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Community rank (largest first)")
        ax.set_ylabel("Community size (nodes)")
        ax.set_title("Community sizes")
        ax.legend()
        figure.tight_layout()
    return figure


def plot_community_genre_matrix(
    communities: np.ndarray, genres: np.ndarray, genre_names: Sequence[str]
) -> Figure:
    """Heat map of the genre make-up of every community.

    ``communities`` and ``genres`` hold one integer per node (community id, genre
    code); ``genre_names[c]`` is the name of genre code ``c``. Each row is a
    community, ordered from the largest down (ties by id), each column a genre, and
    each cell the share of that community's nodes with that genre, so rows sum to 1.
    A graph whose communities follow the genres shows one dark cell per row.
    """
    communities = np.asarray(communities)
    genres = np.asarray(genres)
    if communities.shape != genres.shape or communities.ndim != 1:
        raise ValueError(
            f"communities {communities.shape} and genres {genres.shape} must be "
            "one-dimensional arrays of the same length"
        )
    if len(genres) and (genres.min() < 0 or genres.max() >= len(genre_names)):
        raise ValueError(
            f"genre codes span [{genres.min()}, {genres.max()}] but only "
            f"{len(genre_names)} genre name(s) were given"
        )
    community_ids, community_rows = np.unique(communities, return_inverse=True)
    counts = np.zeros((len(community_ids), len(genre_names)))
    np.add.at(counts, (community_rows, genres), 1.0)
    sizes = counts.sum(axis=1)
    order = np.lexsort((community_ids, -sizes))  # largest first, ties by community id
    shares = counts[order] / sizes[order, None]
    with matplotlib.rc_context(STYLE):
        figure, ax = _new_figure()
        ax.grid(False)
        image = ax.imshow(shares, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_xticks(
            np.arange(len(genre_names)), labels=list(genre_names), rotation=45, ha="right"
        )
        ax.set_xlabel("Genre")
        ax.set_ylabel("Community (largest first)")
        ax.set_title("Genre composition of the communities")
        colorbar = figure.colorbar(image, ax=ax)
        colorbar.set_label("Share of the community's nodes")
        figure.tight_layout()
    return figure


def plot_sign_matrix(deltas: pd.DataFrame) -> Figure:
    """Sign of every delta between representations, one row per graph variant.

    ``deltas`` is the frame of ``variants_deltas.csv`` restricted to one gallery.
    Rows are the graph variants and columns the comparisons (``representation``
    against ``reference``) crossed with the metrics, both in the order the frame
    lists them; white vertical rules separate the comparisons. Each cell takes one
    of three colours: negative or positive when the interval excludes 0,
    inconclusive when it contains it. The canonical variant (``knn10``) is framed
    and its label set in bold: a conclusion is robust when every row of a column
    has the colour of that one.

    An empty frame, more than one gallery, a sign outside {-1, 0, 1}, a repeated
    cell or a missing one raise ``ValueError``.
    """
    if deltas.empty:
        raise ValueError(
            "deltas is empty; expected the rows of variants_deltas.csv for one gallery"
        )
    gallery = _single_value(deltas, "gallery", "the sign matrix")
    unknown = set(deltas["sign"].tolist()) - set(_SIGN_STATES)
    if unknown:
        raise ValueError(f"sign values {sorted(unknown)} found; expected -1, 0 or 1")
    keys = ["graph", "representation", "reference", "metric", "k"]
    repeated = deltas.duplicated(keys)
    if repeated.any():
        raise ValueError(
            f"repeated cell in the sign matrix: {deltas.loc[repeated, keys].iloc[0].to_dict()}; "
            "expected one row per graph, comparison and metric"
        )

    graphs = list(pd.unique(deltas["graph"]))
    keys_in_order = zip(
        deltas["representation"], deltas["reference"], deltas["metric"], deltas["k"], strict=True
    )
    columns = list(dict.fromkeys(keys_in_order))
    row_of = {graph: i for i, graph in enumerate(graphs)}
    column_of = {column: j for j, column in enumerate(columns)}
    signs = np.full((len(graphs), len(columns)), np.nan)
    for row in deltas.itertuples(index=False):
        column = (row.representation, row.reference, row.metric, row.k)
        signs[row_of[row.graph], column_of[column]] = row.sign
    if np.isnan(signs).any():
        i, j = np.argwhere(np.isnan(signs))[0]
        raise ValueError(
            f"the sign matrix has no cell for graph {graphs[i]!r} and comparison "
            f"{columns[j]}; expected every graph to cover every comparison and metric"
        )

    column_labels = [
        f"{representation} vs {reference}: {_metric_label(metric, int(k))}"
        for representation, reference, metric, k in columns
    ]
    row_labels = [f"{g} (canonical)" if g == _CANONICAL_GRAPH else g for g in graphs]
    width = max(float(STYLE["figure.figsize"][0]), 3.5 + 0.3 * len(columns))
    height = 2.8 + 0.35 * len(graphs)
    states = sorted(_SIGN_STATES)
    with matplotlib.rc_context(STYLE):
        figure = _canvas_figure((width, height))
        ax = figure.add_subplot(1, 1, 1)
        ax.grid(False)
        ax.imshow(
            signs,
            aspect="auto",
            cmap=ListedColormap([_SIGN_STATES[s][1] for s in states]),
            norm=BoundaryNorm([s - 0.5 for s in states] + [states[-1] + 0.5], len(states)),
        )
        ax.set_xticks(np.arange(len(columns)), labels=column_labels, rotation=90)
        ax.set_yticks(np.arange(len(graphs)), labels=row_labels)
        for j in range(1, len(columns)):
            if columns[j][:2] != columns[j - 1][:2]:
                ax.axvline(j - 0.5, color="white", linewidth=2.0)
        if _CANONICAL_GRAPH in row_of:
            i = row_of[_CANONICAL_GRAPH]
            ax.get_yticklabels()[i].set_fontweight("bold")
            ax.add_patch(
                Rectangle(
                    (-0.5, i - 0.5), len(columns), 1.0,
                    fill=False, edgecolor="black", linewidth=1.5,
                )
            )  # fmt: skip
        ax.set_xlabel("Comparison and metric")
        ax.set_ylabel("Graph variant")
        ax.set_title(f"Sign of the delta between representations ({gallery})")
        ax.legend(
            handles=[
                Patch(facecolor=_SIGN_STATES[s][1], edgecolor="grey", label=_SIGN_STATES[s][0])
                for s in states
            ],
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
        )
        figure.tight_layout()
    return figure


def plot_robustness_curves(robustness: pd.DataFrame, metric: str) -> Figure:
    """One panel per perturbation: ``metric`` against the perturbation level.

    ``robustness`` is the frame of ``robustness.csv`` (one gallery). Each panel
    has one line per representation with a band for its interval where
    ``ci_low`` and ``ci_high`` are given (the self-rank summaries have none). The
    ``identity`` condition is not a point on the level axis, since it has no
    level in any perturbation's unit: it is drawn in every panel as a dashed
    horizontal line in the colour of its representation, so the distance
    between a curve and its dashed line is what the perturbation changed. For
    ``jaccard@10`` that line sits at 1 and for the ``delta_*`` metrics at 0.

    No row of ``metric``, more than one gallery, a representation without its
    ``identity`` row or without some condition, a repeated ``(representation,
    condition, level)`` or no condition besides ``identity`` raise ``ValueError``.
    """
    rows = robustness[robustness["metric"] == metric]
    if rows.empty:
        raise ValueError(
            f"no rows of metric {metric!r}; expected one of {sorted(robustness['metric'].unique())}"
        )
    gallery = _single_value(rows, "gallery", "the robustness frame")
    repeated = rows.duplicated(["representation", "condition", "level"])
    if repeated.any():
        raise ValueError(
            f"repeated rows of {metric!r}: "
            f"{rows.loc[repeated, ['representation', 'condition', 'level']].iloc[0].to_dict()}; "
            "expected one row per representation, condition and level"
        )
    representations = list(pd.unique(rows["representation"]))
    conditions = [c for c in pd.unique(rows["condition"]) if c != _IDENTITY]
    if not conditions:
        raise ValueError(f"only the {_IDENTITY!r} condition was given; nothing to draw")
    present = set(zip(rows["representation"], rows["condition"], strict=True))
    for label in representations:
        lacking = [c for c in [_IDENTITY, *conditions] if (label, c) not in present]
        if lacking:
            raise ValueError(
                f"representation {label!r} has no {metric!r} rows for {lacking}; "
                f"expected every representation under {[_IDENTITY, *conditions]}"
            )
    identity = rows[rows["condition"] == _IDENTITY].set_index("representation")["value"]

    n_columns = min(len(conditions), _PANELS_PER_ROW)
    n_rows = -(-len(conditions) // n_columns)
    with matplotlib.rc_context(STYLE):
        figure = _canvas_figure((3.4 * n_columns, 2.9 * n_rows + 0.6))
        axes = [figure.add_subplot(n_rows, n_columns, i + 1) for i in range(len(conditions))]
        for i, (ax, condition) in enumerate(zip(axes, conditions, strict=True)):
            for position, label in enumerate(representations):
                curve = rows[
                    (rows["condition"] == condition) & (rows["representation"] == label)
                ].sort_values("level")
                style = _style_of(position)
                ax.plot(
                    curve["level"].to_numpy(),
                    curve["value"].to_numpy(),
                    label=label,
                    linestyle="-",
                    linewidth=1.2,
                    markersize=4,
                    **style,
                )
                with_ci = curve[curve[["ci_low", "ci_high"]].notna().all(axis=1)]
                if not with_ci.empty:
                    ax.fill_between(
                        with_ci["level"].to_numpy(),
                        with_ci["ci_low"].to_numpy(),
                        with_ci["ci_high"].to_numpy(),
                        color=style["color"],
                        alpha=0.2,
                        linewidth=0,
                    )
            for position, label in enumerate(representations):
                ax.axhline(
                    identity[label],
                    color=_style_of(position)["color"],
                    linestyle="--",
                    linewidth=0.9,
                )
            levels = np.sort(rows.loc[rows["condition"] == condition, "level"].unique())
            ax.set_xticks(levels, labels=[f"{level:g}" for level in levels])
            ax.set_title(condition)
            ax.set_xlabel(_LEVEL_LABELS.get(condition, "Level"))
            if i % n_columns == 0:
                ax.set_ylabel(metric)
        handles = list(axes[0].lines[: len(representations)])
        handles.append(Line2D([], [], color="grey", linestyle="--", label=f"{_IDENTITY} (dashed)"))
        axes[0].legend(handles=handles)
        figure.suptitle(f"{metric} under audio perturbations ({gallery})")
        figure.tight_layout()
    return figure


def save_figure(figure: Figure, path_without_suffix: Path) -> list[Path]:
    """Write ``figure`` as ``.png`` and ``.pdf`` next to each other; return both paths.

    The parent directory is created if missing. The suffixes are appended to the
    name as given, so a name that already contains a dot keeps it.
    """
    path_without_suffix = Path(path_without_suffix)
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in (".png", ".pdf"):
        target = path_without_suffix.parent / (path_without_suffix.name + suffix)
        figure.savefig(target)
        written.append(target)
    return written
