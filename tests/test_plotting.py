"""Tests for the structure and sensitivity figures: the plotted numbers, not that it draws."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

from musicsim.plotting import (
    plot_community_genre_matrix,
    plot_community_sizes,
    plot_k_occurrence,
    plot_robustness_curves,
    plot_sign_matrix,
    save_figure,
)


def test_k_occurrence_plots_the_complementary_distribution() -> None:
    # N_k = [0, 1, 1, 2, 4]: P(N_k >= 1) = 4/5, P(N_k >= 2) = 2/5, P(N_k >= 4) = 1/5.
    figure = plot_k_occurrence({"a": np.array([0, 1, 1, 2, 4]), "b": np.array([1, 1, 1, 1, 1])}, 5)
    (ax,) = figure.axes
    *lines, mean_marker = ax.lines  # one line per label, then the vertical line at k
    assert len(lines) == 2
    np.testing.assert_array_equal(lines[0].get_xdata(), [1, 2, 4])
    np.testing.assert_allclose(lines[0].get_ydata(), [0.8, 0.4, 0.2])
    np.testing.assert_allclose(lines[1].get_ydata(), [1.0])
    assert list(mean_marker.get_xdata()) == [5, 5]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a", "b"]
    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert ax.get_xlabel() and ax.get_ylabel()


def test_community_sizes_are_sorted_decreasing() -> None:
    figure = plot_community_sizes({"a": np.array([2, 7, 1]), "b": np.array([5])})
    (ax,) = figure.axes
    assert len(ax.lines) == 2
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), [1, 2, 3])
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [7, 2, 1])
    np.testing.assert_array_equal(ax.lines[1].get_ydata(), [5])
    assert ax.get_xlabel() and ax.get_ylabel()


def test_genre_matrix_rows_are_shares_ordered_by_community_size() -> None:
    # Community 5 has 3 nodes (genres 0, 0, 1); community 2 has 1 node (genre 1).
    figure = plot_community_genre_matrix(
        np.array([2, 5, 5, 5]), np.array([1, 0, 0, 1]), ["rock", "jazz", "pop"]
    )
    image, colorbar = figure.axes[0].images[0], figure.axes[1]
    np.testing.assert_allclose(image.get_array(), [[2 / 3, 1 / 3, 0.0], [0.0, 1.0, 0.0]])
    assert len(figure.axes) == 2  # the heat map and its colour bar
    assert colorbar.get_ylabel()
    assert [t.get_text() for t in figure.axes[0].get_xticklabels()] == ["rock", "jazz", "pop"]
    assert figure.axes[0].get_xlabel() and figure.axes[0].get_ylabel()


def test_genre_matrix_rejects_inconsistent_input() -> None:
    with pytest.raises(ValueError, match="same length"):
        plot_community_genre_matrix(np.array([0, 1]), np.array([0]), ["a"])
    with pytest.raises(ValueError, match="genre name"):
        plot_community_genre_matrix(np.array([0, 1]), np.array([0, 2]), ["a", "b"])


def test_empty_mappings_are_rejected() -> None:
    with pytest.raises(ValueError, match="n_k_by_label is empty"):
        plot_k_occurrence({}, 10)
    with pytest.raises(ValueError, match="sizes_by_label is empty"):
        plot_community_sizes({})


def test_save_figure_writes_png_and_pdf(tmp_path: Path) -> None:
    figure = plot_community_sizes({"a": np.array([3, 1])})
    written = save_figure(figure, tmp_path / "figures" / "sizes_fma.test")
    assert [p.name for p in written] == ["sizes_fma.test.png", "sizes_fma.test.pdf"]
    assert all(p.is_file() and p.stat().st_size > 0 for p in written)
    assert written[0].read_bytes()[:4] == b"\x89PNG" and written[1].read_bytes()[:4] == b"%PDF"


def _deltas(signs: dict[tuple[str, str, str, int], int], gallery: str = "fma_test") -> pd.DataFrame:
    """A variants_deltas.csv frame from ``{(graph, representation, metric, k): sign}``."""
    return pd.DataFrame(
        [
            {
                "representation": rep, "seed": 0, "reference": "mfcc", "gallery": gallery,
                "graph": graph, "metric": metric, "k": k, "delta": 0.1 * sign,
                "ci_low": 0.0, "ci_high": 0.0, "sign": sign, "n_resamples": 1000,
            }
            for (graph, rep, metric, k), sign in signs.items()
        ]
    )  # fmt: skip


# One sign of each kind, and the canonical row second so its position is not trivial.
_HAND_SIGNS = {
    ("knn5", "pca16", "R", 10): 1,
    ("knn5", "pca16", "MAP", 0): 0,
    ("knn5", "random", "R", 10): -1,
    ("knn5", "random", "MAP", 0): -1,
    ("knn10", "pca16", "R", 10): 0,
    ("knn10", "pca16", "MAP", 0): 1,
    ("knn10", "random", "R", 10): -1,
    ("knn10", "random", "MAP", 0): 0,
}


def test_sign_matrix_places_each_sign_in_its_cell_and_colour() -> None:
    figure = plot_sign_matrix(_deltas(_HAND_SIGNS))
    ax = figure.axes[0]
    image = ax.images[0]
    np.testing.assert_array_equal(image.get_array(), [[1, 0, -1, -1], [0, 1, -1, 0]])
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "pca16 vs mfcc: R@10", "pca16 vs mfcc: MAP", "random vs mfcc: R@10", "random vs mfcc: MAP",
    ]  # fmt: skip
    colours = {s: image.cmap(image.norm(s)) for s in (-1, 0, 1)}
    assert colours[-1] == to_rgba("#D55E00") and colours[1] == to_rgba("#0072B2")
    assert len(set(colours.values())) == 3
    assert len(ax.get_legend().get_texts()) == 3
    assert ax.get_xlabel() and ax.get_ylabel()


def test_sign_matrix_marks_the_canonical_row() -> None:
    ax = plot_sign_matrix(_deltas(_HAND_SIGNS)).axes[0]
    labels = ax.get_yticklabels()
    assert [t.get_text() for t in labels] == ["knn5", "knn10 (canonical)"]
    assert labels[1].get_fontweight() == "bold" and labels[0].get_fontweight() == "normal"
    (frame,) = [p for p in ax.patches if isinstance(p, Rectangle) and not p.get_fill()]
    assert frame.get_xy() == (-0.5, 0.5) and frame.get_width() == 4 and frame.get_height() == 1
    # One white rule between the two comparisons, none between metrics of a comparison.
    assert [line.get_xdata()[0] for line in ax.lines] == [1.5]


def test_sign_matrix_rejects_inconsistent_frames() -> None:
    with pytest.raises(ValueError, match="empty"):
        plot_sign_matrix(_deltas({}).reindex(columns=["gallery", "sign"]))
    two_galleries = pd.concat(
        [_deltas(_HAND_SIGNS), _deltas(_HAND_SIGNS, gallery="fma_all")], ignore_index=True
    )
    with pytest.raises(ValueError, match="single gallery"):
        plot_sign_matrix(two_galleries)
    with pytest.raises(ValueError, match="no cell"):
        plot_sign_matrix(_deltas({**_HAND_SIGNS, ("knn20", "pca16", "R", 10): 1}))
    with pytest.raises(ValueError, match="sign values"):
        plot_sign_matrix(_deltas({("knn10", "pca16", "R", 10): 2}))
    repeated = _deltas(_HAND_SIGNS)
    with pytest.raises(ValueError, match="repeated"):
        plot_sign_matrix(pd.concat([repeated, repeated.iloc[:1]], ignore_index=True))


def _robustness() -> pd.DataFrame:
    """robustness.csv rows: two representations, identity plus noise (3 levels) and gain (2)."""
    rows = []
    for rep, offset in (("mfcc", 0.0), ("mfcc_pca32", 0.05)):
        rows.append(("identity", 0.0, rep, 1.0, 1.0, 1.0, "jaccard@10"))
        rows.append(("identity", 0.0, rep, 3.0, np.nan, np.nan, "self_rank_median"))
        for condition, level, value in (
            ("noise", 30.0, 0.9), ("noise", 10.0, 0.5), ("noise", 20.0, 0.7),
            ("gain", -6.0, 0.95), ("gain", 6.0, 0.97),
        ):  # fmt: skip
            v = value - offset
            rows.append((condition, level, rep, v, v - 0.02, v + 0.02, "jaccard@10"))
            rows.append((condition, level, rep, 10 * level, np.nan, np.nan, "self_rank_median"))
    frame = pd.DataFrame(
        rows,
        columns=["condition", "level", "representation", "value", "ci_low", "ci_high", "metric"],
    )
    frame["seed"] = 0
    frame["gallery"] = "fma_test"
    return frame


def test_robustness_curves_have_one_panel_per_perturbation() -> None:
    figure = plot_robustness_curves(_robustness(), "jaccard@10")
    assert [ax.get_title() for ax in figure.axes] == ["noise", "gain"]
    noise = figure.axes[0]
    curves, identity_lines = noise.lines[:2], noise.lines[2:]
    assert len(curves) == 2 and len(identity_lines) == 2
    np.testing.assert_array_equal(curves[0].get_xdata(), [10, 20, 30])  # sorted by level
    np.testing.assert_allclose(curves[0].get_ydata(), [0.5, 0.7, 0.9])
    np.testing.assert_allclose(curves[1].get_ydata(), [0.45, 0.65, 0.85])
    assert all(line.get_linestyle() == "--" for line in identity_lines)
    assert [list(line.get_ydata()) for line in identity_lines] == [[1.0, 1.0], [1.0, 1.0]]
    assert identity_lines[1].get_color() == curves[1].get_color()
    assert len(noise.collections) == 2  # one interval band per representation
    assert noise.get_xlabel() == "SNR (dB)" and noise.get_ylabel() == "jaccard@10"
    assert [t.get_text() for t in noise.get_legend().get_texts()] == [
        "mfcc", "mfcc_pca32", "identity (dashed)",
    ]  # fmt: skip


def test_robustness_curves_without_interval_draw_no_band() -> None:
    figure = plot_robustness_curves(_robustness(), "self_rank_median")
    assert all(len(ax.collections) == 0 for ax in figure.axes)
    assert [list(line.get_ydata()) for line in figure.axes[1].lines[2:]] == [[3.0, 3.0]] * 2


def test_robustness_curves_reject_incomplete_frames() -> None:
    frame = _robustness()
    with pytest.raises(ValueError, match="no rows of metric"):
        plot_robustness_curves(frame, "delta_R@10")
    with pytest.raises(ValueError, match="no 'jaccard@10' rows for \\['identity'\\]"):
        plot_robustness_curves(
            frame[~((frame["condition"] == "identity") & (frame["representation"] == "mfcc"))],
            "jaccard@10",
        )
    with pytest.raises(ValueError, match="only the 'identity' condition"):
        plot_robustness_curves(frame[frame["condition"] == "identity"], "jaccard@10")
    with pytest.raises(ValueError, match="repeated"):
        plot_robustness_curves(pd.concat([frame, frame.iloc[:1]]), "jaccard@10")


def test_sensitivity_figures_are_saved(tmp_path: Path) -> None:
    written = save_figure(plot_sign_matrix(_deltas(_HAND_SIGNS)), tmp_path / "sign_matrix_fma_test")
    written += save_figure(
        plot_robustness_curves(_robustness(), "jaccard@10"), tmp_path / "robustness_jaccard@10"
    )
    assert [p.name for p in written] == [
        "sign_matrix_fma_test.png", "sign_matrix_fma_test.pdf",
        "robustness_jaccard@10.png", "robustness_jaccard@10.pdf",
    ]  # fmt: skip
    assert all(p.is_file() and p.stat().st_size > 0 for p in written)


def test_plotting_leaves_global_state_alone() -> None:
    before = dict(matplotlib.rcParams)
    plot_k_occurrence({"a": np.array([1, 2])}, 1)
    assert dict(matplotlib.rcParams) == before
