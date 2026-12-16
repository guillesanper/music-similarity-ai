"""Grouped cross-validation folds over the MagnaTagATune similarity constraints.

A model trained on the 860 constraints of :mod:`musicsim.datasets.mtt_triplets`
can only be tested on constraints it did not see, so they are split into folds
for cross-validation, ten as in Wolff et al. (2012; key ``Wolff2012`` in
``docs/sources.md``). The unit of the split is not the constraint, nor the
triplet, but the **connected component of clips**: two triplets that share a
clip are linked, and splitting them would let that clip reach the test fold
through training. Every clip therefore lands in exactly one fold, and so do the
constraints of a triplet, which share all three clips. On the real CSV there are
319 components, the largest of 7 clips and 8 constraints, so no giant component
swallows the corpus.

**Grouping by song.** MTT cuts every song into several clips, and two clips of
one song can sit in different components: split that way, a test clip has a
sibling from the same recording in training. With the 319 components alone,
about a fifth of the test clips (19.6-19.8 % with the seeds 0, 1 and 2) shared a
song with the training side of their fold, and about 48 % of the constraints had
such a clip. A constraints frame may therefore carry the group of each of its
clips in :data:`GROUP_COLUMNS` (:func:`with_clip_groups`), and clips of the same
group are then linked too; :func:`clip_songs` gives the songs of
``clip_info_final.csv``. Grouped by song there are 210 components, the largest
of 32 clips and 29 constraints, and no song spans two folds. The groups travel
with the frame, so any split of a subset of it, such as the inner folds of the
nested selection, keeps them together as well. A frame without the columns is
split exactly as before.

**Artists still cross folds.** Grouping by artist would link every constrained
clip into a single component of all 860 constraints (214 artists), so no split
of it can exist. Grouped by song, 93.7-95.2 % of the test clips (seeds 0, 1 and
2) still share an artist with the training side of their fold, and so does at
least one clip of every constraint. This is a documented limitation of the
protocol, not corrected.

**Component ids.** Components are numbered from 0 in increasing order of the
smallest ``triplet_id`` they contain, so the same constraints always yield the
same ids, whatever the row order (our own choice; any deterministic order would
do).

**Balancing.** The folds are balanced by number of constraints, since that is
what each fold trains and tests on. Components are shuffled with the caller's
generator and then dealt, largest first (stable sort, so the shuffle orders
components of equal size), each to the fold with the fewest constraints so far;
ties go to the lowest fold. This is the classic longest-first greedy rule for
balancing loads (our own choice). The shuffle is what makes folds differ between
seeds.

**Balance criterion.** Fixed before looking at any result: no fold may deviate
from the mean size ``n_constraints / n_folds`` by more than ``max_imbalance``
(10 % in ``configs/datasets/mtt.yaml``). A split that misses it, or a component
with more constraints than a mean fold, is an explicit :class:`DatasetError`
that asks for fewer folds: the number of folds is never lowered silently.

Everything here is pure; the generator comes from :mod:`musicsim.seeding`
under the caller's own stream name.
"""

from __future__ import annotations

import logging
from numbers import Integral

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from musicsim.datasets.base import DatasetError

__all__ = [
    "COMPONENT_COLUMN",
    "FOLD_COLUMN",
    "GROUP_BY_COMPONENT",
    "GROUP_BY_OPTIONS",
    "GROUP_BY_SONG",
    "GROUP_COLUMNS",
    "MIN_FOLDS",
    "SONG_COLUMN",
    "clip_songs",
    "constraint_components",
    "constraint_folds",
    "with_clip_groups",
]

logger = logging.getLogger(__name__)

#: Name of the series returned by :func:`constraint_components`.
COMPONENT_COLUMN = "component"

#: Name of the series returned by :func:`constraint_folds`.
FOLD_COLUMN = "fold"

#: Fewest folds a cross-validation can have: one to test, at least one to train.
MIN_FOLDS = 2

#: ``group_by`` value of the ``folds`` section: connected components of clips only.
GROUP_BY_COMPONENT = "component"

#: ``group_by`` value of the ``folds`` section: components joined by song.
GROUP_BY_SONG = "song"

#: Accepted values of ``group_by``. Not ``artist``: see the module docstring.
GROUP_BY_OPTIONS: tuple[str, ...] = (GROUP_BY_COMPONENT, GROUP_BY_SONG)

#: Optional columns of a constraints frame: the group of its anchor, pos and neg clip.
GROUP_COLUMNS: tuple[str, ...] = ("anchor_group", "pos_group", "neg_group")

#: Name of the series returned by :func:`clip_songs`.
SONG_COLUMN = "song"

#: The columns of a constraints frame that the split reads.
_CLIP_COLUMNS: tuple[str, ...] = ("anchor", "pos", "neg")
_REQUIRED_COLUMNS: tuple[str, ...] = (*_CLIP_COLUMNS, "triplet_id")

#: The columns of ``clip_info_final.csv`` that :func:`clip_songs` reads. A song
#: is its ``original_url``, the full track it was cut from; among the clips with
#: audio it matches (artist, album, track_number) one to one.
_CLIP_INFO_COLUMNS: tuple[str, ...] = ("clip_id", "original_url", "mp3_path")


def clip_songs(clip_info: pd.DataFrame) -> pd.Series:
    """The song id of every clip with audio in ``clip_info``, indexed by ``clip_id``.

    ``clip_info`` is ``clip_info_final.csv`` as read by pandas, with at least
    the columns ``clip_id, original_url, mp3_path``. Rows without an
    ``mp3_path`` have no audio and are left out, as from the index. Song ids
    number the distinct ``original_url`` values from 0 in alphabetical order,
    so the same CSV always yields the same ids. Raises :class:`DatasetError` if
    a column is missing or a clip with audio has no ``original_url``.
    """
    missing = [column for column in _CLIP_INFO_COLUMNS if column not in clip_info.columns]
    if missing:
        raise DatasetError(
            f"clip_info is missing columns {missing}; expected {list(_CLIP_INFO_COLUMNS)}"
        )
    with_audio = clip_info[clip_info["mp3_path"].notna()]
    no_song = with_audio.loc[with_audio["original_url"].isna(), "clip_id"]
    if len(no_song):
        raise DatasetError(
            f"{len(no_song)} clip(s) with an mp3_path have no original_url, "
            f"e.g. {no_song.head(3).tolist()}; expected one for every clip with audio"
        )
    urls = with_audio["original_url"].astype(str)
    songs = pd.Categorical(urls, categories=sorted(urls.unique())).codes.astype(np.int64)
    return pd.Series(
        songs,
        index=pd.Index(with_audio["clip_id"].to_numpy(dtype=np.int64), name="clip_id"),
        name=SONG_COLUMN,
    )


def with_clip_groups(constraints: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """``constraints`` with the group of its three clips in :data:`GROUP_COLUMNS`.

    ``groups`` maps clip id (its index) to any hashable group, such as the song
    ids of :func:`clip_songs`. The result is a copy with the same index; split
    by :func:`constraint_folds`, clips of one group stay in one fold. Raises
    :class:`DatasetError` if a clip of the constraints has no group.
    """
    clips = constraints[list(_CLIP_COLUMNS)].to_numpy(dtype=np.int64)
    ungrouped = np.setdiff1d(np.unique(clips), groups.index.to_numpy())
    if len(ungrouped):
        raise DatasetError(
            f"{len(ungrouped)} clip(s) of the constraints have no group, "
            f"e.g. {ungrouped[:3].tolist()}"
        )
    grouped = constraints.copy()
    for clip_column, group_column in zip(_CLIP_COLUMNS, GROUP_COLUMNS, strict=True):
        grouped[group_column] = groups.loc[grouped[clip_column].to_numpy()].to_numpy()
    return grouped


def constraint_components(constraints: pd.DataFrame) -> pd.Series:
    """The connected component of clips of every constraint, aligned with ``constraints``.

    ``constraints`` has at least the columns ``anchor, pos, neg, triplet_id``
    of :func:`musicsim.datasets.mtt_triplets.derive_constraints`. Two clips are
    connected when they appear in the same constraint and, if the frame has the
    :data:`GROUP_COLUMNS` of :func:`with_clip_groups`, when they share a group.
    Ids are numbered from 0 by the smallest ``triplet_id`` of each component.
    Raises :class:`DatasetError` if a column is missing, or if the group
    columns are incomplete, empty somewhere or give one clip two groups.
    """
    missing = [column for column in _REQUIRED_COLUMNS if column not in constraints.columns]
    if missing:
        raise DatasetError(
            f"constraints are missing columns {missing}; expected {list(_REQUIRED_COLUMNS)}"
        )
    if constraints.empty:
        return pd.Series([], index=constraints.index, dtype=np.int64, name=COMPONENT_COLUMN)

    clips = constraints[list(_CLIP_COLUMNS)].to_numpy(dtype=np.int64)
    unique_clips, codes = np.unique(clips, return_inverse=True)
    codes = codes.reshape(clips.shape)
    sources = [codes[:, 0], codes[:, 0]]
    targets = [codes[:, 1], codes[:, 2]]
    n_nodes = len(unique_clips)
    group_codes = _group_codes(constraints, codes)
    if group_codes is not None:
        # Every group is one more node, linked to each of its clips.
        sources.append(codes.ravel())
        targets.append(n_nodes + group_codes)
        n_nodes += int(group_codes.max()) + 1
    sources_all = np.concatenate(sources)
    targets_all = np.concatenate(targets)
    graph = sparse.coo_matrix(
        (np.ones(len(sources_all), dtype=np.int8), (sources_all, targets_all)),
        shape=(n_nodes, n_nodes),
    )
    _, clip_labels = connected_components(graph, directed=False)
    raw = clip_labels[codes[:, 0]]

    first_triplet = pd.Series(constraints["triplet_id"].to_numpy(dtype=np.int64)).groupby(raw).min()
    ordered = first_triplet.sort_values(kind="stable").index.to_numpy()
    renumber = np.empty(len(ordered), dtype=np.int64)
    renumber[ordered] = np.arange(len(ordered))
    return pd.Series(renumber[raw], index=constraints.index, name=COMPONENT_COLUMN)


def constraint_folds(
    constraints: pd.DataFrame,
    *,
    n_folds: int,
    max_imbalance: float,
    generator: np.random.Generator,
) -> pd.Series:
    """The fold, 0 to ``n_folds - 1``, of every constraint, aligned with ``constraints``.

    Whole components go to one fold (:func:`constraint_components`), balanced
    by number of constraints as the module docstring explains. Raises
    :class:`ValueError` if ``n_folds`` is not an integer between
    :data:`MIN_FOLDS` and the number of components, or ``max_imbalance`` is not
    in (0, 1); :class:`DatasetError` if a component is larger than a mean fold
    or the folds deviate from the mean size by more than ``max_imbalance``.
    """
    components = constraint_components(constraints)
    n_components = int(components.nunique())
    if (
        isinstance(n_folds, bool)
        or not isinstance(n_folds, Integral)
        or not MIN_FOLDS <= n_folds <= n_components
    ):
        raise ValueError(
            f"n_folds must be an integer between {MIN_FOLDS} and the number of "
            f"components ({n_components}), got {n_folds!r}"
        )
    if not 0 < max_imbalance < 1:
        raise ValueError(f"max_imbalance must be in (0, 1), got {max_imbalance!r}")

    labels = components.to_numpy()
    sizes = np.bincount(labels, minlength=n_components)
    mean_size = len(constraints) / n_folds
    largest = int(sizes.argmax())
    if sizes[largest] > mean_size:
        raise DatasetError(
            f"component {largest} has {int(sizes[largest])} constraints, more than a "
            f"mean fold of {mean_size:.1f} with n_folds={n_folds}; no grouped split can "
            "be balanced, lower n_folds"
        )

    fold_of_component = _deal(sizes, n_folds, generator)
    fold_sizes = np.bincount(fold_of_component, weights=sizes, minlength=n_folds).astype(np.int64)
    deviation = float(np.abs(fold_sizes - mean_size).max() / mean_size)
    if deviation > max_imbalance:
        raise DatasetError(
            f"the {n_folds} folds have {fold_sizes.tolist()} constraints, up to "
            f"{deviation:.1%} away from the mean {mean_size:.1f}; the criterion allows "
            f"{max_imbalance:.1%}, lower n_folds"
        )
    logger.info(
        "%d constraints in %d components split into %d folds of %s constraints "
        "(largest deviation from the mean %.1f%%)",
        len(constraints),
        n_components,
        n_folds,
        fold_sizes.tolist(),
        100 * deviation,
    )
    return pd.Series(fold_of_component[labels], index=constraints.index, name=FOLD_COLUMN)


def _group_codes(constraints: pd.DataFrame, clip_codes: np.ndarray) -> np.ndarray | None:
    """Group code of every clip occurrence, raveled like ``clip_codes``; ``None`` without groups."""
    present = [column for column in GROUP_COLUMNS if column in constraints.columns]
    if not present:
        return None
    if len(present) != len(GROUP_COLUMNS):
        raise DatasetError(
            f"constraints have the group columns {present} only; expected all of "
            f"{list(GROUP_COLUMNS)} or none"
        )
    groups = constraints[list(GROUP_COLUMNS)].to_numpy(dtype=object).ravel()
    if pd.isna(groups).any():
        raise DatasetError(f"constraints have empty values in {list(GROUP_COLUMNS)}")
    codes, _ = pd.factorize(groups)
    pairs = pd.DataFrame({"clip": clip_codes.ravel(), "group": codes}).drop_duplicates()
    if pairs["clip"].duplicated().any():
        raise DatasetError("a clip of the constraints has more than one group; expected one")
    return codes.astype(np.int64)


def _deal(sizes: np.ndarray, n_folds: int, generator: np.random.Generator) -> np.ndarray:
    """Fold of each component: shuffled, then largest first to the emptiest fold."""
    shuffled = generator.permutation(len(sizes))
    order = shuffled[np.argsort(-sizes[shuffled], kind="stable")]
    loads = np.zeros(n_folds, dtype=np.int64)
    fold_of_component = np.empty(len(sizes), dtype=np.int64)
    for component in order:
        fold = int(loads.argmin())
        fold_of_component[component] = fold
        loads[fold] += sizes[component]
    return fold_of_component
