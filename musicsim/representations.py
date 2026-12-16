"""Several representations of the same items, extracted, embedded and aligned.

An experiment names its representations in a top-level ``representations:``
list. Each entry is either an extractor name (label = the name, no overrides)
or a mapping ``{label, extractor, overrides}``, where ``overrides`` are dotted
configuration keys applied on top of the experiment's configuration. One
mechanism therefore covers a baseline (``random``), several seeds of the same
extractor, a PCA sweep (``embedding.pca.n_components``) and a no-L2 variant
(``embedding.l2_normalize: false``), without a dedicated key for each.

Overrides may not touch ``dataset``: every representation must describe the
same items, and aligning them relies on that. They may not touch
``representations`` either, which would make the list recursive.

:func:`load_aligned_representations` runs the extract and embed stages for each
specification and aligns the results on the sorted intersection of their item
ids. Alignment is always by id, never by position.

**Out-of-fold representations.** An extractor that lists the corpus in its
:attr:`~musicsim.extractors.base.Extractor.out_of_fold_on` (``human_siamese``
on MagnaTagATune) embeds every item with the model of the fold that held it
out, so its matrix mixes one embedding space per fold. Only the triplet
evaluation, which judges each constraint with a single model, can read it; it
passes ``allow_out_of_fold=True``. Every other caller keeps the default and gets
a :class:`ConfigError` before anything is extracted or trained: a graph, a
retrieval ranking, a variant or a robustness score compares items of different
folds, and their distance means nothing.

``musicsim.experiments`` is imported inside the functions that need it: it
orchestrates the evaluators, which import this module, so a module-level import
would be circular (the same arrangement as in the retrieval evaluator).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from musicsim.config import Config, ConfigError

__all__ = [
    "AlignedRepresentations",
    "RepresentationSpec",
    "load_aligned_representations",
    "parse_representations",
    "spec_config",
    "stage_representations",
]

_LABEL = re.compile(r"[a-z0-9_]+")
_ENTRY_KEYS = frozenset({"label", "extractor", "overrides"})


@dataclasses.dataclass(frozen=True, slots=True)
class RepresentationSpec:
    """One representation to evaluate."""

    label: str  # goes to the `representation` column and to directory names
    extractor: str  # a name under configs/extractors/
    overrides: Mapping[str, Any]  # dotted keys -> values, applied on top of the experiment config


@dataclasses.dataclass(frozen=True, slots=True)
class AlignedRepresentations:
    """Embeddings of several representations over the same items, in the same order."""

    X: Mapping[str, np.ndarray]  # label -> (N, d_label), rows aligned with `ids`
    ids: np.ndarray  # (N,), sorted item ids common to every representation
    index: pd.DataFrame  # the item index restricted to `ids`, indexed by item_id, same order
    seeds: Mapping[str, int]  # label -> the `seed` its config resolved to


def parse_representations(config: Config) -> list[RepresentationSpec]:
    """The specifications under ``representations:``, validated.

    Without that key the only representation is the main extractor.
    """
    raw = config.get("representations")
    if raw is None:
        name = str(config.require("extractor.name"))
        return [RepresentationSpec(label=name, extractor=name, overrides={})]
    if isinstance(raw, str) or not isinstance(raw, Sequence):
        raise ConfigError(f"'representations' must be a list, got {raw!r}")

    specs = [_parse_entry(entry) for entry in raw]
    if not specs:
        raise ConfigError("'representations' is empty; list at least one representation")
    labels = [spec.label for spec in specs]
    duplicated = sorted({label for label in labels if labels.count(label) > 1})
    if duplicated:
        raise ConfigError(f"representation labels must be unique, repeated: {duplicated}")
    return specs


def _parse_entry(entry: Any) -> RepresentationSpec:
    if isinstance(entry, str):
        label, extractor, overrides = entry, entry, {}
    elif isinstance(entry, Mapping):
        unknown = sorted(set(entry) - _ENTRY_KEYS)
        if unknown:
            raise ConfigError(
                f"representation entry has unknown key(s) {unknown}; "
                f"expected {sorted(_ENTRY_KEYS)}"
            )
        for key in ("label", "extractor"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise ConfigError(
                    f"representation entry needs a non-empty string {key!r}: {dict(entry)!r}"
                )
        label, extractor = entry["label"], entry["extractor"]
        overrides = entry.get("overrides") or {}
        if not isinstance(overrides, Mapping):
            raise ConfigError(f"'overrides' of {label!r} must be a mapping, got {overrides!r}")
    else:
        raise ConfigError(
            f"a representation is an extractor name or a mapping, got {type(entry).__name__}"
        )

    if not _LABEL.fullmatch(label):
        raise ConfigError(f"representation label {label!r} must match [a-z0-9_]+")
    for key in overrides:
        if key == "dataset" or key.startswith("dataset.") or key.startswith("representations"):
            raise ConfigError(
                f"override {key!r} of representation {label!r} is not allowed: "
                "every representation must share the dataset and cannot redefine the list"
            )
    return RepresentationSpec(label=label, extractor=extractor, overrides=dict(overrides))


def stage_representations(
    config: Config, stage_cfg: dict, main_name: str, stage: str
) -> list[RepresentationSpec]:
    """The representations an evaluator scores: ``representations:``, or main + ``baselines``.

    The two ways of listing them are mutually exclusive: with both present it
    would be unclear which one wins. ``stage`` is the evaluator's name
    (``evaluation.<stage>``), used in error messages. Near-duplicates are
    detected on one representation (the main one, ``extractor.name``, unless the
    evaluator says otherwise), so the main representation must be among them.
    """
    baselines = stage_cfg.get("baselines", [])
    if config.get("representations") is not None:
        if baselines:
            raise ConfigError(
                f"'representations' and 'evaluation.{stage}.baselines' are both set "
                f"(baselines={list(baselines)!r}); use only one of them"
            )
        specs = parse_representations(config)
        labels = [spec.label for spec in specs]
        if main_name not in labels:
            raise ConfigError(
                f"the main representation {main_name!r} (extractor.name) must be listed "
                f"in 'representations', got labels {labels}"
            )
        return specs
    names = [main_name, *(name for name in baselines if name != main_name)]
    return [RepresentationSpec(label=name, extractor=name, overrides={}) for name in names]


def spec_config(config: Config, spec: RepresentationSpec) -> Config:
    """``config`` with ``spec``'s extractor swapped in and its overrides applied."""
    from musicsim.experiments import representation_config

    swapped = representation_config(config, spec.extractor)
    if not spec.overrides:
        return swapped
    data = swapped.to_dict()
    for dotted, value in spec.overrides.items():
        node = data
        *parents, leaf = dotted.split(".")
        for part in parents:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[leaf] = value
    return Config(data=data, source=swapped.source)


def load_aligned_representations(
    config: Config,
    index: pd.DataFrame,
    specs: Sequence[RepresentationSpec],
    *,
    allow_out_of_fold: bool = False,
) -> AlignedRepresentations:
    """Extract, embed and align every specification on the common item ids.

    Out-of-fold representations are refused with :class:`ConfigError` unless
    ``allow_out_of_fold`` is true, which only the triplet evaluation sets (see
    the module docstring). The check runs before any extraction.
    """
    from musicsim.embeddings import load_embeddings
    from musicsim.experiments import embed_stage, extract_stage

    rep_configs = {spec.label: spec_config(config, spec) for spec in specs}
    if not allow_out_of_fold:
        _refuse_out_of_fold(rep_configs)

    loaded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    seeds: dict[str, int] = {}
    for spec in specs:
        rep_config = rep_configs[spec.label]
        extract_stage(rep_config)
        embed_stage(rep_config)
        loaded[spec.label] = load_embeddings(rep_config)
        seeds[spec.label] = int(rep_config.require("seed"))

    common: np.ndarray | None = None
    for _, ids in loaded.values():
        common = ids if common is None else np.intersect1d(common, ids)
    if common is None or len(common) == 0:
        raise ValueError("no item id is common to every representation being evaluated")
    common = np.sort(common)

    aligned: dict[str, np.ndarray] = {}
    for label, (X, ids) in loaded.items():
        position = pd.Series(np.arange(len(ids)), index=ids)
        aligned[label] = X[position.loc[common].to_numpy()]

    index_common = index.set_index("item_id").loc[common]
    return AlignedRepresentations(X=aligned, ids=common, index=index_common, seeds=seeds)


def _refuse_out_of_fold(rep_configs: Mapping[str, Config]) -> None:
    """Raise :class:`ConfigError` if a representation is out of fold on its corpus."""
    from musicsim.registry import EXTRACTORS, load_plugins

    load_plugins()
    offenders: list[str] = []
    directory = ""
    for label, rep_config in rep_configs.items():
        try:
            extractor_cls = EXTRACTORS.get(rep_config.require("extractor.name"))
        except KeyError:
            continue  # extract_stage reports the unknown extractor
        if rep_config.require("dataset.directory") in extractor_cls.out_of_fold_on:
            offenders.append(label)
            directory = rep_config.require("dataset.directory")
    if offenders:
        raise ConfigError(
            f"representations {offenders} are out of fold on {directory!r}: every item "
            "is embedded by the model of the cross-validation fold that held it out, so "
            "the vectors mix one embedding space per fold and a distance between items "
            "of different folds means nothing. Only the triplet evaluation, which judges "
            "each constraint with a single model, accepts them; drop them from this "
            "evaluation or run it on another corpus"
        )
