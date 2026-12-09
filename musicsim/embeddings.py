"""Raw features -> embeddings: standardize -> optional PCA -> L2 normalize.

The scaler and the PCA are fit on the ``embedding.fit_on`` split only (training
by default) and then applied to every item, so normalisation statistics never
see validation/test — the same rule later experiments that train models on
``training`` (siamese, CNN, ...) need anyway.

``embedding.fit_on: all`` fits them on every item instead. That is legitimate
only when no label takes part in anything the embeddings are judged on, as in
the external evaluation on MagnaTagATune (its ``mtt.yaml`` sets it): the
statistics are unsupervised, so fitting them on the evaluated clips leaks
nothing. It is preferred there to reusing the FMA scaler because MagnaTagATune
has nothing above 8 kHz, which would shift every vector the same way, and the
cosine is not invariant to that shift (``docs/ground-truth-study.md`` §4.1; a
decision of ours). It must never be used where labels are evaluated (FMA).

With every row L2-normalised, ``cos(a, b) == a @ b``, so the similarity graph
is a plain matrix product.

Cache keys are deliberately narrow. Features depend only on the ``dataset``,
``audio``, ``spectrogram``, ``extractor`` and ``seed`` sections (the only ones
extractors read), embeddings additionally on ``embedding``. Keying on the whole
configuration would re-extract every item whenever an unrelated key (a graph
parameter, an evaluator option, a new default in ``base.yaml``) changes.
``runtime`` is left out on purpose: ``n_jobs``, ``progress`` and ``cache`` do
not change any value. ``seed`` always enters, even though only some extractors
use it, because that is simpler and never reuses a cache wrongly.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from musicsim import paths, seeding
from musicsim.config import Config, ConfigError, config_hash

__all__ = [
    "EmbeddingError",
    "EmbeddingTransform",
    "build_embeddings",
    "embeddings_cache_dir",
    "features_cache_dir",
    "fit_embedding",
    "load_embeddings",
]

#: Configuration sections that determine the raw features.
_FEATURE_SECTIONS: tuple[str, ...] = ("dataset", "audio", "spectrogram", "extractor", "seed")

#: Tolerance on |norm - 1| after L2-normalising and casting to float32.
_NORM_TOL = 1e-4

#: ``embedding.fit_on`` value that fits the scaler and the PCA on every item.
_FIT_ON_ALL = "all"


class EmbeddingError(ValueError):
    """The feature matrix and the item index are inconsistent, or a step failed."""


def features_cache_dir(config: Config, *, create: bool = False) -> Path:
    """Directory of the cached raw features of ``config``'s dataset + extractor.

    The single place that decides where features live; every stage and test
    reaches the cache through here instead of rebuilding the path by hand.
    """
    dataset = config.require("dataset.directory")
    extractor_name = config.require("extractor.name")
    key = _section_hash(config, _FEATURE_SECTIONS)
    return paths.cache_dir(dataset, f"features-{extractor_name}", key, create=create)


def embeddings_cache_dir(config: Config, *, create: bool = False) -> Path:
    """Directory of the cached embeddings of ``config``'s dataset + extractor."""
    dataset = config.require("dataset.directory")
    extractor_name = config.require("extractor.name")
    key = _section_hash(config, (*_FEATURE_SECTIONS, "embedding"))
    return paths.cache_dir(dataset, f"embeddings-{extractor_name}", key, create=create)


def _section_hash(config: Config, sections: tuple[str, ...]) -> str:
    """Hash of the named top-level sections as resolved; an absent one counts as ``{}``."""
    resolved = config.to_dict()
    return config_hash({name: resolved.get(name, {}) for name in sections})


@dataclasses.dataclass(frozen=True)
class EmbeddingTransform:
    """The fitted standardize -> PCA -> L2 steps, applicable to any feature matrix.

    Produced by :func:`fit_embedding`. Holding the fitted scaler and PCA is what
    lets vectors that were not in the fit (a perturbed clip, say) go through
    exactly the parameters learned on the fit split, instead of refitting them.
    """

    scaler: StandardScaler | None
    pca: PCA | None
    l2_normalize: bool

    def transform(self, X: np.ndarray) -> np.ndarray:
        """``(n, d)`` float32 embeddings of ``X``, with the checks of the original pipeline."""
        Z = X.astype(np.float64)
        if self.scaler is not None:
            Z = self.scaler.transform(Z)
        if self.pca is not None:
            Z = self.pca.transform(Z)

        if self.l2_normalize:
            norms = np.linalg.norm(Z, axis=1, keepdims=True)
            if (norms == 0).any():
                raise EmbeddingError(
                    f"{int((norms == 0).sum())} row(s) have zero norm; cannot L2-normalise"
                )
            Z = Z / norms

        Z = Z.astype(np.float32)
        if self.l2_normalize:
            final_norms = np.linalg.norm(Z.astype(np.float64), axis=1)
            max_err = float(np.abs(final_norms - 1).max())
            if max_err > _NORM_TOL or not np.isfinite(Z).all():
                raise EmbeddingError(
                    f"L2 norms out of tolerance ({_NORM_TOL}) after casting to float32 "
                    f"(max |norm - 1| = {max_err:.2e}), or non-finite values"
                )
        return Z


def fit_embedding(
    X: np.ndarray, ids: np.ndarray, index: pd.DataFrame, config: Config
) -> tuple[EmbeddingTransform, dict]:
    """Fit the scaler and the PCA on the ``embedding.fit_on`` split; return the transform.

    ``info`` carries ``n_fit`` (items the scaler/PCA were fit on) and
    ``explained_variance_ratio`` (``None`` unless PCA is enabled).
    """
    if len(X) != len(ids):
        raise EmbeddingError(f"rows ({len(X)}) and ids ({len(ids)}) are misaligned")
    if pd.Index(ids).has_duplicates:
        raise EmbeddingError("duplicate ids in the feature matrix")

    fit_split = config.get("embedding.fit_on", "training")
    split_by_id = index.set_index("item_id")["split"]
    missing = pd.Index(ids).difference(split_by_id.index)
    if len(missing):
        raise EmbeddingError(
            f"{len(missing)} id(s) not present in the index, e.g. {list(missing[:5])}"
        )

    if fit_split == _FIT_ON_ALL:
        fit_mask = np.ones(len(ids), dtype=bool)
    else:
        fit_mask = split_by_id.loc[ids].to_numpy() == fit_split
    if not fit_mask.any():
        raise EmbeddingError(f"no item belongs to the '{fit_split}' split; nothing to fit on")

    Z = X.astype(np.float64)
    info: dict = {"n_fit": int(fit_mask.sum()), "explained_variance_ratio": None}

    scaler = None
    if config.get("embedding.standardize", True):
        scaler = StandardScaler().fit(Z[fit_mask])
        Z = scaler.transform(Z)

    pca = None
    if config.get("embedding.pca.enabled", False):
        n_components = config.get("embedding.pca.n_components")
        if not n_components:
            raise EmbeddingError(
                "embedding.pca.enabled is true but embedding.pca.n_components is not set"
            )
        if not 0 < n_components <= Z.shape[1]:
            raise EmbeddingError(
                f"embedding.pca.n_components must be in [1, {Z.shape[1]}], got {n_components}"
            )
        random_state = seeding.derive_seed(config.require("seed"), "embedding", "pca")
        pca = PCA(n_components=n_components, random_state=random_state).fit(Z[fit_mask])
        info["explained_variance_ratio"] = pca.explained_variance_ratio_

    transform = EmbeddingTransform(
        scaler=scaler, pca=pca, l2_normalize=bool(config.get("embedding.l2_normalize", True))
    )
    return transform, info


def build_embeddings(
    X: np.ndarray, ids: np.ndarray, index: pd.DataFrame, config: Config
) -> tuple[np.ndarray, dict]:
    """Return ``(Z, info)``, ``Z`` aligned row-for-row with ``X`` / ``ids``.

    Fits with :func:`fit_embedding` and transforms ``X`` with the result;
    ``info`` is the one :func:`fit_embedding` returns.
    """
    transform, info = fit_embedding(X, ids, index, config)
    return transform.transform(X), info


def load_embeddings(config: Config) -> tuple[np.ndarray, np.ndarray]:
    """``(X, ids)`` of the cached embeddings ``config``'s dataset + extractor produced.

    This is the ``load_embeddings`` half of the B.1.8 interface contract: any
    stage past ``embed`` reaches the cache only through this function, never
    by rebuilding ``paths.cache_dir(...)`` by hand. Raises :class:`ConfigError`
    (a usage error, not a crash) when the embed stage has not run yet.
    """
    extractor_name = config.require("extractor.name")
    embed_dir = embeddings_cache_dir(config)
    embeddings_path = embed_dir / "embeddings.npy"
    ids_path = embed_dir / "ids.npy"
    if not embeddings_path.is_file() or not ids_path.is_file():
        raise ConfigError(
            f"no cached embeddings for extractor {extractor_name!r} at "
            f"{paths.relative_to_repo(embed_dir)}; run the embed stage first"
        )
    return np.load(embeddings_path), np.load(ids_path)
