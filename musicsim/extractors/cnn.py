"""Models trained on log-mel spectrograms, and the ``cnn`` genre classifier.

Three extractors learn an embedding from the cached log-mel spectrogram of every
clip (:mod:`musicsim.audio`): ``cnn`` (this module) with the cross-entropy of a
genre classifier, ``siamese_mel`` with the contrastive loss and ``triplet_mel``
with the triplet loss (:mod:`musicsim.extractors.metric_learning`). They share
everything but the loss, so the three are compared on equal terms: the same
:class:`~musicsim.training.models.CnnBackbone`, the same input, the same PxK
batches of random 3 s crops, the same optimiser, epoch budget and early
stopping, and the same inference. That shared part is
:class:`SpectrogramModelExtractor`; each model only says which network it trains
and with which loss.

**Input.** The log-mel spectrogram in dB that MFCC also reads, from its cache
(computed on the first request if missing), standardised per mel band with the
mean and standard deviation of every frame of the training split's clips. The
thesis plan asked for ``log(1 + 10000·x)`` instead; reusing the cached dB values
avoids a second cache of the whole corpus, both are logarithmic compressions with
the same role, and the per-band standardisation removes the scale difference
between them (a declared deviation of ours). A band constant on the training
frames keeps a scale of one, as in
:func:`musicsim.extractors.vector_siamese.standardize_on_training`.

**Training crops.** Each training step sees one random crop of
``extractor.crop_seconds`` (3 s: 130 frames at 22 050 Hz with hop 512, see
:func:`musicsim.training.data.frames_for_seconds`) of every clip of a PxK batch
(:class:`musicsim.training.data.MelCropDataset`), drawn from the loop's own
generator. The classifier is trained on the same PxK batches as the two metric
models, although cross-entropy needs no pairs, so that the three see the same
number of crops per step and of steps per epoch (our choice).

**Inference.** A clip is cut into non-overlapping crops of the training length
from its first frame (:func:`clip_crops`; a 30 s FMA clip of 1292 frames gives
nine 130-frame crops, and its last 122 frames are left out), every crop is
embedded by the backbone, and the clip's embedding is the mean of its crops'
outputs scaled to unit L2 norm. The same rule holds for the three models: for
``cnn`` the embedding is the backbone's 128-dimensional output, the layer below
the classifier, never its logits. Early stopping scores the validation clips by
Recall@10 with exactly this embedding.

**Training corpus and other corpora.** As for the heads over cached vectors
(:mod:`musicsim.extractors.vector_siamese`, whose
:data:`~musicsim.extractors.vector_siamese.TRAINING_CORPUS` is reused here), a
model always learns on FMA small, the only corpus with genre labels, and is only
applied elsewhere. Another corpus (MagnaTagATune) is standardised per band with
its own statistics, on the rows its ``embedding.fit_on`` names, the rule every
representation of it follows.

**Validation exclusion groups.** Recall@10 on validation excludes each query's
near-duplicates, which are found once, before training, on a fixed summary of the
audio: the mean and standard deviation over time of every band of the
standardised spectrogram, compared by cosine with
:data:`musicsim.graphs.duplicates.NEAR_DUP_SIM`. A whole spectrogram would do too,
but the 800 validation clips would take ~0.5 GB; identical audio gives identical
summaries either way (our choice).

**Checkpoints.** Exactly as in :mod:`musicsim.extractors.vector_siamese`: the
model lives in ``paths.checkpoints_dir("<name>-<hash8>")``, the hash covering
this extractor's section, the run seed and the name of the training corpus's
spectrogram cache directory (which hashes the ``audio`` and ``spectrogram``
settings). :data:`~musicsim.extractors.vector_siamese.TRAINING_SUMMARY`, written
last, marks a finished run, which is then only loaded; without it an existing
:data:`~musicsim.training.train.LAST_CHECKPOINT` is resumed. The summary records
the number of trainable parameters, the device it trained on and the collapse
diagnostics of the validation embedding.

**Device.** As in :mod:`musicsim.extractors.vector_siamese`: training, a loaded
model and the clip embeddings all run on
:func:`~musicsim.extractors.vector_siamese.training_device`
(``runtime.training_device``, ``cpu`` when absent, outside the checkpoint hash),
and the embeddings come back as ``float32`` arrays on the CPU. A
:class:`SpectrogramTask` builds its crops on the device given to
:meth:`SpectrogramTask.to`, which the extractor sets to the training device
before the loop starts (its subclasses' losses take the crops from
:meth:`SpectrogramTask.crops` without seeing the device).

``torch`` is imported inside the methods, so registering these extractors does
not require the optional ``[dl]`` extra.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from musicsim import paths
from musicsim.audio import AudioError, load_or_compute_melspec, melspec_cache_dir
from musicsim.config import Config, ConfigError, compose, config_hash
from musicsim.extractors import vector_siamese
from musicsim.extractors.base import Extractor, TrainingOutcome
from musicsim.extractors.vector_siamese import (
    RESOLVED_CONFIG,
    TRAINING_SUMMARY,
    collapse_diagnostics,
    module_device,
    read_training_outcome,
    training_device,
)
from musicsim.graphs.duplicates import NEAR_DUP_SIM, duplicate_groups, near_duplicate_pairs
from musicsim.registry import register_extractor
from musicsim.relevance.base import label_codes
from musicsim.seeding import derive_seed
from musicsim.training.data import MelCropDataset, PKSampler, frames_for_seconds

if TYPE_CHECKING:
    import torch
    from torch import nn

__all__ = [
    "ClassificationTask",
    "CnnExtractor",
    "SpectrogramModelExtractor",
    "SpectrogramScan",
    "SpectrogramTask",
    "StandardizedSpectrograms",
    "clip_crops",
    "embed_clips",
    "scan_spectrograms",
]

logger = logging.getLogger(__name__)

#: Clips embedded per forward pass at inference: nine 128 x 130 crops each, so
#: the first block's activations stay around 150 MB (this project's choice).
ITEMS_PER_FORWARD = 8

#: Index columns the training reads: split, relevance label and artist.
_SPLIT_COLUMN = "split"
_GENRE_COLUMN = "genre_top"
_ARTIST_COLUMN = "artist_id"

#: Split the model and the band statistics are fitted on, and the one early
#: stopping is scored on.
_TRAINING_SPLIT = "training"
_VALIDATION_SPLIT = "validation"

#: ``embedding.fit_on`` value naming every item, and the default, as in
#: :mod:`musicsim.embeddings`.
_FIT_ON_ALL = "all"
_FIT_ON_DEFAULT = _TRAINING_SPLIT

#: Axes of a spectrogram, ``(n_mels, n_frames)``.
_SPECTROGRAM_NDIM = 2

#: Suffix of the temporary file the summary is written to before renaming.
_PARTIAL_SUFFIX = ".partial"


# --- pure helpers --------------------------------------------------------------
def clip_crops(spectrogram: np.ndarray, crop_frames: int) -> np.ndarray:
    """Non-overlapping ``crop_frames``-long crops of ``spectrogram``, from its first frame.

    Returns ``(n_crops, n_mels, crop_frames)``. The frames after the last whole
    crop are left out; a spectrogram shorter than one crop is an error.
    """
    spectrogram = np.asarray(spectrogram)
    if spectrogram.ndim != _SPECTROGRAM_NDIM:
        raise ValueError(
            f"expected an (n_mels, n_frames) spectrogram, got shape {spectrogram.shape}"
        )
    if crop_frames < 1:
        raise ValueError(f"crop_frames must be at least 1, got {crop_frames}")
    n_mels, n_frames = spectrogram.shape
    n_crops = n_frames // crop_frames
    if n_crops == 0:
        raise ValueError(f"{n_frames} frames are shorter than one {crop_frames}-frame crop")
    used = spectrogram[:, : n_crops * crop_frames]
    return used.reshape(n_mels, n_crops, crop_frames).transpose(1, 0, 2)


@dataclass(frozen=True)
class SpectrogramScan:
    """One pass over a corpus's spectrograms: which load, and their band statistics.

    ``ids`` and ``paths`` are the items whose spectrogram loaded, in index
    order; ``failures`` the ``(item_id, reason)`` of the others. ``mean`` and
    ``std`` are per mel band, over every frame of the fit items; ``summary`` is,
    per item, the mean and the standard deviation over time of every band of
    its standardised spectrogram, ``(n_items, 2 * n_mels)``.
    """

    ids: np.ndarray
    paths: np.ndarray
    failures: list[tuple[int, str]]
    mean: np.ndarray
    std: np.ndarray
    summary: np.ndarray


def scan_spectrograms(
    config: Config, index: pd.DataFrame, fit: np.ndarray, *, progress: bool = False
) -> SpectrogramScan:
    """Load every item's spectrogram once (computing missing ones) and summarise them.

    ``fit`` marks, per row of ``index``, the items the band statistics are
    computed on. An item whose audio cannot be decoded is recorded as a
    failure; any other error stops the scan.
    """
    fit = np.asarray(fit, dtype=bool)
    if fit.shape != (len(index),):
        raise ValueError(f"fit must have one entry per index row ({len(index)}), got {fit.shape}")

    ids: list[int] = []
    item_paths: list[str] = []
    failures: list[tuple[int, str]] = []
    pooled: list[np.ndarray] = []
    band_sum = band_sum_sq = None
    n_fit_frames = 0
    rows = zip(index["item_id"], index["path"], fit, strict=True)
    for item_id, path, is_fit in tqdm(
        rows, total=len(index), desc="spectrograms", disable=not progress
    ):
        try:
            spectrogram = load_or_compute_melspec(path, int(item_id), config)
        except AudioError as exc:
            failures.append((int(item_id), f"{type(exc).__name__}: {exc}"))
            continue
        spectrogram = np.asarray(spectrogram, dtype=np.float64)
        if spectrogram.ndim != _SPECTROGRAM_NDIM or (
            pooled and spectrogram.shape[0] != len(pooled[0]) // 2
        ):
            raise ValueError(
                f"item {int(item_id)}: expected an (n_mels, n_frames) spectrogram like the "
                f"previous ones, got shape {spectrogram.shape}"
            )
        ids.append(int(item_id))
        item_paths.append(str(path))
        pooled.append(np.concatenate([spectrogram.mean(axis=1), spectrogram.std(axis=1)]))
        if is_fit:
            frames_sum, frames_sum_sq = spectrogram.sum(axis=1), np.square(spectrogram).sum(axis=1)
            band_sum = frames_sum if band_sum is None else band_sum + frames_sum
            band_sum_sq = frames_sum_sq if band_sum_sq is None else band_sum_sq + frames_sum_sq
            n_fit_frames += spectrogram.shape[1]

    if band_sum is None or band_sum_sq is None:
        raise ValueError("no fit item has a spectrogram to compute the band statistics on")
    mean = band_sum / n_fit_frames
    std = np.sqrt(np.maximum(band_sum_sq / n_fit_frames - np.square(mean), 0.0))
    std[std == 0] = 1.0

    raw = np.stack(pooled)
    n_mels = len(mean)
    summary = np.concatenate([(raw[:, :n_mels] - mean) / std, raw[:, n_mels:] / std], axis=1)
    return SpectrogramScan(
        ids=np.asarray(ids, dtype=np.int64),
        paths=np.asarray(item_paths, dtype=object),
        failures=failures,
        mean=mean,
        std=std,
        summary=summary.astype(np.float32),
    )


class StandardizedSpectrograms:
    """The scanned items' spectrograms, read lazily and standardised per band.

    ``spectrograms(position)`` is the ``float32`` ``(n_mels, n_frames)``
    spectrogram of the scan's item at ``position``; nothing is held in memory.
    """

    def __init__(self, config: Config, scan: SpectrogramScan) -> None:
        self._config = config
        self._ids = scan.ids
        self._paths = scan.paths
        self._mean = scan.mean[:, None]
        self._std = scan.std[:, None]

    def __len__(self) -> int:
        return len(self._ids)

    def __call__(self, position: int) -> np.ndarray:
        spectrogram = load_or_compute_melspec(
            self._paths[position], int(self._ids[position]), self._config
        )
        return ((spectrogram - self._mean) / self._std).astype(np.float32)


def embed_clips(
    backbone: nn.Module,
    load: StandardizedSpectrograms,
    positions: np.ndarray,
    crop_frames: int,
    *,
    progress: bool = False,
) -> np.ndarray:
    """``(len(positions), dims)`` mean backbone output over each clip's crops, not normalised.

    Runs ``backbone`` as it is (the caller sets evaluation mode), without
    gradients, :data:`ITEMS_PER_FORWARD` clips at a time, on its own device
    (:func:`~musicsim.extractors.vector_siamese.module_device`); the result is on
    the CPU.
    """
    import torch

    device = module_device(backbone)
    outputs: list[np.ndarray] = []
    chunks = range(0, len(positions), ITEMS_PER_FORWARD)
    for start in tqdm(chunks, desc="embedding", unit="chunk", disable=not progress):
        crops = [
            clip_crops(load(int(p)), crop_frames)
            for p in positions[start : start + ITEMS_PER_FORWARD]
        ]
        counts = [len(c) for c in crops]
        inputs = torch.from_numpy(np.concatenate(crops)).to(device)
        with torch.no_grad():
            embedded = backbone(inputs).detach().cpu().numpy()
        bounds = np.cumsum([0, *counts])
        outputs += [embedded[a:b].mean(axis=0) for a, b in pairwise(bounds)]
    return np.stack(outputs).astype(np.float32, copy=False)


# --- training tasks ----------------------------------------------------------------
class SpectrogramTask(ABC):
    """What the three spectrogram models share as a :class:`~musicsim.training.train.EmbeddingTask`.

    The training items are ``train_positions`` into ``spectrograms``, with
    their genre codes ``labels`` and ``artists``; the validation items are
    ``validation_positions``, in the order of the
    :class:`~musicsim.training.train.ValidationSet`. ``backbone`` maps the
    trained network to the module whose output is the embedding. Subclasses
    define :meth:`loss`. :attr:`device` is where :meth:`crops` puts the crops
    (``"cpu"`` until :meth:`to` says otherwise); it must be the model's device.
    """

    def __init__(
        self,
        spectrograms: StandardizedSpectrograms,
        train_positions: np.ndarray,
        labels: np.ndarray,
        artists: np.ndarray,
        validation_positions: np.ndarray,
        *,
        crop_frames: int,
        p: int,
        k: int,
        backbone: Any,
    ) -> None:
        self._spectrograms = spectrograms
        self._train_positions = np.asarray(train_positions, dtype=np.int64)
        self._labels = np.asarray(labels)
        self._artists = np.asarray(artists)
        if (
            self._labels.shape != self._train_positions.shape
            or self._artists.shape != self._labels.shape
        ):
            raise ValueError(
                f"labels and artists must be aligned with the {len(self._train_positions)} "
                f"training items, got shapes {self._labels.shape} and {self._artists.shape}"
            )
        self._validation_positions = np.asarray(validation_positions, dtype=np.int64)
        self.crop_frames = int(crop_frames)
        self.p = int(p)
        self.k = int(k)
        self._backbone = backbone
        self.device = "cpu"

    def to(self, device: str) -> SpectrogramTask:
        """Build the crops on ``device`` (the model's) from now on; returns the task."""
        self.device = str(device)
        return self

    def batches(self, rng: np.random.Generator) -> PKSampler:
        """One epoch of PxK batches, drawn from the loop's generator."""
        return PKSampler(self._labels, self._artists, p=self.p, k=self.k, generator=rng)

    def crops(self, batch: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        """One random training crop of each item of ``batch``, drawn from ``rng``.

        The crops are on :attr:`device`.
        """
        import torch

        dataset = MelCropDataset(
            lambda position: self._spectrograms(int(self._train_positions[position])),
            len(self._train_positions),
            crop_frames=self.crop_frames,
            generator=rng,
        )
        return torch.from_numpy(dataset[batch]).to(self.device)

    @abstractmethod
    def loss(self, model: nn.Module, batch: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        """The scalar loss of ``model`` on one batch."""

    def embed_validation(self, model: nn.Module) -> np.ndarray:
        """Embeddings of the validation items, in order (the loop sets evaluation mode)."""
        return embed_clips(
            self._backbone(model), self._spectrograms, self._validation_positions, self.crop_frames
        )


class ClassificationTask(SpectrogramTask):
    """Cross-entropy of the genre classifier on the crops of a batch."""

    def loss(self, model: nn.Module, batch: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        import torch

        from musicsim.training.losses import cross_entropy_loss

        logits = model(self.crops(batch, rng))
        targets = torch.from_numpy(self._labels[batch].astype(np.int64)).to(logits.device)
        return cross_entropy_loss(logits, targets)


# --- the extractors ----------------------------------------------------------------
class SpectrogramModelExtractor(Extractor):
    """Trains (once per configuration) and applies a CNN over log-mel spectrograms.

    Subclasses say which network is trained (:meth:`build_model`), which part
    of it gives the embedding (:meth:`backbone`) and with which loss
    (:meth:`make_task`); everything else is shared.
    """

    trainable = True

    @abstractmethod
    def build_model(self, n_classes: int, generator: torch.Generator) -> nn.Module:
        """The untrained network; ``n_classes`` is the number of training genres."""

    @abstractmethod
    def make_task(
        self,
        spectrograms: StandardizedSpectrograms,
        train_positions: np.ndarray,
        labels: np.ndarray,
        artists: np.ndarray,
        validation_positions: np.ndarray,
    ) -> SpectrogramTask:
        """The training task of this model's loss."""

    def backbone(self, model: nn.Module) -> nn.Module:
        """The part of ``model`` whose output is the embedding (the whole model by default)."""
        return model

    def extract_one(self, item_id: int, path: str) -> np.ndarray:
        raise NotImplementedError(
            f"the {self.name!r} extractor embeds the whole index at once (its band "
            "standardisation and training need every item); use extract_all"
        )

    def extract_all(
        self,
        index: pd.DataFrame,
        *,
        n_jobs: int = -1,
        progress: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, str]]]:
        """``(X, ids, failures)`` as in :meth:`Extractor.extract_all`, X unit-norm rows.

        On the training corpus the model is trained (or loaded) on ``index`` and
        applied to it; on another corpus it is trained (or loaded) on the
        training corpus's own index and applied to ``index``. ``n_jobs`` is
        accepted for the common interface; the work runs in this process.
        """
        self._check_dim()
        training = self.training_config()
        on_training_corpus = training is self.config
        training_index = (
            index
            if on_training_corpus
            else pd.read_csv(paths.dataset_index(training.require("dataset.directory")))
        )
        _require_columns(training_index, [_SPLIT_COLUMN, _GENRE_COLUMN, _ARTIST_COLUMN])
        training_fit = training_index[_SPLIT_COLUMN].to_numpy() == _TRAINING_SPLIT
        scan = scan_spectrograms(training, training_index, training_fit, progress=progress)
        model = self._trained_model(training, scan, training_index)
        if not on_training_corpus:
            scan = scan_spectrograms(
                self.config, index, _fit_rows(self.config, index), progress=progress
            )
            logger.info(
                "%s: %d items of %r embedded with the model trained on %r",
                self.name,
                len(scan.ids),
                self.config.require("dataset.directory"),
                training.require("dataset.directory"),
            )
        spectrograms = StandardizedSpectrograms(self.config, scan)
        X = self._project(model, spectrograms, np.arange(len(scan.ids)), progress=progress)
        return X, scan.ids, scan.failures

    # -- configuration ------------------------------------------------------------
    def training_config(self) -> Config:
        """The configuration the model is trained under.

        This configuration itself on the training corpus; on another corpus, this
        one with its ``dataset`` section replaced by the training corpus's.
        """
        corpus = compose(vector_siamese.TRAINING_CORPUS)
        if self.config.require("dataset.directory") == corpus["dataset"]["directory"]:
            return self.config
        data = self.config.to_dict()
        data["dataset"] = corpus["dataset"]
        return Config(data=data, source=self.config.source)

    def crop_frames(self) -> int:
        """Frames of a crop of ``extractor.crop_seconds`` at the configured rate and hop."""
        return frames_for_seconds(
            float(self.config.require("extractor.crop_seconds")),
            sample_rate=int(self.config.require("audio.sample_rate")),
            hop_length=int(self.config.require("spectrogram.hop_length")),
        )

    def checkpoint_dir(self) -> Path:
        """``paths.checkpoints_dir("<name>-<hash8>")``, the same on every corpus."""
        training = self.training_config()
        key = config_hash(
            {
                "extractor": self.config.to_dict()["extractor"],
                "seed": int(self.config.require("seed")),
                "spectrograms": melspec_cache_dir(
                    training.require("dataset.directory"), training
                ).name,
            }
        )
        return paths.checkpoints_dir(f"{self.name}-{key[:8]}")

    def training_outcome(self) -> TrainingOutcome:
        """The model's checkpoint directory and its best validation Recall@10."""
        return read_training_outcome(self.checkpoint_dir())

    def _check_dim(self) -> None:
        from musicsim.training.models import EMBEDDING_DIM

        if self.dim != EMBEDDING_DIM:
            raise ConfigError(
                f"extractor.dim of {self.name!r} must be the backbone's output size "
                f"{EMBEDDING_DIM}, got {self.dim}"
            )

    # -- model and training ---------------------------------------------------------
    def _new_model(self, n_classes: int) -> nn.Module:
        import torch

        seed = int(self.config.require("seed"))
        generator = torch.Generator().manual_seed(derive_seed(seed, "extractor", self.name, "init"))
        return self.build_model(n_classes, generator)

    def _trained_model(
        self, training: Config, scan: SpectrogramScan, index: pd.DataFrame
    ) -> nn.Module:
        """The model of this configuration, loaded if trained, trained otherwise."""
        import torch

        from musicsim.training.models import count_parameters
        from musicsim.training.train import BEST_CHECKPOINT

        items = index.set_index("item_id").loc[
            scan.ids, [_SPLIT_COLUMN, _GENRE_COLUMN, _ARTIST_COLUMN]
        ]
        split = items[_SPLIT_COLUMN].to_numpy()
        train_rows = np.flatnonzero(split == _TRAINING_SPLIT)
        genres = label_codes(items[_GENRE_COLUMN].iloc[train_rows])
        device = training_device(self.config)
        model = self._new_model(len(np.unique(genres)))
        logger.info("%s: %d trainable parameters", self.name, count_parameters(model))

        out_dir = self.checkpoint_dir()
        if (out_dir / TRAINING_SUMMARY).is_file():
            logger.info("%s: using the trained model in %s", self.name, out_dir)
            model.load_state_dict(
                torch.load(out_dir / BEST_CHECKPOINT, weights_only=True, map_location="cpu")
            )
            return model.to(device)

        val_rows = np.flatnonzero(split == _VALIDATION_SPLIT)
        if len(val_rows) == 0:
            raise ValueError(
                f"no {_VALIDATION_SPLIT!r} item to select the epoch on; the index's "
                f"{_SPLIT_COLUMN!r} column holds {sorted(set(split))}"
            )
        self._train(training, model, scan, items, train_rows, genres, val_rows, out_dir, device)
        return model

    def _train(
        self,
        training: Config,
        model: nn.Module,
        scan: SpectrogramScan,
        items: pd.DataFrame,
        train_rows: np.ndarray,
        genres: np.ndarray,
        val_rows: np.ndarray,
        out_dir: Path,
        device: str,
    ) -> None:
        """Train ``model`` on ``device`` (resuming an interrupted run) and write the summary."""
        from musicsim.training.models import count_parameters
        from musicsim.training.train import (
            LAST_CHECKPOINT,
            TrainingSettings,
            ValidationSet,
            train,
        )

        spectrograms = StandardizedSpectrograms(training, scan)
        val_ids = scan.ids[val_rows]
        validation = ValidationSet(
            val_ids,
            _exclusion_groups(scan.summary[val_rows], val_ids),
            label_codes(items[_GENRE_COLUMN].iloc[val_rows]),
        )
        task = self.make_task(
            spectrograms,
            train_rows,
            genres,
            items[_ARTIST_COLUMN].to_numpy()[train_rows],
            val_rows,
        ).to(device)
        settings = TrainingSettings(
            lr=float(self.config.require("extractor.training.lr")),
            max_epochs=self.config.require("extractor.training.max_epochs"),
            patience=self.config.require("extractor.training.patience"),
            weight_decay=float(self.config.require("extractor.training.weight_decay")),
        )

        resume = (out_dir / LAST_CHECKPOINT).is_file()
        logger.info(
            "%s: %s training in %s (%d training, %d validation items, %d-frame crops)",
            self.name,
            "resuming" if resume else "starting",
            out_dir,
            len(train_rows),
            len(val_rows),
            self.crop_frames(),
        )
        training.write(out_dir / RESOLVED_CONFIG)
        result = train(
            model,
            task,
            validation,
            settings,
            out_dir,
            seed=int(self.config.require("seed")),
            resume=resume,
            device=device,
        )

        diagnostics = collapse_diagnostics(self._project(model, spectrograms, val_rows))
        summary = {
            "n_parameters": count_parameters(model),
            "best_epoch": result.best_epoch,
            "best_recall_at_10": result.best_score,
            "epochs": result.epochs,
            "stopped_early": result.stopped_early,
            "device": result.device,
            "n_training_items": len(train_rows),
            "n_validation_items": len(val_rows),
            "crop_frames": self.crop_frames(),
            "spectrograms": melspec_cache_dir(training.require("dataset.directory"), training).name,
            "validation_effective_rank": diagnostics["effective_rank"],
            "validation_mean_cosine": diagnostics["mean_cosine"],
            "collapsed": diagnostics["collapsed"],
        }
        _write_summary(out_dir / TRAINING_SUMMARY, summary)
        logger.info(
            "%s: best validation R@10 %.4f at epoch %d of %d",
            self.name,
            result.best_score,
            result.best_epoch,
            result.epochs,
        )

    def _project(
        self,
        model: nn.Module,
        spectrograms: StandardizedSpectrograms,
        positions: np.ndarray,
        *,
        progress: bool = False,
    ) -> np.ndarray:
        """Unit-norm ``float32`` clip embeddings of ``positions`` on the CPU, in evaluation mode."""
        was_training = model.training
        model.eval()
        embedded = embed_clips(
            self.backbone(model), spectrograms, positions, self.crop_frames(), progress=progress
        )
        model.train(was_training)
        norms = np.linalg.norm(embedded, axis=1, keepdims=True)
        return (embedded / np.where(norms == 0, 1.0, norms)).astype(np.float32)


@register_extractor("cnn")
class CnnExtractor(SpectrogramModelExtractor):
    """Genre classifier over log-mel crops; its embedding is the backbone's output."""

    def build_model(self, n_classes: int, generator: torch.Generator) -> nn.Module:
        from musicsim.training.models import CnnClassifier

        return CnnClassifier(n_classes, generator=generator)

    def backbone(self, model: nn.Module) -> nn.Module:
        return model.backbone

    def make_task(
        self,
        spectrograms: StandardizedSpectrograms,
        train_positions: np.ndarray,
        labels: np.ndarray,
        artists: np.ndarray,
        validation_positions: np.ndarray,
    ) -> SpectrogramTask:
        return ClassificationTask(
            spectrograms,
            train_positions,
            labels,
            artists,
            validation_positions,
            crop_frames=self.crop_frames(),
            p=int(self.config.require("extractor.training.p")),
            k=int(self.config.require("extractor.training.k")),
            backbone=self.backbone,
        )


# --- module helpers ---------------------------------------------------------------
def _require_columns(index: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = [column for column in ["item_id", *columns] if column not in index.columns]
    if missing:
        raise ValueError(
            f"the index needs the columns item_id, {', '.join(columns)}; missing {missing}"
        )


def _fit_rows(config: Config, index: pd.DataFrame) -> np.ndarray:
    """Rows of ``index`` the band statistics of a corpus are fitted on (``embedding.fit_on``)."""
    fit_on = config.get("embedding.fit_on", _FIT_ON_DEFAULT)
    if fit_on == _FIT_ON_ALL:
        return np.ones(len(index), dtype=bool)
    if _SPLIT_COLUMN not in index.columns:
        raise ValueError(
            f"embedding.fit_on is {fit_on!r}, but the index has no {_SPLIT_COLUMN!r} column; "
            f"it has {list(index.columns)}"
        )
    return index[_SPLIT_COLUMN].to_numpy() == fit_on


def _exclusion_groups(summary: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Near-duplicate group of every item, from the cosine of its spectrogram summary."""
    norms = np.linalg.norm(summary, axis=1, keepdims=True)
    unit = summary / np.where(norms == 0, 1.0, norms)
    return duplicate_groups(ids, near_duplicate_pairs(unit, ids, threshold=NEAR_DUP_SIM))


def _write_summary(path: Path, summary: dict[str, Any]) -> None:
    """Write the summary through a temporary file, so its presence means it is complete."""
    partial = path.with_name(path.name + _PARTIAL_SUFFIX)
    partial.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(path)
