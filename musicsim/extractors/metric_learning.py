"""Metric learning on log-mel spectrograms: ``siamese_mel`` and ``triplet_mel``.

Both train the :class:`~musicsim.training.models.CnnBackbone` of the ``cnn``
extractor directly as an embedding, on the same input, batches, budget and
inference (:class:`musicsim.extractors.cnn.SpectrogramModelExtractor`); only
the loss differs, so the three spectrogram models compare the training
objectives and nothing else.

* ``siamese_mel``: the contrastive loss on the cosine distance (``Hadsell2006``)
  over the balanced positive and negative pairs of every PxK batch
  (:func:`musicsim.training.data.contrastive_pairs`), the loss of
  ``siamese_emb`` and ``siamese_desc``.
* ``triplet_mel``: the triplet loss with semi-hard negatives mined inside the
  batch (``Schroff2015``), every anchor-positive pair of the batch counting.

Positives are same-genre crops by different artists and negatives
different-genre crops, the rule of every learned model of this project
(:mod:`musicsim.training.data`). The margin (``extractor.training.margin``) is
on the cosine distance, in ``(0, 2]`` (:mod:`musicsim.training.losses`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from musicsim.extractors.cnn import (
    SpectrogramModelExtractor,
    SpectrogramTask,
    StandardizedSpectrograms,
)
from musicsim.registry import register_extractor
from musicsim.training.data import contrastive_pairs

if TYPE_CHECKING:
    import torch
    from torch import nn

__all__ = [
    "ContrastiveTask",
    "SiameseMelExtractor",
    "TripletMelExtractor",
    "TripletTask",
]


# --- training tasks ----------------------------------------------------------------
class ContrastiveTask(SpectrogramTask):
    """Contrastive loss of the batch's balanced positive and negative pairs of crops."""

    def __init__(self, *args: object, margin: float, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.margin = float(margin)

    def loss(self, model: nn.Module, batch: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        from musicsim.training.losses import contrastive_loss

        embeddings = model(self.crops(batch, rng))
        first, second, is_positive = contrastive_pairs(
            self._labels[batch], self._artists[batch], generator=rng
        )
        return contrastive_loss(embeddings, first, second, is_positive, margin=self.margin)


class TripletTask(SpectrogramTask):
    """Triplet loss with semi-hard negatives over the crops of a batch."""

    def __init__(self, *args: object, margin: float, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.margin = float(margin)

    def loss(self, model: nn.Module, batch: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        from musicsim.training.losses import triplet_semihard_loss

        embeddings = model(self.crops(batch, rng))
        return triplet_semihard_loss(
            embeddings, self._labels[batch], self._artists[batch], margin=self.margin
        )


# --- the extractors ----------------------------------------------------------------
class _MetricLearningExtractor(SpectrogramModelExtractor):
    """The backbone trained as an embedding, with the task of :attr:`task_class`."""

    task_class: type[ContrastiveTask | TripletTask]

    def build_model(self, n_classes: int, generator: torch.Generator) -> nn.Module:
        """The bare backbone; ``n_classes`` is unused, there is no classifier."""
        from musicsim.training.models import CnnBackbone

        return CnnBackbone(generator=generator)

    def make_task(
        self,
        spectrograms: StandardizedSpectrograms,
        train_positions: np.ndarray,
        labels: np.ndarray,
        artists: np.ndarray,
        validation_positions: np.ndarray,
    ) -> SpectrogramTask:
        return self.task_class(
            spectrograms,
            train_positions,
            labels,
            artists,
            validation_positions,
            crop_frames=self.crop_frames(),
            p=int(self.config.require("extractor.training.p")),
            k=int(self.config.require("extractor.training.k")),
            backbone=self.backbone,
            margin=float(self.config.require("extractor.training.margin")),
        )


@register_extractor("siamese_mel")
class SiameseMelExtractor(_MetricLearningExtractor):
    """The backbone trained with the contrastive loss."""

    task_class = ContrastiveTask


@register_extractor("triplet_mel")
class TripletMelExtractor(_MetricLearningExtractor):
    """The backbone trained with the semi-hard triplet loss."""

    task_class = TripletTask
