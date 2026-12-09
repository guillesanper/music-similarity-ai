"""Evaluators: score a run's representation(s) and write metrics under it.

Importing this package registers every evaluator (``retrieval``, ``structure``,
``triplets``, ``robustness``, ``variants``) in
:data:`musicsim.registry.EVALUATORS`. The pure metric functions live in
:mod:`musicsim.evaluation.hubness`, :mod:`musicsim.evaluation.structure` and
:mod:`musicsim.evaluation.triplets`.
"""

from __future__ import annotations

from musicsim.evaluation import (
    graph_evaluator,  # noqa: F401  (registers "structure")
    retrieval,  # noqa: F401  (registers "retrieval")
    robustness_evaluator,  # noqa: F401  (registers "robustness")
    triplets,  # noqa: F401  (registers "triplets")
    variants,  # noqa: F401  (registers "variants")
)
from musicsim.evaluation.base import Evaluator

__all__ = ["Evaluator"]
