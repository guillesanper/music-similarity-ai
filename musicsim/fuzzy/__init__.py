"""Fuzzy modelling: graded membership instead of a crisp 0/1 decision.

Importing this package registers the ``fuzzy_knn`` graph builder in
:data:`musicsim.registry.GRAPH_BUILDERS`, which is what
:func:`musicsim.registry.load_plugins` relies on.
"""

from __future__ import annotations

from musicsim.fuzzy import graph  # noqa: F401  (register "fuzzy_knn")

__all__: list[str] = []
