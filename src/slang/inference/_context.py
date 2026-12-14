from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from slang.memory import Context
from slang.semantics import (
    CompositionProjection,
    LocalSemanticSpace,
    SemanticVector,
)

from ._policy import InferencePolicy
from ._temporal import _TemporalSpan, build_temporal_hierarchy

_FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class _Options:
    rows: _FloatArray
    costs: _FloatArray


@dataclass(frozen=True)
class _ContextLevel:
    spans: tuple[_TemporalSpan, ...]
    options: tuple[_Options, ...]
    length: int


@dataclass(frozen=True)
class _ReferenceLevel:
    """Sparse, reusable representation of a fully observed context."""

    spans: tuple[_TemporalSpan, ...]
    vectors: tuple[SemanticVector, ...]
    length: int

    def encode(self, local: LocalSemanticSpace) -> _ContextLevel:
        rows = local.encode(self.vectors)
        return _ContextLevel(
            self.spans,
            tuple(_Options(rows[i:i + 1], np.zeros(1)) for i in range(len(rows))),
            self.length,
        )


class _ContextEncoder:
    def __init__(
        self,
        vectors: Mapping[str, SemanticVector],
        local: LocalSemanticSpace,
        projection: CompositionProjection,
        policy: InferencePolicy,
    ) -> None:
        self.local = local
        self._rows = dict(
            zip(vectors, local.encode(tuple(vectors.values())), strict=True)
        )
        self._missing = local.encode((SemanticVector({}),))
        self._projection = projection
        self._policy = policy

    def _leaf(self, choices: Context) -> tuple[_Options, ...]:
        return tuple(
            _Options(
                np.stack([self._rows[sense.concept_id] for sense in senses]),
                np.array([1.0 - sense.prior for sense in senses]),
            )
            if senses
            else _Options(self._missing, np.ones(1))
            for senses in choices
        )

    def _group(self, options: _Options, *, bound: bool) -> _Options:
        # Keep the best prior representative in each quantized region.
        # Fine resolution is rebuilt from the original lexical choices.
        representatives: dict[tuple[int, ...], int] = {}
        for i in np.argsort(options.costs, kind="stable"):
            key = self.local.quantized_key(options.rows[i], self._policy.possibility_bins)
            representatives.setdefault(key, int(i))
        indices = list(representatives.values())
        if bound:
            indices = indices[:self._policy.beam_width]
        return _Options(options.rows[indices], options.costs[indices])

    def hierarchy(self, context: Context) -> tuple[_TemporalSpan, ...]:
        leaves = tuple(self._group(leaf, bound=True) for leaf in self._leaf(context))
        return build_temporal_hierarchy(
            tuple(leaf.rows for leaf in leaves), self.local, self._projection
        )

    def encode(
        self, context: Context, hierarchy: tuple[_TemporalSpan, ...], depth: int
    ) -> _ContextLevel:
        leaves = self._leaf(context)
        if depth == 0:
            return _ContextLevel(hierarchy[:len(context)], leaves, len(context))

        options = [self._group(leaf, bound=True) for leaf in leaves]
        for span in hierarchy[len(leaves):]:
            left_index, right_index = span.children
            left, right = options[left_index], options[right_index]
            left_span = hierarchy[left_index]
            left_length = left_span.stop - left_span.start
            right_length = span.stop - span.start - left_length
            combined = _Options(
                self.local.compose(left.rows, right.rows, self._projection),
                (
                    np.add.outer(left.costs * left_length, right.costs * right_length)
                    / (left_length + right_length)
                ).ravel(),
            )
            options.append(self._group(combined, bound=True))

        frontier = [len(hierarchy) - 1]
        # Expand the data-dependent temporal tree as semantic detail increases.
        for _ in range(self._policy.semantic_levels - depth):
            frontier = [
                child
                for i in frontier
                for child in (hierarchy[i].children or (i,))
            ]
        return _ContextLevel(
            tuple(hierarchy[i] for i in frontier),
            tuple(options[i] for i in frontier),
            len(context),
        )

    def reference(
        self, context: Context, hierarchy: tuple[_TemporalSpan, ...], depth: int,
    ) -> _ReferenceLevel:
        level = self.encode(context, hierarchy, depth)
        return _ReferenceLevel(
            level.spans,
            tuple(self.local.decode(option.rows[0]) for option in level.options),
            level.length,
        )

    def key(self, level: _ContextLevel, continuation: str) -> tuple[object, ...]:
        return (
            tuple(
                (span.stop - span.start, self.local.quantized_key(option.rows[0], self._policy.possibility_bins))
                for span, option in zip(level.spans, level.options, strict=True)
            ),
            self.local.quantized_key(self._rows[continuation], self._policy.possibility_bins),
        )
