"""Compatibility imports for the original public API."""
from slang.semantic import (
    AxisStatistics,
    CompositionProjection,
    Concept,
    LocalSemanticSpace,
    SemanticSpace,
    SemanticVector,
    Specificity,
    axis_statistics,
    hierarchy_specificity,
    matching_errors,
    project_vectors,
    semantic_affinities,
    symmetric_errors,
)
from slang.semantic import SemanticFit as TemporalFit
from slang.temporal import TemporalElement, TemporalLink, TemporalSequence

__all__ = [
    "AxisStatistics",
    "CompositionProjection",
    "Concept",
    "LocalSemanticSpace",
    "SemanticSpace",
    "SemanticVector",
    "Specificity",
    "TemporalElement",
    "TemporalFit",
    "TemporalLink",
    "TemporalSequence",
    "axis_statistics",
    "hierarchy_specificity",
    "matching_errors",
    "project_vectors",
    "semantic_affinities",
    "symmetric_errors",
]
