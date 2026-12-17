from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from slang.semantic import SemanticVector, comparison_specificity

from ._support import weighted_mean

_FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ContextFit:
    """Agreement on supporting anchors and their share of the requested weight."""

    agreement: float | None = None
    coverage: float = 0.0
    specificity: float = 0.0


@dataclass(frozen=True)
class ContextEvidence:
    support: _FloatArray
    fits: tuple[ContextFit, ...]


def aggregate_context(
    anchors: tuple[int, ...], contributions: list[_FloatArray],
    grounded: list[NDArray[np.bool_]], weights: _FloatArray, information: list[_FloatArray],
) -> tuple[ContextEvidence, ...]:
    """Average over comparable anchors, with zero for missing matches in a region."""
    indices = np.asarray(anchors)
    available = np.zeros(len(anchors), dtype=bool)
    for j, values in enumerate(contributions):
        available |= values[grounded[j]].any(axis=0)
    # Estimate the information of a missing cue from its measured occurrences.
    # A cue absent everywhere is missing, a cue present elsewhere can distinguish targets.
    known = np.concatenate([info[mask] for info, mask in zip(information, grounded, strict=True)])
    counts = (known > 0).sum(axis=0)
    reference = np.divide(known.sum(axis=0), counts, out=np.zeros_like(weights), where=counts > 0)
    support = []
    for j, values in enumerate(contributions):
        # Trace coverage also counts unsupported anchors, excluding the target.
        requested = indices != j
        mask = available & requested
        measured = information[j] * weights * grounded[j][:, None]
        total = measured[:, mask].sum(axis=1)
        scores = (values[:, mask] * measured[:, mask]).sum(axis=1)
        requested_mass = weights[requested].sum()
        matched = (values[:, mask] > 0) @ weights[mask]
        fits = tuple(
            ContextFit(float(score / info), float(mass / requested_mass), float(info / mass))
            if info and mass else ContextFit()
            for score, mass, info in zip(scores, matched, total, strict=True)
        )
        denominator = total + ((information[j][:, mask] == 0) * (reference * weights)[mask]).sum(axis=1)
        scores = np.divide(scores, denominator, out=np.zeros_like(scores), where=denominator > 0)
        support.append(ContextEvidence(scores, fits))
    return tuple(support)


def candidate_evidence(
    observations: Sequence[SemanticVector], vectors: Sequence[SemanticVector],
    weights: _FloatArray, fits: Sequence[ContextFit], affinity: _FloatArray,
    threshold: float, specificity: Mapping[str, float] | None,
) -> tuple[tuple[float, ContextFit], ...]:
    """Match observations within one assignment and retain measured rejections."""
    results = []
    for vector, column in zip(vectors, affinity.T, strict=True):
        matches = np.flatnonzero(column >= threshold)
        if not len(matches):
            # A below-threshold positive overlap is a measured rejection.
            known = [
                comparison_specificity(observations[i], vector, specificity)
                for i in np.flatnonzero(column > 0)
            ]
            fit = ContextFit(0.0, 0.0, sum(known) / len(known)) if known else ContextFit()
            results.append((0.0, fit))
            continue
        # Repeated observations in this assignment can support one candidate.
        # Use identical coefficients for the score and its diagnostic measurements.
        details = [
            (fits[i].specificity + comparison_specificity(observations[i], vector, specificity)) / 2
            for i in matches
        ]
        def pool(values: Sequence[float]) -> float:
            return weighted_mean(list(zip(values, details, strict=True)))

        fit = ContextFit(
            pool([fits[i].agreement or 0.0 for i in matches]),
            pool([fits[i].coverage for i in matches]),
            sum(details) / len(details),
        )
        results.append((pool([float(weights[i] * column[i]) for i in matches]), fit))
    return tuple(results)


def context_score(levels: Sequence[tuple[float, ContextFit]]) -> float:
    """Each resolution contributes once. Skip missing fits and include measured zeros."""
    return weighted_mean([
        (score, fit.specificity) for score, fit in levels if fit.agreement is not None
    ])
