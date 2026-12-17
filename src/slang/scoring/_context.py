from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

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
    weights: _FloatArray, information: list[_FloatArray],
) -> tuple[ContextEvidence, ...]:
    """Every requested cue has a share, even when no observation supports it."""
    indices = np.asarray(anchors)
    support = []
    for j, values in enumerate(contributions):
        # Trace coverage also counts unsupported anchors, excluding the target.
        requested = indices != j
        measured = information[j] * weights
        total = measured[:, requested].sum(axis=1)
        scores = (values[:, requested] * measured[:, requested]).sum(axis=1)
        requested_mass = weights[requested].sum()
        matched = (values[:, requested] > 0) @ weights[requested]
        fits = tuple(
            ContextFit(float(score / info), float(mass / requested_mass), float(info / mass))
            if info and mass else ContextFit()
            for score, mass, info in zip(scores, matched, total, strict=True)
        )
        scores = scores / requested_mass if requested_mass else np.zeros_like(scores)
        support.append(ContextEvidence(scores, fits))
    return tuple(support)


def candidate_evidence(
    weights: _FloatArray, fits: Sequence[ContextFit], affinity: _FloatArray,
    threshold: float, specificity: _FloatArray,
) -> tuple[tuple[float, ContextFit], ...]:
    """Match observations within one assignment and retain measured rejections."""
    results = []
    for information, column in zip(specificity.T, affinity.T, strict=True):
        matches = np.flatnonzero(column >= threshold)
        if not len(matches):
            # A below-threshold positive overlap is a measured rejection.
            known = [
                float(information[i])
                for i in np.flatnonzero(column > 0)
            ]
            fit = ContextFit(0.0, 0.0, sum(known) / len(known)) if known else ContextFit()
            results.append((0.0, fit))
            continue
        # Repeated observations in this assignment can support one candidate.
        # Use identical coefficients for the score and its diagnostic measurements.
        details = [
            (fits[i].specificity + float(information[i])) / 2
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
