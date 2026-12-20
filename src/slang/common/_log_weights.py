"""Stable summation of mutually exclusive alternatives."""

from collections.abc import Iterable
from math import exp, fsum, log


def log_sum_exp(weights: Iterable[float]) -> float:
    terms = tuple(weights)
    if len(terms) == 1:
        return terms[0]
    largest = max(terms)
    return largest + log(fsum(exp(term - largest) for term in terms))
