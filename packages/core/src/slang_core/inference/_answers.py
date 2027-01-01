"""Keep competing answers separate across worlds."""

from dataclasses import dataclass, replace
from math import exp, log

from slang_core.common import UNION, log_sum_exp
from slang_core.memory import Address, Values, members
from slang_core.scoring import log_score
from slang_core.semantic import Composition

from ._comparison import world_comparisons
from ._concept_lookup import ConceptLookup, condition_for


@dataclass(frozen=True)
class AnswerCandidate:
    value: Values
    log_weight: float
    attribute: Address | None = None

    @property
    def weight(self) -> float:
        return exp(self.log_weight)


def _descriptions(read, conditions):
    """Fold descriptive conditions into the request. Keep operation provenance exact."""
    terms = iter((read.target,))
    checks = []
    for condition in conditions:
        if (
            condition.target != read.target
            or isinstance(read.target, int)
            or condition.value is None
            or condition.calculated
        ):
            checks.append(condition)
            continue
        terms = _modified(terms, condition)
    return terms, checks


def _modified(terms, condition):
    action = UNION if condition.kind == "input" else condition.kind
    for term in terms:
        yield from (
            Composition({term}) if isinstance(term, str) else term
        ).modifications(condition.attribute, condition.value, action)


def _supported(heap, target, subject, checks, local):
    for check in checks:
        ref = subject if check.target == target else check.target
        if isinstance(ref, Composition):
            ref = heap.lookup(ref)
        if ref is None or not heap.matches_all(
            [condition_for(ref, check.attribute, check.kind, check.value)], local
        ):
            return False
    return True


class _AnswerTerm:
    """Existing/new allocation for one description in one interpretation."""

    def __init__(self, weights):
        self.weights = weights
        self.matches = []
        self.total = float("-inf")
        self.strongest = 0.0
        self.direct = False
        self.evaluated = False

    def candidates(self, weight, axis):
        if not self.matches:
            return [AnswerCandidate(None, weight, axis)]
        if self.direct:
            return [AnswerCandidate(value, weight, axis) for value, _ in self.matches]
        missing, offset = self.weights.log_allocation(self.strongest, self.total)
        return [AnswerCandidate(None, weight + missing, axis)] + [
            AnswerCandidate(value, weight + score + offset, axis)
            for value, score in self.matches
        ]


class _AnswerReading:
    """Keep one read operation's outcomes separate from other interpretations."""

    def __init__(self, choices, local, read, weight):
        self.choices = choices
        self.local = local
        self.read = read
        self.weight = weight
        self.terms = []

    def add_steps(self, conditions):
        heap = self.choices.heap
        read = self.read
        terms, checks = _descriptions(read, conditions)
        for term in terms:
            group = _AnswerTerm(self.choices.weights)
            self.terms.append(group)
            yield
            if isinstance(term, int):
                value = (
                    heap.read(term, read.attribute, self.local)
                    if self.choices.available(term, self.local)
                    and _supported(heap, term, term, checks, self.local)
                    else None
                )
                group.direct = True
                group.matches.append((value, 0.0))
                group.evaluated = True
                yield
                continue
            for subject, score in self.choices.contributions(
                term, self.local, read_axis=read.attribute
            ):
                yield
                if not _supported(heap, read.target, subject, checks, self.local):
                    continue
                group.matches.append(
                    (heap.read(subject, read.attribute, self.local), score)
                )
                group.total = log_sum_exp((group.total, score))
                group.strongest = max(group.strongest, score)
                group.evaluated = True
                yield
            group.evaluated = True
            yield

    @property
    def evaluated(self):
        return any(term.evaluated for term in self.terms)

    def candidates(self, weight):
        active = [term for term in self.terms if term.evaluated]
        for term in active:
            yield from term.candidates(weight - log(len(active)), self.read.attribute)


class QueryEvaluation:
    """Retain each interpretation and each remembered match independently."""

    def __init__(self, state, local, confidence):
        self.choices = ConceptLookup(state)
        self.local = local
        self.confidence = confidence
        self.readings = []
        self._prior = 0
        self._dirty = False
        self._answers = ()

    def add_steps(self, reading, prior):
        if (
            reading.ownership_context is not None
            and not reading.ownership_context.matches(self.local)
        ):
            return
        reads = tuple(dict.fromkeys(e for e in reading.operations if e.kind == "read"))
        conditions = tuple(e for e in reading.operations if e.kind != "read")
        comparisons = world_comparisons(
            self.choices.heap, reading.comparisons, self.local
        )
        weight = log_score(reading.log_prior, comparisons, self.confidence) - log(
            len(reads)
        )
        self._prior = prior
        for read in reads:
            outcome = _AnswerReading(self.choices, self.local, read, weight)
            self.readings.append(outcome)
            for _ in outcome.add_steps(conditions):
                self._dirty = True
                yield
        self._dirty = True
        yield

    @property
    def answers(self):
        if not self._dirty:
            return self._answers
        active = [reading for reading in self.readings if reading.evaluated]
        scale = log_sum_exp(reading.weight for reading in active) if active else 0.0
        self._answers = tuple(
            candidate
            for reading in active
            for candidate in reading.candidates(self._prior + reading.weight - scale)
        )
        self._dirty = False
        return self._answers


def _normalize(candidates):
    if not candidates:
        return ()
    scale = log_sum_exp(c.log_weight for c in candidates)
    return tuple(
        sorted(
            (replace(c, log_weight=c.log_weight - scale) for c in candidates),
            key=lambda c: (-c.log_weight, sorted(map(repr, members(c.value)))),
        )
    )
