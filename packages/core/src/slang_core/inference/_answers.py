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


class _AnswerAxis:
    """Accumulate the existing query formula without replaying earlier meanings."""

    def __init__(self, choices, local):
        self.choices = choices
        self.local = local
        self.mass = float("-inf")
        self.total = float("-inf")
        self.strongest = 0.0
        self.prior = float("-inf")
        self.proposals = {}
        self.direct = {}
        self.evaluated = False

    def add_steps(self, read, conditions, prior):
        self.mass = log_sum_exp((self.mass, prior))
        heap = self.choices.heap
        terms, checks = _descriptions(read, conditions)
        for term in terms:
            yield
            if isinstance(term, int):
                value = (
                    heap.read(term, read.attribute, self.local)
                    if self.choices.available(term, self.local)
                    and _supported(heap, term, term, checks, self.local)
                    else None
                )
                self.direct[value] = max(self.direct.get(value, prior), prior)
                self.evaluated = True
                yield True
                continue
            for subject, score in self.choices.contributions(
                term, self.local, read_axis=read.attribute
            ):
                yield
                if not _supported(heap, read.target, subject, checks, self.local):
                    continue
                value = heap.read(subject, read.attribute, self.local)
                self.total = log_sum_exp((self.total, score))
                self.strongest = max(self.strongest, score)
                self.prior = max(self.prior, prior)
                weighted = prior + score
                self.proposals[value] = max(
                    self.proposals.get(value, weighted), weighted
                )
                self.evaluated = True
                yield True

    def candidates(self, weight, axis):
        matches = dict(self.direct)
        if self.proposals:
            missing, offset = self.choices.weights.log_allocation(
                self.strongest, self.total
            )
            value = self.prior + missing
            matches[None] = max(matches.get(None, value), value)
            for value, score in self.proposals.items():
                weighted = score + offset
                matches[value] = max(matches.get(value, weighted), weighted)
        if not matches:
            return [AnswerCandidate(None, weight, axis)]
        scale = log_sum_exp(matches.values())
        return [
            AnswerCandidate(value, weight + score - scale, axis)
            for value, score in matches.items()
        ]


class QueryEvaluation:
    """Evaluate each available query reading in one world immediately.

    Candidate weights are conditional on the readings processed so far. They
    are revised as that competition grows; unexplored readings remain pending.
    """

    def __init__(self, state, local, confidence):
        self.choices = ConceptLookup(state)
        self.local = local
        self.confidence = confidence
        self.axes = {}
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
        for read in reads:
            axis = self.axes.setdefault(
                read.attribute, _AnswerAxis(self.choices, self.local)
            )
            for changed in axis.add_steps(read, conditions, weight):
                if changed:
                    self._refresh(prior)
                yield
            axis.evaluated = True
        self._refresh(prior)
        yield

    def _refresh(self, prior):
        self._prior = prior
        self._dirty = True

    @property
    def answers(self):
        if not self._dirty:
            return self._answers
        active = {name: axis for name, axis in self.axes.items() if axis.evaluated}
        scale = log_sum_exp(axis.mass for axis in active.values())
        self._answers = tuple(
            candidate
            for name, axis in active.items()
            for candidate in axis.candidates(self._prior + axis.mass - scale, name)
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
