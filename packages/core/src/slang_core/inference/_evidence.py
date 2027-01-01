"""Reevaluate each input once, conditioned on its world's parent hypothesis."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from math import fsum

from slang_core.memory import Evidence, Parents, Patch, members
from slang_core.possibility import ConceptSelectionWeights
from slang_core.scoring import Comparison, log_score
from slang_core.semantic import Composition, TurnProjections

from ._bound_operation import BoundOperation
from ._comparison import world_comparisons
from ._concept_lookup import remembered_fit


@dataclass(frozen=True)
class _Input:
    prefix: Patch
    before: Patch
    comparisons: tuple[Comparison, ...]
    targets: tuple[tuple[str | int | Composition, str | int], ...]
    candidates: tuple[tuple[str | int, ...], ...]
    expectations: tuple[BoundOperation, ...]
    selection_weights: ConceptSelectionWeights
    log_prior: float
    parents: frozenset[str] = frozenset()

    def parent_dependencies(self, heap):
        """Only mutable definitions reachable from this comparison can revise it."""
        pending = [term for pair in self.targets for term in pair]
        pending.extend(candidate for group in self.candidates for candidate in group)
        pending.extend(term for c in self.comparisons for term in (c.left, c.right))
        pending.extend(
            term for e in self.expectations for term in (e.target, e.attribute, e.value)
        )
        fields = defaultdict(list)
        for (subject, axis), value in self.prefix | self.before:
            fields[subject].extend((axis, *members(value)))
        seen = set()
        while pending:
            term = pending.pop()
            if term in seen:
                continue
            seen.add(term)
            if isinstance(term, Composition):
                pending.extend(term.labels)
                for axis, values in term.attributes.items():
                    pending.extend((axis, *values))
            elif isinstance(term, (str, int)):
                pending.extend(heap.labels(term))
                pending.extend(heap.references(term))
                pending.extend(fields[term])
        return frozenset(seen & heap.introduced)

    def evaluate(self, heap, parents, confidence, sequence):
        heap = heap.with_facts(self.prefix)
        local = dict(self.before) | parents
        projections = TurnProjections(heap.space_for(local))
        reference = []
        for (term, subject), candidates in zip(
            self.targets, self.candidates, strict=True
        ):
            if isinstance(term, int):
                continue
            fits = [
                remembered_fit(projections, heap, term, candidate, local)
                for candidate in candidates
            ]
            weights = self.selection_weights.log_weights(
                tuple(fit.contribution for fit in fits)
            )
            index = candidates.index(subject) + 1 if subject in candidates else 0
            reference.append(weights[index])
        base = self.log_prior + fsum(reference)
        comparisons = world_comparisons(heap, self.comparisons, local)
        gains = defaultdict(list)
        targets = dict(self.targets)
        for comparison in comparisons:
            if comparison.left in targets:
                gains[targets[comparison.left]].append(comparison)
        contribution = log_score(0, comparisons, 1) + _memory_score(
            heap, self.expectations, local
        )
        return _InputEvidence(
            tuple(c.affinity for c in dict.fromkeys(comparisons)),
            confidence,
            frozenset(
                (target, log_score(0, tuple(gains[target]), confidence))
                for target in targets.values()
            ),
            base,
            sequence=sequence,
            contribution=contribution,
            _input=self if self.parents else None,
            _parents=frozenset(
                (
                    (name, Parents()),
                    local.get((name, Parents()), heap.local(name, Parents())),
                )
                for name in self.parents
            ),
        )


@dataclass(frozen=True)
class _InputEvidence(Evidence):
    sequence: int = field(default=0, kw_only=True)
    contribution: float = field(default=0, kw_only=True)
    _input: _Input | None = field(kw_only=True, compare=False, repr=False)
    _parents: frozenset = field(kw_only=True, compare=False, repr=False)

    @property
    def log_weight(self):
        return self.log_prior + self.confidence * self.contribution

    @property
    def references(self):
        inputs = self._input
        if inputs is None:
            return frozenset()
        refs = set()
        for (subject, axis), value in inputs.prefix | inputs.before:
            refs.update((subject, axis, *members(value)))
        for term, subject in inputs.targets:
            refs.update((term, subject))
        for candidates in inputs.candidates:
            refs.update(candidates)
        for operation in inputs.expectations:
            refs.update((operation.target, operation.attribute, operation.value))
        for comparison in inputs.comparisons:
            refs.update((comparison.left, comparison.right))
        pending = [ref for ref in refs if isinstance(ref, Composition)]
        while pending:
            term = pending.pop()
            nested = set(term.labels)
            for axis, values in term.attributes.items():
                nested.update((axis, *values))
            pending.extend(ref for ref in nested - refs if isinstance(ref, Composition))
            refs.update(nested)
        return frozenset(ref for ref in refs if isinstance(ref, int))


def distribute_support(support, log_weight, *, sequence=None):
    """Record a conditional allocation in the input that generated the branch."""
    latest = max(
        (
            e
            for e in support.evidence
            if isinstance(e, _InputEvidence)
            and (sequence is None or e.sequence == sequence)
        ),
        key=lambda e: e.sequence,
    )
    offset = log_weight - support.log_weight
    shifted = replace(
        latest,
        log_prior=latest.log_prior + offset,
        _input=replace(latest._input, log_prior=latest._input.log_prior + offset)
        if latest._input is not None
        else None,
    )
    return replace(
        support,
        log_weight=log_weight,
        evidence=(support.evidence - {latest}) | {shifted},
    )


def _memory_score(heap, expectations, local):
    """Compare requested values only with the facts preceding this input."""
    projections = TurnProjections(heap.space_for(local))
    scores = []
    for expectation in dict.fromkeys(expectations):
        if expectation.value is None:
            continue
        fits = (
            remembered_fit(projections, heap, expectation.value, value, local)
            for value in members(heap.read(*expectation.key, local))
        )
        scores.append(
            max((fit.contribution for fit in fits if fit is not None), default=0)
        )
    return fsum(scores)


class _InputEvaluation:
    """Turn-local reuse of identical evaluations; never pool world weights."""

    def __init__(self, heap):
        self.heap = heap
        self._cache = {}

    def revise(self, support, local):
        parents = {
            (name, Parents()): local.get(
                (name, Parents()), self.heap.local(name, Parents())
            )
            for name in self.heap.introduced
        }
        evidence = set()
        changes = []
        for previous in support.evidence:
            if not isinstance(previous, _InputEvidence) or previous._input is None:
                evidence.add(previous)
                continue
            links = frozenset(
                (key, value)
                for key, value in parents.items()
                if key[0] in previous._input.parents
            )
            if previous._parents == links:
                evidence.add(previous)
                continue
            key = previous._input, links, previous.confidence, previous.sequence
            if key not in self._cache:
                self._cache[key] = previous._input.evaluate(
                    self.heap, parents, previous.confidence, previous.sequence
                )
            current = self._cache[key]
            evidence.add(current)
            changes.append(current.log_weight - previous.log_weight)
        return replace(
            support,
            log_weight=support.log_weight + fsum(changes),
            evidence=frozenset(evidence),
        )
