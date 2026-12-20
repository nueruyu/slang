"""Merge interchangeable subtrees only for idempotent reads and writes."""

from dataclasses import replace

from slang_core.common import log_sum_exp
from slang_core.inference import (
    Execution,
    Interpretation,
    _interpret,
    execute,
    interpret_all,
)
from slang_core.inference.slots import Formation
from slang_core.memory import Memory
from slang_core.relational import ResultKind
from slang_core.semantic import Composition, TurnProjections

from ._knowledge import Knowledge
from .slots import SlotChart


class _PackedChart(SlotChart):
    def __init__(self, knowledge: Knowledge):
        super().__init__(knowledge)
        self.collapsed = False
        self._safe: set[Formation] = set()
        self._projections = TurnProjections(knowledge.space)
        self._folded: dict[Formation, Interpretation] = {}

    def add(self, word: str) -> frozenset[Formation]:
        # Only keep the frontier. Earlier spans can be recomputed if revisited.
        self._folded.clear()
        return super().add(word)

    def _protected(self, item: Formation) -> bool:
        ops = item.shape.operations
        if any(
            (
                op.predicate is not None
                or op.role is not None
                or op.result_kind is ResultKind.STATEMENT
            )
            for op in ops
        ):
            return True
        if any(slot.share_target for slot in item.shape.slots):
            return True
        exposed = item.exposed
        return any(exposed.accepts(name) for name in self._knowledge.predicate_shapes)

    def _compact(self, items: set[Formation]) -> set[Formation]:
        groups = {}
        merged = {}
        kept = set()
        for item in items:
            ops = item.shape.operations
            if not item.arguments:
                if not ops:
                    self._safe.add(item)
                kept.add(item)
                continue

            # A wrapping operation can inspect its operand as a predicate.
            # Shared targets and non-idempotent operations retain their trees.
            if self._protected(item):
                kept.add(item)
                continue
            op = next(iter(ops), None)
            if op and op.result_kind is ResultKind.EXPRESSION and op.target is not None:
                target = item.arguments[op.target]
                inner = next(iter(target.shape.operations), None) if target else None
                if inner and inner.result_kind in {
                    ResultKind.STATEMENT,
                    ResultKind.QUERY,
                }:
                    # A modifier cannot consume a statement or read as a value.
                    self.collapsed = True
                    continue
            if not all(child in self._safe for child in item.arguments):
                kept.add(item)
                continue
            if len(items) > 1:
                # A parent can inspect the source, head and exposed shape.
                head = item.head
                interface = (
                    item.source.concept.id,
                    item.source.key,
                    head.concept.id,
                    head.key,
                    item.exposed.id,
                )
                # Refine a grammatical group only by its observable semantics.
                # Distinct construction values may have identical projected axes.
                seen = groups.setdefault(interface, {})
                reading = _interpret(item, self._projections, self._folded)
                key = (
                    reading.expression,
                    frozenset(reading.effects),
                    reading.comparisons,
                    reading.conflicts,
                )
                if key in seen:
                    self.collapsed = True
                    first = seen[key]
                    merged.setdefault(first, [first.log_prior]).append(item.log_prior)
                    continue
                seen[key] = item
                if (
                    isinstance(reading.expression, Composition)
                    and not reading.comparisons
                ):
                    self._folded[item] = reading
            self._safe.add(item)
            kept.add(item)
        for representative, priors in merged.items():
            kept.remove(representative)
            kept.add(replace(representative, packed_log_prior=log_sum_exp(priors)))
        return kept


def _chart(knowledge: Knowledge, words: tuple[str, ...]) -> SlotChart:
    senses = [knowledge.lexicon.lookup(w) for w in words]
    if sum(len(row) > 1 for row in senses) < 2:
        return SlotChart(knowledge)
    return _PackedChart(knowledge)


def _readings(
    knowledge: Knowledge, words: tuple[str, ...], chart: SlotChart | None = None
) -> tuple[Interpretation, ...]:
    chart = chart or SlotChart(knowledge)
    items = frozenset()
    for word in words:
        items = chart.add(word)
    return interpret_all(items, knowledge.space)


def execute_turn(
    state: Memory,
    knowledge: Knowledge,
    words: tuple[str, ...],
    *,
    question: bool,
    confidence: float = 1.0,
    observation_id: str | None = None,
) -> Execution:
    chart = _chart(knowledge, words)
    result = execute(
        state,
        knowledge.apply_mood(_readings(knowledge, words, chart), question),
        confidence=confidence,
        observation_id=observation_id,
    )
    if isinstance(chart, _PackedChart) and chart.collapsed:
        # Reconstruct diagnostics from the immutable inputs, never replay writes.
        return replace(
            result,
            _readings=lambda: knowledge.apply_mood(
                _readings(knowledge, words), question
            ),
        )
    return result
