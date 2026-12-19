"""Merge interchangeable subtrees only for idempotent reads and writes."""

from dataclasses import replace
from functools import partial

from slang.memory import Knowledge, State

from ._execution import Execution, execute
from ._operations import Interpretation, interpret
from .slots import Formation, SlotChart


class _PackedChart(SlotChart):
    collapsed = False

    def _compact(self, items: set[Formation]) -> set[Formation]:
        if len(items) < 2:
            return items
        seen = set()
        kept = set()
        for item in items:
            if item.arguments and None not in item.arguments and item.complete:
                # A parent can inspect the source, head and exposed shape.
                # Preserve the order of distinct factors in the score product.
                reading = interpret(item, self._knowledge.space)
                key = (
                    item.source.concept.id,
                    item.source.position,
                    item.head.concept.id,
                    item.head.position,
                    item.exposed.id,
                    reading.expression,
                    frozenset(reading.effects),
                    tuple(dict.fromkeys(reading.requirements)),
                    reading.conflicts,
                )
                if key in seen:
                    self.collapsed = True
                    continue
                seen.add(key)
            kept.add(item)
        return kept


def _packable(knowledge: Knowledge, words: tuple[str, ...]) -> bool:
    senses = [knowledge.lexicon.lookup(w) for w in words]
    if sum(len(row) > 1 for row in senses) < 2:
        return False
    keys = {sense.concept_id for row in senses for sense in row}
    keys.update(
        key for entries in knowledge.implicit_bindings.values() for key, _ in entries
    )
    for key in keys:
        binding = knowledge.bindings.get(key)
        if not binding:
            continue
        if any(slot.share_target for slot in binding.shape.slots):
            return False
        op = binding.operation
        if op and (op.kind not in ("assign", "compose", "read") or op.role is not None):
            return False
    return True


def _readings(
    knowledge: Knowledge, words: tuple[str, ...], chart: SlotChart | None = None
) -> tuple[Interpretation, ...]:
    chart = chart or SlotChart(knowledge)
    items = frozenset()
    for word in words:
        items = chart.add(word)
    return tuple(interpret(item, knowledge.space) for item in items if item.complete)


def execute_turn(
    state: State, knowledge: Knowledge, words: tuple[str, ...], *, question: bool
) -> Execution:
    chart = (
        _PackedChart(knowledge) if _packable(knowledge, words) else SlotChart(knowledge)
    )
    result = execute(state, _readings(knowledge, words, chart), question=question)
    if isinstance(chart, _PackedChart) and chart.collapsed:
        # Reconstruct diagnostics from the immutable inputs, never replay writes.
        return replace(result, _readings=partial(_readings, knowledge, words))
    return result
