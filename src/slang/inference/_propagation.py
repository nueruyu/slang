from collections.abc import Sequence

from slang.language import LexicalSense

from ._span_search import _SpanResult
from ._temporal import _TemporalSpan


def propagate_context(
    spans: Sequence[_TemporalSpan], results: Sequence[_SpanResult]
) -> tuple[tuple[float | None, ...], ...]:
    """Max-sum outside messages, excluding the receiving child's inside score."""
    outside: list[list[float | None]] = [
        [None] * len(result.groups) for result in results
    ]
    if not outside:
        return ()
    outside[-1] = [0.0] * len(outside[-1])
    for index in range(len(spans) - 1, -1, -1):
        if not spans[index].children:
            continue
        left, right = spans[index].children
        for group, context in zip(results[index].groups, outside[index], strict=True):
            if context is None:
                continue
            for member in group.members:
                i, j = member.children
                messages = (
                    (left, i, context + member.local_score + results[right].groups[j].best.inside),
                    (right, j, context + member.local_score + results[left].groups[i].best.inside),
                )
                for child, state, message in messages:
                    previous = outside[child][state]
                    if previous is None or message > previous:
                        outside[child][state] = message
    return tuple(tuple(row) for row in outside)


def refine_choices(
    choices: Sequence[Sequence[LexicalSense]],
    results: Sequence[_SpanResult],
    outside: Sequence[Sequence[float | None]],
) -> tuple[tuple[LexicalSense, ...], ...]:
    """Retain the union of leaf members reachable from the root frontier."""
    refined = []
    for index, senses in enumerate(choices):
        reachable = {
            member.senses[0].concept_id
            for group, context in zip(results[index].groups, outside[index], strict=True)
            if context is not None
            for member in group.members
        }
        refined.append(tuple(sense for sense in senses if sense.concept_id in reachable))
    return tuple(refined)


def supported_groups(
    spans: Sequence[_TemporalSpan],
    results: Sequence[_SpanResult],
    senses: Sequence[str],
) -> tuple[tuple[bool, ...], ...]:
    """Whether a detailed assignment has a derivation inside each coarse group."""
    supported: list[tuple[bool, ...]] = []
    for index, span in enumerate(spans):
        if not span.children:
            supported.append(tuple(
                any(member.senses[0].concept_id == senses[index] for member in group.members)
                for group in results[index].groups
            ))
            continue
        left, right = span.children
        supported.append(tuple(
            any(
                supported[left][member.children[0]]
                and supported[right][member.children[1]]
                for member in group.members
            )
            for group in results[index].groups
        ))
    return tuple(supported)
