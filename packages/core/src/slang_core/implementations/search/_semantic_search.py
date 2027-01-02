"""Lazy local combinations, ranked after their formed meanings are available."""

from dataclasses import dataclass, replace
from heapq import heappop, heappush
from itertools import count

from slang_core.models.possibility._choices import RelationalChoices


@dataclass
class _Resolved:
    formation: object
    selections: dict


class _Sequence:
    def __init__(self, source):
        self.source = iter(source)
        self.values = []
        self.complete = False

    def get(self, index):
        while len(self.values) <= index and not self.complete:
            value = next(self.source, None)
            if value is None:
                self.complete = True
            else:
                self.values.append(value)
        return self.values[index] if index < len(self.values) else None


class SemanticSearch:
    def __init__(self, meanings):
        self.meanings = meanings
        self.streams = {}
        self.counter = count()
        self.combinations = 0
        self.retained = {}

    def explore(self, sources):
        """Compare offered continuations, retaining unselected evaluated readings."""
        return _leading_forms(sources, self)

    def forms(self, node):
        if node not in self.streams:
            self.streams[node] = _Sequence(self._forms(node))
        return self.streams[node]

    def _push(self, queue, resolved, payload):
        heappush(
            queue,
            (
                -self.meanings.priority(resolved.formation),
                next(self.counter),
                resolved,
                payload,
            ),
        )

    def _forms(self, node):
        if isinstance(node, RelationalChoices):
            queue = []
            for variant in sorted(
                node.alternatives, key=lambda n: repr(n.source.concept.id)
            ):
                stream = self.forms(variant)
                if first := stream.get(0):
                    self._push(queue, first, (stream, 0))
            while queue:
                _, _, resolved, (stream, index) = heappop(queue)
                yield _Resolved(
                    resolved.formation, resolved.selections | {node: resolved.formation}
                )
                if following := stream.get(index + 1):
                    self._push(queue, following, (stream, index + 1))
            return
        children = tuple(dict.fromkeys(c for c in node.arguments if c is not None))
        streams = tuple(self.forms(child) for child in children)
        queue = []
        seen = set()

        def offer(indices):
            if indices in seen:
                return
            seen.add(indices)
            selected = tuple(
                stream.get(i) for stream, i in zip(streams, indices, strict=True)
            )
            if any(value is None for value in selected):
                return
            choices = {}
            valid = True
            for value in selected:
                for key, choice in value.selections.items():
                    if key in choices and choices[key] != choice:
                        valid = False
                    choices[key] = choice
            replacements = {
                child: value.formation
                for child, value in zip(children, selected, strict=True)
            }
            formation = replace(
                node, arguments=tuple(replacements.get(c, c) for c in node.arguments)
            )
            resolved = _Resolved(formation, choices)
            self.combinations += 1
            if valid:
                self._push(queue, resolved, (indices, True))
            else:
                heappush(
                    queue,
                    (float("inf"), next(self.counter), resolved, (indices, False)),
                )

        offer((0,) * len(children))
        while queue:
            _, _, resolved, (indices, valid) = heappop(queue)
            if valid:
                yield resolved
            for i in range(len(children)):
                offer(indices[:i] + (indices[i] + 1,) + indices[i + 1 :])


def _leading_forms(sources, order):
    queue = []
    sequence = count()
    emitted = set()

    def readings(source):
        for root in source:
            stream = order.forms(root)
            index = 0
            while (resolved := stream.get(index)) is not None:
                yield resolved.formation
                index += 1

    def offer(stream):
        for formation in stream:
            if formation not in emitted:
                order.retained.setdefault(formation, None)
                heappush(
                    queue,
                    (
                        -order.meanings.priority(formation),
                        next(sequence),
                        formation,
                        stream,
                    ),
                )
                return

    for source in sources:
        offer(readings(source))
    while queue:
        _, _, formation, stream = heappop(queue)
        if formation not in emitted:
            emitted.add(formation)
            yield formation
        offer(stream)
