"""Extend each world with independent explanations of newly observed fields."""

from slang_core.models.memory import Parents, Presence
from slang_core.models.possibility import combinations
from slang_core.models.semantic import parent_candidates


def _observed(heap, name, local):
    # Keep examples separate: ownership can generalize, individual values cannot.
    return {
        subject: fields
        for subject in sorted({name, *heap.instances(name)}, key=repr)
        if (
            subject not in heap.conditional
            or local.get((subject, Presence())) == subject
        )
        and (fields := heap.observations(subject, local))
    }


def _axes(examples):
    return {axis for fields in examples.values() for axis in fields}


def infer_parents(heap, before, patch, *, search=None):
    local = before | patch
    choices = []
    for name in sorted(heap.introduced):
        fields = _observed(heap, name, local)
        previous = _observed(heap, name, before)
        if fields == previous:
            continue
        current = next(iter(heap.field(name, Parents(), before).coordinates), None)
        if _axes(fields) != _axes(previous):
            candidates = (
                *(
                    search.find(_axes(fields))
                    if search is not None
                    else parent_candidates(
                        heap.space, _axes(fields), exclude=heap.introduced
                    )
                ),
                None,
            )
        else:
            # New values update the existing explanation without duplicating forks.
            candidates = (current,)
        options = [
            (
                (name, Parents()),
                frozenset({parent}) if parent else frozenset(),
            )
            for parent in candidates
        ]
        choices.append(options)
    for selected in combinations(choices):
        yield patch | dict(selected)


class ParentSearch:
    """Find candidate parents using the model's ownership rule."""

    def __init__(self, space, excluded=()):
        self.space = space
        self.excluded = frozenset(excluded)

    def find(self, axes):
        return parent_candidates(self.space, axes, exclude=self.excluded)
