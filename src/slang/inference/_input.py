from dataclasses import dataclass
from typing import Literal

from slang.memory import Context
from slang.semantics import SemanticSpace, SemanticVector


@dataclass(frozen=True)
class InputExpectation:
    """Local evidence about the nearest comparable observation of a semantic cue."""

    cue: str
    side: Literal["before", "after"]
    axes: tuple[str, ...]

    def validate(self, space: SemanticSpace) -> None:
        if self.side not in ("before", "after") or not self.axes:
            raise ValueError("Expected a direction and at least one input axis")
        space.validate(SemanticVector(dict.fromkeys((self.cue, *self.axes), 1.0)))


@dataclass(frozen=True)
class InputIssue:
    position: int
    reason: Literal["incompatible", "ambiguous"]
    axes: tuple[str, ...]
    alternatives: tuple[str, ...]


def assess_input(
    space: SemanticSpace, words: Context, expectations: tuple[InputExpectation, ...],
) -> InputIssue | None:
    """Compare observed senses only where the dataset supplies an expectation."""
    if not expectations:
        return None
    profiles = [
        [space.concepts[s.concept_id].vector.coordinates for s in senses]
        for senses in words
    ]
    requirements: dict[int, set[str]] = {}
    for i, choices in enumerate(profiles):
        for rule in expectations:
            if not choices or not all(v.get(rule.cue, 0) > 0 for v in choices):
                continue
            step = -1 if rule.side == "before" else 1
            target = i + step
            while 0 <= target < len(words):
                # Missing axes provide no evidence. Stop at the first
                # comparable observation, even if its evidence is negative.
                if any(v.keys() & rule.axes for v in profiles[target]):
                    requirements.setdefault(target, set()).update(rule.axes)
                    break
                target += step

    ambiguous = None
    for i, axes in requirements.items():
        options = profiles[i]
        required = tuple(sorted(axes))
        viable = [j for j, v in enumerate(options) if all(v.get(a) != 0 for a in axes)]
        if options and not viable:
            return InputIssue(i, "incompatible", required, ())
        supported = [j for j in viable if all(options[j].get(a, 0) > 0 for a in axes)]
        if len(supported) < 2:
            continue
        # Only evidence shared by every interpretation of a different word
        # can break a tie. Common properties of the alternatives cancel out.
        context = sorted(set().union(*(
            set.intersection(*[{a for a, x in v.items() if x > 0} for v in choices])
            for k, choices in enumerate(profiles) if k != i and choices
        )))
        scores = {
            j: (sum(options[j].get(a, 0) for a in context), words[i][j].prior)
            for j in supported
        }
        best = max(scores.values())
        tied = tuple(words[i][j].concept_id for j in supported if scores[j] == best)
        if len(tied) > 1:
            ambiguous = InputIssue(i, "ambiguous", required, tied)
    return ambiguous
