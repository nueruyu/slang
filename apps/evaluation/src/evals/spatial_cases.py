"""Controlled generalization cases. World semantics here are evaluation-only."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product

from slang_core.semantic import Concept, SemanticSpace, SemanticVector
from slang_language import Knowledge
from slang_language.language import LexicalSense, Lexicon

from .evaluation import Case

_OBJECTS = ("ball", "box", "ring", "rod", "cone", "plate")
_PLACES = ("a", "b", "c", "d", "e", "f")
_ORIGINAL_OBJECTS = frozenset(_OBJECTS[:2])
_ORIGINAL_PLACES = frozenset(_PLACES[:2])
_DISTRACTOR_COUNTS = (2, 4, 8)


@dataclass(frozen=True)
class _Observation:
    entity: str
    destination: str
    origin: str | None = None
    stationary: bool = False

    @property
    def text(self) -> str:
        if self.stationary:
            return f"{self.entity} at {self.destination}"
        if self.origin is not None:
            return f"{self.entity} move from {self.origin} to {self.destination}"
        return f"{self.entity} move to {self.destination}"


def extend_vocabulary(base: Knowledge, *, unused_per_kind: int = 0) -> Knowledge:
    """Add specific coordinates only; preserve every existing vector and pattern."""
    if unused_per_kind < 0:
        raise ValueError("unused_per_kind must be nonnegative")
    concepts = dict(base.concepts)
    entries = dict(base.lexicon.entries)
    bindings = dict(base.bindings)

    objects = (*_OBJECTS[2:], *(f"object-{i:03}" for i in range(unused_per_kind)))
    places = (*_PLACES[2:], *(f"place-{i:03}" for i in range(unused_per_kind)))
    for words, exemplar, detail, parent in (
        (objects, "ball", "sphere_shape", "physical_object"),
        (places, "a", "place_a", "location"),
    ):
        # Preserve the exemplar's common properties, not its distinguishing axis.
        common = {
            axis: value
            for axis, value in base.concepts[exemplar].parent_links.coordinates.items()
            if axis != detail
        }
        for word in words:
            axis = f"detail_{word}"
            if word in concepts or word in entries or axis in concepts:
                raise ValueError(f"Vocabulary extension collision: {word}")
            concepts[axis] = Concept(
                axis,
                {parent},
                f"Specific meaning of {word}",
                scales=base.concepts[detail].scales,
            )
            scales = dict(base.concepts[exemplar].scales)
            if detail in scales:
                scales[axis] = scales.pop(detail)
            concepts[word] = Concept(
                word, SemanticVector({**common, axis: 1}), scales=scales
            )
            bindings[word] = base.bindings[exemplar]
            entries[word] = (LexicalSense(word, 1.0),)

    return replace(
        base,
        space=SemanticSpace(tuple(concepts.values())),
        lexicon=Lexicon(entries),
        bindings=bindings,
    )


def _case(
    category: str,
    entity: str,
    destination: str,
    observations: Sequence[_Observation],
    *,
    fronted: bool = False,
) -> Case:
    # Independent oracle: the final observed destination for each object.
    # This operation is never imported by the inference engine.
    locations = {item.entity: item.destination for item in observations}
    question = f"where {entity}?" if fronted else f"{entity} where?"
    tags = [category]
    tags.append(
        "original-words"
        if entity in _ORIGINAL_OBJECTS
        and destination in _ORIGINAL_PLACES
        and all(
            item.entity in _ORIGINAL_OBJECTS
            and item.destination in _ORIGINAL_PLACES
            and (item.origin is None or item.origin in _ORIGINAL_PLACES)
            for item in observations
        )
        else "new-words"
    )
    return {
        "id": f"{category}/{entity}/{destination}",
        "tags": tags,
        "turns": [
            *({"text": item.text, "output": None} for item in observations),
            {"text": question, "output": locations.get(entity, "unknown")},
        ],
    }


def generate_cases() -> tuple[Case, ...]:
    """Fixed factorial cases and paired distance probes; no random tuning."""
    cases: list[Case] = []
    for (i, entity), (j, destination) in product(
        enumerate(_OBJECTS), enumerate(_PLACES)
    ):
        other = _OBJECTS[(i + 1) % len(_OBJECTS)]
        other_place = _PLACES[(j + 1) % len(_PLACES)]
        target = _Observation(entity, destination)
        distractor = _Observation(other, other_place)
        old = _Observation(entity, other_place)
        cases.extend(
            (
                _case("direct", entity, destination, (target,)),
                _case(
                    "origin",
                    entity,
                    destination,
                    (_Observation(entity, destination, origin=other_place),),
                ),
                _case("update", entity, destination, (old, target)),
                _case("interleaved-after", entity, destination, (target, distractor)),
                _case("interleaved-before", entity, destination, (distractor, target)),
                _case("unrelated", entity, destination, (distractor,)),
                _case(
                    "stationary",
                    entity,
                    destination,
                    (_Observation(entity, destination, stationary=True),),
                ),
                _case("fronted-question", entity, destination, (target,), fronted=True),
            )
        )

    # Each distance probe keeps the same target and destination; only the number
    # of irrelevant intervening observations changes. Eight distractors put
    # the relevant event outside a 64-position context.
    for i, entity in enumerate(_OBJECTS):
        for j in (i, (i + 3) % len(_PLACES)):
            destination = _PLACES[j]
            for count in _DISTRACTOR_COUNTS:
                distractions = tuple(
                    _Observation(
                        _OBJECTS[(i + 1 + k % (len(_OBJECTS) - 1)) % len(_OBJECTS)],
                        _PLACES[(j + 1 + k % (len(_PLACES) - 1)) % len(_PLACES)],
                    )
                    for k in range(count)
                )
                cases.append(
                    _case(
                        f"distance-{count}",
                        entity,
                        destination,
                        (_Observation(entity, destination), *distractions),
                    )
                )
    return tuple(cases)


def held_out_cases(development: Sequence[Case]) -> tuple[Case, ...]:
    """Exclude exact input-sequence matches with the five development cases."""
    known = {tuple(turn["text"] for turn in case["turns"]) for case in development}
    return tuple(
        case
        for case in generate_cases()
        if tuple(turn["text"] for turn in case["turns"]) not in known
    )


def scale_cases(cases: Sequence[Case]) -> tuple[Case, ...]:
    """Matched subset for a larger vocabulary with unchanged input histories."""
    return tuple(
        case
        for case in cases
        if case["id"].split("/")[0] in ("direct", "interleaved-after")
        and "new-words" in case.get("tags", [])
        and case["id"].endswith(("/c", "/f"))
    )


def direction_cases() -> tuple[Case, ...]:
    """Hold entity and places fixed while reversing or omitting the destination."""
    cases: list[Case] = []
    for entity in _OBJECTS:
        for i, origin in enumerate(_PLACES):
            destination = _PLACES[(i + 1) % len(_PLACES)]
            for tag, statement, answer in (
                (
                    "reversed",
                    f"{entity} move to {destination} from {origin}",
                    destination,
                ),
                ("origin-only", f"{entity} move from {origin}", "unknown"),
            ):
                cases.append(
                    {
                        "id": f"{tag}/{entity}/{origin}",
                        "tags": [tag],
                        "turns": [
                            {"text": statement, "output": None},
                            {"text": f"{entity} where?", "output": answer},
                        ],
                    }
                )
    return tuple(cases)


def departure_cases() -> tuple[Case, ...]:
    """An earlier arrival cannot establish the current location after departure."""
    return tuple(
        {
            "id": f"arrival-departure/{entity}/{place}",
            "tags": ["arrival-departure"],
            "turns": [
                {"text": f"{entity} move to {place}", "output": None},
                {"text": f"{entity} move from {place}", "output": None},
                {"text": f"{entity} where?", "output": "unknown"},
            ],
        }
        for entity, place in product(_OBJECTS, _PLACES)
    )
