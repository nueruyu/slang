from math import exp

import pytest
from slang_core.inference import (
    Interpretation,
    OperandRequirement,
    weigh_interpretations,
)
from slang_core.semantic import Composition, Concept, SemanticSpace


@pytest.fixture
def space():
    return SemanticSpace(
        [
            Concept("color"),
            Concept("red"),
            Concept("blue"),
            Concept("physical", attributes={"color": frozenset()}),
            Concept("cup", {"physical"}),
            Concept("red_cup", {"physical"}, attributes={"color": {"red"}}),
            Concept("blue_cup", {"physical"}, attributes={"color": {"blue"}}),
            Concept("unknown"),
        ]
    )


def requirement(term, *, novel=False):
    return OperandRequirement("apply-color", (0, 2), term, frozenset({"color"}), novel)


@pytest.mark.parametrize("term", ["cup", "red_cup", "blue_cup"])
def test_ownership_includes_empty_and_inherited_fields(space, term):
    assert requirement(term).fitness(space) == 1
    assert requirement("unknown").fitness(space) == 0


def reading(term, *, novel=False):
    return Interpretation(
        None, (), frozenset(), requirements=(requirement(term, novel=novel),)
    )


@pytest.mark.parametrize("known", [("cup",), ("cup", "red_cup", "blue_cup")])
def test_new_concept_mass_does_not_depend_on_existing_count(space, known):
    rows = weigh_interpretations(
        [*(reading(term) for term in known), reading("unknown", novel=True)], space
    )
    new = [r for r in rows if r.requirements[0].novel]
    assert exp(new[0].log_prior) == pytest.approx(0.05)
    assert [
        exp(r.log_prior) for r in rows if not r.requirements[0].novel
    ] == pytest.approx([1.0] * len(known))


def test_unknown_whole_concept_and_inferred_attribute_both_survive(space):
    rows = weigh_interpretations(
        [reading("red"), reading("unknown", novel=True)], space
    )
    assert len(rows) == 3
    existing = [r for r in rows if not r.inferred_attributes]
    inferred = [r for r in rows if r.inferred_attributes]
    assert exp(existing[0].log_prior) == pytest.approx(0.05)
    assert sorted(exp(r.log_prior) for r in inferred) == pytest.approx([1.0] * 2)
    assert not space.concepts["red"].attributes


def test_shared_requirement_is_not_multiplied_twice(space):
    r = reading("cup")
    repeated = Interpretation(None, (), frozenset(), requirements=r.requirements * 2)
    assert (
        weigh_interpretations([r], space)[0].log_prior
        == weigh_interpretations([repeated], space)[0].log_prior
    )


def test_relation_preparation_resolves_world_ownership_before_execution(space):
    from dataclasses import replace

    from slang_core.inference import BoundOperation, ReadingSource
    from slang_core.inference._concept_lookup import ConceptLookup
    from slang_core.inference._plans import plans
    from slang_core.memory import ConceptHeap, Memory, Support, Worldline

    state = Memory(ConceptHeap(space.concepts))
    base = replace(
        Interpretation.of(BoundOperation("input", "unknown", "color", "red")),
        requirements=(requirement("unknown"),),
    )
    preview = weigh_interpretations([base], space)
    assert len(preview) == 2
    for fields, expected_count in [({}, 2), ({("unknown", "color"): frozenset()}, 1)]:
        # Bind a fixed address to isolate operand ownership from reference scoring.
        with state.heap.temporary():
            address = state.heap.create(Composition({"unknown"}))
            reading = replace(
                base,
                operations=(BoundOperation("input", address, "color", "red"),),
                requirements=(replace(requirement("unknown"), meaning=address),),
            )
            local = {(address, axis): value for (_, axis), value in fields.items()}
            preview = weigh_interpretations([reading], space, heap=state.heap, local={})
            assert len(preview) == 2
            world = state.in_world(Worldline(None, frozenset(local.items()), Support()))
            source = ReadingSource(world, preview)
            for _ in source.prepare():
                pass
            rows = list(
                plans(
                    state,
                    source.interpretations(),
                    1,
                    ConceptLookup(state),
                    local,
                    frozenset(),
                    1,
                )
            )
            assert len(rows) == expected_count
            assert sorted(p.support.weight for p in rows) == pytest.approx(
                [0.05, 1.0] if expected_count == 2 else [1.0]
            )


def test_reweighing_does_not_duplicate_inferred_alternatives(space):
    first = weigh_interpretations(
        [reading("red"), reading("unknown", novel=True)], space
    )
    second = weigh_interpretations(first, space)
    assert second == first


def test_composed_operands_include_their_worlds_learned_fields(space):
    from dataclasses import replace

    from slang_core.memory import ConceptHeap

    heap = ConceptHeap(space.concepts)
    req = replace(requirement("unknown"), meaning=Composition({"unknown"}))
    assert req.fitness(space, heap=heap, local={}) == 0
    assert req.fitness(space, heap=heap, local={("unknown", "color"): frozenset()}) == 1
    assert req.fitness(space, heap=heap, local={}) == 0


def test_operand_allocation_evaluates_only_the_requested_comparison(space, monkeypatch):
    from dataclasses import replace

    from slang_core.inference._operands import OperandWeights

    requested = (reading("cup"), reading("unknown", novel=True))
    unrelated = replace(
        reading("red"), requirements=(replace(requirement("red"), operation="other"),)
    )
    evaluated = []
    original = OperandRequirement.fitness

    def fitness(operand, *args, **kwargs):
        evaluated.append(operand)
        return original(operand, *args, **kwargs)

    monkeypatch.setattr(OperandRequirement, "fitness", fitness)
    weights = OperandWeights((*requested, unrelated), space)
    assert not evaluated
    rows = tuple(weights.weigh(requested[0]))
    assert set(evaluated) == {r.requirements[0] for r in requested}
    assert len(rows) == 1
    assert exp(rows[0].log_prior) == pytest.approx(1.0)
    assert unrelated.requirements[0] not in evaluated
