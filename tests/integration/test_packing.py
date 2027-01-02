from collections import defaultdict
from dataclasses import replace

import pytest
from slang_core import Inference
from slang_core.implementations.search._forest import FormationStore
from slang_core.inference import ConceptRecognition, ReadingSource
from slang_core.models.memory import Memory
from slang_language import Engine, load_knowledge
from slang_language.implementations.parsing._tokenization import is_question


def _pending(state):
    # Compaction may change allocation order. Compare every referenced
    # construction and value set, preserving branches and evidence.
    def identity(address):
        if isinstance(address, frozenset):
            return frozenset(map(identity, address))
        if not isinstance(address, int):
            return address
        return state.heap.origin(address)

    rows = defaultdict(list)
    for patch, support in state.branches:
        facts = frozenset(
            ((identity(s), identity(k)), identity(v)) for (s, k), v in patch
        )
        evidence = frozenset(
            replace(e, gains=frozenset((identity(a), g) for a, g in e.gains))
            for e in support.evidence
        )
        rows[facts, evidence].append(support.log_weight)
    return {key: sorted(weights) for key, weights in rows.items()}


@pytest.mark.parametrize(
    "suffix",
    [
        "cup",
        "cup where?",
        "cup where",
        "mouse",
        "cup is not red",
        "cup is red",
        "cup is not not red",
        "red not red cup at garden",
        "cup moves to garden",
        "cup belongs in kitchen",
        "mouse belongs in office",
    ],
)
def test_packing_preserves_evidence_and_exhaustive_diagnostics(suffix, exhaustive):
    k = load_knowledge("datasets/spatial-world")
    engine = Engine(k)
    text = suffix
    reference_engine = Engine(k)
    stream = reference_engine.begin()
    stream.chart._pack = False
    stream.feed(text.rstrip("?"))
    full = stream.interpretations
    state = Memory(reference_engine.memory.heap.snapshot())
    reference = exhaustive(
        Inference(state, (ReadingSource(state, k.apply_mood(full, is_question(text))),))
    )
    actual = exhaustive(engine.evaluate(text))
    assert sorted(w for _, w in engine.memory.worlds()) == pytest.approx(
        sorted(w for _, w in state.worlds()), abs=1e-13
    )
    assert actual.committed == reference.committed
    assert actual.answer == reference.answer
    assert actual.query == reference.query
    assert actual.unresolved == reference.unresolved
    packed, exhaustive = _pending(engine.memory), _pending(state)
    assert packed.keys() == exhaustive.keys()
    for key, weights in packed.items():
        assert weights == pytest.approx(exhaustive[key], abs=1e-13)
    assert set(actual.readings) == set(k.apply_mood(full, is_question(text)))
    assert actual.readings is actual.readings


def test_shared_target_selects_one_alternative_for_all_uses():
    from slang_core.models.possibility import RelationalChoices, expand_choices
    from slang_core.models.relational import Shape, Slot
    from slang_core.models.relational._formation import Formation, Occurrence
    from slang_core.models.semantic import Concept

    atomic = Shape("atom")
    leaves = frozenset(
        Formation(Occurrence(0, Concept(name), atomic), (), atomic)
        for name in ("a", "b")
    )
    choice = RelationalChoices(leaves, atomic, atomic, frozenset({0}))
    shape = Shape(
        "pair", declared_slots=(Slot("before", "atom"), Slot("after", "atom"))
    )
    parent = Formation(Occurrence(1, Concept("op"), shape), (choice, choice), shape)
    rows = tuple(expand_choices(parent))
    assert len(rows) == 2
    assert all(row.arguments[0] == row.arguments[1] for row in rows)


def test_relation_factors_do_not_require_the_world_product():
    from itertools import islice

    from slang_core.inference import RelationEvaluator
    from slang_core.models.possibility import (
        RelationalChoices,
        expand_choices,
    )
    from slang_core.models.relational import Operation, ResultKind, Shape, Slot
    from slang_core.models.relational._formation import Formation, Occurrence
    from slang_core.models.semantic import Concept, SemanticSpace

    atom = Shape("atom")
    concepts = [Concept(f"choice{i}") for i in range(40)]
    op = Concept("operation")
    slots = tuple(
        Slot(
            "after",
            "atom",
            effect=Operation(ResultKind.ROLE, operand=0, role="role")
            if i == 0
            else None,
        )
        for i in range(20)
    )
    shape = Shape("operation", declared_slots=slots)
    choices = tuple(
        RelationalChoices(
            frozenset(
                Formation(Occurrence(i, concepts[2 * i + j], atom), (), atom)
                for j in range(2)
            ),
            atom,
            atom,
            frozenset({i}),
        )
        for i in range(20)
    )
    packed = Formation(Occurrence(20, op, shape), choices, shape)
    evaluation = RelationEvaluator(SemanticSpace([op, *concepts]))
    catalog = evaluation.inspect(packed, store=FormationStore((packed,)))
    # Forty local options, not 2**20 complete relational combinations.
    assert len(catalog.requirements) == 40
    weights = ConceptRecognition((catalog,), evaluation.space, evaluator=evaluation)
    selected = next(expand_choices(packed))
    (relation,) = weights.weigh(evaluation.inspect(selected))
    from math import exp

    assert exp(relation.log_weight) == pytest.approx(1.0)
    assert len(list(islice(expand_choices(packed), 3))) == 3
