from dataclasses import replace

import pytest
from slang_core.inference import execute
from slang_core.memory import BranchList, ConceptHeap, Memory
from slang_language import Engine, load_knowledge
from slang_language.language import is_question


def _pending(state):
    # Compaction may change allocation order. Compare every referenced
    # construction and value set, preserving branches and evidence.
    def identity(address):
        if isinstance(address, frozenset):
            return frozenset(map(identity, address))
        if not isinstance(address, int):
            return address
        return state.heap.origin(address)

    return tuple(
        {
            frozenset(
                ((identity(s), identity(k)), identity(v)) for (s, k), v in patch
            ): replace(
                support,
                evidence=frozenset(
                    replace(e, gains=frozenset((identity(a), g) for a, g in e.gains))
                    for e in support.evidence
                ),
            )
            for patch, support in group.items()
        }
        for group in state.branches
    )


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
        "cup moves to garden",
        "cup belongs in kitchen",
        "mouse belongs in office",
    ],
)
def test_packing_preserves_evidence_and_exhaustive_diagnostics(suffix):
    k = load_knowledge("datasets/spatial-world")
    engine = Engine(k)
    text = "light " * 5 + suffix
    full = engine.interpret(text)
    state = Memory(ConceptHeap(k.concepts), BranchList())
    reference = execute(state, k.apply_mood(full, is_question(text)))
    actual = engine.infer(text).execution
    assert callable(actual._readings)
    if suffix == "cup":
        assert len(full) == 32
    assert sorted(w for _, w in engine.memory.worlds()) == pytest.approx(
        sorted(w for _, w in state.worlds()), abs=1e-13
    )
    assert actual.committed == reference.committed
    assert actual.answer == reference.answer
    assert actual.query == reference.query
    assert actual.unresolved == reference.unresolved
    for packed, exhaustive in zip(
        _pending(engine.memory), _pending(state), strict=True
    ):
        assert packed.keys() == exhaustive.keys()
        for patch, support in packed.items():

            def priors(branch):
                return {replace(e, log_prior=0): e.log_prior for e in branch.evidence}

            assert priors(support) == pytest.approx(
                priors(exhaustive[patch]), abs=1e-13
            )
            assert support.log_weight == pytest.approx(
                exhaustive[patch].log_weight, abs=1e-13
            )
    assert set(actual.readings) == set(full)
    assert actual.readings is actual.readings


@pytest.mark.parametrize(
    "suffix",
    [
        "cup at kitchen",
        "cup is red",
        "cup is not red",
        "cup is not not red",
        "cup where?",
    ],
)
def test_packing_preserves_all_distinct_subjects_and_their_evidence(suffix):
    from slang_language._optimization._packing import _PackedChart, _readings
    from slang_language.language import tokenize

    k = load_knowledge("datasets/spatial-world")
    text = "light " * 5 + suffix
    chart = _PackedChart(k)
    packed = _readings(k, tokenize(text), chart)
    exhaustive = Engine(k).interpret(text)

    def supported(readings):
        return {
            (r.effects, r.viable, frozenset(r.comparisons))
            for r in readings
            if r.viable
        }

    assert chart.collapsed
    assert len(packed) < len(exhaustive)
    assert all(r.viable for r in packed)
    assert len({r.effects for r in packed}) == 3
    assert supported(packed) == supported(exhaustive)
