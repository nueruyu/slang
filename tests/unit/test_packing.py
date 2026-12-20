import pytest

from slang import Engine, load_knowledge
from slang.inference import execute
from slang.language import is_question
from slang.memory import ConceptHeap, State


@pytest.mark.parametrize("suffix", ["cup", "cup where?", "mouse", "cup is not red"])
def test_packing_preserves_evidence_and_exhaustive_diagnostics(suffix):
    k = load_knowledge("datasets/spatial-world")
    engine = Engine(k)
    text = "light " * 5 + suffix
    full = engine.interpret(text)
    state = State(ConceptHeap(k.concepts))
    reference = execute(state, full, question=is_question(text))
    actual = engine.infer(text).execution
    if suffix == "cup":
        assert callable(actual._readings)
        assert len(full) == 32
    assert actual.committed == reference.committed
    assert actual.answer == reference.answer
    assert actual.query == reference.query
    assert actual.unresolved == reference.unresolved
    assert engine.memory.state(k).pending == state.pending
    assert set(actual.readings) == set(full)
    assert actual.readings is actual.readings


def test_packing_preserves_all_distinct_subjects_and_their_evidence():
    from slang.inference._packing import _PackedChart, _readings
    from slang.language import tokenize

    k = load_knowledge("datasets/spatial-world")
    text = "light " * 5 + "cup at kitchen"
    chart = _PackedChart(k)
    packed = _readings(k, tokenize(text), chart)
    exhaustive = Engine(k).interpret(text)

    def supported(readings):
        return {(r.effects, r.score, r.comparisons) for r in readings if r.viable}

    assert chart.collapsed
    assert len(packed) < len(exhaustive)
    assert len(supported(packed)) == 3
    assert supported(packed) == supported(exhaustive)
