from evals.references import evaluate, open_descriptions
from slang_language import Engine, load_knowledge


def test_project_only_after_agreement_and_keep_exact_metric_independent():
    world = load_knowledge("examples/references/knowledge.json")
    expanded = open_descriptions(world, "noun")
    cases = [
        {
            "id": "places",
            "turns": [
                {"text": "cup at kitchen"},
                {"text": "cup where?", "answer_concept": "kitchen"},
                {"text": "cup at kitchen"},
                {"text": "cup where?", "answer_concept": "kitchen"},
            ],
        }
    ]
    first, ambiguous = evaluate(expanded, cases)["records"]
    assert not first["agreed_address_with_label"] and not first["exact_id"]
    assert first["candidate_count"] == 2 and first["rank"] == 1
    assert (
        not ambiguous["label_consensus"] and not ambiguous["agreed_address_with_label"]
    )
    assert evaluate(world, cases)["summary"]["exact_id"] == 2

    engine = Engine(expanded)
    engine.interact("cup at kitchen")
    assert engine.interact("cup where?").output == "unknown"
    engine.interact("cup at kitchen")
    assert engine.interact("cup where?").output == "unknown"


def test_unanswered_world_prevents_label_consensus():
    world = load_knowledge("examples/references/knowledge.json")
    cases = [
        {
            "id": "missing",
            "turns": [
                {"text": "cup is red"},
                {"text": "cup at kitchen"},
                {"text": "red cup where?", "answer_concept": "kitchen"},
            ],
        }
    ]
    (row,) = evaluate(world, cases)["records"]
    assert not row["label_consensus"]
    assert 0 < row["weight"] < 1
    assert row["candidate_count"] == 2


def test_unrestricted_reference_includes_unlocated_operands():
    world = load_knowledge("datasets/spatial-world")
    engine = Engine(world)
    engine.interact("cup at kitchen")
    engine.interact("ball is red")
    result = engine.interact("it where?")
    assert result.output == "unknown"
    assert {engine.answer_label(c.value) for c in result.execution.candidates} == {
        None,
        "kitchen",
    }


def test_different_addresses_can_agree_on_a_label_only():
    from types import SimpleNamespace

    from evals.references import _answer
    from slang_core.semantic import Composition

    engine = Engine(load_knowledge("examples/references/knowledge.json"))
    with engine.memory.heap.temporary():
        address = engine.memory.heap.create(Composition({"kitchen"}))
        options = [SimpleNamespace(value=v, weight=0.5) for v in (address, "kitchen")]
        execution = SimpleNamespace(query=True, answer=None, candidates=options)
        row = _answer(engine, SimpleNamespace(execution=execution), "kitchen")
        assert row["label_consensus"] and not row["agreed_address_with_label"]
        execution.answer = address
        execution.candidates = [SimpleNamespace(value=address, weight=1)]
        row = _answer(engine, SimpleNamespace(execution=execution), "kitchen")
        assert row["agreed_address_with_label"] and not row["exact_id"]
