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
    assert first["agreed_address_with_label"] and not first["exact_id"]
    assert ambiguous["label_consensus"] and not ambiguous["agreed_address_with_label"]
    assert evaluate(world, cases)["summary"]["exact_id"] == 2

    engine = Engine(expanded)
    engine.interact("cup at kitchen")
    assert engine.interact("cup where?").output == "kitchen"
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
    assert row["weight"] == 0.5
    assert row["tied"]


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
