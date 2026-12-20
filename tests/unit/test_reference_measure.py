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
                {"text": "ball at kitchen"},
                {"text": "it where?", "answer_concept": "kitchen"},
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
    engine.interact("ball at kitchen")
    assert engine.interact("it where?").output == "unknown"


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
