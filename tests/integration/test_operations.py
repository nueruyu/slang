import pytest
from slang_core.inference import Effect
from slang_core.semantic import Composition
from slang_language import Engine, load_knowledge


@pytest.fixture(scope="module")
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


@pytest.mark.parametrize(
    "text",
    [
        "cup move to garden to kitchen",
        "cup move from garden from kitchen",
    ],
)
def test_complete_but_unsupported_operations(engine, text):
    readings = engine.interpret(text)
    assert readings and not any(r.viable for r in readings)


def test_read_only_composition_preserves_both_scopes(engine):
    readings = engine.interpret("red cup at kitchen")
    assert len(readings) == 2
    (viable,) = (r for r in readings if r.viable)
    subject = Composition(frozenset({"cup"})).modified("color_value", "red")
    assert viable.effects == (Effect("assign", subject, "location", "kitchen"),)
    assert any(r.conflicts for r in readings)
    assert engine.memory.heap.read("cup", "location") is None


@pytest.mark.parametrize("phrase", ["from garden to kitchen", "to kitchen from garden"])
def test_role_binding_is_independent_of_word_order(engine, phrase):
    (reading,) = engine.interpret(f"dog moves cup {phrase}")
    assert reading.viable
    assert reading.effects == (Effect("assign", "cup", "location", "kitchen"),)


def test_copula_and_redirection_do_not_write_operator_tokens(engine):
    for text, axis in [
        ("fish is at river", "location"),
        ("fish belongs in river", "home_relation"),
    ]:
        readings = [r for r in engine.interpret(text) if r.viable]
        assert readings
        assert all(
            r.effects == (Effect("assign", "fish", axis, "river"),) for r in readings
        )


@pytest.mark.parametrize(
    "text",
    [
        "cup move to dog",
        "garden move to kitchen",
        "cup in box",
        "garden is light",
        "key garden",
        "garden belongs in kitchen",
    ],
)
def test_semantic_labels_do_not_reject_grammatical_readings(engine, text):
    readings = engine.interpret(text)
    assert any(r.viable for r in readings)


def test_removing_the_last_member_leaves_no_value():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    engine.interact("cup is red")
    engine.interact("cup is not red")
    key = ("cup", "color_value")
    assert {dict(p)[key] for p in engine.memory.snapshots({key})} == {None, "red"}
    assert engine.interact("cup what-color?").output == "unknown"
    engine.interact("cup is blue")
    assert engine.interact("cup what-color?").output == "blue"


def test_consensus_is_read_without_promoting_branch_local_facts():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    result = engine.interact("red cup at bank")
    state = engine.memory
    assert result.execution.unresolved
    (subject,) = state.heap.instances("cup")
    assert state.heap.read(subject, "color_value") is None
    assert state.resolve({(subject, "color_value")}) == "red"
    assert state.heap.read(subject, "location") is None
    assert state.heap.read("cup", "color_value") is None
    assert state.heap.read("cup", "location") is None
    assert {dict(branch)[subject, "location"] for branch, _ in state.branches} == {
        "bank_building",
        "bank_riverside",
    }
    assert engine.interact("cup where?").output == "unknown"
    engine.interact("red cup at garden")
    _, fresh = state.heap.instances("cup")
    keys = {(subject, "location"), (fresh, "location")}
    assert {
        (dict(p)[subject, "location"], dict(p)[fresh, "location"])
        for p in state.snapshots(keys)
    } == {("garden", None), ("bank_building", "garden"), ("bank_riverside", "garden")}
    assert engine.interact("cup where?").output == "garden"


def test_a_question_cannot_execute_its_modifiers():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    engine.interact("cup is blue")
    engine.interact("red cup where?")
    assert engine.interact("cup what-color?").output == "blue"


def test_arithmetic_creates_a_fresh_value_without_mutating_other_references():
    from dataclasses import replace

    from slang_core.relational import Operation, ResultKind
    from slang_core.semantic import Concept, SemanticSpace, SemanticVector

    base = load_knowledge("datasets/spatial-world")
    concepts = dict(base.concepts)
    concepts["red"] = Concept(
        "red", SemanticVector({"color_value": 0.3}), attributes={"color_value": {"red"}}
    )
    concepts["blue"] = Concept("blue", SemanticVector({"color_value": 0.5}))
    bindings = dict(base.bindings)
    bindings["blue"] = bindings["blue"].with_effect(
        Operation(ResultKind.STATEMENT, 0, "color_value", action="add"),
    )
    knowledge = replace(
        base,
        bindings=bindings,
        space=SemanticSpace(tuple(concepts.values())),
    )
    engine = Engine(knowledge)
    engine.interact("cup is red")
    engine.interact("dog is red")
    engine.interact("cup is blue")
    heap = engine.memory.heap
    combined = heap.meaning(heap.read("cup", "color_value")).coordinates
    assert combined["color_value"] == 0.8
    assert combined["red"] == combined["blue"] == 1
    assert heap.read("dog", "color_value") == "red"
    assert heap.meaning("red").coordinates["color_value"] == 0.3
    assert "blue" not in heap.meaning("red").coordinates


@pytest.mark.parametrize("first", ["cave", "stadium"])
def test_relation_comparison_works_in_either_order(first):
    engine = Engine(load_knowledge("datasets/spatial-world"))
    second = "cave" if first == "stadium" else "stadium"
    state = engine.memory
    for place in (first, second):
        result = engine.interact(f"bat belongs in {place}")
        assert result.execution.unresolved and not result.execution.committed
        options = state.branches
        seen = set()
        for patch, path in options:
            (target,) = [
                s for (s, axis), v in patch if axis == "home_relation" and v == place
            ]
            (subject,) = state.heap.origin(target).labels
            seen.add(subject)
            # A reading can bind to a remembered subject with another label.
            assert any(
                {s for s, _ in e.gains} == {target}
                and e.affinities
                == tuple(c.affinity for c in dict.fromkeys(r.comparisons))
                and any(
                    c.axis == "typical_context"
                    and c.left == r.effects[0].target
                    and c.right == place
                    for c in r.comparisons
                )
                for r in result.execution.readings
                for e in path.evidence
            )
        assert seen == {"bat_animal", "bat_equipment"}
    result = engine.interact("baseball-bat home?")
    assert {c.value for c in result.execution.candidates} == {first, second, None}
    assert state.heap.read("bat_animal", "home_relation") is None
    engine.interact("baseball-bat belongs in stadium")
    assert engine.interact("baseball-bat home?").output == "stadium"
    assert state.heap.read("bat_equipment", "location") is None


def test_an_ambiguous_update_hides_stale_answers_without_leaking_to_another_dialogue():
    knowledge = load_knowledge("datasets/spatial-world")
    engine = Engine(knowledge)
    engine.interact("cup at garden")
    assert Engine(knowledge).interact("cup where?").output == "unknown"
    for _ in range(3):
        previous = len(engine.memory.parents())
        engine.interact("cup at bank")
        assert len(engine.memory.branches) >= 2 * previous
        assert engine.interact("cup where?").output == "unknown"
    assert engine.memory.heap.local("cup", "location") == "garden"


def test_operator_does_not_contribute_its_own_meaning(engine):
    (reading,) = engine.interpret("cup is red")
    assert reading.effects == (Effect("include", "cup", "color_value", "red"),)
    assert engine.knowledge.concepts["is"].parent_links.coordinates == {}


def test_predicate_mapping_and_destination_are_independent(tmp_path):
    import json
    import shutil

    directory = tmp_path / "world"
    shutil.copytree("datasets/spatial-world", directory)
    for filename, names in [("objects", ["cup"]), ("properties", ["red", "blue"])]:
        path = directory / f"core/concepts/{filename}.json"
        concepts = json.loads(path.read_text())
        for name in names:
            concepts[name].setdefault("attributes", {})["attribute"] = []
        path.write_text(json.dumps(concepts))
    operations = directory / "core/shapes.json"
    rules = json.loads(operations.read_text())
    rules["arbitrary_name"] = rules.pop("apply_predicate")
    rule = rules["arbitrary_name"]["slots"]["predicate"]["effect"]
    rule["attribute"] = "attribute"
    lexicon = directory / "language/en/lexicon.json"
    lexicon.write_text(
        lexicon.read_text().replace('"apply_predicate"', '"arbitrary_name"')
    )
    for mapping, expected in [(None, {"red", "blue"}), ({"include": "assign"}, "blue")]:
        if mapping:
            rule["transforms"] = mapping
        operations.write_text(json.dumps(rules))
        engine = Engine(load_knowledge(directory))
        engine.interact("cup is red")
        engine.interact("cup is blue")
        heap = engine.memory.heap
        (new,) = heap.instances("cup")
        keys = {("cup", "attribute"), (new, "attribute")}
        assert {
            (dict(p)["cup", "attribute"], dict(p)[new, "attribute"])
            for p in engine.memory.snapshots(keys)
        } == {
            (frozenset(expected) if isinstance(expected, set) else expected, None),
            ("red", "blue"),
        }
        assert heap.read("cup", "color_value") is None


def test_remapping_is_checked_at_each_nested_scope(tmp_path):
    import json
    import shutil

    directory = tmp_path / "world"
    shutil.copytree("datasets/spatial-world", directory)
    path = directory / "core/shapes.json"
    rules = json.loads(path.read_text())
    rules["exclude"]["slots"]["predicate"]["effect"]["transforms"] = {
        "include": "remove",
        "remove": "remove",
    }
    path.write_text(json.dumps(rules))
    engine = Engine(load_knowledge(directory))
    engine.interact("cup is red")
    engine.interact("cup is not not red")
    assert engine.interact("cup what-color?").output == "unknown"

    del rules["exclude"]["slots"]["predicate"]["effect"]["transforms"]["remove"]
    path.write_text(json.dumps(rules))
    engine = Engine(load_knowledge(directory))
    engine.interact("cup is red")
    assert engine.interact("cup is not not red").termination == "abstained"
    assert engine.interact("cup what-color?").output == "red"


def test_one_modifier_applies_all_direct_and_inherited_members(tmp_path):
    import json
    import shutil

    from slang_core.semantic import Effect

    world = tmp_path / "world"
    shutil.copytree("datasets/spatial-world", world)
    concepts = {
        "profile": {
            "labels": [],
            "attributes": {"brightness": ["light_brightness"], "color_value": ["red"]},
        },
        "prism": {
            "labels": ["profile"],
            "attributes": {"color_value": ["red", "blue"], "weight": ["light_weight"]},
        },
    }
    (world / "core/concepts/probe.json").write_text(json.dumps(concepts))
    path = world / "language/en/lexicon.json"
    entries = json.loads(path.read_text())
    entries["prism"] = [
        {"concept": "prism", "shape": "adjective", "structure": "modify"}
    ]
    path.write_text(json.dumps(entries))
    engine = Engine(load_knowledge(world))
    expected = {
        ("color_value", "red"),
        ("color_value", "blue"),
        ("weight", "light_weight"),
        ("brightness", "light_brightness"),
    }
    (reading,) = engine.interpret("prism cup")
    assert reading.expression.labels == {"cup"}
    assert reading.expression.properties == expected
    assert not engine.interact("prism cup").execution.committed
    (negative,) = engine.interpret("not prism")
    assert negative.expression == {
        Effect("remove", None, axis, value) for axis, value in expected
    }
    engine.interact("cup is white")
    result = engine.interact("cup is prism")
    (statement,) = result.execution.readings
    assert len(statement.effects) == len(expected)
    heap = engine.memory.heap

    def values():
        targets = ("cup", *heap.instances("cup"))
        axes = ("color_value", "weight", "brightness")
        keys = {(s, a) for s in targets for a in axes}
        return [
            tuple(tuple(heap.read(s, a, dict(p)) for a in axes) for s in targets)
            for p in engine.memory.snapshots(keys)
        ]

    empty = (None, None, None)
    white = ("white", None, None)
    prism = (frozenset({"red", "blue"}), "light_weight", "light_brightness")
    combined = (frozenset({"red", "blue", "white"}), *prism[1:])
    assert set(values()) == {(combined, empty), (white, prism)}
    engine.interact("cup is not prism")
    worlds = values()
    assert (white, empty, empty) in worlds
    assert all(
        row[0] in (white, combined) and row[1] in (prism, empty) and row[2] == empty
        for row in worlds
    )


@pytest.mark.parametrize(
    "text",
    [
        "cup at kitchen",
        "cup where?",
        "red cup at kitchen",
        "mouse move from garden to kitchen",
    ],
)
def test_spatial_connections_have_measurable_support(engine, text):
    viable = [r for r in engine.interpret(text) if r.viable]
    assert viable
    for reading in viable:
        assert any(c.axis == "spatial" and c.affinity > 0 for c in reading.comparisons)
