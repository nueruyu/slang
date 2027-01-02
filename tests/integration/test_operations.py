import pytest
from slang_core.common import NEGATED, UNION
from slang_core.inference import BoundOperation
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
def test_complete_but_unsupported_operations(engine, text, declared):
    readings = declared(engine.interpret(text))
    assert readings and not any(r.viable for r in readings)


def test_read_only_composition_preserves_both_scopes(engine, declared):
    readings = declared(engine.interpret("red cup at kitchen"))
    assert len(readings) == 2
    (viable,) = (r for r in readings if r.viable)
    subject = Composition(frozenset({"cup"})).modified("color_value", "red")
    assert viable.operations == (
        BoundOperation("input", subject, "location", "kitchen"),
    )
    assert any(r.conflicts for r in readings)
    assert engine.memory.heap.read("cup", "location") is None


@pytest.mark.parametrize("phrase", ["from garden to kitchen", "to kitchen from garden"])
def test_role_binding_is_independent_of_word_order(engine, phrase, declared):
    (reading,) = declared(engine.interpret(f"dog moves cup {phrase}"))
    assert reading.viable
    assert reading.operations == (
        BoundOperation("input", "cup", "location", "kitchen"),
    )


def test_copula_and_redirection_do_not_write_operator_tokens(engine, declared):
    for text, axis in [
        ("fish is at river", "location"),
        ("fish belongs in river", "home_relation"),
    ]:
        readings = [r for r in declared(engine.interpret(text)) if r.viable]
        assert readings
        assert all(
            r.operations == (BoundOperation("input", "fish", axis, "river"),)
            for r in readings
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


def test_conflicting_signs_leave_both_answers_open():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    engine.interact("cup is red")
    engine.interact("cup is not red")
    key = ("cup", "color_value")
    assert {
        engine.memory.heap.read(*key, dict(p)) for p in engine.memory.snapshots({key})
    } == {None, "red"}
    assert engine.interact("cup what-color?").output == "unknown"
    engine.interact("cup is blue")
    result = engine.interact("cup what-color?")
    assert result.output == "unknown"
    assert {"blue", frozenset({"blue", "red"})} <= {
        c.value for c in result.execution.candidates
    }


def test_consensus_is_read_without_promoting_branch_local_facts(declared_engine):
    engine = declared_engine(load_knowledge("datasets/spatial-world"))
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
        "bank_institution",
    }
    assert engine.interact("cup where?").output == "unknown"
    engine.interact("red cup at garden")
    _, fresh = state.heap.instances("cup")
    keys = {(subject, "location"), (fresh, "location")}
    assert {
        (dict(p)[subject, "location"], dict(p)[fresh, "location"])
        for p in state.snapshots(keys)
    } == {
        ("garden", None),
        ("bank_building", "garden"),
        ("bank_riverside", "garden"),
        ("bank_institution", "garden"),
    }
    assert engine.interact("cup where?").output == "garden"


def test_a_question_cannot_execute_its_modifiers():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    engine.interact("cup is blue")
    engine.interact("red cup where?")
    assert engine.interact("cup what-color?").output == "blue"


@pytest.mark.parametrize("first", ["cave", "stadium"])
def test_relation_comparison_works_in_either_order(first, declared_engine):
    engine = declared_engine(load_knowledge("datasets/spatial-world"))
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
                    and c.left == r.operations[0].target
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


def test_an_ambiguous_update_hides_stale_answers_without_leaking_to_another_dialogue(
    declared_engine,
):
    knowledge = load_knowledge("datasets/spatial-world")
    engine = declared_engine(knowledge)
    engine.interact("cup at garden")
    assert declared_engine(knowledge).interact("cup where?").output == "unknown"
    for _ in range(3):
        previous = sum(1 for _ in engine.memory.parents())
        engine.interact("cup at bank")
        assert len(engine.memory.branches) >= 2 * previous
        assert engine.interact("cup where?").output == "unknown"
    assert engine.memory.heap.local("cup", "location") == "garden"


def test_operator_does_not_contribute_its_own_meaning(engine, declared):
    (reading,) = declared(engine.interpret("cup is red"))
    assert reading.operations == (BoundOperation(UNION, "cup", "color_value", "red"),)
    assert engine.knowledge.concepts["is"].parent_links.coordinates == {}


def test_predicate_mapping_and_destination_are_independent(
    tmp_path, declared, execute_declared
):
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
    for mapping, expected in [(None, {"red", "blue"}), ("input", "blue")]:
        if mapping:
            rule["action"] = mapping
        operations.write_text(json.dumps(rules))
        engine = Engine(load_knowledge(directory))
        execute_declared(engine, "cup is red")
        execute_declared(engine, "cup is blue")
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


def test_invalid_formula_fails_at_load(tmp_path):
    import json
    import shutil

    directory = tmp_path / "world"
    shutil.copytree("datasets/spatial-world", directory)
    path = directory / "core/shapes.json"
    rules = json.loads(path.read_text())
    rules["exclude"]["slots"]["predicate"]["effect"]["action"] = [
        "unknown",
        "input",
        -1,
    ]
    path.write_text(json.dumps(rules))
    with pytest.raises(ValueError, match="semantic expression"):
        load_knowledge(directory)


def test_one_modifier_applies_all_direct_and_inherited_members(
    tmp_path, declared, execute_declared
):
    import json
    import shutil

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
    (reading,) = declared(engine.interpret("prism cup"))
    assert reading.expression.labels == {"cup"}
    assert reading.expression.properties == expected
    assert not execute_declared(engine, "prism cup").committed
    (negative,) = declared(engine.interpret("not prism"))
    assert negative.expression == {
        BoundOperation(NEGATED, None, axis, value) for axis, value in expected
    }
    execute_declared(engine, "cup is white")
    result = execute_declared(engine, "cup is prism")
    (statement,) = result.readings
    assert len(statement.operations) == len(expected)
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
    execute_declared(engine, "cup is not prism")
    worlds = values()
    # Four independent signed coordinates, including two in one field.
    from itertools import product

    variants = set()
    for red, blue, weight, brightness in product((False, True), repeat=4):
        colors = frozenset(
            c for c, present in (("red", red), ("blue", blue)) if present
        )
        variants.add(
            (colors, prism[1] if weight else None, prism[2] if brightness else None)
        )

    def normalized(row):
        from slang_core.memory import members

        return members(row[0]), *row[1:]

    assert {normalized(row[1]) for row in worlds if row[0] == white} == variants
    assert {
        (normalized(row[0])[0] - {"white"}, *row[0][1:])
        for row in worlds
        if row[1] == empty
    } == variants
    assert all("white" in normalized(row[0])[0] and row[2] == empty for row in worlds)


@pytest.mark.parametrize(
    "text", ["red not red cup", "red not red red cup", "not red red not red cup"]
)
def test_modifier_conflict_is_resolved_once_per_coordinate(text, declared):
    engine = Engine(load_knowledge("datasets/spatial-world"))
    readings = [r.expression for r in declared(engine.interpret(text)) if r.viable]
    assert len(readings) == 2
    assert {t.attributes["color_value"]["red"] for t in readings} == {1, -1}
    assert not engine.memory.branches


@pytest.mark.parametrize(
    "text",
    [
        "cup at kitchen",
        "cup where?",
        "red cup at kitchen",
        "mouse move from garden to kitchen",
    ],
)
def test_location_operations_use_attribute_ownership(engine, text, declared):
    viable = [r for r in declared(engine.interpret(text)) if r.viable]
    assert viable
    for reading in viable:
        assert any(
            "location" in requirement.attributes for requirement in reading.requirements
        )
        # Owning a location is an operand requirement, not semantic similarity
        # between the object and its destination.
        assert not any(c.axis == "spatial" for c in reading.comparisons)
