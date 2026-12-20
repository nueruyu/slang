import pytest
from evals.references import fixed_descriptions
from slang_core.semantic import Composition
from slang_language import Engine, load_knowledge


@pytest.fixture
def engine():
    return Engine(fixed_descriptions(load_knowledge("datasets/spatial-world")))


def test_expression_alone_does_not_write_or_retain_a_subject(engine):
    engine.interact("cup is blue")
    heap = engine.memory.heap
    result = engine.interact("red cup")
    assert not result.execution.committed
    assert result.execution.readings[0].expression == Composition(
        frozenset({"cup"})
    ).modified("color_value", "red")
    assert engine.interact("red cup where?").output == "unknown"
    assert heap.instances("cup") == ()
    assert engine.interact("cup what-color?").output == "blue"


def test_identity_survives_changes_to_the_defining_attribute(engine):
    engine.interact("red cup at kitchen")
    heap = engine.memory.heap
    (subject,) = heap.instances("cup")
    engine.interact("red cup is blue")
    assert heap.origin(subject).properties == {("color_value", "red")}
    assert heap.read(subject, "color_value") == {"red", "blue"}
    assert engine.interact("red cup where?").output == "kitchen"
    engine.interact("red cup at garden")
    assert engine.interact("red cup what-color?").output == "blue red"
    assert engine.interact("red cup where?").output == "garden"
    assert heap.instances("cup") == (subject,)
    assert not heap.has_facts("cup")


def test_two_identical_current_colors_do_not_merge_distinct_constructions(engine):
    engine.interact("red cup at kitchen")
    engine.interact("blue cup at garden")
    engine.interact("red cup is blue")
    assert engine.interact("cup what-color?").output == "unknown"
    engine.interact("red cup is not red")
    assert engine.interact("cup where?").output == "unknown"
    assert engine.interact("red cup where?").output == "kitchen"
    # Both the original blue construction and the currently blue subject match.
    result = engine.interact("blue cup where?")
    assert result.output == "unknown"
    assert {c.value for c in result.execution.candidates} == {"garden", "kitchen"}
    result = engine.interact("cup at school")
    assert (
        result.output is None
        and result.execution.unresolved
        and result.execution.published
    )
    state = engine.memory
    red, blue = state.heap.instances("cup")
    assert state.heap.read(red, "location") == "kitchen"
    assert state.heap.read(blue, "location") == "garden"
    (alternatives,) = state.branches
    assert set(alternatives) == {
        frozenset({((target, "location"), "school")}) for target in ("cup", red, blue)
    }
    assert engine.interact("red cup where?").output == "unknown"
    assert engine.interact("blue cup where?").output == "unknown"
    assert engine.interact("cup what-color?").output == "blue"


def test_evaluating_a_question_cannot_allocate_a_missing_compound(engine):
    engine.interact("red cup at kitchen")
    heap = engine.memory.heap
    before = heap.instances("cup")
    assert engine.interact("blue cup where?").output == "unknown"
    assert engine.interact("blue cup at garden?").output == "unknown"
    assert heap.instances("cup") == before


def test_modifiers_are_preserved_through_transfer_and_implicit_roles(engine):
    engine.interact("dog moves red cup to garden")
    engine.interact("blue cup moved to kitchen")
    assert engine.interact("red cup where?").output == "garden"
    assert engine.interact("blue cup where?").output == "kitchen"


def test_existing_bare_facts_and_a_compound_do_not_authorize_guessing(engine):
    engine.interact("cup at kitchen")
    engine.interact("red cup at garden")
    assert engine.interact("red cup where?").output == "garden"
    result = engine.interact("cup at school")
    assert (
        result.output is None
        and result.execution.unresolved
        and result.execution.published
    )
    state = engine.memory
    (red,) = state.heap.instances("cup")
    assert state.heap.read("cup", "location") == "kitchen"
    assert state.heap.read(red, "location") == "garden"
    assert engine.interact("red cup where?").output == "unknown"
    engine.interact("red cup at garden")
    assert engine.interact("red cup where?").output == "garden"
    assert engine.interact("cup where?").output == "unknown"


def test_modifier_order_and_selective_negation(engine):
    expressions = []
    for text in ("red blue cup", "blue red cup"):
        result = engine.interact(text)
        assert result.output is None and not result.execution.committed
        expressions.append(result.execution.readings[0].expression)
    assert expressions[0] == expressions[1]
    assert expressions[0].labels == {"cup"}
    assert expressions[0].properties == {
        ("color_value", "blue"),
        ("color_value", "red"),
    }
    engine.interact("red blue cup at kitchen")
    engine.interact("blue red cup is not red")
    assert engine.interact("cup what-color?").output == "blue"
    assert engine.interact("blue red cup where?").output == "kitchen"
    heap = engine.memory.heap
    (subject,) = heap.instances("cup")
    assert heap.read(subject, "color_value") == "blue"
    assert not heap.has_facts("cup")


def test_apply_combines_properties_and_preserves_relation_operations(engine):
    for color in ("blue", "red", "blue"):
        engine.interact(f"cup is {color}")
    assert engine.interact("cup what-color?").concepts == ("blue", "red")
    engine.interact("cup at garden")
    engine.interact("cup is at kitchen")
    assert engine.interact("red cup where?").output == "kitchen"
    assert engine.interact("blue cup where?").output == "kitchen"
    engine.interact("cup moved to garden")
    assert engine.interact("cup where?").output == "garden"
    engine.interact("cup is not red")
    assert engine.interact("cup what-color?").output == "blue"


def test_inheritance_precedes_negation_without_changing_the_source(engine):
    engine.interact("cup is red")
    engine.interact("cup is blue")
    engine.interact("not red cup at kitchen")
    assert engine.interact("not red cup what-color?").output == "blue"
    heap = engine.memory.heap
    assert heap.read("cup", "color_value") == {"red", "blue"}


@pytest.mark.parametrize("prior_color", [False, True])
def test_one_compound_and_its_label_are_distinct_write_candidates(engine, prior_color):
    if prior_color:
        engine.interact("cup is red")
    engine.interact("red cup at kitchen")
    result = engine.interact("cup is blue")
    assert result.execution.unresolved and not result.execution.committed
    state = engine.memory
    (red,) = state.heap.instances("cup")
    (options,) = state.branches
    both = frozenset({"red", "blue"})
    assert set(options) == {
        frozenset({(("cup", "color_value"), both if prior_color else "blue")}),
        frozenset({((red, "color_value"), both)}),
    }
    assert engine.interact("red cup where?").output == "kitchen"


def test_exact_origin_does_not_hide_a_match_or_inherit_a_sibling_edit(engine):
    engine.interact("cup is red")
    engine.interact("cup at garden")
    engine.interact("red cup at kitchen")
    state = engine.memory
    (subject,) = state.heap.instances("cup")
    assert state.heap.local(subject, "color_value") == "red"
    assert {
        c.value for c in engine.interact("red cup where?").execution.candidates
    } == {"garden", "kitchen"}
    engine.interact("cup is blue")
    keys = {("cup", "color_value"), (subject, "color_value")}
    both = frozenset({"red", "blue"})
    assert {
        (
            state.heap.read("cup", "color_value", dict(p)),
            state.heap.read(subject, "color_value", dict(p)),
        )
        for p in state.snapshots(keys)
    } == {("red", both), (both, "red")}


def test_bare_location_does_not_become_a_compound_fact(engine):
    engine.interact("cup at kitchen")
    engine.interact("red cup is blue")
    assert engine.interact("red cup where?").output == "unknown"
    assert engine.interact("cup where?").output == "kitchen"


def test_qualified_write_keeps_the_same_existing_references_as_the_read(engine):
    engine.interact("cup is red")
    engine.interact("cup at garden")
    engine.interact("red cup at kitchen")
    state = engine.memory
    (subject,) = state.heap.instances("cup")
    assert {
        c.value for c in engine.interact("red cup where?").execution.candidates
    } == {"garden", "kitchen"}
    result = engine.interact("red cup at office")
    assert result.execution.unresolved and not result.execution.committed
    assert state.heap.instances("cup") == (subject,)
    assert {
        (dict(p)["cup", "location"], dict(p)[subject, "location"])
        for p in state.snapshots({("cup", "location"), (subject, "location")})
    } == {("office", "kitchen"), ("garden", "office")}


def test_qualified_write_resolves_membership_inside_each_history(engine):
    engine.interact("red cup at garden")
    engine.interact("blue cup at kitchen")
    engine.interact("cup is red")
    engine.interact("red cup at office")
    state = engine.memory
    red, blue = state.heap.instances("cup")
    keys = {(s, a) for s in ("cup", red, blue) for a in ("location", "color_value")}
    histories = state.snapshots(keys)
    for patch in histories:
        values = dict(patch)
        for target in ("cup", red, blue):
            if values[target, "location"] == "office":
                assert state.heap.matches(
                    state.heap.read(target, "color_value", values), "red"
                )
    # Assigning to either eligible subject must not favor a history with
    # two eligible targets over a history with only one.
    assert sum(
        s.weight for p, s in histories.items() if dict(p)["cup", "color_value"] == "red"
    ) == pytest.approx(1 / 3)
    assert sum(
        s.weight for p, s in histories.items() if dict(p)[blue, "location"] == "office"
    ) == pytest.approx(1 / 6)


def test_reference_never_materializes_a_sibling_worlds_subject(engine):
    engine.infer("light cup at garden")
    engine.infer("cup at school")
    memory = engine.memory
    instances = memory.heap.instances("cup")
    assert len(instances) == 2
    keys = {(s, "location") for s in (*instances, "cup")}
    worlds = memory.snapshots(keys)
    # The bare reference and one existing construction are eligible per path.
    assert len(worlds) == 4
    for patch, weight in worlds.items():
        local = dict(patch)
        assert sum(local[i, "location"] is not None for i in instances) == 1
        assert weight.weight == pytest.approx(0.25)
