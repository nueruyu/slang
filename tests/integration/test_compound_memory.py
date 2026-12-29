import pytest
from slang_core.semantic import Composition
from slang_language import Engine, load_knowledge


@pytest.fixture
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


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
    _, duplicate = heap.instances("cup")
    keys = {(s, "color_value") for s in (subject, duplicate)}
    both = frozenset({"red", "blue"})
    assert {
        (dict(p)[subject, "color_value"], dict(p)[duplicate, "color_value"])
        for p in engine.memory.snapshots(keys)
    } == {(both, None), ("red", both)}
    assert engine.interact("red cup where?").output == "kitchen"
    engine.interact("red cup at garden")
    assert engine.interact("red cup what-color?").output == "blue red"
    assert engine.interact("red cup where?").output == "garden"
    assert all(heap.origin(s) == heap.origin(subject) for s in heap.instances("cup"))
    assert not heap.has_facts("cup")


def test_two_identical_current_colors_do_not_merge_distinct_constructions(engine):
    # Establish two different addresses explicitly. Inferring them from
    # successive utterances would already admit a single multicolored cup.
    state = engine.memory
    heap = state.heap
    with heap.temporary():
        red, blue = (
            heap.create(Composition({"cup"}).modified("color_value", c))
            for c in ("red", "blue")
        )
        heap.commit(
            {
                (red, "location"): "kitchen",
                (blue, "location"): "garden",
                (red, "color_value"): "blue",
                (blue, "color_value"): "blue",
            }
        )
    assert engine.interact("red cup where?").output == "unknown"
    result = engine.interact("blue cup where?")
    assert result.output == "unknown"
    assert {c.value for c in result.execution.candidates} == {"garden", "kitchen", None}
    result = engine.interact("cup at school")
    assert result.execution.unresolved and result.execution.published
    assert heap.read(red, "location") == "kitchen"
    assert heap.read(blue, "location") == "garden"
    alternatives = state.branches
    assert {p for p, _ in alternatives} == {
        frozenset({((target, "location"), "school")}) for target in ("cup", red, blue)
    }
    assert engine.interact("cup what-color?").output == "blue"


def test_evaluating_a_question_cannot_allocate_a_missing_compound(engine):
    engine.interact("red cup at kitchen")
    heap = engine.memory.heap
    before = heap.instances("cup")
    query = engine.interact("blue cup where?")
    assert {c.value for c in query.execution.candidates} == {"kitchen", None}
    assert not query.execution.committed
    assert engine.interact("blue cup at garden?").output == "unknown"
    assert heap.instances("cup") == before


def test_modifiers_are_preserved_through_transfer_and_implicit_roles(engine):
    engine.interact("dog moves red cup to garden")
    engine.interact("blue cup moved to kitchen")
    # The preferred reading is measured in challenge/reference.json.
    # Reusing the subject and introducing a second one must both be possible.
    old, new = engine.memory.heap.instances("cup")
    heap = engine.memory.heap
    outcomes = {}
    for local, weight in engine.memory.worlds():
        original = heap.read(old, "location", local)
        outcomes[original] = heap.read(new, "location", local)
        assert heap.matches(heap.read(old, "color_value", local), "red")
        blue = new if original == "garden" else old
        assert heap.matches(heap.read(blue, "color_value", local), "blue")
    assert outcomes == {"garden": "kitchen", "kitchen": None}
    red = engine.interact("red cup where?").execution
    assert {c.value for c in red.candidates} == set(outcomes) | {None}
    assert engine.interact("blue cup where?").output == "kitchen"


def test_read_keeps_all_supported_locations_after_a_bare_write(engine):
    engine.interact("cup at kitchen")
    engine.interact("red cup at garden")
    result = engine.interact("red cup where?")
    assert result.output == "garden"
    assert [c.value for c in result.execution.candidates].count("garden") == 2
    assert {c.value for c in result.execution.candidates} == {"garden", "kitchen", None}
    assert sum(c.weight for c in result.execution.candidates) == pytest.approx(1)
    result = engine.interact("cup at school")
    assert (
        result.output is None
        and result.execution.unresolved
        and result.execution.published
    )

    def locations(query):
        return {c.value for c in engine.interact(query).execution.candidates}

    assert locations("red cup where?") == {"school", "garden", "kitchen", None}
    assert locations("cup where?") == {"school", "garden", "kitchen", None}
    engine.interact("red cup at garden")
    assert engine.interact("red cup where?").output == "garden"
    assert "kitchen" in locations("cup where?")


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
    assert engine.interact("cup what-color?").output == "unknown"
    assert engine.interact("blue cup where?").output == "kitchen"
    result = engine.interact("blue red cup where?")
    assert {c.value for c in result.execution.candidates} == {None, "kitchen"}
    heap = engine.memory.heap
    old, new = heap.instances("cup")
    keys = {(s, "color_value") for s in (old, new)}
    assert {
        (heap.read(old, "color_value", dict(p)), heap.read(new, "color_value", dict(p)))
        for p in engine.memory.snapshots(keys)
    } == {
        ("blue", None),
        (frozenset({"blue", "red"}), "blue"),
        (frozenset({"blue", "red"}), None),
        (frozenset({"blue", "red"}), frozenset({"blue", "red"})),
    }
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
    assert engine.interact("cup what-color?").output == "unknown"


def test_negation_applies_only_to_selected_subject(engine):
    state = engine.memory
    both = frozenset({"red", "blue"})
    key = ("cup", "color_value")
    state.publish([{key: both}])
    engine.interact("not red cup at kitchen")
    query = engine.interact("not red cup what-color?")
    assert {c.value for c in query.execution.candidates} == {"blue", both, None}
    (fresh,) = state.heap.instances("cup")
    keys = {key, (fresh, "location"), ("cup", "location"), (fresh, "color_value")}
    assert {
        (
            state.heap.read(*key, dict(p)),
            dict(p)["cup", "location"],
            dict(p)[fresh, "location"],
            state.heap.read(fresh, "color_value", dict(p)),
        )
        for p in state.snapshots(keys)
    } == {
        (both, None, "kitchen", None),
        ("blue", "kitchen", None, None),
        (both, "kitchen", None, None),
    }


@pytest.mark.parametrize("prior_color", [False, True])
def test_one_compound_and_its_label_are_distinct_write_candidates(engine, prior_color):
    if prior_color:
        engine.interact("cup is red")
    engine.interact("red cup at kitchen")
    result = engine.interact("cup is blue")
    assert result.execution.unresolved
    state = engine.memory
    targets = ("cup", *state.heap.instances("cup"))
    keys = {(s, "color_value") for s in targets}
    selected = set()
    for patch in state.snapshots(keys):
        local = dict(patch)
        (target,) = [
            s
            for s in targets
            if state.heap.matches(state.heap.read(s, "color_value", local), "blue")
        ]
        selected.add(target)
        if target == "cup":
            assert local[target, "color_value"] == (
                {"red", "blue"} if prior_color else "blue"
            )
    assert selected == set(targets)
    assert engine.interact("red cup where?").output == "kitchen"


def test_existing_and_fresh_modifier_targets_do_not_inherit_each_others_locations(
    engine,
):
    state = engine.memory
    engine.interact("cup at kitchen")
    engine.interact("red cup is blue")
    (fresh,) = state.heap.instances("cup")
    keys = {(s, a) for s in ("cup", fresh) for a in ("color_value", "location")}
    both = frozenset({"red", "blue"})
    worlds = [dict(p) for p in state.snapshots(keys)]
    assert all(
        p["cup", "location"] == "kitchen" and p[fresh, "location"] is None
        for p in worlds
    )
    assert {(p["cup", "color_value"], p[fresh, "color_value"]) for p in worlds} == {
        (both, None),
        (None, both),
    }
    result = engine.interact("red cup where?")
    assert {c.value for c in result.execution.candidates} == {None, "kitchen"}
    assert engine.interact("cup where?").output == "kitchen"


def test_qualified_write_preserves_two_existing_references_and_a_fresh_option(engine):
    state = engine.memory
    heap = state.heap
    term = Composition({"cup"}).modified("color_value", "red")
    with heap.temporary():
        subject = heap.create(term)
        heap.commit(
            {
                ("cup", "color_value"): "red",
                ("cup", "location"): "garden",
                (subject, "color_value"): "red",
                (subject, "location"): "kitchen",
            }
        )
    assert {
        c.value for c in engine.interact("red cup where?").execution.candidates
    } == {"garden", "kitchen", None}
    engine.interact("red cup at office")
    _, fresh = heap.instances("cup")
    keys = {(s, "location") for s in ("cup", subject, fresh)}
    assert {
        tuple(dict(p)[s, "location"] for s in ("cup", subject, fresh))
        for p in state.snapshots(keys)
    } == {
        ("office", "kitchen", None),
        ("garden", "office", None),
        ("garden", "kitchen", "office"),
    }
    engine.interact("cup is blue")
    colors = {(s, "color_value") for s in ("cup", *heap.instances("cup"))}
    for patch in state.snapshots(colors):
        assert sum(heap.matches(value, "blue") for _, value in patch) == 1


def test_qualified_write_resolves_membership_inside_each_history(engine):
    from slang_core.memory import Presence

    engine.interact("red cup at garden")
    engine.interact("blue cup at kitchen")
    state = engine.memory
    _, blue = state.heap.instances("cup")
    key = (blue, Presence())

    def prior():
        best = {}
        for local, weight in state.worlds():
            value = local.get(key)
            best[value] = max(best.get(value, weight), weight)
        return {k: w - max(best.values()) for k, w in best.items()}

    before = prior()
    engine.interact("cup is red")
    engine.interact("red cup at office")
    targets = ("cup", *state.heap.instances("cup"))
    keys = {(s, a) for s in targets for a in ("location", "color_value")}
    for patch in state.snapshots(keys):
        values = dict(patch)
        (target,) = [s for s in targets if values[s, "location"] == "office"]
        assert state.heap.matches(values[target, "color_value"], "red")
    # Varying the number of eligible targets cannot reweight the parent history.
    assert prior() == pytest.approx(before)


def test_reference_never_materializes_a_sibling_worlds_subject(engine):
    engine.infer("light cup at garden")
    engine.infer("cup at school")
    memory = engine.memory
    instances = memory.heap.instances("cup")
    assert len(instances) == 2
    keys = {(s, "location") for s in (*instances, "cup")}
    worlds = tuple(memory.weighted_snapshots(keys))
    # Each sibling has its own candidate and the fresh alternative.
    assert len(worlds) == 4
    for patch, weight in worlds:
        local = dict(patch)
        assert sum(local[i, "location"] is not None for i in instances) == 1
        (subject,) = [s for s in instances if local[s, "location"] is not None]
        # Neither the light reading nor the location refines the cup ID.
        reuse = 0.95
        assert weight.weight == pytest.approx(
            0.5 * (reuse if local[subject, "location"] == "school" else 1 - reuse)
        )
