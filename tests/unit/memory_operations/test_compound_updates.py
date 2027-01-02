import pytest
from slang_core.common import NEGATED, UNION
from slang_core.inference import BoundOperation, Interpretation, execute
from slang_core.semantic import Composition

RED = Composition({"cup"}).modified("color_value", "red")
BLUE = Composition({"cup"}).modified("color_value", "blue")
NOT_RED = Composition({"cup"}).modified("color_value", "red", NEGATED)


def test_identity_survives_changes_to_the_defining_attribute(state):
    execute(
        state, (Interpretation.of(BoundOperation("input", RED, "location", "kitchen")),)
    )
    heap = state.heap
    (subject,) = heap.instances("cup")
    execute(
        state, (Interpretation.of(BoundOperation(UNION, RED, "color_value", "blue")),)
    )
    assert heap.origin(subject).properties == {("color_value", "red")}
    _, duplicate = heap.instances("cup")
    keys = {(s, "color_value") for s in (subject, duplicate)}
    both = frozenset({"red", "blue"})
    assert {
        (dict(p)[subject, "color_value"], dict(p)[duplicate, "color_value"])
        for p in state.snapshots(keys)
    } == {(both, None), ("red", both)}
    assert (
        execute(
            state, (Interpretation.of(BoundOperation("read", RED, "location", None)),)
        ).answer
        == "kitchen"
    )
    execute(
        state, (Interpretation.of(BoundOperation("input", RED, "location", "garden")),)
    )
    assert execute(
        state, (Interpretation.of(BoundOperation("read", RED, "color_value", None)),)
    ).answer == frozenset({"blue", "red"})
    assert (
        execute(
            state, (Interpretation.of(BoundOperation("read", RED, "location", None)),)
        ).answer
        == "garden"
    )
    assert all(heap.origin(s) == heap.origin(subject) for s in heap.instances("cup"))
    assert not heap.has_facts("cup")


def test_two_identical_current_colors_do_not_merge_distinct_constructions(state):
    # Establish two different addresses explicitly. Inferring them from
    # successive utterances would already admit a single multicolored cup.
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
    assert (
        execute(
            state, (Interpretation.of(BoundOperation("read", RED, "location", None)),)
        ).answer
        is None
    )
    result = execute(
        state, (Interpretation.of(BoundOperation("read", BLUE, "location", None)),)
    )
    assert result.answer is None
    assert {c.value for c in result.candidates} == {"garden", "kitchen", None}
    result = execute(
        state,
        (Interpretation.of(BoundOperation("input", "cup", "location", "school")),),
    )
    assert result.unresolved and result.published
    assert heap.read(red, "location") == "kitchen"
    assert heap.read(blue, "location") == "garden"
    alternatives = state.branches
    assert {p for p, _ in alternatives} == {
        frozenset({((target, "location"), "school")}) for target in ("cup", red, blue)
    }
    assert (
        execute(
            state,
            (Interpretation.of(BoundOperation("read", "cup", "color_value", None)),),
        ).answer
        == "blue"
    )


def test_read_keeps_all_supported_locations_after_a_bare_write(state):
    execute(
        state,
        (Interpretation.of(BoundOperation("input", "cup", "location", "kitchen")),),
    )
    execute(
        state, (Interpretation.of(BoundOperation("input", RED, "location", "garden")),)
    )
    result = execute(
        state, (Interpretation.of(BoundOperation("read", RED, "location", None)),)
    )
    assert result.answer == "garden"
    assert [c.value for c in result.candidates].count("garden") == 2
    assert {c.value for c in result.candidates} == {"garden", "kitchen", None}
    assert sum(c.weight for c in result.candidates) == pytest.approx(1)
    result = execute(
        state,
        (Interpretation.of(BoundOperation("input", "cup", "location", "school")),),
    )
    assert result.answer is None and result.unresolved and result.published

    def locations(subject):
        result = execute(
            state, (Interpretation.of(BoundOperation("read", subject, "location")),)
        )
        return {c.value for c in result.candidates}

    assert locations(RED) == {"school", "garden", "kitchen", None}
    assert locations("cup") == {"school", "garden", "kitchen", None}
    execute(
        state, (Interpretation.of(BoundOperation("input", RED, "location", "garden")),)
    )
    assert (
        execute(
            state, (Interpretation.of(BoundOperation("read", RED, "location", None)),)
        ).answer
        == "garden"
    )
    assert "kitchen" in locations("cup")


@pytest.mark.parametrize("prior_color", [False, True])
def test_one_compound_and_its_label_are_distinct_write_candidates(state, prior_color):
    if prior_color:
        execute(
            state,
            (Interpretation.of(BoundOperation(UNION, "cup", "color_value", "red")),),
        )
    execute(
        state, (Interpretation.of(BoundOperation("input", RED, "location", "kitchen")),)
    )
    result = execute(
        state, (Interpretation.of(BoundOperation(UNION, "cup", "color_value", "blue")),)
    )
    assert result.unresolved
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
    assert (
        execute(
            state, (Interpretation.of(BoundOperation("read", RED, "location", None)),)
        ).answer
        == "kitchen"
    )


def test_existing_and_fresh_modifier_targets_do_not_inherit_each_others_locations(
    state,
):
    execute(
        state,
        (Interpretation.of(BoundOperation("input", "cup", "location", "kitchen")),),
    )
    execute(
        state, (Interpretation.of(BoundOperation(UNION, RED, "color_value", "blue")),)
    )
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
    result = execute(
        state, (Interpretation.of(BoundOperation("read", RED, "location", None)),)
    )
    assert {c.value for c in result.candidates} == {None, "kitchen"}
    assert (
        execute(
            state, (Interpretation.of(BoundOperation("read", "cup", "location", None)),)
        ).answer
        == "kitchen"
    )


def test_qualified_write_preserves_two_existing_references_and_a_fresh_option(
    state,
):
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
        c.value
        for c in execute(
            state, (Interpretation.of(BoundOperation("read", RED, "location", None)),)
        ).candidates
    } == {"garden", "kitchen", None}
    execute(
        state, (Interpretation.of(BoundOperation("input", RED, "location", "office")),)
    )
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
    execute(
        state, (Interpretation.of(BoundOperation(UNION, "cup", "color_value", "blue")),)
    )
    colors = {(s, "color_value") for s in ("cup", *heap.instances("cup"))}
    for patch in state.snapshots(colors):
        assert sum(heap.matches(value, "blue") for _, value in patch) == 1


def test_qualified_write_resolves_membership_inside_each_history(state):
    from slang_core.memory import Presence

    execute(
        state, (Interpretation.of(BoundOperation("input", RED, "location", "garden")),)
    )
    execute(
        state,
        (Interpretation.of(BoundOperation("input", BLUE, "location", "kitchen")),),
    )
    _, blue = state.heap.instances("cup")
    key = (blue, Presence())

    def prior():
        best = {}
        for local, weight in state.worlds():
            value = local.get(key)
            best[value] = max(best.get(value, weight), weight)
        return {k: w - max(best.values()) for k, w in best.items()}

    before = prior()
    execute(
        state, (Interpretation.of(BoundOperation(UNION, "cup", "color_value", "red")),)
    )
    execute(
        state, (Interpretation.of(BoundOperation("input", RED, "location", "office")),)
    )
    targets = ("cup", *state.heap.instances("cup"))
    keys = {(s, a) for s in targets for a in ("location", "color_value")}
    for patch in state.snapshots(keys):
        values = dict(patch)
        (target,) = [s for s in targets if values[s, "location"] == "office"]
        assert state.heap.matches(values[target, "color_value"], "red")
    # Varying the number of eligible targets cannot reweight the parent history.
    assert prior() == pytest.approx(before)
