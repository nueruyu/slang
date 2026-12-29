import pytest
from slang_core.common import NEGATED, UNION
from slang_core.inference import BoundOperation, Interpretation, Observation, observe
from slang_core.memory import ConceptHeap, Presence, new_memory
from slang_core.semantic import Composition, Concept


def memory():
    concepts = {
        k: Concept(k, attributes={"color": frozenset(), "link": frozenset()})
        for k in ("item", "other", "color", "link", "red", "blue", "x", "y")
    }
    return new_memory(ConceptHeap(concepts))


RED = Composition({"item"}).modified("color", "red")
CREATE = Interpretation.of(BoundOperation("input", RED, "link", "x"))
OTHER = Interpretation.of(BoundOperation("input", "other", "link", "y"))


def apply(state, *readings):
    return observe(state, Observation(readings))


def test_correlated_updates_match_separate_sessions():
    shared = memory()
    apply(shared, CREATE, OTHER)
    change = Interpretation.of(BoundOperation(UNION, RED, "color", "blue"))
    apply(shared, change)

    def outcomes(state):
        subjects = state.heap.instances("item")
        keys = {(s, axis) for s in subjects for axis in ("color", "link")}
        keys.add(("other", "link"))
        worlds = set()
        for patch in state.snapshots(keys):
            local = dict(patch)
            # Allocation order is local to a session.
            items = tuple(
                (local[s, "color"], local[s, "link"])
                for s in subjects
                if local[s, "color"]
            )
            worlds.add((items, local["other", "link"]))
        return worlds

    independent = set()
    for reading in (CREATE, OTHER):
        separate = memory()
        apply(separate, reading)
        apply(separate, change)
        independent.update(outcomes(separate))
    assert outcomes(shared) == independent
    both = frozenset({"red", "blue"})
    assert independent == {
        (((both, "x"),), None),
        ((("red", "x"), (both, None)), None),
        (((both, None),), "y"),
        # The remembered other subject can also receive the edit.
        ((), "y"),
    }


@pytest.mark.parametrize("action", ["input", UNION, NEGATED])
def test_conditional_addresses_cannot_be_used_outside_their_branch(action):
    state = memory()
    apply(state, CREATE, OTHER)
    (ref,) = state.heap.instances("item")
    apply(state, Interpretation.of(BoundOperation(action, "other", "color", ref)))
    key = ("other", "color")
    exists = (ref, Presence())
    sign = -1 if action == NEGATED else 1
    outcomes = {
        (dict(p)[exists], state.heap.field(*key, dict(p)).coordinates.get(ref, 0))
        for p in state.snapshots({key, exists})
    }
    assert outcomes == {(ref, sign), (ref, 0), (None, 0)}
    # A visible reference can itself be the selected target, never a sibling.
    for local, _ in state.worlds():
        destinations = {
            s
            for s in ("other", ref)
            if state.heap.field(s, "color", local).coordinates.get(ref, 0) == sign
        }
        assert len(destinations) == int(local.get(exists) == ref)


def test_resolved_conflicts_are_atomic_in_either_order():
    for reverse in (False, True):
        state = memory()
        apply(state, CREATE)
        (ref,) = state.heap.instances("item")
        edits = (
            BoundOperation("input", RED, "link", "x"),
            BoundOperation("input", ref, "link", "y"),
        )
        result = apply(
            state, Interpretation.of(*(reversed(edits) if reverse else edits))
        )
        # Reuse would conflict. Only the atomic write to distinct addresses survives.
        assert result.published and not result.unresolved
        _, new = state.heap.instances("item")
        assert state.heap.read(ref, "link") == "y"
        assert state.heap.read(new, "link") == "x"


def test_non_writing_interpretation_preserves_prior_world():
    state = memory()
    apply(state, OTHER, Interpretation.of())
    key = ("other", "link")
    assert {
        state.heap.read(*key, dict(p)): s.weight
        for p, s in state.weighted_snapshots({key})
    } == pytest.approx({"y": 0.5, None: 0.5})


def test_cached_memory_matches_reference_after_every_turn():
    from random import Random

    from slang_core.memory import Memory

    random = Random(2026)
    indexed = memory()
    reference = Memory(
        ConceptHeap(
            {
                k: Concept(k)
                for k in ("item", "other", "color", "link", "red", "blue", "x", "y")
            }
        ),
    )
    keys = {("item", "color"), ("other", "color"), ("other", "link")}
    for _ in range(12):
        branches = [
            {
                k: random.choice(("red", "blue", None))
                for k in sorted(keys)
                if random.randrange(2)
            }
            for _ in range(2)
        ]
        for state in (reference, indexed):
            state.publish(branches)
        assert reference.resolve(keys) == indexed.resolve(keys)
        requests = [(("other", "link"), frozenset({(("item", "color"), "blue")}))]
        assert reference.resolve_filtered(requests) == indexed.resolve_filtered(
            requests
        )
        assert reference.snapshots(keys) == indexed.snapshots(keys)


def test_union_forks_only_the_conflicting_member():
    state = memory()
    heap = state.heap
    with heap.temporary():
        subject = heap.create(Composition({"item"}))
        key = (subject, "color")
        heap.commit({key: frozenset({"red", "blue"})})
    result = apply(state, Interpretation.of(BoundOperation(NEGATED, *key, "red")))
    assert result.unresolved
    assert {heap.read(*key, local) for local, _ in state.worlds()} == {
        "blue",
        frozenset({"red", "blue"}),
    }


def test_distinct_readings_keep_individual_weights_for_identical_writes():
    from math import exp

    from slang_core.inference.slots import Formation, Occurrence
    from slang_core.relational import Shape

    state = memory()
    heap = state.heap
    with heap.temporary():
        subject = heap.create(Composition({"item"}))
        key = (subject, "color")
        heap.commit({key: "red"})

    def reading(sense, prior, color):
        source = Occurrence(0, Concept(sense), prior=prior)
        return Interpretation(
            Formation(source, (), Shape("statement")),
            (BoundOperation("input", *key, color),),
            frozenset(),
        )

    apply(
        state,
        reading("a", 0.2, "blue"),
        reading("b", 0.35, "blue"),
        reading("c", 0.45, "red"),
    )
    result = apply(state, Interpretation.of(BoundOperation("read", *key)))
    assert result.answer == "red"
    assert [c.weight for c in result.candidates] == pytest.approx([0.45, 0.35, 0.2])
    assert sorted(exp(w) for _, w in state.worlds()) == pytest.approx([0.2, 0.35, 0.45])


def test_converging_writes_preserve_each_path_and_its_weight():
    from math import exp, log

    from slang_core.memory import Evidence, Support

    state = memory()
    with state.heap.temporary():
        item = state.heap.create(Composition({"item"}))
        color, link = (item, "color"), (item, "link")
        state.heap.commit({color: "red", link: "x"})
    weights = [0.3, 0.3, 0.4]
    evidence = [Evidence((i / 10,)) for i in range(3)]
    state.publish_branches(
        [
            (frozenset({(color, c), (link, v)}), Support(log(w), frozenset({e})))
            for (c, v), w, e in zip(
                [("red", "x"), ("red", "y"), ("blue", "y")],
                weights,
                evidence,
                strict=True,
            )
        ]
    )
    for key, value in [(link, "y"), (color, "blue")]:
        apply(state, Interpretation.of(BoundOperation("input", *key, value)))
        worlds = list(state.worlds())
        assert [exp(w) for _, w in worlds] == pytest.approx(weights)
        assert all(local[key] == value for local, _ in worlds)
        assert state.resolve({key}) == value
    assert state.heap.local(*link) == "x"
    assert state.heap.local(*color) == "red"
    assert [s.evidence.intersection(evidence) for _, s in state.branches] == [
        {e} for e in evidence
    ]
    apply(
        state,
        Interpretation.of(BoundOperation("input", *link, "x")),
        Interpretation.of(BoundOperation("input", *link, "y")),
    )
    assert sorted(exp(w) for _, w in state.worlds()) == pytest.approx(
        [0.15] * 4 + [0.2] * 2
    )
