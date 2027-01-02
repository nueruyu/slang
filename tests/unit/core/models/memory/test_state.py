from itertools import product

import pytest
from slang_core import new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.semantic import Concept, SemanticVector

A, B = ("a", "key"), ("b", "key")


@pytest.fixture
def state():
    return new_memory(
        ConceptHeap(
            {x: Concept(x, SemanticVector({})) for x in ("a", "b", "key", "x", "y")}
        )
    )


def test_resolution_matches_explicit_histories(state):
    groups = [
        [{A: "x"}, {B: "x"}],
        [{B: "x"}],
        [{A: None}, {}],
        [{A: "y", B: None}, {B: "y", A: None}],
        [{A: None}, {B: None}],
        [{A: "x"}, {A: "y"}],
        [{A: "x", B: "x"}],
    ]
    for end, options in enumerate(groups, 1):
        state.publish(options)
        for keys in ({A}, {B}, {A, B}):
            answers = set()
            for history in product(*groups[:end]):
                world = {}
                for patch in history:
                    world.update(patch)
                values = {world.get(key) for key in keys} - {None}
                answers.add(values.pop() if len(values) == 1 else None)
            expected = answers.pop() if len(answers) == 1 else None
            assert state.resolve(keys) == expected, (end, keys)


def test_pending_reference_is_live_until_superseded(state):
    with state.heap.temporary():
        value = state.heap.allocate(SemanticVector({}))
        state.publish([{A: value}, {}])
    assert state.heap.meaning(value).coordinates == {}
    state.publish([{A: "x"}])
    assert len(state.branches) == 2
    assert state.resolve({A}) == "x"
    with pytest.raises(KeyError):
        state.heap.meaning(value)


def test_ambiguous_replacement_preserves_the_prefix(state):
    state.publish([{A: "x", B: "x"}])
    assert state.publish([{A: "y"}, {A: "x"}]) == frozenset()
    assert state.heap.read(*A) == "x"
    assert state.heap.read(*B) == "x"
    assert state.resolve({A}) is None


def test_partial_overwrite_preserves_individual_evidence_and_empty_branch(state):
    from slang_core.models.memory import Evidence

    weak = Evidence((0.1,))
    strong = Evidence((0.9,))
    state.publish(
        [{A: "x", B: "x"}, {A: "y", B: "x"}, {}], evidence=[weak, strong, weak]
    )
    state.publish([{A: "x"}])
    assert len(state.branches) == 3
    for (patch, support), evidence, value in zip(
        state.branches, (weak, strong, weak), ("x", "x", None), strict=True
    ):
        assert dict(patch).get(B) == value
        assert dict(patch)[A] == "x"
        assert support.evidence == {evidence}
        assert support.weight == pytest.approx(1 / 3)
    assert state.resolve({B}) is None


def test_a_clear_masks_a_known_value_only_in_its_own_branch(state):
    state.publish([{A: "x", B: "x"}])
    state.publish([{A: None}, {B: None}])
    assert state.resolve({A, B}) == "x"
    assert state.resolve({A}) is None
    state.publish([{A: None}, {}])
    assert state.resolve({A, B}) is None


def test_projecting_one_attribute_keeps_each_independent_path(state):
    c, d = ("x", "key"), ("y", "key")
    state.publish([{A: "x", B: "y"}, {}])
    state.publish([{B: "x", c: "y"}, {}])
    state.publish([{d: "x"}, {d: "y"}])
    assert len(state.snapshots({A})) == 8
    assert len(set(state.snapshots({A}))) == 2
    assert len(set(state.snapshots({A, B, c, d}))) == 8


@pytest.mark.parametrize("pending", [True, False])
def test_dynamic_attribute_key_survives_publication(state, pending):
    with state.heap.temporary():
        key = state.heap.allocate(SemanticVector({}))
        options = [{("a", key): "x"}]
        if pending:
            options.append({})
        state.publish(options)
    assert state.heap.meaning(key).coordinates == {}


def test_mismatched_support_is_rejected_before_commit(state):
    from slang_core.models.memory import Evidence

    with pytest.raises(ValueError):
        state.publish([{A: "x"}, {A: "y"}], evidence=[Evidence((0.25,))])
    assert not state.branches and state.heap.read(*A) is None


def test_projected_histories_match_exhaustive_replay(state):
    c = ("x", "key")
    groups = [
        [{A: "x", B: "y"}, {B: "x"}],
        [{B: None, c: "x"}, {A: "y"}],
        [{A: "x"}, {B: "x", c: None}, {}],
        [{B: "y"}],
    ]
    for end, options in enumerate(groups, 1):
        state.publish(options)
        for keys in ({A}, {B, c}, {A, B, c}):
            expected = set()
            for history in product(*groups[:end]):
                values = dict.fromkeys(keys)
                for patch in history:
                    values.update((k, v) for k, v in patch.items() if k in keys)
                expected.add(frozenset(values.items()))
            assert set(state.snapshots(keys)) == expected


def test_partial_reads_match_projected_histories_after_each_update(state):
    c = ("x", "key")
    requests = [(A, frozenset({(B, "x")})), (c, frozenset({(A, "y")}))]
    for options in [
        [{A: "y", B: "x"}, {A: "y", c: "y"}],
        [{B: "x"}, {}],
        [{B: "x"}, {}],
        [{B: "x"}, {}],
        [{A: None}, {c: "x"}],
        [{A: "x", B: "x"}],
    ]:
        state.publish(options)
        answers = set()
        for branch in state.snapshots({A, B, c}):
            values = dict(branch)
            matches = {
                values[key] for key, conditions in requests if conditions <= branch
            } - {None}
            answers.add(matches.pop() if len(matches) == 1 else None)
        expected = answers.pop() if len(answers) == 1 else None
        assert state.resolve_filtered(requests) == expected


def test_invalid_pending_update_leaves_branches_and_roots_unchanged(state):
    state.publish([{A: "x"}, {B: "y"}])
    original = state.branches
    with pytest.raises(KeyError):
        state.publish([{A: "missing"}, {A: "x"}])
    assert state.branches is original
    assert len(state.snapshots({A})) == 2


def test_dynamic_value_survives_until_its_last_reference_is_removed(state):
    with state.heap.temporary():
        ref = state.heap.allocate(SemanticVector({}))
        state.publish([{A: ref}, {}])
    state.publish([{B: ref}, {}])
    state.publish([{A: None}])
    assert state.heap.meaning(ref).coordinates == {}
    state.publish([{B: None}])
    with pytest.raises(KeyError):
        state.heap.meaning(ref)


def test_simultaneous_values_are_distinct_from_alternatives(state):
    both = frozenset({"x", "y"})
    state.publish([{A: "x"}, {A: "y"}])
    assert state.resolve({A}) is None
    state.publish([{A: both}])
    assert state.resolve({A}) == both
    assert state.resolve_filtered([(A, frozenset({(A, "x"), (A, "y")}))]) == both
    state.publish([{A: both}, {A: "x"}])
    assert state.resolve({A}) is None


def test_inherited_reads_respect_correlation_between_labels():
    vocabulary = {i: Concept(i) for i in ("a", "b", "x", "y", "key")}
    vocabulary["item"] = Concept("item", frozenset({"a", "b"}))
    state = new_memory(ConceptHeap(vocabulary))
    item = ("item", "key")
    state.publish([{A: "x", B: "y"}, {A: "y", B: "x"}])
    assert state.resolve({item}) == {"x", "y"}
    assert state.resolve_filtered([(item, frozenset({(item, "y")}))]) == {"x", "y"}
    state.publish([{A: "x", B: "x"}, {A: "y", B: "y"}])
    assert state.resolve({item}) is None


def test_every_member_of_a_pending_set_stays_live_until_replaced(state):
    with state.heap.temporary():
        x, y = (state.heap.allocate(SemanticVector({})) for _ in range(2))
        pair = frozenset({x, y})
        state.publish([{A: pair}, {}])
    state.publish([{A: pair}])
    assert state.resolve({A}) == pair
    state.publish([{A: x}])
    assert state.heap.meaning(x).coordinates == {}
    with pytest.raises(KeyError):
        state.heap.meaning(y)


def test_equal_projections_keep_individual_weights_after_overwrite(state):
    from math import log

    from slang_core.models.memory import Support

    state.publish_branches(
        [
            (frozenset({(A, "x"), (B, "x")}), Support(log(0.5))),
            (frozenset({(A, "y"), (B, "x")}), Support(log(0.3))),
            (frozenset({(A, "x"), (B, "y")}), Support(log(0.2))),
        ]
    )
    for _ in range(2):
        weights = [(dict(p)[A], s.weight) for p, s in state.weighted_snapshots({A})]
        assert [v for v, _ in weights] == ["x", "y", "x"]
        assert [w for _, w in weights] == pytest.approx([0.5, 0.3, 0.2])
        state.publish([{B: "y"}])


def test_equal_projections_preserve_distinct_evidence_paths(state):
    from slang_core.models.possibility import Evidence

    first = Evidence((0.1,), confidence=1)
    second = Evidence((0.2,), confidence=1)
    state.publish([{A: "x", B: "y"}, {A: "y", B: "x"}], evidence=[first, second])
    state.publish([{A: "x"}])
    assert {tuple(sorted(dict(p).items())) for p in state.snapshots({A, B})} == {
        ((A, "x"), (B, "x")),
        ((A, "x"), (B, "y")),
    }
    state.publish(
        [{A: "x", B: "x"}, {A: "x", B: "x"}, {}], evidence=[first, second, first]
    )
    assert len(state.branches) == 6
    assert [s.evidence for _, s in state.branches] == [
        {parent, child}
        for parent in (first, second)
        for child in (first, second, first)
    ]


def test_memory_matches_full_copy_for_correlated_updates(state):
    from random import Random

    random = Random(430)
    keys = {A, B, ("x", "key")}
    copies = [{}]
    for _ in range(9):
        options = [
            {
                k: random.choice(["x", "y", None])
                for k in sorted(keys)
                if random.randrange(2)
            }
            for _ in range(2)
        ]
        copies = [parent.copy() | change for parent in copies for change in options]
        state.publish(options)
        assert [local for local, _ in state.worlds()] == copies
        assert [s.weight for _, s in state.branches] == pytest.approx(
            [1 / len(copies)] * len(copies)
        )
