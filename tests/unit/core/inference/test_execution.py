from dataclasses import replace

import pytest
from slang_core import execute, new_memory
from slang_core.implementations.storage import ConceptHeap
from slang_core.models.common import NEGATED, UNION
from slang_core.models.possibility import Interpretation
from slang_core.models.relational import BoundOperation, Shape
from slang_core.models.relational._formation import Formation, Occurrence
from slang_core.models.semantic import Concept, SemanticVector

KEY = ("item", "property")


@pytest.fixture
def state():
    vocabulary = {name: Concept(name, SemanticVector({})) for name in (*KEY, "exclude")}
    for name, value in [("initial", 0.6), ("delta", 0.2)]:
        vocabulary[name] = Concept(name, SemanticVector({"property": value}))
    for name in ("item", "initial", "delta"):
        vocabulary[name] = Concept(
            name, vocabulary[name].parent_links, attributes={"exclude": frozenset()}
        )
    state = new_memory(ConceptHeap(vocabulary))
    state.publish([{KEY: "initial"}])
    return state


@pytest.fixture
def bound_key(state):
    """Exercise an operation on a known address without inferring a referent."""
    from slang_core.models.semantic import Composition

    with state.heap.temporary():
        target = state.heap.create(Composition({"item"}))
        key = target, "property"
        state.heap.commit({key: "initial"})
    return key


def reading(*effects):
    source = Occurrence(0, Concept("operation", SemanticVector({})))
    formation = Formation(source, (), Shape("statement"))
    return Interpretation(formation, effects, frozenset())


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (("add", "left", "right"), 0.8),
        (("add", "left", ("multiply", "right", -1)), 0.4),
    ],
)
def test_arithmetic_uses_the_bound_operator(state, bound_key, kind, expected):
    result = execute(state, (reading(BoundOperation(kind, *bound_key, "delta")),))
    value = state.heap.read(*bound_key)
    assert result.committed == frozenset({(bound_key, value)})
    assert state.heap.meaning(value).coordinates["property"] == pytest.approx(expected)
    assert state.heap.meaning("initial").coordinates["property"] == 0.6


def test_negating_a_different_value_preserves_known_value(state):
    result = execute(state, (reading(BoundOperation(NEGATED, *KEY, "delta")),))
    assert not result.committed
    assert state.resolve({KEY}) == "initial"


def test_read_cannot_publish_a_modifier_or_clear_pending_changes(state):
    other = ("item", "exclude")
    state.publish([{other: "delta"}, {}])
    before = state.branches
    modifier = BoundOperation("input", *other, "initial")
    query = reading(BoundOperation("read", *KEY), modifier)
    result = execute(state, (query,))
    assert result.query and result.answer == "initial"
    assert sorted(c.weight for c in result.candidates) == pytest.approx(
        [0.025, 0.25, 0.25, 0.475]
    )
    assert not result.committed
    assert state.branches is before
    assert state.heap.read(*other) is None


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (("add", "left", "right"), (0.8, 0.4)),
        (("add", "left", ("multiply", "right", -1)), (0.4, 0.0)),
    ],
)
def test_arithmetic_preserves_branch_associations_and_evidence(
    state, bound_key, kind, expected
):
    from slang_core.models.memory import Evidence

    label = ("item", "exclude")
    weak, strong = Evidence((0.2,)), Evidence((0.8,))
    state.publish(
        [
            {bound_key: "initial", label: "delta"},
            {bound_key: "delta", label: "initial"},
        ],
        evidence=[weak, strong],
    )
    result = execute(state, (reading(BoundOperation(kind, *bound_key, "delta")),))
    assert result.unresolved
    group = state.branches
    assert len(group) == 2
    for branch, support in group:
        values = dict(branch)
        index = 0 if values[label] == "delta" else 1
        assert (weak, strong)[index] in support.evidence
        vector = state.heap.meaning(values[bound_key])
        assert vector.coordinates.get("property", 0) == pytest.approx(expected[index])


def test_missing_field_supplies_zero_to_arithmetic_in_its_own_world(state, bound_key):
    state.publish([{bound_key: "delta"}, {bound_key: None}])
    result = execute(
        state,
        (
            reading(
                BoundOperation(("add", "left", "right"), *bound_key, "initial"),
            ),
        ),
    )
    assert result.unresolved
    worlds = state.snapshots({bound_key})
    assert len(worlds) == 2
    assert sorted(
        state.heap.meaning(dict(p)[bound_key]).coordinates["property"] for p in worlds
    ) == pytest.approx([0.6, 0.8])


def test_empty_result_is_not_an_answer_but_supplies_zero_to_arithmetic(
    state, bound_key
):
    removal = reading(BoundOperation(("multiply", "current", 0), *bound_key))
    execute(state, (removal,))
    assert state.heap.read(*bound_key) is None
    assert state.heap.has_attribute(*bound_key)
    assert state.resolve({bound_key}) is None
    assert not execute(state, (removal,)).committed
    result = execute(
        state, (reading(BoundOperation(("add", "left", "right"), *bound_key, "delta")),)
    )
    assert result.published
    value = state.heap.read(*bound_key)
    assert state.heap.meaning(value).coordinates["property"] == pytest.approx(0.2)


def test_union_combines_each_alternative_with_its_own_input(state, bound_key):
    state.publish([{bound_key: "initial"}, {bound_key: "delta"}])
    execute(state, (reading(BoundOperation(UNION, *bound_key, "initial")),))
    assert state.resolve({bound_key}) is None
    assert {dict(branch)[bound_key] for branch, _ in state.branches} == {
        "initial",
        frozenset({"initial", "delta"}),
    }
    execute(state, (reading(BoundOperation(UNION, *bound_key, "delta")),))
    assert state.resolve({bound_key}) == {"initial", "delta"}
    assert len(state.branches) == 2


@pytest.mark.parametrize(
    "target_has_axis,operand_has_axis", [(True, False), (False, True), (False, False)]
)
def test_assignment_infers_target_axis_without_requiring_it_on_operand(
    target_has_axis, operand_has_axis
):
    concepts = {
        c.id: c
        for c in (
            Concept("link"),
            Concept("source", attributes={"link": set()} if target_has_axis else {}),
            Concept(
                "destination", attributes={"link": set()} if operand_has_axis else {}
            ),
        )
    }
    state = new_memory(ConceptHeap(concepts))
    result = execute(
        state, (reading(BoundOperation("input", "source", "link", "destination")),)
    )
    assert result.published and not result.unresolved
    assert state.heap.read("source", "link") == "destination"
    assert state.heap.has_attribute("source", "link")
    assert state.heap.has_attribute("destination", "link") == operand_has_axis
    assert ("link" in concepts["source"].attributes) == target_has_axis


def test_dynamic_members_supply_an_axis_without_affecting_the_label():
    from slang_core.models.semantic import Composition

    concepts = [Concept(name) for name in ("item", "axis", "value", "peer")]
    state = new_memory(ConceptHeap({c.id: c for c in concepts}))
    with state.heap.temporary():
        subject = state.heap.create(Composition({"item"}))
        peer = state.heap.create(Composition({"peer"}))
        state.heap.commit({(subject, "axis"): "value", (peer, "axis"): "value"})
    result = execute(state, (reading(BoundOperation("input", subject, "axis", peer)),))
    assert not result.unresolved
    assert state.heap.read(subject, "axis") == peer
    assert not state.heap.has_attribute("item", "axis")
    reference = Composition({"value"}).modified("axis", "item")
    assign = reading(BoundOperation("input", peer, "axis", reference))
    assert execute(state, (assign,)).committed
    assert not execute(state, (assign,)).unresolved
    address = state.heap.lookup(reference)
    assert state.heap.read(address, "axis") == "item"
    execute(state, (reading(BoundOperation("input", peer, "axis", subject)),))
    assert state.heap.lookup(reference) is None


def test_clearing_an_inherited_value_does_not_reveal_it_again():
    concepts = [
        Concept("axis"),
        Concept("parent", attributes={"axis": {"peer"}}),
        Concept("peer"),
        Concept("item", {"parent"}),
    ]
    state = new_memory(ConceptHeap({c.id: c for c in concepts}))
    assert state.heap.read("item", "axis") == "peer"
    execute(state, (reading(BoundOperation("input", "item", "axis")),))
    assert state.heap.read("item", "axis") is None
    assert state.heap.has_attribute("item", "axis")
    assert state.heap.read("parent", "axis") == "peer"


def test_all_member_edits_to_one_label_share_one_target_per_branch(state):
    from slang_core.models.semantic import Composition

    term = Composition({"item"}).modified("property", "delta")
    with state.heap.temporary():
        subject = state.heap.create(term)
        state.heap.commit(
            {(subject, "exclude"): "initial", (subject, "property"): "delta"}
        )
    edits = reading(
        BoundOperation(UNION, "item", "property", "item"),
        BoundOperation(UNION, "item", "exclude", "delta"),
    )
    result = execute(state, (edits,))
    assert result.unresolved
    options = state.branches
    _, fresh = state.heap.instances("item")
    assert len(options) == 3
    assert {
        frozenset(
            (target, axis) for (target, axis), _ in branch if isinstance(axis, str)
        )
        for branch, _ in options
    } == {
        frozenset({(target, "property"), (target, "exclude")})
        for target in ("item", subject, fresh)
    }


def test_query_retains_the_zero_affinity_reading_when_selecting_the_leader(
    state, bound_key
):
    from slang_core.models.semantic import Comparison, Composition

    with state.heap.temporary():
        second_subject = state.heap.create(Composition({"exclude"}))
        state.heap.commit({(second_subject, "property"): "delta"})
    strong = replace(
        reading(BoundOperation("read", *bound_key)),
        comparisons=(Comparison("item", "initial", "property", 1.0),),
    )
    weak = replace(
        reading(BoundOperation("read", second_subject, "property")),
        comparisons=(Comparison("exclude", "delta", "property", 0.0),),
    )
    assert execute(state, (strong,)).answer == "initial"
    assert execute(state, (weak,)).answer == "delta"
    for order in ((strong, weak), (weak, strong)):
        result = execute(state, order)
        assert result.answer == "initial"
        first, second = result.candidates
        assert second.value == "delta"
        assert first.log_weight - second.log_weight == pytest.approx(1.0)


def test_derived_updates_keep_the_weight_of_their_parent_history(state, bound_key):
    from math import log

    from slang_core.models.memory import Support

    state.publish_branches(
        [
            (frozenset({(bound_key, "initial")}), Support(log(0.7))),
            (frozenset({(bound_key, "delta")}), Support(log(0.3))),
        ]
    )
    execute(state, (reading(BoundOperation(UNION, *bound_key, "item")),))
    result = execute(state, (reading(BoundOperation("read", *bound_key)),))
    assert result.answer == {"initial", "item"}
    assert {c.value: c.weight for c in result.candidates} == pytest.approx(
        {
            frozenset({"initial", "item"}): 0.7,
            frozenset({"delta", "item"}): 0.3,
        }
    )


def test_distinct_comparisons_accumulate_across_attributes(state):
    from math import exp

    from slang_core.models.semantic import Comparison, Composition

    with state.heap.temporary():
        first = state.heap.create(Composition({"item"}))
        second = state.heap.create(Composition({"initial"}))
        state.heap.commit(
            {(first, "property"): "initial", (second, "property"): "initial"}
        )
    for axis, value in [("property", "delta"), ("exclude", "item")]:
        alternatives = tuple(
            replace(
                reading(BoundOperation(UNION, target, axis, value)),
                comparisons=(Comparison(target, value, axis, affinity),),
            )
            for target, affinity in [(first, 1.0), (second, 0.0)]
        )
        execute(state, alternatives)
    worlds = list(state.worlds())
    assert len(worlds) == 4
    scores = {
        tuple(
            state.heap.matches(state.heap.read(first, axis, local), value)
            for axis, value in [("property", "delta"), ("exclude", "item")]
        ): score
        for local, score in worlds
    }
    base = scores[False, False]
    assert {key: score - base for key, score in scores.items()} == pytest.approx(
        {(False, False): 0, (True, False): 1, (False, True): 1, (True, True): 2}
    )
    result = execute(state, (reading(BoundOperation("read", first, "exclude")),))
    best = {}
    for candidate in result.candidates:
        best.setdefault(candidate.value, candidate.weight)
    assert best["item"] / best[None] == pytest.approx(exp(1))


def test_rejected_assignment_cannot_reinforce_a_subject(state):
    from slang_core.models.semantic import Comparison

    rejected = replace(
        reading(BoundOperation("input", "item", "exclude", "property")),
        comparisons=(Comparison("item", "property", "exclude", 1.0),),
        conflicts=frozenset({"invalid binding"}),
    )
    assert execute(state, (rejected,)).unresolved
    assert not state.branches


def test_mixed_interpretations_preserve_query_and_statement_worlds(state, bound_key):
    query = reading(BoundOperation("read", *bound_key))
    statement = reading(BoundOperation(UNION, *bound_key, "delta"))
    result = execute(state, (query, statement))
    assert result.proposed == (statement.operations,)
    assert [c.value for c in result.candidates] == ["initial"]
    assert result.answer == "initial"
    assert result.published
    values = {state.heap.read(*bound_key, local) for local, _ in state.worlds()}
    assert values == {"initial", frozenset({"initial", "delta"})}


def test_invalid_read_does_not_block_a_statement(state, bound_key):
    query = reading(BoundOperation("read", *bound_key))
    invalid = replace(query, conflicts=frozenset({"invalid"}))
    statement = reading(BoundOperation(UNION, *bound_key, "delta"))
    result = execute(state, (invalid, statement))
    assert result.published and state.heap.read(*bound_key) == {"initial", "delta"}


@pytest.mark.parametrize(
    "kind,other",
    [
        (("add", "left", "right"), ("add", "left", ("multiply", "right", -1))),
        (("add", "left", ("multiply", "right", -1)), ("add", "left", "right")),
    ],
)
def test_calculation_conditions_match_the_derivation_of_the_current_value(
    state, bound_key, kind, other
):
    query = BoundOperation("read", bound_key[0], "exclude")
    state.publish([{query.key: "initial"}])
    calculation = BoundOperation(kind, *bound_key, "delta")
    filtered = reading(query, calculation)
    assert execute(state, (filtered,)).answer is None
    execute(state, (reading(calculation),))
    assert execute(state, (filtered,)).answer == "initial"
    assert (
        execute(state, (reading(query, replace(calculation, kind=other)),)).answer
        is None
    )
    assert (
        execute(state, (reading(query, replace(calculation, value="initial")),)).answer
        is None
    )
    state.publish([{bound_key: "delta"}])
    assert execute(state, (filtered,)).answer is None


def test_invalid_reading_cannot_cancel_valid_sibling(state):
    from slang_core import observe
    from slang_core.inference import Observation

    state.publish([{KEY: None}])
    observation = Observation(
        (
            replace(
                Interpretation.of(
                    BoundOperation(("add", "left", "right"), *KEY, "initial")
                ),
                conflicts=frozenset({"invalid binding"}),
            ),
            Interpretation.of(BoundOperation(UNION, *KEY, "delta")),
        ),
        id="sample",
    )
    assert observe(state, observation).committed == {(KEY, "delta")}
    assert observe(state, observation).duplicate


@pytest.mark.parametrize("dependent", ["target", "value"])
def test_assignment_can_add_a_missing_axis_in_each_world(state, dependent):
    from slang_core.models.semantic import Composition

    with state.heap.temporary():
        target = state.heap.create(Composition({"item"}))
        value = state.heap.create(Composition({"delta"}))
        state.heap.commit(
            {(target, "property"): "initial", (value, "property"): "initial"}
        )
    key, other = (target, "property"), (value, "property")
    ambiguous, constant = (key, other) if dependent == "target" else (other, key)
    # Both an empty field and an absent field can receive a new value.
    state.publish(
        [
            {ambiguous: "initial", constant: "initial"},
            {ambiguous: frozenset(), constant: "initial"},
            {ambiguous: None, constant: "initial"},
        ]
    )
    result = execute(state, (Interpretation.of(BoundOperation("input", *key, value)),))
    assert result.published
    worlds = list(state.worlds())
    assert len(worlds) == 3
    assert [state.heap.read(*key, local) for local, _ in worlds] == [
        value,
        value,
        value,
    ]
    if dependent == "value":
        assert dict(state.branches[2][0])[ambiguous] is None


def test_arithmetic_creates_a_fresh_value_without_mutating_other_references():
    from slang_core import execute, new_memory
    from slang_core.implementations.storage import ConceptHeap
    from slang_core.models.possibility import Interpretation
    from slang_core.models.semantic import Composition, Concept, SemanticVector

    concepts = [Concept(name) for name in ("item", "axis")]
    concepts += [
        Concept("red", SemanticVector({"axis": 0.3})),
        Concept("blue", SemanticVector({"axis": 0.5})),
    ]
    state = new_memory(ConceptHeap({c.id: c for c in concepts}))
    with state.heap.temporary():
        target = state.heap.create(Composition({"item"}))
        other = state.heap.create(Composition({"item"}))
        state.heap.commit({(target, "axis"): "red", (other, "axis"): "red"})
    execute(
        state,
        (
            Interpretation.of(
                BoundOperation(("add", "left", "right"), target, "axis", "blue")
            ),
        ),
    )
    value = state.heap.read(target, "axis")
    assert value not in ("red", "blue")
    combined = state.heap.meaning(value).coordinates
    assert combined["axis"] == pytest.approx(0.8)
    assert combined["red"] == combined["blue"] == 1
    assert state.heap.read(other, "axis") == "red"
    assert state.heap.meaning("red").coordinates["axis"] == 0.3
    assert "blue" not in state.heap.meaning("red").coordinates


def test_vector_expression_forks_and_subsequent_arithmetic_releases_sign(
    state, bound_key
):
    # Only the shared property has opposite signs. Unique IDs remain unchanged.
    fork = ("union", "left", ("multiply", "right", -1))
    execute(state, (reading(BoundOperation(fork, *bound_key, "delta")),))

    def coordinates():
        return [
            state.heap.meaning(state.heap.read(*bound_key, local)).coordinates
            for local, _ in state.worlds()
        ]

    assert sorted(c["property"] for c in coordinates()) == pytest.approx([-0.2, 0.6])
    assert all(c["initial"] == 1 and c["delta"] == -1 for c in coordinates())
    execute(
        state,
        (reading(BoundOperation(("add", "left", "right"), *bound_key, "initial")),),
    )
    assert sorted(c["property"] for c in coordinates()) == pytest.approx([0.4, 1.2])
    assert all(c["initial"] == 2 for c in coordinates())
