import pytest
from slang_core.inference import Effect, Interpretation, Observation, observe
from slang_core.memory import BranchList, ConceptHeap, Memory, Presence, new_memory
from slang_core.semantic import Reference
from slang_language import Engine, load_knowledge


@pytest.fixture(params=["indexed", "scan"])
def engine(request):
    world = load_knowledge("examples/references/knowledge.json")
    heap = ConceptHeap(world.concepts)
    state = (
        new_memory(heap) if request.param == "indexed" else Memory(heap, BranchList())
    )
    return Engine(world, state)


def locations(memory):
    """Inspect the joint assignment, including absence in sibling branches."""
    addresses = memory.heap.instances("cup")
    keys = {(s, k) for s in addresses for k in ("location", Presence())}
    result = {}
    for patch, support in memory.snapshots(keys).items():
        local = dict(patch)
        row = []
        for subject in addresses:
            value = memory.heap.read(subject, "location", local)
            if (
                subject in memory.heap.conditional
                and local[subject, Presence()] is None
            ):
                assert value is None
            else:
                row.append(value)
        result[tuple(row)] = support.weight
    return result


def test_equal_description_can_reuse_or_introduce_then_refer_locally(engine):
    engine.interact("red cup at kitchen")
    turn = engine.interact("red cup at garden", observation_id="second")
    assert turn.execution.unresolved and turn.execution.published
    assert engine.interact(
        "red cup at garden", observation_id="second"
    ).execution.duplicate
    assert locations(engine.memory) == {("garden",): 0.5, ("kitchen", "garden"): 0.5}
    answer = engine.interact("red cup where?")
    assert answer.output == "unknown"
    assert {c.value: c.weight for c in answer.execution.candidates} == pytest.approx(
        {"garden": 0.75, "kitchen": 0.25}
    )
    engine.interact("that red cup at office")
    assert locations(engine.memory) == pytest.approx(
        {("office",): 0.5, ("office", "garden"): 0.25, ("kitchen", "office"): 0.25}
    )


def test_equal_prior_per_binding_with_branch_specific_counts(engine):
    for place in ("kitchen", "garden", "office"):
        engine.interact(f"cup at {place}")
    assert locations(engine.memory) == pytest.approx(
        {
            ("office",): 1 / 4,
            ("garden", "office"): 1 / 4,
            ("kitchen", "office"): 1 / 6,
            ("office", "garden"): 1 / 6,
            ("kitchen", "garden", "office"): 1 / 6,
        }
    )


def test_reference_is_a_substitution_and_reads_current_attributes(engine):
    assert engine.interact("it at office").termination == "abstained"
    assert engine.interact("cup where?").output == "unknown"
    assert not engine.memory.heap.instances("cup")
    engine.interact("cup at kitchen")
    engine.interact("it is red")
    for subject in ("this", "that", "that red cup", "red cup", "this container"):
        assert engine.interact(f"{subject} where?").output == "kitchen"
    engine.interact("ball at garden")
    engine.interact("this cup at office")
    assert engine.interact("container where?").output == "office"
    assert engine.interact("ball where?").output == "garden"
    assert engine.interact("it where?").output == "unknown"
    assert len(engine.memory.heap.instances("cup")) == 1


def test_later_evidence_changes_weights_without_erasing_either_reading(engine):
    engine.interact("cup at kitchen")
    engine.interact("cup at garden")
    subject = Reference({"cup"})
    move = Interpretation(
        None,
        (Effect("assign", subject, "location", "office"),),
        frozenset(),
        expectations=(Effect("read", subject, "location", "kitchen"),),
    )
    observe(engine.memory, Observation((move,)))
    outcomes = locations(engine.memory)
    assert len(outcomes) == 3
    assert outcomes["office", "garden"] > outcomes["kitchen", "office"] > 0
    assert outcomes["office",] > 0


def test_unknown_modifier_can_be_learned_without_merging_histories(engine):
    engine.interact("cup at kitchen")
    engine.interact("red cup at garden")
    assert locations(engine.memory) == {("garden",): 0.5, ("kitchen", "garden"): 0.5}
    first, second = engine.memory.heap.instances("cup")
    keys = {(s, k) for s in (first, second) for k in ("color", "location")}
    assert {
        (dict(p)[first, "color"], dict(p)[second, "color"], dict(p)[first, "location"])
        for p in engine.memory.snapshots(keys)
    } == {("red", None, "garden"), (None, "red", "kitchen")}


def test_qualified_reference_learns_unknown_but_respects_conflict(engine):
    engine.interact("cup at kitchen")
    engine.interact("that red cup at garden")
    assert locations(engine.memory) == {("garden",): 1}
    assert engine.interact("red cup where?").output == "garden"
    engine.interact("that blue cup at office")
    assert locations(engine.memory) == {("garden",): 1}


def test_unanswered_referent_is_not_eliminated(engine):
    engine.interact("cup at kitchen")
    engine.interact("ball is red")
    result = engine.interact("it where?")
    assert result.output == "unknown"
    assert {c.value: c.weight for c in result.execution.candidates} == pytest.approx(
        {"kitchen": 0.5, None: 0.5}
    )
