import pytest
from slang_core.inference import Effect, Interpretation, Observation, observe
from slang_core.memory import BranchList, ConceptHeap, Memory, Presence, new_memory
from slang_core.semantic import Composition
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
    addresses = ("cup", *memory.heap.instances("cup"))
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
        result[tuple(row)] = result.get(tuple(row), 0) + support.weight
    return result


def test_equal_description_can_reuse_or_introduce_then_refer_locally(engine):
    engine.interact("red cup at kitchen")
    turn = engine.interact("red cup at garden", observation_id="second")
    assert turn.execution.unresolved and turn.execution.published
    assert engine.interact(
        "red cup at garden", observation_id="second"
    ).execution.duplicate
    assert set(locations(engine.memory)) == {
        ("garden",),
        ("kitchen", "garden"),
        ("garden", "kitchen"),
    }
    answer = engine.interact("red cup where?")
    assert answer.output == "unknown"
    assert {c.value for c in answer.execution.candidates} == {"garden", "kitchen"}
    engine.interact("that red cup at office")
    assert all("office" in row for row in locations(engine.memory))


def test_general_and_derived_bindings_have_equal_initial_support(engine):
    engine.interact("cup at kitchen")
    (derived,) = engine.memory.heap.instances("cup")
    keys = {(s, "location") for s in ("cup", derived)}
    assert {
        tuple(dict(p)[s, "location"] for s in ("cup", derived)): w.weight
        for p, w in engine.memory.snapshots(keys).items()
    } == pytest.approx({("kitchen", None): 0.5, (None, "kitchen"): 0.5})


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
    assert "office" in {
        c.value for c in engine.interact("container where?").execution.candidates
    }
    assert "garden" in {
        c.value for c in engine.interact("ball where?").execution.candidates
    }
    assert engine.interact("it where?").output == "unknown"
    assert len(engine.memory.heap.instances("cup")) == 1


def test_later_evidence_changes_weights_without_erasing_either_reading(engine):
    engine.interact("cup at kitchen")
    engine.interact("cup at garden")
    subject = Composition({"cup"}, key=0)
    move = Interpretation(
        None,
        (Effect("assign", subject, "location", "office"),),
        frozenset(),
        expectations=(Effect("read", subject, "location", "kitchen"),),
    )
    observe(engine.memory, Observation((move,)))
    outcomes = locations(engine.memory)
    assert sum(outcomes.values()) == pytest.approx(1)
    assert outcomes["office", "garden"] > outcomes["kitchen", "office"] > 0
    assert outcomes["office",] > 0


def test_unknown_modifier_can_be_learned_without_merging_histories(engine):
    engine.interact("cup at kitchen")
    engine.interact("red cup at garden")
    keys = {
        (s, k)
        for s in ("cup", *engine.memory.heap.instances("cup"))
        for k in ("color", "location")
    }
    rows = set()
    for patch in engine.memory.snapshots(keys):
        row = dict(patch)
        rows.add(
            tuple(
                sorted(
                    (v, row[s, "color"])
                    for (s, k), v in row.items()
                    if k == "location" and v
                )
            )
        )
    assert rows == {(("garden", "red"),), (("garden", "red"), ("kitchen", None))}


def test_qualified_reference_can_apply_despite_different_attributes(engine):
    engine.interact("cup at kitchen")
    engine.interact("that red cup at garden")
    assert locations(engine.memory) == {("garden",): 1}
    assert engine.interact("red cup where?").output == "garden"
    engine.interact("that blue cup at office")
    assert locations(engine.memory) == {("office",): 1}


def test_unanswered_referent_is_not_eliminated(engine):
    engine.interact("cup at kitchen")
    engine.interact("ball is red")
    result = engine.interact("it where?")
    assert result.output == "unknown"
    assert {c.value for c in result.execution.candidates} == {"kitchen", None}
