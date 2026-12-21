from slang_core.scoring import meaning_affinity
from slang_language import Engine, load_knowledge


def test_recursive_projection_keeps_attribute_arithmetic_at_each_depth():
    knowledge = load_knowledge("examples/composition/knowledge.json")
    engine = Engine(knowledge)
    space = knowledge.space
    (tree,) = engine.compose("red cup common blue cup")
    common = tree.meaning(space)
    assert common.at(0).coordinates == {"cup": 1}
    assert common.at(1).coordinates == {"container": 1}
    assert not common.at(0, "attribute", "color").coordinates
    assert common.at(1, "attribute", "color").coordinates == {"color": 1}
    (contrast,) = engine.compose("red cup contrast blue cup")
    difference = contrast.meaning(space)
    assert not difference.at(0).coordinates
    assert difference.at(0, "attribute", "color").coordinates == {"red": 1, "blue": 1}
    assert len(difference.levels) == 1
    left, right = (child.meaning(space) for child in tree.arguments)
    assert left.combine(common, "subtract").at(0, "attribute", "color").coordinates == {
        "red": 1
    }
    assert right.combine(common, "subtract").at(
        0, "attribute", "color"
    ).coordinates == {"blue": 1}
    nested = engine.compose("cup common box common cup")
    assert nested
    for formation in nested:
        assert formation.meaning(space).at(1).coordinates == {"container": 1}
    assert engine.memory.turn == 0


def test_assignment_direction_and_modifier_survive_projection():
    world = load_knowledge("datasets/spatial-world")
    engine = Engine(world)

    def project(text):
        (reading,) = [r for r in engine.interpret(text) if r.viable]
        return reading.formation.meaning(world.space)

    forward = project("cup at kitchen")
    reverse = project("kitchen at cup")
    role = ("role",)
    assert forward.at(0, *role, "target").coordinates == {"cup": 1}
    assert reverse.at(0, *role, "value").coordinates == {"cup": 1}
    assert forward.at(0, *role, "value").coordinates == {"kitchen": 1}
    assert forward != reverse
    assert meaning_affinity(world.space, forward, forward) == 1
    assert meaning_affinity(world.space, forward, reverse) < 1
    red = project("red cup at kitchen")
    assert red.at(0, *role, "target", "attribute", "color_value").coordinates == {
        "red": 1
    }
    assert engine.memory.turn == 0


def test_operations_with_identical_writes_retain_their_distinct_meanings():
    world = load_knowledge("datasets/spatial-world")
    engine = Engine(world)
    position, move = (
        next(r for r in engine.interpret(text) if r.viable)
        for text in ("cup at kitchen", "cup move to kitchen")
    )
    from dataclasses import replace

    (at,) = position.effects
    (moved,) = move.effects
    # The destination occurs at a different input position.
    assert at == replace(moved, value=replace(moved.value, key=at.value.key))
    assert position.meaning.at(0).coordinates == {"at": 1}
    assert move.meaning.at(0).coordinates == {"move": 1}
    assert meaning_affinity(world.space, position.meaning, move.meaning) < 1


def test_roles_align_across_slot_permutations():
    world = load_knowledge("datasets/spatial-world")
    engine = Engine(world)

    def meaning(text):
        return next(r.meaning for r in engine.interpret(text) if r.viable)

    original = meaning("cup move to garden from kitchen")
    assert original == meaning("cup move from kitchen to garden")
    assert original != meaning("cup move from garden to kitchen")


def test_rebinding_the_same_subject_preserves_predicates_and_their_sign():
    from slang_core.inference._projection import substitute
    from slang_core.semantic import Meaning

    world = load_knowledge("datasets/spatial-world")
    engine = Engine(world)
    for text in ("cup is red", "cup is not red", "cup is not at kitchen"):
        reading = next(r for r in engine.interpret(text) if r.viable)
        subject = reading.effects[0].target
        bound = substitute(
            world.space, reading, {subject: Meaning.from_term(world.space, "cup")}
        )
        assert bound == reading.meaning, text


def test_modified_subject_does_not_replace_the_predicate():
    from slang_core.inference._projection import substitute
    from slang_core.semantic import Meaning

    world = load_knowledge("datasets/spatial-world")
    engine = Engine(world)
    (reading,) = (r for r in engine.interpret("red cup is not blue") if r.viable)
    assert reading.meaning.at(0, "role", "predicate").coordinates == {"blue": -1}
    subject = reading.effects[0].target
    bound = substitute(
        world.space, reading, {subject: Meaning.from_term(world.space, "chair")}
    )
    assert bound.at(0, "role", "predicate").coordinates == {"blue": -1}
    assert bound.at(0, "role", "target").coordinates == {"chair": 1}
