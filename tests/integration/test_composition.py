from slang_language import Engine, load_knowledge


def test_recursive_projection_preserves_both_input_structures():
    knowledge = load_knowledge("examples/composition/knowledge.json")
    engine = Engine(knowledge)
    space = knowledge.space
    (tree,) = engine.compose("red cup common blue cup")
    assert tree.meaning(space).coordinates.keys() == {"cup", "container", "color"}
    left, right = tree.arguments
    assert left.meaning(space).coordinates == {"red": 1, "cup": 1}
    assert right.meaning(space).coordinates == {"blue": 1, "cup": 1}
    (contrast,) = engine.compose("red cup contrast blue cup")
    assert contrast.meaning(space).coordinates["red"] == 1
    for nested in engine.compose("cup common box common cup"):
        assert nested.meaning(space).coordinates.keys() == {"container"}
    assert engine.memory.turn == 0
