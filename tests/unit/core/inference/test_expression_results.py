import pytest
from slang_core.models.common import UNION
from slang_core.models.relational import BoundOperation
from slang_core.models.semantic import Composition
from slang_language import Engine, load_knowledge


@pytest.fixture(scope="module")
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


RED = Composition(frozenset({"cup"})).modified("color_value", "red")


def test_predicate_application_consumes_a_modifier_without_rewriting_the_subject(
    engine, declared
):
    (expression,) = declared(engine.interpret("red cup"))
    assert expression.expression == RED and not expression.operations
    (statement,) = declared(engine.interpret("cup is red"))
    assert statement.expression is None
    assert statement.operations == (BoundOperation(UNION, "cup", "color_value", "red"),)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("red cup at kitchen", BoundOperation("input", RED, "location", "kitchen")),
        ("red cup where?", BoundOperation("read", RED, "location")),
        ("red cup is blue", BoundOperation(UNION, RED, "color_value", "blue")),
        (
            "the red cup moved to garden",
            BoundOperation("input", RED, "location", "garden"),
        ),
    ],
)
def test_only_value_returning_scopes_can_be_modified(engine, text, expected, declared):
    viable = [r for r in declared(engine.interpret(text)) if r.viable]
    assert viable and all(r.operations == (expected,) for r in viable)


def test_attribute_values_do_not_become_labels_of_the_subject(engine, declared):
    for phrase in ("red cup", "not red cup"):
        (reading,) = declared(engine.interpret(phrase))
        assert reading.expression.labels == {"cup"}
        assert reading.expression.parent_links(
            engine.knowledge.concepts
        ).coordinates == {"cup": 1}


def test_projected_levels_are_shared_without_conflating_equal_vector_names(
    engine, monkeypatch
):
    from slang_core.models.semantic import TurnProjections

    space = engine.knowledge.space
    blue = Composition(frozenset({"cup"})).modified("color_value", "blue")
    expected = space.abstraction_levels(RED.parent_links(space.concepts))
    assert expected[0].coordinates == {"cup": 1}
    assert "cup" not in expected[1].coordinates
    assert expected[1] == space.concepts["cup"].parent_links
    calls = []
    project = space._project_once

    def counted(vector, *, retain_terminal):
        calls.append(vector)
        return project(vector, retain_terminal=retain_terminal)

    monkeypatch.setattr(space, "_project_once", counted)
    turn = TurnProjections(space)
    assert RED != blue
    for term in (RED, blue):
        for axis in ("color_value", "mobility", "physical_object", "absent"):
            assert turn.observations(term, axis) == tuple(
                (depth, v.coordinates[axis])
                for depth, v in enumerate(expected)
                if axis in v.coordinates
            )
    assert calls == list(expected)


def test_compound_branch_comparison_uses_evaluated_meaning(engine):
    from slang_core.models.semantic import TurnProjections, match_terms

    space = engine.knowledge.space
    turn = TurnProjections(space)
    assert match_terms(turn, "cup", "red", "color_value") is None
    assert match_terms(turn, RED, "red", "color_value").score == 1


def test_property_edits_affect_only_relevant_comparisons(engine, declared):
    from slang_core.models.semantic import Comparison, TurnProjections

    projections = TurnProjections(engine.knowledge.space)
    blue = Composition({"cup"}).modified("color_value", "blue")
    (negative,) = declared(engine.interpret("not red cup"))
    for target, expected in ((RED, 1), (blue, 0.08), (negative.expression, 0.08**2)):
        fit = Comparison.compare(projections, "red_property", target, "color_value")
        assert fit.affinity == pytest.approx(expected)
    for term in ("cup", RED, blue, negative.expression):
        (score,) = Comparison.connection(projections, "at", term, (("spatial", 1),))
        assert score.affinity > 0
        if term == "cup":
            base = score.affinity
        else:
            assert score.affinity == base


def test_new_definitions_do_not_restart_retained_semantic_work(monkeypatch):
    from slang_core.inference import SemanticEvaluator
    from slang_core.inference import _semantic_evaluator as module
    from slang_core.models.relational import Shape
    from slang_core.models.relational._formation import Formation, Occurrence
    from slang_core.models.semantic import Concept, SemanticSpace

    first, second = Concept("first"), Concept("second")
    initial = SemanticSpace((first,))
    extended = SemanticSpace((first, second))
    shape = Shape("atom")
    a = Formation(Occurrence(0, first, shape), (), shape)
    b = Formation(Occurrence(1, second, shape), (), shape)
    visited = []
    original = module.iter_interpretations

    def record(items, projections):
        visited.append(projections.space)
        yield from original(items, projections)

    monkeypatch.setattr(module, "iter_interpretations", record)
    evaluator = SemanticEvaluator(initial)
    stream = evaluator.evaluate(a)
    evaluator.update_space(extended)
    (old,) = stream
    assert old.expression == Composition({"first"})
    assert next(evaluator.evaluate(a)) is old
    assert next(evaluator.evaluate(b)).expression == Composition({"second"})
    assert visited == [initial, extended]
