"""Independent behavioral contracts for the opt-in prefix feedback experiment."""

from collections import Counter
from dataclasses import replace
from math import exp

import pytest
from evals.feedback_search import FeedbackEngine, FeedbackSession
from slang_core.inference import EvaluationBudget
from slang_core.semantic import Composition
from slang_language import Engine, load_knowledge
from slang_language.language import Lexicon


def make_engine(attribute="weight", reverse=False):
    knowledge = load_knowledge("datasets/spatial-world")
    if reverse:
        knowledge = replace(
            knowledge,
            lexicon=Lexicon(
                {
                    word: tuple(reversed(senses))
                    for word, senses in knowledge.lexicon.entries.items()
                }
            ),
        )
    engine = Engine(knowledge)
    value = "light_weight" if attribute == "weight" else "light_brightness"
    engine.memory.publish([{("cup", "location"): "kitchen", ("cup", attribute): value}])
    return engine


@pytest.mark.parametrize("attribute", ["weight", "brightness"])
@pytest.mark.parametrize("reverse", [False, True])
def test_formed_meaning_changes_work_order_before_the_question(attribute, reverse):
    engine = make_engine(attribute, reverse)
    session = FeedbackSession(engine)
    session.add("light")
    session.run(seconds=0.1)
    assert "cup" not in session.words
    session.add("cup")
    session.run(seconds=0.2)
    matching = [
        r for r in session.snapshot() if r.subject == "cup" and r.term is not None
    ]
    assert matching
    top = max(matching, key=lambda r: r.log_weight)
    assert top.term.labels == {"cup"}
    assert attribute in top.term.attributes
    assert exp(top.selection_log_weight) == pytest.approx(0.95)


def test_each_modifier_uses_the_formed_operand_without_counting_lookup_again():
    engine = make_engine("brightness", reverse=False)
    session = FeedbackSession(engine)
    before = engine.memory.heap.facts()
    for word in ["light"] * 8:
        session.add(word)
    session.add("cup")
    session.run(seconds=0.5)
    matches = [
        r for r in session.snapshot() if r.subject == "cup" and r.term is not None
    ]
    top = max(matches, key=lambda r: r.log_weight)
    assert top.term.attributes["brightness"] == {"light_brightness": 1}
    assert top.relation_log_weight == 0
    assert exp(top.selection_log_weight) == pytest.approx(0.95)
    assert exp(top.log_weight) == pytest.approx(0.95)
    assert engine.memory.heap.facts() == before
    assert top.formation.extent == frozenset(range(9))


def test_a_following_operator_retains_the_completed_operand_meaning():
    session = FeedbackSession(make_engine())
    for word in ("red", "cup"):
        session.add(word)
        session.run(seconds=0.1)
    previous = set(session.meanings.results)
    session.add("is")
    session.run(seconds=0.2)
    assert previous <= set(session.meanings.results)
    assert any(
        r.pending
        and r.term is not None
        and r.term.labels == {"cup"}
        and "color_value" in r.term.attributes
        for r in session.snapshot()
    )


def test_a_modifier_sequence_remains_one_pending_hypothesis_without_a_noun():
    session = FeedbackSession(make_engine())
    for length in range(1, 9):
        session.add("light")
        for _ in range(8):
            if session.complete:
                break
            session.step()
        rows = session.snapshot()
        top = rows[0]
        assert top.pending
        assert top.term is None
        assert top.formation.extent == frozenset(range(length))
        assert top.relation_log_weight == 0
        assert top.selection_log_weight == 0
    session.add("cup")
    for _ in range(8):
        if session.complete:
            break
        session.step()
    rows = session.snapshot()
    top = max(
        (r for r in rows if r.term is not None and r.term.labels == {"cup"}),
        key=lambda r: r.log_weight,
    )
    assert top.log_weight == pytest.approx(rows[0].log_weight)
    assert not top.pending
    assert top.term.labels == {"cup"}
    assert top.term.attributes["weight"] == {"light_weight": 1}
    assert exp(top.selection_log_weight) == pytest.approx(0.95)


def test_later_source_revises_the_subject_before_the_destination_arrives():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    with engine.memory.heap.temporary():
        a = engine.memory.heap.create(Composition({"cup"}))
        b = engine.memory.heap.create(Composition({"cup"}))
        engine.memory.publish(
            [
                {
                    (a, "weight"): "light_weight",
                    (a, "location"): "kitchen",
                    (b, "brightness"): "light_brightness",
                    (b, "location"): "garden",
                }
            ]
        )
    before = engine.memory.heap.facts(), tuple(engine.memory.parents())
    session = FeedbackSession(engine)
    for word in "light cup move from garden to office".split():
        session.add(word)
        for _ in range(8):
            if session.complete:
                break
            session.step()
        rows = session.snapshot()
        if word in {"garden", "to", "office"}:
            top = rows[0]
            assert top.subject == b
            assert top.formation.source.concept.id == "move"
            assert top.term.attributes["brightness"] == {"light_brightness": 1}
            assert any(e.value == "garden" for e in top.expectations)
            assert exp(top.selection_log_weight) == pytest.approx(0.95)
            if word == "office":
                assert not top.pending
                assert any(op.value == "office" for op in top.operations)
    assert (engine.memory.heap.facts(), tuple(engine.memory.parents())) == before


def test_prefix_scores_keep_incompatible_memory_worlds_separate():
    engine = Engine(load_knowledge("datasets/spatial-world"))
    engine.memory.publish(
        [
            {("cup", "weight"): "light_weight", ("cup", "location"): "kitchen"},
            {("cup", "brightness"): "light_brightness", ("cup", "location"): "garden"},
        ]
    )
    before = tuple(engine.memory.parents())
    session = FeedbackSession(engine)
    for word in ("light", "cup"):
        session.add(word)
        for _ in range(10):
            if session.complete:
                break
            session.step()
    seen = set()
    for row in session.snapshot():
        if row.subject != "cup" or row.term is None:
            continue
        world = dict(row.world)
        remembered = "weight" if ("cup", "weight") in world else "brightness"
        if remembered in row.term.attributes:
            assert exp(row.selection_log_weight) == pytest.approx(0.95)
            seen.add(remembered)
        else:
            assert exp(row.selection_log_weight) < 0.95
        assert not {("cup", "weight"), ("cup", "brightness")} <= world.keys()
    assert seen == {"weight", "brightness"}
    assert tuple(engine.memory.parents()) == before


@pytest.mark.parametrize(
    "text",
    [
        "cup where?",
        "light cup where?",
        "red cup is light",
        "unseen move to kitchen",
        "cup is not red",
    ],
)
def test_feedback_order_keeps_final_meanings_and_raw_factors(text):
    outputs = []
    for cls in (Engine, FeedbackEngine):
        engine = cls(load_knowledge("datasets/spatial-world"))
        engine.memory.publish(
            [{("cup", "location"): "kitchen", ("cup", "weight"): "light_weight"}]
        )
        task = engine.evaluate(text)
        try:
            result = task.run(EvaluationBudget(total_seconds=4), limit=0)
            assert result.meaning_complete
            outputs.append(
                Counter(
                    (
                        r.formation,
                        r.operations,
                        r.expression,
                        r.conflicts,
                        r.comparisons,
                        r.expectations,
                        r.log_prior,
                        r.inferred_attributes,
                    )
                    for r in result.readings
                )
            )
        finally:
            task.close()
    assert outputs[0] == outputs[1]
