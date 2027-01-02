import pytest
from slang_language import Engine, load_knowledge


@pytest.fixture
def engine():
    return Engine(load_knowledge("datasets/spatial-world"))


@pytest.mark.parametrize(
    "text",
    [
        "is cup red?",
        "cup is red?! ",
        "cup where what-color?",
    ],
)
def test_unsupported_turn_cannot_supply_an_answer_or_change_state(engine, text):
    engine.interact("cup is white")
    engine.interact("cup at bank")
    state = engine.memory
    expected = engine.interact("cup what-color?").execution.candidates
    before = state.branches
    result = engine.interact(text)
    assert result.output == "unknown"
    assert not result.execution.committed
    assert state.branches == before
    assert engine.interact("cup what-color?").execution.candidates == expected


def test_unset_color_ranks_between_matching_and_unrelated_values(engine):
    def strongest_location(result):
        return max(c.weight for c in result.execution.candidates if c.value == "garden")

    engine.interact("cup at garden")
    unset = strongest_location(engine.interact("red cup where?"))
    engine.interact("cup is blue")
    unrelated = strongest_location(engine.interact("red cup where?"))
    before = engine.memory.branches
    result = engine.interact("blue cup where?")
    assert result.output == "garden"
    assert unrelated < unset < strongest_location(result)
    assert {c.value for c in result.execution.candidates} == {"garden", None}
    assert sum(c.weight for c in result.execution.candidates) == pytest.approx(1)
    assert engine.memory.branches is before


def test_confirmation_of_one_sense_preserves_consensus(engine):
    engine.interact("mouse is white")
    assert engine.interact("mouse what-color?").output == "white"
    engine.interact("computer-mouse is white")
    assert engine.interact("mouse what-color?").output == "white"


def test_multiple_attributes_do_not_collapse_to_one_known_value(engine):
    engine.interact("cup is red")
    assert engine.interact("cup where what-color?").output == "unknown"


def test_role_cannot_escape_its_operand_slot(engine, declared_engine):
    engine = declared_engine(engine.knowledge)
    from dataclasses import replace

    bindings = dict(engine.knowledge.bindings)
    move = bindings["move"]
    bindings["move"] = replace(
        move,
        declared_slots=(
            replace(move.slots[0], effect=replace(move.operations[0], operand=0)),
            replace(move.slots[1], effect=None),
        ),
    )
    changed = declared_engine(replace(engine.knowledge, bindings=bindings))
    (reading,) = changed.interpret("cup move to kitchen")
    assert reading.conflicts == {"destination"}
    assert not reading.viable
    changed.interact("cup at garden")
    changed.interact("cup move to kitchen")
    assert changed.interact("cup where?").output == "garden"


@pytest.mark.parametrize(
    ("history", "question", "expected"),
    [
        (["white mouse at garden"], "white mouse where?", "garden"),
        (["white mouse at garden"], "mouse at garden what-color?", "white"),
        (
            ["white mouse at garden", "white computer-mouse at kitchen"],
            "white mouse where?",
            "unknown",
        ),
        (["mouse is white", "mouse is not white"], "mouse what-color?", "unknown"),
        (["cup at garden", "cup is light"], "light cup where?", "garden"),
        (["red cup is not blue"], "cup what-color?", "red"),
        (["red cup is not red"], "cup what-color?", "unknown"),
        (["red cup is red"], "cup what-color?", "red"),
    ],
)
def test_conditions_and_updates_share_the_same_history(
    engine, history, question, expected
):
    for text in history:
        engine.interact(text)
    state = engine.memory
    pending = state.branches
    assert engine.interact(question).output == expected
    assert state.branches is pending


def test_unrelated_negation_preserves_candidates_and_their_support(
    engine, declared_engine
):
    engine = declared_engine(engine.knowledge)
    engine.interact("cup at bank")
    state = engine.memory

    key = ("cup", "location")
    before = {dict(p)[key]: s.weight for p, s in state.branches}
    assert set(before) == {"bank_building", "bank_riverside", "bank_institution"}
    result = engine.interact("cup is not at garden")
    assert not result.execution.committed
    for location, prior in before.items():
        paths = sorted(
            s.weight
            for p, s in state.branches
            if state.heap.read(*key, dict(p)) == location
        )
        assert paths == pytest.approx([prior * 0.05, prior * 0.95])


def test_incomplete_predicates_do_not_execute(engine):
    from dataclasses import replace

    from slang_core.relational import ResultKind

    bindings = dict(engine.knowledge.bindings)
    red = bindings["red_property"]
    bindings["red_property"] = red.with_effect(
        replace(
            red.operations[0],
            result_kind=ResultKind.STATEMENT,
            action="input",
            attribute="color_value",
            role="destination",
        ),
    )
    changed = Engine(replace(engine.knowledge, bindings=bindings))
    changed.interact("cup is white")
    for text in ("cup is not red", "cup is the"):
        before = changed.memory.branches
        result = changed.interact(text)
        assert not result.execution.published
        assert changed.memory.branches is before
    assert changed.interact("cup what-color?").output == "white"


@pytest.mark.parametrize("text", ["dog move", "dog move from garden"])
def test_missing_value_must_be_declared_to_clear_a_binding(engine, text):
    from dataclasses import replace

    engine.interact("dog at garden")
    assert engine.interact(text).output is None
    assert engine.interact("dog where?").output == "unknown"

    bindings = dict(engine.knowledge.bindings)
    movement = bindings["move"]
    bindings["move"] = replace(
        movement,
        declared_slots=(
            replace(movement.slots[0], effect=movement.operations[0]),
            replace(movement.slots[1], effect=None),
        ),
    )
    strict = Engine(replace(engine.knowledge, bindings=bindings))
    strict.interact("dog at garden")
    assert strict.interact(text).output == "unknown"
    assert strict.interact("dog where?").output == "garden"


def test_question_mark_is_language_data(engine):
    from dataclasses import replace

    custom = Engine(replace(engine.knowledge, question_marks="？"))
    query = custom.interact("cup at garden？")
    assert query.execution.proposed
    assert not query.execution.published
    assert custom.interact("cup where？").output == "unknown"
    custom.interact("cup at garden")
    assert custom.interact("cup where？").output == "garden"


def test_multiple_reads_preserve_each_value_without_rendering_a_partial_answer(engine):
    engine.interact("cup at garden")
    engine.interact("cup is blue")
    result = engine.interact("cup where what-color?")
    assert result.output == "unknown"
    assert {(c.attribute, c.value) for c in result.execution.candidates} == {
        ("location", "garden"),
        ("color_value", "blue"),
        ("location", None),
        ("color_value", None),
    }


def test_marked_statement_checks_evidence_instead_of_discarding_the_predicate(
    engine, declared_engine
):
    engine = declared_engine(engine.knowledge)
    engine.interact("cup at kitchen")
    state = engine.memory
    before = state.branches
    assert engine.interact("cup at kitchen?").execution.verification == (1.0,)
    assert engine.interact("cup at garden?").execution.verification == (0.0,)
    assert engine.interact("cup where?").output == "kitchen"
    assert state.branches is before


def test_mood_mapping_is_selected_by_the_bound_operation(engine, declared_engine):
    engine = declared_engine(engine.knowledge)
    from dataclasses import replace

    modes = dict(engine.knowledge.verification_modes)
    modes["at"] = False
    custom = declared_engine(replace(engine.knowledge, verification_modes=modes))
    assert custom.interact("cup at garden?").execution.published
    assert custom.interact("cup at kitchen").execution.verification == (0.0,)
    assert custom.interact("cup is red?").execution.verification == (0.0,)
    assert custom.interact("cup where?").output == "garden"


def test_verification_keeps_uncertain_bindings_without_committing(
    engine, declared_engine
):
    engine = declared_engine(engine.knowledge)
    engine.interact("mouse at garden")
    state = engine.memory
    before = state.branches
    result = engine.interact("computer-mouse at garden?")
    # The two memory worlds remain separate even when they produce the
    # same verification score.
    assert result.execution.verification == pytest.approx((0.5, 0.5))
    assert not result.execution.published
    assert state.branches is before


@pytest.mark.parametrize(
    ("origin", "confidence"),
    [("kitchen", 1), ("garden", 1), ("office", 1), ("kitchen", 0)],
)
def test_source_evidence_reweights_correlated_worlds_without_dropping_either(
    engine, origin, confidence, declared_engine
):
    engine = declared_engine(engine.knowledge)
    from math import exp

    from slang_core.semantic import TurnProjections, match_terms

    projections = TurnProjections(engine.knowledge.space)
    odds = confidence * (
        match_terms(projections, origin, "kitchen").contribution
        - match_terms(projections, origin, "garden").contribution
    )
    location = ("cup", "location")
    color = ("cup", "color_value")
    engine.memory.publish(
        [{location: "kitchen", color: "red"}, {location: "garden", color: "blue"}]
    )
    engine.infer(f"cup move from {origin} to school", confidence=confidence)
    (new,) = engine.memory.heap.instances("cup")
    worlds = engine.memory.weighted_snapshots({location, color, (new, "location")})
    weights = {}
    for patch, support in worlds:
        local = dict(patch)
        if local[location] == "school":
            weights[local[color]] = support.weight
        else:
            assert local[new, "location"] == "school"
            assert local[location] == {"red": "kitchen", "blue": "garden"}[local[color]]
    # Source evidence applies to the worlds that moved the remembered cup.
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}
    assert weights == pytest.approx(
        {"red": exp(odds) / (1 + exp(odds)), "blue": 1 / (1 + exp(odds))}
    )


def test_destination_alone_does_not_witness_a_transition(engine, declared_engine):
    engine = declared_engine(engine.knowledge)
    engine.infer("cup at kitchen")
    check = engine.infer("cup move from garden to kitchen?")
    assert check.execution.verification == (0.0,)
    assert engine.infer("cup at kitchen?").execution.verification == (1.0,)
    assert engine.memory.heap.read("cup", "location") == "kitchen"


@pytest.mark.parametrize(
    "history",
    [
        ["mouse is white", "computer-mouse is not red"],
        ["computer-mouse is white", "mouse is not red"],
    ],
)
def test_ambiguous_mouse_color_keeps_known_and_unanswered_candidates(engine, history):
    for text in history:
        engine.interact(text)
    before = engine.memory.branches
    result = engine.interact("mouse what-color?")
    candidates = result.execution.candidates
    assert {c.value for c in candidates} == {"white", None}
    assert all(c.weight > 0 for c in candidates)
    assert sum(c.weight for c in candidates) == pytest.approx(1)
    assert engine.memory.branches is before


def test_unspecified_modifier_keeps_the_known_location_as_a_candidate(engine):
    # Light is not an observed property; the desired reading is a challenge target.
    engine.interact("cup at garden")
    before = engine.memory.branches
    result = engine.interact("light cup where?")
    assert {c.value for c in result.execution.candidates} == {"garden", None}
    assert all(c.weight > 0 for c in result.execution.candidates)
    assert engine.memory.branches is before
