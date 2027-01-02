from pathlib import Path

import pytest
from slang_language import Engine, load_knowledge
from slang_language.implementations.parsing._chart import SlotChart


@pytest.fixture(scope="module")
def world():
    return load_knowledge(
        Path(__file__).resolve().parents[2] / "datasets/spatial-world"
    )


def _tree(item):
    return (item.source.concept.id, *(_tree(a) if a else None for a in item.arguments))


def _complete(world, text, declared):
    return {
        _tree(item) for item in declared(Engine(world).compose(text)) if item.complete
    }


def test_contiguous_scope_keeps_two_distinct_readings(world, declared):
    assert _complete(world, "red cup at kitchen", declared) == {
        ("at", ("red_property", ("cup",)), ("kitchen",)),
        ("red_property", ("at", ("cup",), ("kitchen",))),
    }
    assert not _complete(world, "red cup at", declared)


def test_shared_target_and_unmodified_noun(world, declared):
    for color in ("red", "blue"):
        (item,) = declared(Engine(world).compose(f"cup is {color}"))
        assert item.head.concept is world.concepts["cup"]
        assert item.arguments[1].arguments[0] is item.arguments[0]
    assert world.bindings["cup"].slot_count == 0
    assert _complete(world, "fish belongs in pond", declared) == {
        ("belong", ("fish",), ("in", ("fish",), ("pond",)))
    }


@pytest.mark.parametrize("phrase", ["from garden to kitchen", "to kitchen from garden"])
def test_unspoken_route_preserves_roles_in_either_order(world, phrase, declared):
    route = ("route", ("from", ("garden",)), ("to", ("kitchen",)))
    if phrase.startswith("to"):
        route = ("route", route[2], route[1])
    assert _complete(world, f"the red cup moved {phrase}", declared) == {
        ("move", ("the", ("red_property", ("cup",))), route)
    }
    assert _complete(world, f"dog moves cup {phrase}", declared) == {
        ("move", ("dog",), ("cup",), route)
    }


@pytest.mark.parametrize(
    "text",
    [
        "",
        "cup move to",
        "move from garden to kitchen",
        "dog go cup to garden",
        "cup move to kitchen dog",
        "cup nonsense move",
    ],
)
def test_missing_or_incompatible_arguments_do_not_complete(world, text, declared):
    assert not _complete(world, text, declared)


def test_incremental_extension_preserves_alternatives_and_snapshots(world):
    chart = SlotChart(world)
    chart.add("cup")
    assert {
        (x.source.concept.id, x.shape.id, x.complete) for x in chart.add("move")
    } == {
        ("move", "intransitive", True),
        ("move", "transitive", False),
    }
    chart.add("from")
    (prefix,) = chart.add("garden")
    assert prefix.complete and list(prefix.vacancies) == [(1, 1)]
    (pending,) = chart.add("to")
    assert not pending.complete and list(pending.vacancies) == [(1, 1, 0)]
    (full,) = chart.add("kitchen")
    assert full.complete and not list(full.vacancies)
    assert list(prefix.vacancies) == [(1, 1)]


def test_lexical_senses_share_shapes_independently_of_meaning(world):
    senses = {s.concept_id for s in world.lexicon.lookup("key")}
    assert {world.bindings[k].slot_count for k in senses} == {0, 1}
    adjective = world.bindings["red_property"]
    assert adjective is world.bindings["blue_property"]
    assert adjective is world.bindings["key_importance_property"]
    assert adjective.parent.id == "modifier"
    assert adjective.slots[0].effect is adjective.operations[0]
    assert adjective.slot_count == 1


def test_chart_index_matches_exhaustive_slot_binding(world, monkeypatch):
    from slang_language.implementations.parsing._chart import _Cell

    def exhaustive(self, other, side):
        for item in self.items:
            for i, _ in item.openings(side):
                for child in other.items:
                    if result := item.bind(i, child, shapes=self.shapes):
                        yield result, item, child
            for path in item.vacancies:
                if len(path) < 2:
                    continue
                parent = item
                for index in path:
                    slot = parent.shape.slots[index]
                    if (
                        not slot.share_target
                        or slot.relation not in (side, "either")
                        or parent.arguments[parent.shape.result]
                    ):
                        break
                    parent = parent.arguments[index]
                else:
                    for child in other.items:
                        if result := item.bind_path(path, child, shapes=self.shapes):
                            yield result, item, child

    texts = [
        "red cup at kitchen",
        "key move",
        "bat move to bank",
        "cup move from garden to",
        "dog move cup to kitchen from garden",
        "cup is red",
        "cup is not not red",
        "not not not red",
    ]
    engine = Engine(world)
    indexed = [engine.compose(text) for text in texts]
    monkeypatch.setattr(_Cell, "join", exhaustive)
    exhaustive = [engine.compose(text) for text in texts]
    assert indexed == exhaustive
    for left, right in zip(indexed, exhaustive, strict=True):
        assert {item: item.partitions for item in left} == {
            item: item.partitions for item in right
        }


@pytest.mark.parametrize(
    "text",
    [
        "cup move to garden to kitchen",
        "cup move from garden from kitchen",
        "cup move to dog",
        "garden move to kitchen",
    ],
)
def test_grammar_leaves_semantic_constraints_to_operations(world, text, declared):
    assert _complete(world, text, declared)


def test_implicit_composition_is_independent_of_dictionary_membership(world, declared):
    from dataclasses import replace

    from slang_language.models import LexicalSense, Lexicon

    word = "path"
    with_alias = replace(
        world,
        lexicon=Lexicon({**world.lexicon.entries, word: (LexicalSense("route", 1),)}),
    )
    text = "cup move to garden"
    assert _complete(world, text, declared) == _complete(with_alias, text, declared)
    assert _complete(with_alias, text, declared)
    bindings = dict(world.bindings)
    bindings["route"] = replace(bindings["route"], implicit=False)
    assert not _complete(replace(world, bindings=bindings), text, declared)


def test_redirect_cannot_select_the_outer_subject(world):
    from dataclasses import replace

    bindings = dict(world.bindings)
    link = bindings["belong"]
    bindings["belong"] = link.with_effect(replace(link.operations[0], predicate=0))
    with pytest.raises(ValueError, match="predicate slot"):
        replace(world, bindings=bindings)


def test_repeated_equal_roles_are_still_duplicate_bindings(world, declared):
    readings = declared(Engine(world).interpret("cup move to garden to garden"))
    assert readings and all("destination" in r.conflicts for r in readings)


def test_grammar_variants_do_not_dilute_each_other(world, declared):
    for word in ("cup", "red", "orange"):
        assert {s.prior for s in world.lexicon.lookup(word)} == {1}
    forms = declared(Engine(world).compose("red"))
    assert {form.shape.id: form.source.concept.id for form in forms} == {
        "adjective": "red_property",
        "noun": "red",
    }


def test_orange_interpretations_apply_the_color_without_assuming_its_owner(
    world, declared
):
    engine = Engine(world)
    heap = engine.memory.heap
    assert heap.has_attribute("orange_fruit", "color_value")
    assert heap.read("orange_fruit", "color_value") is None
    assert not heap.has_attribute("orange_color", "color_value")
    readings = declared(engine.interpret("orange is orange"))
    targets = set()
    factors = {}
    for reading in readings:
        if not reading.viable:
            continue
        (effect,) = reading.operations
        assert (effect.attribute, effect.value) == ("color_value", "orange_color")
        targets.add(effect.target)
        from math import exp

        factors[effect.target] = exp(reading.log_prior)
    assert targets == {"orange_fruit", "orange_color"}
    # The fruit owns the required field; the color value does not. Retaining
    # the latter possibility must not give it a fully fitting weight.
    assert factors == pytest.approx({"orange_fruit": 1, "orange_color": 0.05})
