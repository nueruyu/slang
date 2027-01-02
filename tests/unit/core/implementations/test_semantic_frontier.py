from math import log

from slang_core.implementations.search._semantic_search import SemanticSearch
from slang_core.models.relational import Shape
from slang_core.models.relational._formation import Formation, Occurrence
from slang_core.models.semantic import Concept


class Meanings:
    def priority(self, node):
        return log(node.source.prior)


def node(name, weight):
    shape = Shape("atom")
    return Formation(Occurrence(name, Concept(name), shape, prior=weight), (), shape)


def test_independent_continuations_compete_before_one_is_exhausted():
    first, later, other = node("first", 1), node("later", 0.4), node("other", 0.9)
    search = SemanticSearch(Meanings())
    readings = search.explore((iter((first, later)), iter((other,))))
    assert next(readings) == first
    assert other in search.retained
    assert list(readings) == [other, later]


def test_duplicate_routes_do_not_duplicate_or_discard_meanings():
    a, b = node("a", 0.7), node("b", 0.5)
    search = SemanticSearch(Meanings())
    assert list(search.explore((iter((a, b)), iter((a, b))))) == [a, b]
    assert set(search.retained) == {a, b}


def test_unselected_reading_can_lead_after_the_next_observation():
    first, alternative = node("first", 1), node("alternative", 0.8)

    class Context:
        weights = {first: 1, alternative: 0.8}

        def priority(self, formation):
            return log(self.weights[formation])

    meanings = Context()
    before = SemanticSearch(meanings)
    offered = before.explore((iter((first,)), iter((alternative,))))
    assert next(offered) == first
    meanings.weights[first] = 0.4
    after = SemanticSearch(meanings)
    assert list(after.explore(iter((n,)) for n in before.retained)) == [
        alternative,
        first,
    ]


def test_first_reading_does_not_expand_all_independent_combinations():
    from slang_core.models.possibility import RelationalChoices
    from slang_core.models.relational import Slot

    width = 20
    atom = Shape("atom")
    shape = Shape("group", declared_slots=(Slot("after", "atom"),) * width)
    children = tuple(
        RelationalChoices(
            frozenset((node(f"a{i}", 1), node(f"b{i}", 0.8))),
            atom,
            atom,
            frozenset({i}),
        )
        for i in range(width)
    )
    root = Formation(Occurrence("group", Concept("group"), shape), children, shape)
    search = SemanticSearch(Meanings())
    first = next(search.explore((iter((root,)),)))
    assert len(first.arguments) == width
    # Two leaf readings per operand, then one combined reading; not 2**width.
    assert search.combinations == 2 * width + 1
