from itertools import permutations

import pytest
from slang_core.inference._references import remembered_fit
from slang_core.memory import ConceptHeap
from slang_core.semantic import Composition, Concept, TurnProjections, match_terms
from slang_core.semantic._assignment import best_pairs


@pytest.mark.parametrize(
    "scores",
    [
        [[9, 8], [8, 0]],
        [[1, 2, 3], [2, 4, 6]],
        [[-1, -2], [-3, -4], [-5, -6]],
    ],
)
def test_assignment_reaches_exhaustive_optimum(scores):
    pairs = best_pairs(scores)
    rows, cols = len(scores), len(scores[0])
    count = min(rows, cols)
    assert len({i for i, _ in pairs}) == len({j for _, j in pairs}) == count
    assert sum(scores[i][j] for i, j in pairs) == max(
        sum(scores[i][j] for i, j in zip(xs, ys, strict=True))
        for xs in permutations(range(rows), count)
        for ys in permutations(range(cols), count)
    )


def test_named_and_remembered_endpoints_have_the_same_evidence_per_world():
    concepts = [
        Concept("root"),
        Concept("endpoint"),
        Concept("color"),
        Concept("red", {"color"}, scales={"color": 0.5}),
        Concept("blue", {"color"}, scales={"color": 0.5}),
        Concept("cup", {"root"}, scales={"root": 0.125}),
        Concept("red_cup", {"cup"}, attributes={"color": {"red"}}),
        Concept("blue_cup", {"cup"}, attributes={"color": {"blue"}}),
        Concept("distance", {"root"}, scales={"root": 0.5}),
        Concept("pair", {"distance"}, attributes={"endpoint": {"red_cup", "blue_cup"}}),
    ]
    heap = ConceptHeap({x.id: x for x in concepts})
    p = TurnProjections(heap.space)
    with heap.temporary():
        a, b, d = (
            heap.create(Composition({key})) for key in ("cup", "cup", "distance")
        )
        heap.commit(
            {
                (a, "color"): "blue",
                (b, "color"): "red",
                (d, "endpoint"): frozenset({a, b}),
            }
        )

        def fit(local):
            return remembered_fit(p, heap, "pair", d, local).contribution

        assert fit({}) == match_terms(p, "pair", "pair").contribution == 1
        assert fit({(b, "color"): "blue"}) < 1
        assert fit({(d, "endpoint"): a}) == pytest.approx((5 / 9) ** 2)
        assert fit({(a, "endpoint"): d}) == 1
        assert fit({}) == 1
