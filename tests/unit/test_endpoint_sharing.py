from slang.inference._endpoints import _EndpointIndex
from slang.semantic import SemanticFit, SemanticVector
from slang.temporal import TemporalElement, TemporalLink, TemporalSequence


def test_equal_projections_share_only_the_fit_at_that_depth():
    left = SemanticVector({"x": 1})
    right = SemanticVector({"y": 1})
    zero = SemanticVector({"x": 1, "y": 0})
    projections = {"a": (left, left), "b": (right, left), "c": (zero, zero)}
    patterns = tuple(
        TemporalSequence(
            str(depth),
            depth,
            (TemporalElement(left), TemporalElement(zero)),
            (TemporalLink(1),),
        )
        for depth in (0, 1)
    )
    weights = {"x": 0.3, "y": 0.5}
    index = _EndpointIndex(patterns, projections, ("a", "c"), weights)
    for pattern in patterns:
        for i, node in enumerate(pattern.elements):
            endpoint = index._endpoints[pattern.id, i]
            for key, levels in projections.items():
                expected = SemanticFit.compare(
                    levels[pattern.depth], node.vector, weights
                )
                if expected.coverage:
                    assert endpoint.fits[key] == expected
                else:
                    assert key not in endpoint.fits
            assert "b" not in endpoint.outputs
    shared = index._endpoints["1", 1].fits
    assert shared["a"] is shared["b"]
    assert shared["a"] != shared["c"]
