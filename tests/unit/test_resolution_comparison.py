import numpy as np
from slang_core.semantic import SemanticVector
from slang_core.semantic._optimization._comparison_cache import _ComparisonCache


def test_profile_comparison_retains_nonshared_axes_and_skips_empty_levels() -> None:
    # The fine profiles share one of three axes. Their broad profiles coincide.
    profiles = {
        "a": (SemanticVector({"kind": 1, "a": 1}), SemanticVector({"root": 1})),
        "b": (SemanticVector({"kind": 1, "b": 1}), SemanticVector({"root": 1})),
        "opposed": (SemanticVector({"kind": 0}), SemanticVector({"root": 1})),
    }
    weights = {"kind": 1.0, "a": 1.0, "b": 1.0, "root": 0.5}
    cache = _ComparisonCache(profiles, weights, capacity=2)
    scores, details = cache.compare(("a", "a"), ("b", "opposed", "a"))
    # An empty fine profile adds no evidence to the broad comparison.
    expected = [(1 / 2 + 0.5) / 2, 0.5, (1 + 0.5) / 2]
    np.testing.assert_allclose(scores * details, [expected, expected])
    assert len(cache._cache) == 2
    # Reverse the order and mix hits with misses after eviction.
    reverse, info = cache.compare(("b", "opposed", "a"), ("a",))
    np.testing.assert_allclose((reverse * info)[:, 0], expected)


def test_short_profile_does_not_truncate_other_comparisons_in_the_batch() -> None:
    shared = SemanticVector({"broad": 1})
    profiles = {
        "short": (SemanticVector({"x": 1}),),
        "long": (SemanticVector({"x": 1}), shared),
        "query": (SemanticVector({"y": 1}), shared),
    }
    cache = _ComparisonCache(profiles, {"x": 1, "y": 1, "broad": 0.4})
    scores, details = cache.compare(("short", "long"), ("query",))
    np.testing.assert_allclose((scores * details)[:, 0], [0, 0.4])
