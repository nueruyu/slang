from slang_core.inference._parents import infer_parents
from slang_core.memory import ConceptHeap
from slang_core.memory._optimization._parents import cached_parent_search
from slang_core.semantic import Concept, SemanticSpace, parent_candidates


def test_parent_search_reuses_axis_sets_without_changing_results(monkeypatch):
    import slang_core.memory._optimization._parents as optimized

    space = SemanticSpace(
        [
            Concept("a"),
            Concept("b"),
            Concept("value"),
            Concept("owner", attributes={"a": set()}),
            Concept("both", {"owner"}, attributes={"b": set()}),
        ]
    )
    calls = []

    def counted(space, axes, *, exclude):
        calls.append(axes)
        return parent_candidates(space, axes, exclude=exclude)

    monkeypatch.setattr(optimized, "parent_candidates", counted)
    search = cached_parent_search(space, {"value"})
    for axes in [{"a"}, {"a", "b"}, {"a"}, {"b", "a"}]:
        assert search(axes) == parent_candidates(space, axes, exclude={"value"})
    assert calls == [frozenset({"a"}), frozenset({"a", "b"})]


def test_cached_search_preserves_separate_world_parent_alternatives():
    heap = ConceptHeap(
        {
            c.id: c
            for c in [
                Concept("a"),
                Concept("b"),
                Concept("value"),
                Concept("owner_a", attributes={"a": set()}),
                Concept("owner_b", attributes={"b": set()}),
            ]
        }
    )
    heap.introduce(["x"])
    search = cached_parent_search(heap.space, heap.introduced)
    for before in [{}, {("x", "b"): "value"}]:
        patch = {("x", "a"): "value"}
        assert list(infer_parents(heap, before, patch, search=search)) == list(
            infer_parents(heap, before, patch)
        )
    assert not heap.space.concepts["x"].attributes


def test_complete_learning_keeps_identical_worlds_and_weights(monkeypatch):
    from slang_core.memory import Memory
    from slang_core.memory._optimization import CachedMemory
    from slang_language import Engine, load_knowledge

    def run():
        engine = Engine(load_knowledge("datasets/spatial-world"))
        for text in ("unseen move to kitchen", "unseen is red"):
            engine.infer(text)
        return [
            (patch, support.log_weight) for patch, support in engine.memory.parents()
        ]

    optimized = run()
    monkeypatch.setattr(CachedMemory, "parent_search", Memory.parent_search)
    assert run() == optimized
