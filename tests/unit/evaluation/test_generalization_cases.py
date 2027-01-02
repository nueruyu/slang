from evals.evaluation import load_cases
from evals.spatial_cases import (
    extend_vocabulary,
    generate_cases,
    held_out_cases,
    scale_cases,
)
from slang_language import load_knowledge
from slang_language.implementations.parsing._tokenization import tokenize


def test_extension_preserves_the_original_model(minimal_world_directory) -> None:
    base = load_knowledge(minimal_world_directory / "knowledge.json")
    extended = extend_vocabulary(base, unused_per_kind=24)

    assert all(extended.bindings[key] == value for key, value in base.bindings.items())
    assert all(
        extended.concepts[key] == concept for key, concept in base.concepts.items()
    )
    assert all(
        extended.lexicon.lookup(word) == senses
        for word, senses in base.lexicon.entries.items()
    )
    assert len(extended.lexicon.entries) == len(base.lexicon.entries) + 8 + 48

    for word, exemplar in (("ring", "ball"), ("c", "a")):
        vector = extended.concepts[word].parent_links
        original = base.concepts[exemplar].parent_links
        assert vector == original
        assert extended.concepts[word].id != base.concepts[exemplar].id
        assert all(
            extended.space.relative_scale(word, key) is not None
            for key in vector.coordinates
        )
        assert extended.space.project(vector, 1) == base.space.project(original, 1)


def test_held_out_generation_is_deterministic_and_disjoint(
    minimal_world_directory,
) -> None:
    development = load_cases(minimal_world_directory, "challenge")
    cases = held_out_cases(development)
    sequences = {tuple(turn["text"] for turn in case["turns"]) for case in cases}
    known = {tuple(turn["text"] for turn in case["turns"]) for case in development}

    assert len(generate_cases()) == 324
    assert len(cases) == len(sequences) == len({case["id"] for case in cases})
    assert sequences.isdisjoint(known)
    assert cases == held_out_cases(development)
    assert len(cases) >= 300


def test_labels_follow_observations_not_the_inference_engine() -> None:
    cases = {case["id"]: case for case in generate_cases()}

    assert cases["direct/ring/c"]["turns"] == [
        {"text": "ring move to c", "output": None},
        {"text": "ring where?", "output": "c"},
    ]
    assert cases["origin/ring/c"]["turns"][0]["text"] == "ring move from d to c"
    assert cases["origin/ring/c"]["turns"][-1]["output"] == "c"
    assert cases["update/ring/c"]["turns"][0]["text"] == "ring move to d"
    assert cases["update/ring/c"]["turns"][-1]["output"] == "c"
    assert cases["interleaved-after/ring/c"]["turns"][1]["text"] == "rod move to d"
    assert cases["interleaved-after/ring/c"]["turns"][-1]["output"] == "c"
    assert cases["unrelated/ring/c"]["turns"][-1]["output"] == "unknown"
    assert len(cases["distance-8/ring/c"]["turns"]) == 10


def test_scaling_subset_uses_only_the_shared_vocabulary(
    minimal_world_directory,
) -> None:
    cases = held_out_cases(load_cases(minimal_world_directory, "challenge"))
    subset = scale_cases(cases)
    base = load_knowledge(minimal_world_directory / "knowledge.json")
    small = extend_vocabulary(base)
    large = extend_vocabulary(base, unused_per_kind=24)

    assert len(subset) == 24
    assert all(case in cases for case in subset)
    for case in cases:
        for turn in case["turns"]:
            for word in tokenize(turn["text"]):
                assert small.lexicon.lookup(word)
                assert small.lexicon.lookup(word) == large.lexicon.lookup(word)


def test_direction_probes_balance_the_same_objects_and_origins():
    from evals.spatial_cases import direction_cases

    cases = direction_cases()
    assert len(cases) == len({c["id"] for c in cases}) == 72
    for reversed_case, partial in zip(cases[::2], cases[1::2], strict=True):
        statement, question = reversed_case["turns"]
        entity, _, _, destination, _, origin = statement["text"].split()
        assert origin != destination
        assert question["output"] == destination
        assert partial["turns"] == [
            {"text": f"{entity} move from {origin}", "output": None},
            {"text": question["text"], "output": "unknown"},
        ]
