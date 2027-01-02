"""Scope legacy semantic invariants to their explicitly declared readings."""

import pytest


@pytest.fixture
def declared():
    def known(node):
        return node is None or (
            not node.source.novel
            and all(known(c) for c in node.arguments if c is not None)
        )

    def select(items):
        return tuple(
            item
            for item in items
            if known(getattr(item, "formation", item))
            and not getattr(item, "inferred_attributes", ())
        )

    return select


@pytest.fixture
def exhaustive():
    """Complete a small equivalence fixture before comparing its results."""
    from slang_core.inference import SearchBudget

    def finish(task):
        # A guard against accidentally turning a reference fixture into a large
        # search. Incomplete searches must not masquerade as equivalent results.
        result = task.run(SearchBudget(max_steps=20000))
        assert result.relation_complete and result.meaning_complete
        return task.finish(SearchBudget(max_steps=0))

    return finish


@pytest.fixture
def execute_declared(declared):
    """Exercise operations with known lexical meanings fixed by the test premise."""
    from slang_core import execute

    def apply(engine, text):
        readings = declared(engine.interpret(text))
        assert readings, "The fixture must contain a known lexical interpretation"
        return execute(engine.memory, readings)

    return apply


@pytest.fixture
def declared_engine(declared):
    """Language adapter for fixtures that explicitly fix known lexical meanings.

    This still branches over remembered individuals and operator outcomes.
    Unrestricted recognition is exercised with the ordinary Engine elsewhere.
    """
    from slang_core import Inference
    from slang_core.inference import ReadingSource
    from slang_language import Engine
    from slang_language.implementations.parsing._tokenization import (
        is_question,
        tokenize,
    )

    class DeclaredEngine(Engine):
        def interpret(self, text):
            return declared(super().interpret(text))

        def evaluate(self, text, *, confidence=1.0, observation_id=None):
            source = self.create_source(
                tokenize(text, self.knowledge.question_marks),
                question=is_question(text, self.knowledge.question_marks),
                confidence=confidence,
            )
            for _ in source.prepare():
                pass
            readings = declared(tuple(source.interpretations()))
            assert readings
            return Inference(
                self.memory,
                (ReadingSource(self.memory, readings),),
                confidence=confidence,
                observation_id=observation_id,
            )

    return DeclaredEngine


@pytest.fixture(scope="session")
def minimal_world_directory(pytestconfig):
    return pytestconfig.rootpath / "examples/minimal-world"
