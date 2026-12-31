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
