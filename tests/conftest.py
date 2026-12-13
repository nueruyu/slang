from pathlib import Path

import pytest

from slang import Knowledge, load_knowledge

MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "examples" / "minimal-world" / "knowledge.json"
)


@pytest.fixture
def knowledge() -> Knowledge:
    return load_knowledge(MODEL_PATH)
