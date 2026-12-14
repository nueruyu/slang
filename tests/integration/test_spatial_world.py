from pathlib import Path

import pytest

from slang import Engine, load_knowledge
from slang.inference import MultiscaleSearchPolicy

_DATASET = Path(__file__).resolve().parents[2] / "datasets/spatial-world"


@pytest.mark.parametrize("multiscale", [None, MultiscaleSearchPolicy()])
def test_spatial_world_observations_and_queries(
    multiscale: MultiscaleSearchPolicy | None,
) -> None:
    engine = Engine(load_knowledge(_DATASET), multiscale=multiscale)

    assert engine.interact("where is ball?").output == "unknown"
    result = engine.interact("the ball moved to the kitchen")
    assert result.inference.selected is not None
    assert result.inference.selected.expression.arguments["entity"] == "ball_sphere"
    assert engine.interact("where is ball?").output == "sphere at kitchen"
    engine.interact("ball is orange")
    assert engine.interact("ball what-color?").output == "sphere is orange"


@pytest.mark.parametrize("multiscale", [None, MultiscaleSearchPolicy()])
def test_typical_location_disambiguates_same_category_senses(
    multiscale: MultiscaleSearchPolicy | None,
) -> None:
    engine = Engine(load_knowledge(_DATASET), multiscale=multiscale)

    animal = engine.interact("bat belongs in cave")
    equipment = engine.interact("bat belongs in stadium")
    assert animal.inference.selected is not None
    assert equipment.inference.selected is not None
    assert animal.inference.selected.expression.arguments["entity"] == "bat_animal"
    assert equipment.inference.selected.expression.arguments["entity"] == "bat_equipment"
    assert engine.memory.lookup("belong", "bat_animal") == "cave"
    assert engine.memory.lookup("belong", "bat_equipment") == "stadium"
