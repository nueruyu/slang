from slang_core.semantic import Composition, Concept, combine_values


def test_identity_and_inherited_scoped_attributes_use_the_same_coordinates():
    concepts = {
        "object": Concept("object"),
        "cup": Concept("cup", {"object"}),
        "color": Concept("color"),
        "red": Concept("red", {"color"}, attributes={"color": {"red"}}),
        "blue": Concept("blue", {"color"}),
        "named": Concept("named", {"cup"}, attributes={"color": {"red"}}),
    }
    red, blue = (concepts[k].meaning(concepts) for k in ("red", "blue"))
    assert combine_values(red, blue, "subtract").coordinates["red"] == 1
    assert not combine_values(red, red, "subtract").coordinates

    formed = Composition({"cup"}).modified("color", "red").materialize(0)
    for term in (concepts["named"], formed):
        assert term.meaning(concepts).coordinates == {
            term.id: 1,
            "cup": 1,
            "object": 1,
            ("color", "red"): 1,
            ("color", "color"): 1,
        }
    removed = Composition({"named"}).modified("color", "red", "remove").materialize(1)
    assert not removed.properties(concepts)
    assert concepts["named"].properties(concepts) == {("color", "red")}
