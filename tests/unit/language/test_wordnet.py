import json
from pathlib import Path

import pytest
from slang_language import load_vocabulary
from slang_language.implementations.loading import _wordnet as wordnet


def test_build_vocabulary_from_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "sources/english-wordnet"
    directory = source / "src/yaml"
    directory.mkdir(parents=True)
    monkeypatch.setattr(wordnet, "_checkout", lambda path: None)
    for name in ("LICENSE.md", "WNDB_License.txt"):
        (source / name).write_text("fixture")
    (directory / "noun.test.yaml").write_text("""
root:
  definition: [top]
left:
  definition: [first]
  hypernym: [root]
right:
  definition: [second]
  hypernym: [root]
leaf:
  similar: [left]
  definition: [specific]
  instance_hypernym: [left, right]
  example: [An example.]
""")
    (directory / "entries-a.yaml").write_text("""
on:
  n:
    form: [001]
    sense: [{synset: left}, {synset: right}]
  v:
    sense: [{synset: right}]
one word:
  n:
    sense: [{synset: leaf}]
""")
    counts = wordnet.build_wordnet(tmp_path)
    assert counts == dict(concepts=4, words=2, phrases=1, examples=1, links=4)
    output = tmp_path / "generated/wordnet"
    space, lexicon = load_vocabulary(output)
    assert json.loads((output / "relations.json").read_text()) == {
        "leaf": {"similar": ["left"]}
    }
    assert lexicon.lookup("001") == lexicon.lookup("on")
    assert [s.prior for s in lexicon.lookup("on")] == [1, 1]
    assert space.concepts["leaf"].description == "specific"
    assert space.relative_scale("leaf", "left") is None
    assert space.relative_scale("left", "root") is None
    assert space.project_concept("leaf").coordinates == {"leaf": 1}
    assert space.project_concept("leaf", 1).coordinates == {"left": 1, "right": 1}
    assert space.project_concept("leaf", 2).coordinates == {"root": 1}
    assert (
        json.loads((output / "phrases.json").read_text())["one word"][0]["concept"]
        == "leaf"
    )
    assert json.loads((output / "examples.json").read_text()) == {
        "leaf": ["An example."]
    }


@pytest.mark.parametrize(
    "target, message", [("missing", "Unknown parent"), ("child", "cycle")]
)
def test_reject_invalid_hierarchies(tmp_path, target, message):
    (tmp_path / "noun.test.yaml").write_text(
        f"child: {{definition: [child], hypernym: [{target}]}}"
    )
    with pytest.raises(ValueError, match=message):
        wordnet._build_fragments(tmp_path, tmp_path / "output")


def test_reject_dangling_sense(tmp_path: Path) -> None:
    (tmp_path / "noun.test.yaml").write_text("root: {definition: [top]}")
    (tmp_path / "entries-a.yaml").write_text("a: {n: {sense: [{synset: missing}]}}")
    with pytest.raises(ValueError, match="missing"):
        wordnet._build_fragments(tmp_path, tmp_path / "output")
