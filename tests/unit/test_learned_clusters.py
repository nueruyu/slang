from slang.language import LexicalSense, Lexicon
from slang.learning import (
    ClusterIndex,
    ContextStatistics,
    Cue,
    Example,
    TemporalCluster,
    cluster,
)
from slang.semantics import Concept, SemanticSpace, SemanticVector


def test_membership_depends_on_level_and_does_not_learn_from_own_occurrence():
    space = SemanticSpace(
        [
            Concept("root", SemanticVector({})),
            Concept("a", SemanticVector({"root": 1})),
            Concept("b", SemanticVector({"root": 1})),
            Concept("place", SemanticVector({}), "other"),
        ]
    )
    lexicon = Lexicon(
        {"word": (LexicalSense("a", 1),), "other": (LexicalSense("b", 1),)}
    )
    item = Example(("word", "unique", "location"), 2, "place")
    stats = ContextStatistics(
        space, lexicon, {}, [item, Example(("unrelated",), 0, "root")]
    )
    assert cluster(stats, item, 0, training=True).cues == ()
    assert [c.word for c in cluster(stats, item, 1, training=True).cues] == ["word"]
    assert stats.evidence("place", "unique", 0)["examples"] > 0


def test_order_control_uses_identical_evidence_and_no_gap_cutoff():
    index = ClusterIndex()
    index.add(TemporalCluster(0, 0, ("a",), (Cue(1, "one", 0.25), Cue(2, "two", 0.5))))
    forward = TemporalCluster(0, 0, ("a",), (Cue(5, "one", 0.25), Cue(90, "two", 1)))
    reverse = TemporalCluster(0, 0, ("a",), (Cue(1, "two", 1), Cue(2, "one", 0.25)))
    assert index.support(forward) == (0.75, 0.75)
    assert index.support(reverse) == (0.5, 0.75)
    assert index.support(TemporalCluster(0, 100, ("a",), forward.cues)) == (0, 0.75)
    assert index.support(TemporalCluster(1, 0, ("a",), forward.cues)) == (0, 0)
    assert index.support(TemporalCluster(0, 0, ("b",), forward.cues)) == (0, 0)


def test_repeated_cue_cannot_reuse_one_training_position():
    index = ClusterIndex()
    index.add(TemporalCluster(0, 0, ("a",), (Cue(1, "one", 1),)))
    repeated = TemporalCluster(0, 0, ("a",), (Cue(1, "one", 1), Cue(2, "one", 1)))
    assert index.support(repeated) == (1, 1)
