# Semantic LOD search

This document describes the original `lod` strategy. For the later temporal,
semantic and possibility hierarchy, see [multiscale inference](multiscale-inference.md).

## Purpose

The expensive search space is the Cartesian product of the possible meanings of
the words, not just the set of individual meanings. Abstracting each candidate
independently does not reduce that product unless candidates can be treated as a
group. This experiment makes the group, rather than the individual candidate,
the unit of coarse search.

A group is a temporary region of semantic space. It is not a new concept or a
new word sense. Concepts retain their identities when a region is refined.

## Algorithm

1. Look up the lexical senses for each word and the applicable composition rules.
2. Project each candidate's semantic vector onto the axes at the coarsest
   configured depth. Preserve terminal axes across depths.
3. For each word within each active region, group candidates by the quantized
   coordinates of their projections. Keep missing coordinates distinct from
   known zero. Use the coordinate-wise mean as the group's representative and
   the maximum member lexical prior as its prior.
4. Project the slot targets and relation axes to the same depth. Evaluate
   combinations of representatives across all slots and applicable rules.
5. Retain the highest-scoring combinations globally, up to the beam width.
   Refine their member sets independently at the next finer projection depth.
6. At depth zero, enumerate the retained individual senses. Evaluate the same
   detailed objective as the exhaustive reference. Return the selected meaning
   or an unresolved interpretation.

The regions at a finer depth partition their parent regions. A discarded region
is not reintroduced. No fine-scale candidate is scored in order to choose a
coarse group. Both modes reuse independent slot scores.

## Dependent composition scores

An optional composition relation expresses a preference for similar coordinates
between two bound roles. For example:

```json
{
  "left_role": "origin",
  "right_role": "location",
  "axes": ["location"],
  "weight": 2.0
}
```

The relation penalty is the weighted mean squared difference on the specified
axes, with a unit error when a coordinate is missing. These penalties enter
the same semantic penalty as the slot errors. At coarse resolutions the axes
are projected, and the representatives are compared instead of their members.
The coarse estimates only rank regions; they do not impose hard constraints.

This small relation model makes the objective depend on combinations rather
than solely on independent lexical and slot scores. It is not a general model
of semantic relations or logical equivalence.

## Example and controls

```sh
uv run slang examples/minimal-world/knowledge.json --search lod \
  --lod-levels 2 --lod-bins 4 --lod-beam-width 4 --trace
uv run python examples/lod_benchmark.py
```

Exhaustive search is the default. The three LOD controls respectively specify
the number of abstraction hops, coordinate quantization intervals, and
maximum number of retained group combinations at each depth. The trace records
the full reference candidate count, actual coarse and fine combination counts,
retained group members, representative vectors, score contributions, and
whether pruning occurred.

## Evaluation

If each of three words has four senses grouped into two coarse regions,
exhaustive search scores 64 individual combinations. Retaining one coarse
combination of groups of two members requires eight group evaluations and
eight fine evaluations, plus any intermediate refinement evaluations.
The unit tests exercise this case with a dependent objective and compare the
selected meanings and scores against exhaustive search.

The benchmark reports actual combination counts and elapsed wall time,
including projection and grouping, and whether the selected result agrees
with the reference. These synthetic examples measure the search mechanism,
not natural-language understanding or generalization.

## Limitations

- Group centroids and maximum member priors are heuristic representatives,
  not upper bounds on the fine objective. A narrow beam may discard the true
  winner or competing interpretations. The tests include a deliberate failure
  case. No global confidence or exactness guarantee follows from the trace.
- Projecting several dimensions onto shared parent axes can erase distinctions.
  Quantization and abstraction are independent choices.
- Grouping and projection are currently performed per inference. Persistent
  multi-resolution indexes, learned grouping, and cached projections across
  requests remain possible improvements.
- The coarse Cartesian product can itself be large. The beam limits retained
  combinations, not the number scored at a level. When few candidates can
  be merged, grouping can make inference slower.
- Word segmentation, free-form composition, learned relation weights,
  contextual memory scoring, and LOD search of background memory are outside
  this experiment.

The next criterion is not just a reduced candidate count: measure accuracy
against exhaustive search and end-to-end runtime as ambiguity, sentence length,
axis count, and model size vary.
