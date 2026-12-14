# Multiscale inference

## Goal

Reduce the search space before performing detailed interpretation. The system
should use sparse, editable knowledge and local numerical operations rather
than score a full Cartesian product of word senses. This is an experimental
algorithm, not a claim of general language understanding or linear-time exact
inference for arbitrary dependency graphs.

## Three resolutions

| Resolution | Coarse | Fine | Operation |
| --- | --- | --- | --- |
| Semantic | Abstract axes | Specific axes | Max-product projection |
| Temporal | Contiguous input/observation spans | Individual tokens | Ordered composition |
| Possibility | Regions of candidate vectors | Individual senses or derivations | Clustering |

Temporal means order and extent in the input sequence, not a word's semantic
time value. A representation combines a vector, an ordered span, candidate
derivations and scores. Grouping preserves references to members; pruning
discards exploration of regions. They are different operations.

No dense three-dimensional array of all possible states is allocated.

## Local coordinates and numeric operations

The knowledge model stores sparse vectors and sparse axis associations. Start
with the lexical senses, project them at all configured semantic depths, and
collect their coordinate IDs. At each resolution include the applicable rule
targets, projected relation axes, retrieved background vectors and reachable
composition destinations. Map these axes to contiguous local columns. No
global square axis matrix is needed.

Use NumPy float64 matrices locally. NaN is a missing coordinate, distinct
from a known zero. Sparse projection edges are represented by source indices,
destination indices and weights. A batched max-product reduction evaluates

```text
project(X)[row, j] = max_i (X[row, i] * A[i, j])
```

over present source coordinates and positive edges. Terminal axes are retained.

For adjacent left and right candidate matrices, compose ordered pairs using

```text
C(a, b) = elementwise_max(P_left(a), P_right(b))
```

where the P operations are sparse max-product projections. The model specifies
left and right mappings; an unmapped axis passes through unchanged. Missing
coordinates are excluded from the maximum. For example:

```json
{
  "composition_projection": {
    "left": {
      "physical_object": {"physical_object": 1, "left_object": 1}
    },
    "right": {
      "location": {"location": 1, "right_location": 1}
    }
  }
}
```

All source and destination axes must exist in the semantic space. The same
mapping mechanism applies at every semantic depth; mappings for coarse axes
can also be defined. The current operator is not guaranteed associative or
sufficient for arbitrary semantic composition. The hierarchy and ordered
sense assignments preserve order independently of vector pooling.

Matching uses batched squared distances. For target matching, evaluate known
target coordinates, charging a unit error when the candidate is missing a
requested coordinate. For temporal similarity, evaluate the union of known
coordinates. For explicit inter-role relations, both values must be known on
all requested axes. Masked dot products compute pairwise distances without
materializing a separate dense tensor for each distance term.

## Background evidence

A background entry has an ID, a vector, and optionally the length of the span
it describes. Static entries are editable knowledge data. Successful
multiscale assignment observations also retain their composed vectors in
memory. Both use a sparse inverted index by axis ID.

For each relevant axis, retrieve a bounded number of recent posting entries,
rank by overlap, and take at most the configured limit from each index.
Project the retrieved entries into the current semantic resolution. This is
a bounded, approximate retrieval policy rather than nearest-neighbor search
over every memory. Observations made through the older strategies do not
automatically gain composed vectors.

Each span may match a retrieved background vector of the same length (or one
without a length restriction). The local evidence is the greatest matching
similarity, multiplied by background_weight / number_of_temporal_nodes.
This bounds the total bonus for a complete interpretation. The bonus is a
heuristic preference, not a factual constraint or a calibrated probability.
The same evidence is not cumulatively added across semantic LODs.

## Temporal hierarchy

From the coarsest projected lexical candidates, group by quantized coordinates
and retain representative rows for layout only. Score adjacent span pairs by
their closest representative vectors. Greedily merge nonoverlapping pairs
in order of increasing distance and repeat until one span remains. A maximal
matching guarantees progress even where no adjacent vectors are close.
Only neighboring spans are eligible. This creates a data-dependent binary
hierarchy; it is not a fixed-length dyadic subdivision. It is a heuristic
layout, not a parse commitment. The final hierarchy has at most 2N - 1 nodes.
The representative chosen for layout does not eliminate lexical hypotheses.

## Search and feedback

For each applicable ordered composition rule:

1. At the current semantic depth, score lexical candidates against projected
   slot targets. At coarse depths group nearby candidates by their quantized
   local coordinates, with missing values in a distinct cell. Preserve all
   member senses at leaves.
2. Traverse the temporal hierarchy bottom-up. Evaluate the Cartesian product
   of the retained groups of **two neighboring child spans only**. Compose
   their representative vectors in a batch; score each relation when its two
   roles first belong to the same parent. Include the local background bonus.
3. Cluster composite candidates by their quantized vectors. A group uses its
   best-scoring member as the representative; retain the actual local
   derivation links to child groups. Keep at most beam_width groups at internal
   spans. At depth zero, individual assignments are not clustered.
4. Propagate max-sum outside scores top-down. For a parent derivation with
   local score r and children A and B, the message to A is

   ```text
   outside(A) = max(outside(A), outside(parent) + r + inside(B))
   ```

   The receiving child's inside score is excluded. No score is repeatedly
   added to itself. Only derivations reachable from retained root groups
   contribute. This identifies the surviving leaf members for the next
   semantic depth.
5. Recompute scores at the next finer semantic depth, using the union of
   reachable leaf choices. The union is a relaxation: different surviving
   parent derivations may recombine. Re-evaluate all local relations for the
   new derivations rather than treating a coarse score as a proof.
6. At depth zero, apply the reference slot compatibility requirements and
   score surviving concrete assignments with the existing detailed objective
   plus the optional accumulated background bonus. If no compatible root
   path survives and pruning occurred, restart once with twice the beam width.
   Report fine scores back to groups with a supporting derivation, including
   groups that have no surviving support. There is no unbounded iteration.

With background_weight = 0, the final score of any retained assignment is
the reference exhaustive score. The search can still lose its optimum or
hide competing interpretations. Without group pruning and with sufficient
beam width, the fine evaluation can enumerate the full reference space.
With background enabled, the objective has a new, explicit bonus; comparing
scores against an exhaustive run without that bonus is not an exact
same-objective comparison.

## Complexity and limitations

Let N be the word count, L the semantic resolution count, K the maximum
retained group count (including lexical groups), D the local axis count,
B the retrieved background count and E the number of declared pair relations.
With K, D, B and L bounded, there are at most O(L N K^2) local pair
evaluations, plus O(L E K^2) relation entries. Temporal layout sorts a shrinking
sequence of adjacent pair affinities; its scheduling overhead is O(N log N).
The numerical composition and background matching costs also depend on D, B
and sparse projection edges. Full paths and detailed traces can introduce
additional span-length-dependent time and memory overhead.

The bound is conditional. The first merge may see more lexical groups than
the beam width; local group count, related axes, or background retrieval may
grow with the input. Retaining all possible temporal trees or unbounded
derivations is not part of this implementation. Group representatives can
obscure correlations or discard the globally best meaning. A finite beam does
not guarantee calibrated confidence. Current ordered composition schemas still
restrict what can be interpreted. Tokenization, free-form grammar acquisition,
general reasoning, and automatic semantic data construction remain out of scope.

## Reproduce

```sh
uv run slang examples/minimal-world/knowledge.json --search multiscale --trace
uv run python examples/lod_benchmark.py --words 4 --beam-width 4
uv run python examples/lod_benchmark.py --words 32 --beam-width 4
```

The trace reports the actual local axes, retrieved background IDs, temporal
ranges and children, candidate groups, inside and outside messages, local
score, background contribution, member derivations, fine support, and
discarded-group counts for each resolution and retry. Local pair evaluation
counts and leaf evaluations are distinct work units, not counts of complete
sentence assignments. The benchmark times inference including grouping,
numerical operations and trace construction, and skips exponential reference
runs above a configurable cap. Synthetic success demonstrates mechanics, not
natural-language accuracy or performance at arbitrary knowledge scales.
