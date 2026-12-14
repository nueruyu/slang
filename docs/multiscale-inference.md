# Multiscale continuation inference

## Objective

Use the same three-resolution search for each next-output-concept prediction.
The engine has no sentence schemas, logical expressions or rule-based world
updates. It is an initial, non-learned contextual predictor.

## Background and indexing

For an observed turn with input x and output y, append the input boundary, x,
and the output boundary to the preceding observed context. For each successive
concept in y, followed by the end boundary, store the current prefix and that
concept as a continuation record. Truncate prefixes to the context limit.
An empty observed response contributes an end continuation directly.

Index positive coordinates of the concepts in each prefix at every configured
semantic depth. A query uses the union of candidate coordinates across its
context. For each requested axis/depth posting, read at most retrieval_limit
entries; weight matches by inverse posting length and inverse depth. Retain
at most retrieval_limit records by overlap score. This is bounded approximate
retrieval, not exact nearest-neighbor search. Background insertion order can
matter when postings are capped.

## Local semantic operations

Only projected query and retrieved reference concepts and reachable composition
axes contribute to the current local coordinate system. Missing values are
represented by NaN in the matrix and distinguished from known zero.

```text
project(v)[j] = max_i(v[i] * A[i, j])
compose(a, b) = elementwise_max(P_left(a), P_right(b))
```

Both maps use sparse max-product edges. Unmapped composition coordinates pass
through. These operations are provisional; order is also preserved separately
by the temporal sequence. No special syntactic or semantic role mapping is
required. Symmetric squared distances charge unit error for a coordinate
known on only one side and normalize by the union of known coordinates.

## Temporal and possibility resolution

Construct a temporal hierarchy independently for the query and each retrieved
reference at the coarsest semantic resolution. Compare candidate vectors in
neighboring spans, greedily merge nonoverlapping closest pairs, and repeat
until one span remains. This is a data-dependent binary layout, not a fixed
sentence partition. It is a heuristic and does not search all segmentations.

At coarse resolutions, quantize each span's candidate vectors. For the query,
retain the best lexical-prior representative of each cell, with a bounded
frontier. Compose local child pairs in a batch, then quantize again. The
original lexical candidates remain available to rebuild the finer levels.
At fine resolution compare individual token candidates without clustering.

The first context comparison uses the root summaries. Subsequent semantic
levels expand the temporal frontier toward its children. At depth zero the
frontier contains the tokens. Background records are grouped by quantized
frontier vectors, span lengths, and continuation vector. Evaluate one
representative per group; retain all member references in selected groups.
This is possibility LOD, not a rule restricting input length.

Observed prefixes have single known senses. Their sparse summaries at each
resolution are cached on demand; dense matrices remain local to the query.

## Scoring and refinement

Compare any two temporal frontiers using a weighted edit-distance alignment.
The local substitution cost is a combination of semantic distance and lexical
prior cost (one minus the prior). Use the minimum over the query's alternatives
for each aligned pair. Gaps are permitted in either sequence. Recency decay
weights later positions more strongly. A span's weight is the sum of its
positions' weights.

For query/reference span weights w, u and local cost d:

```text
substitution = min(w, u) * d + gap_cost * abs(w - u)
deletion = gap_cost * w
insertion = gap_cost * u
similarity = clip(1 - min_alignment_cost / max(total_w, total_u), 0, 1)
```

The dynamic program computes the least-cost ordered alignment. There is no
requirement that the input and reference have equal length or a matching
sequence of predefined types. Fine scoring does not add coarse scores to
itself. Each coarse beam restricts the finer reference frontier. Final
similarities are reported back to retained coarse groups that support them.

For each candidate continuation, take the largest retained fine similarity
among its supporting references. Choose the best candidate if its similarity
exceeds the minimum and is not tied within the ambiguity margin. These are
uncalibrated heuristic scores, not probabilities. In particular, maximizing
over individual alternatives is not exact joint inference.

## Generation and memory

Append the selected concept to the current context and repeat the same
prediction. An end symbol yields an empty or completed response. Unknown
input, insufficient evidence, ties or the output limit yield the configured
unknown response. Do not expose a partially generated response as complete.

Memory records the actual input candidates and emitted outputs in time order.
It never executes an assignment/query operation and does not treat predictions
as training evidence. The context window is bounded; this is not yet
long-term retrieval over arbitrary episodic memory.

## Limitations and cost

The beam and capped postings can discard the best reference. Query summaries
can conceal ambiguity. The current model can only emit lexical concepts
observed as output continuations; it has no learned continuation distribution,
copy mechanism or general rule for a novel answer. A new combination may
therefore retrieve an analogous but incorrect answer. It may also generate
incoherent sequences. The small authored corpus is not evidence of
general-language accuracy.

For a bounded context of N tokens, K retained query groups per span, D local
axes, L resolutions and B retrieved references, local compositions are bounded
by O(L N K^2) pairs and fine alignment by O(B N^2) cells, with numeric work
depending on D. Reference preprocessing, group key construction, retrieval,
and trace costs must also be measured. The algorithm is not a guarantee of
linear inference time or better CPU latency than other models.

```sh
uv run slang datasets/spatial-world --trace
uv run python -m evals.run datasets/spatial-world --split challenge
```

The trace exposes candidate scores, source observation/turn/offset IDs,
resolution, actual local axes, temporal spans, group sizes, retained evidence,
and fine feedback. It describes performed operations, not a post-hoc rationale.
