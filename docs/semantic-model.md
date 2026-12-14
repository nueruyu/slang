# Semantic model

Status: exploratory. The purpose is to test a general explicit numerical model
rather than predefine which sentences are valid or how each should be executed.

## Representations

A concept is a sparse vector over named semantic axes. An axis itself has a
vector expressing associations with more abstract axes. Coordinates in [0, 1]
describe a degree or distinction; they are not necessarily probabilities. An
absent coordinate means unavailable information. It must not be silently
converted to a known zero.

A word maps to multiple candidate concepts with lexical priors. Concepts are
not forced to belong to a single category. Distinctions such as a particular
location, an attribute, or a grammatical association can be represented in
data using the same coordinate representation. No dedicated identity manager
or symbolic subject/object binding is required for this experiment.

## Three resolutions

| Space | Coarse | Fine |
| --- | --- | --- |
| Semantic | More abstract axes | More specific coordinates |
| Temporal | Contiguous ranges in an observation sequence | Individual tokens |
| Possibility | Groups of nearby alternatives | Individual alternatives |

Projection is max-product over positive axis associations. Terminal coordinates
are retained. Temporal grouping combines adjacent vectors with editable left
and right projections and an elementwise maximum. The hierarchy is chosen by
semantic affinity rather than fixed-length partitioning. Possibility grouping
uses quantized coordinates and keeps references to background members.

These operations have different purposes even when the current algorithm
schedules them together. None guarantees preservation of every useful
distinction. Coarse summaries and representatives are approximate.

## Context and prediction

The conceptual objective is to estimate the next output concept conditioned on
input, preceding outputs, and background observations:

```text
next = argmax_c score(c | context, background)
```

An observation is an ordered sequence of inputs and outputs. Empty output is
permitted. At inference time, context retains candidate senses at each input
position, rather than requiring a selected logical expression. Boundary
concepts mark dialogue structure. Previous predictions are context, not newly
verified facts or automatic training data.

Candidate scoring uses semantic similarity and variable-length temporal
alignment of the observed prefixes. A candidate is supported by a reference
in which that concept occurs as the next output. This is a provisional
nearest-evidence objective, not a learned model or a calibrated probability.
It deliberately does not derive or execute predicate/argument rules.

Generation repeatedly predicts the next concept and realizes its lexical
surface form. The end symbol, insufficient support, ambiguity and the output
limit terminate generation. A later prediction can disagree with a prior
prediction; the current implementation does not guarantee global optimality.

## Open questions

- Can abstract context similarity support genuinely unseen combinations rather
  than reproducing nearby observations?
- What representations and scoring operators preserve enough temporal and
  semantic information to predict useful continuations?
- Can candidate retrieval and refinement remain efficient at large knowledge
  scales without missing important evidence?
- How should data, coordinates, associations and score parameters be learned
  from observations while maintaining interpretability?

See [multiscale inference](multiscale-inference.md).
