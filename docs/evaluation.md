# Structured knowledge and evaluation

The spatial-world dataset is an authored research fixture, not a complete
English lexicon or a learned language model.

```text
datasets/spatial-world/
  knowledge.json                # dialogue symbols and unknown response concept
  axes/                         # named coordinates and abstraction relationships
  concepts/                     # sparse concept vectors
  lexicon/                      # all senses and priors for each word
  background/                   # observed input/output concept sequences
  composition_projection.json   # optional generic vector maps
  cases/
    development/
    challenge/
```

Files are recursively loaded in deterministic path order. Duplicate mapping
IDs, duplicate JSON keys, unknown axis references and invalid background
concepts are rejected. Directory names are editorial classifications, not
the semantic graph. The monolithic minimal-world file uses the same current
schema; old rule-based models are intentionally unsupported.

Background entries contain an ID and a sequence of observed turns. Each turn
contains input and output arrays of lexical concept IDs. An empty output is an
observed silent response. The engine indexes these observations as continuation
evidence, not executable instructions. The new corpus is small and authored;
some individual utterances can overlap with the evaluation fixture. There is
no claim of statistically independent training and test data.

Previously identical vectors for different colors, objects, locations or
senses received named distinguishing axes in the data. These distinctions are
ordinary semantic coordinates with ordinary parent associations, not a new
world-identity mechanism. Coordinates and priors remain provisional.

## Evaluation

Each case starts with empty conversational memory. Input texts and expected
output strings (including null) from the preceding 103-turn fixture remain
unchanged. Old structured predicate/role labels were removed because this
model does not produce them. Gold outputs are never read by the predictor.

```sh
uv run python -m evals.run datasets/spatial-world
uv run python -m evals.run datasets/spatial-world --split challenge
uv run python -m evals.run datasets/spatial-world --beam-width 12
```

The runner reports exact output accuracy separately for silent responses,
unknown responses and actual answers, plus per-tag results, generation
termination counts, latency, retrieved evidence and evaluated groups. It
includes every failed turn with its expected and actual output. Each case
uses fresh context but can reuse immutable reference encodings.

This is a diagnostic evaluation, not a pass/fail accuracy threshold. No
specialized memory update, query, or grammar rule is allowed to recover the
old accuracy. Exact surface-string comparison may also reject semantically
equivalent answers. The current corpus does not establish generalization
or large-scale efficiency.
