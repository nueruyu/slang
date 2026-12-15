# slang

Experimental CPU-oriented language inference with explicit semantic, temporal
and possibility spaces. Knowledge is editable and score contributions are
inspectable. The engine estimates concepts at unobserved time positions using
abstract temporal associations and multiscale context. It does not select a
sentence schema, execute world-specific rules, or retrieve stored answers.

Requires Python 3.11+ and uv.

```sh
uv sync
uv run slang examples/minimal-world/knowledge.json --trace
uv run slang datasets/spatial-world --trace
uv run python -m evals.run examples/minimal-world/knowledge.json
uv run python -m evals.run datasets/spatial-world
uv run python -m evals.generalization --report reports/generalization.json
uv run ruff check .
uv run pytest
```

The minimal example contains no concrete dialogue/answer pairs. Its separate
evaluation fixture tests location-related continuations from a few abstract
temporal associations. The spatial-world fixture retains the earlier gold
outputs for diagnostic comparison. These are research experiments, not
evidence of general language understanding.

See [research direction](docs/research-direction.md),
[semantic model](docs/semantic-model.md), [architecture](docs/architecture.md),
[multiscale inference](docs/multiscale-inference.md) and [evaluation](docs/evaluation.md).

## Build the English vocabulary

Run `uv run slang build wordnet` with Git installed. The first build downloads
[Open English WordNet 2026](https://github.com/globalwordnet/english-wordnet/releases/tag/2026-edition)
into `data/sources/english-wordnet`. Each build checks the revision and clean
working tree, then regenerates `data/generated/wordnet`. Both directories are
ignored by Git. Use `--data-dir PATH` to change the data root.

```python
from slang import load_vocabulary

space, lexicon = load_vocabulary("data/generated/wordnet")
for sense in lexicon.lookup("cat"):
    print(space.concepts[sense.concept_id].description)
    print(space.project_concept(sense.concept_id, depth=1).coordinates)
```

- Each synset becomes a concept. At depth zero, `project_concept` uses its own
  ID with strength 1. Each hop follows hypernyms and instance hypernyms with
  strength 1. Identity requires no stored self-edge.
- Specificity is `1 - log(covered) / log(max(2, concept_count))`. Coverage
  includes the concept and each distinct descendant once. Leaves and isolated
  concepts both score 1. This estimates hierarchy coverage only.
- Lemmas and listed forms preserve spelling and case. Each distinct sense of
  a form gets equal prior weight. Multiword forms are stored in `phrases.json`
  separately from the single-token lexicon.
- `examples.json` preserves source examples by synset for future pattern learning.
  This stage produces vocabulary fragments only. Dialogue needs additional
  configuration and temporal patterns. Existing experiments keep their own data.

The generated files adapt Princeton WordNet and Open English WordNet.
See `source.json` for the revision and counts, and the accompanying
`LICENSE.md` and `WNDB_License.txt` for attribution and terms.

### Full evaluation

Add the `full-eval` label to a pull request to run **Full evaluation** once.
Further pushes do not repeat it. Remove and reapply the label to evaluate a
new revision. Once the workflow is on the default branch, you can also select
**Actions → Full evaluation → Run workflow** and choose a branch.

The job rebuilds WordNet, reloads the vocabulary, and checks counts, lexical
coverage and example references. The log and the `wordnet-evaluation` artifact
include the source revision, build and load times, output size, and hierarchy
statistics. Build time includes the initial download on a fresh runner.
These metrics describe the vocabulary. The regular CI evaluates inference
on the existing datasets.

Run locally with `uv run python -m evals.wordnet --report reports/wordnet.json`.

### Context evidence

Full evaluation also runs a sense ranking experiment. After rebuilding the
vocabulary, run `uv run python -m evals.context` to repeat it locally.
`relations.json` stores typed links separately from abstraction edges.

Use the example's synset to locate a single matching token and to check the
result. The candidate list comes from that token alone. Missing or ambiguous
positions are counted separately. A lexical hit does not establish that the
correct sense exists for an arbitrary context word. Phrase segmentation and
inflection recovery remain open.

Hash the case-folded token sequence into five buckets. Reserve bucket zero
for evaluation and score its polysemous targets only. Identical token sequences
stay together. Only training examples contribute to document frequencies and
synset context counts. The dictionary is shared. The target surface is excluded
from its own context. The examples provide weak labels, so this measures internal
WordNet consistency, not generalization to independent text.

Compare uniform choice, definition overlap, normalized inverse document frequency
(IDF), projected definition and relation overlap, and positive excess context
frequency over background. Projection uses the concept itself and two successive
parent levels. Each context word contributes at most once using its strongest
weighted signal across levels and sources. The raw definition count is a separate
baseline. Report unique winners and correct unique winners. Overall accuracy
credits a tied gold winner with 1 divided by the number of winners.

### Ordered cluster experiment

The context evaluation also writes `data/generated/wordnet-clusters.jsonl`.
A row represents one training occurrence at one semantic depth. It contains
the target position, projected target axes and ordered context cues with
their positions, surface forms and importance. No fixed arity, distance range
or per-pattern weight is required. Omit unsupported cues and empty groups.
Membership can change with the candidate sense and depth. To avoid rewarding
a singleton co-occurrence, subtract the current training example from its
association counts. IDF still uses the whole training partition.

For each candidate and depth, retrieve training clusters sharing a target
axis and a cue. Match identical cue forms on either side of the target by
weighted longest common subsequence, using the smaller importance of each
matched pair. Keep the strongest cluster match across levels. The unordered
control permits the same occurrences to match in any order across the anchor.
Compare each score added to the independent evidence baseline. The additive
combination is experimental and can reuse evidence from the same words.

These are alternative target-centered groups. This experiment does not infer
a recursive parse of the entire sentence or change dialogue inference.
