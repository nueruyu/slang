# Structured knowledge and evaluation

The editable spatial-world knowledge directory contains:

```text
datasets/spatial-world/
  knowledge.json
  concepts/
    abstractions/               # ordinary concept fragments
  lexicon/
  temporal/                      # arrays of abstract temporal associations
    dialogue.json
    communication.json
    neighborhood.json
    phrasing.json
  composition_projection.json    # optional
  cases/
    development/
    challenge/
```

The loader also accepts a single JSON file with a temporal_patterns array.
Fragments are loaded recursively in sorted path order; duplicate map IDs,
pattern IDs, JSON keys and unknown concept references are errors. The old concrete
dialogue background format is removed. Case data is not part of knowledge.

Each concept entry contains a `vector` keyed by concept ID. See the
[semantic model](semantic-model.md) for an example. Subdirectories are
organizational only. The loader accepts the previous split JSON format
when an `axes` object or directory is present. It wraps the old bare
vectors and merges the two ID sets, rejecting collisions. New files
should use one namespace. Positive abstraction cycles remain invalid.

Evaluation reports count all registered meanings under `concepts` and the
distinct IDs with lexical entries under `lexical_concepts`. This replaces
the earlier split counts of concepts and axes. SpatialWorld has 244 total
concepts, 102 with lexical entries and three dialogue symbols.

A temporal pattern defines ordered element vectors, semantic depth and a link
with distance bounds and weight per adjacent pair. All values are
authored provisional coefficients, not learned statistics. Each pattern
uses the same numerical evaluation and can be edited independently of code.
The three-space representation is not a fixed sentence template.

Run the five minimal-world cases (new short-answer fixture) and the previous
spatial-world benchmark (103 unchanged expected outputs):

```sh
uv run python -m evals.run examples/minimal-world/knowledge.json
uv run python -m evals.run datasets/spatial-world
uv run python -m evals.run datasets/spatial-world --split challenge --window-size 8
```

Each case starts with empty memory. The evaluator reports exact output accuracy,
silent/unknown/answer counts, per-tag scores, latency, generation termination,
retrieved candidate and evaluated group counts, and individual failures.
The old fixture may reject a semantically correct shorter answer: do not
compare its exact-string accuracy directly with the new minimal fixture.
No gold answers are inserted into temporal knowledge. These authored examples
do not constitute a statistical training/test split or a scalability benchmark.

## Frozen temporal generalization experiment

Run a reproducible held-out experiment without changing the nine temporal
patterns, their coefficients, the existing concept vectors or any inference
policy. The original minimal-world fixture remains unchanged. The evaluator
constructs an extended copy of the model, adding four objects and four
locations with ordinary distinguishing semantic coordinates. Each added
concept projects to the same depth-one vector as its original exemplar.
These are controlled concepts, not a test of natural language or word-sense
learning. No concrete answers are added to knowledge.

```sh
uv run python -m evals.generalization --report reports/generalization.json
```

The generator independently models the last observed location of each object
**only to calculate gold outputs**. It renders histories as input turns and
expects silent observations and a short answer or unknown for the final
question. The engine never imports the generator, oracle or labels.

Before excluding exact input-sequence matches with the five development
cases, the suite contains 324 cases:

| Factor | Cases |
| --- | ---: |
| Direct observation | 36 |
| Explicit origin and destination | 36 |
| Updating a location | 36 |
| Interleaved unrelated observation after the target | 36 |
| Interleaved unrelated observation before the target | 36 |
| Only unrelated observations | 36 |
| Stationary location statement | 36 |
| Question word before the object | 36 |
| Two, four, or eight unrelated intervening observations | 12 each |

Each of the first eight factors crosses six objects with six locations.
The last three factors vary only the number of distractors for the same
12 target/destination pairs. Eight distractors can exceed the former
64-position context limit, including boundary symbols. The default is now 96. This is a deliberate
stress probe, not evidence that information outside that limit is available.

The report separates the exact output accuracy of all turns, silent
observations, known answers, unknown answers and whole dialogues. It also
reports per-factor counts, original versus added words, first-prediction
gold candidate rank, retention at each reached LOD, score components and
failed turns. An absent gold concept in the first retained coarse frontier
cannot distinguish retrieval failure from coarse pruning; do not report it
as either alone. Retention with no positive score is distinguished from a
ranked but unselected candidate. A correct first prediction can still fail
at output completion. These diagnostics apply only to single-word expected
answers; multiword outputs retain the exact-string metric.

A separate matched comparison runs the same 24 cases in the six-object,
six-location world and in an expanded world with 24 extra unused concepts
of each kind. Neither the input histories nor the gold outputs change.
Compare latency, setup time, evaluated groups, and accuracy across the two
runs. This is a small controlled scaling probe, not a general complexity
proof or a peak-memory measurement.

CI saves the complete JSON report as the temporal-generalization artifact.
No accuracy threshold is imposed on the new evaluation. Negative results
must remain visible. This suite is held out by concrete history and new
vocabulary, not by independent data provenance or by an unrestricted
language grammar. The cases are known to the developers; subsequent
parameter tuning against them would invalidate their use as held-out data.

## Semantic value and feedback comparisons

The older spatial-world exact-string expectations remain unchanged. Its
37 concrete answers also have explicit expected value concept IDs, including
color senses of ambiguous words. A value succeeds if generation finishes
and produces that single concept, or produces the expected full string
containing the expected concept. This measures the requested value, not the
validity of arbitrary alternative sentences. Gold values exist only in
evaluation cases and are never read by inference.

The spatial-world knowledge distinguishes concrete values from requests or
relations about a dimension. A generic inquiry/value association shares
the relevant abstract topic rather than rewarding the question word itself.
Current and typical spatial relationships also have distinct topic axes.
These are provisional semantic data improvements, not dedicated answer
schemas. The original minimal-world knowledge remains unchanged.

```sh
uv run python -m evals.run datasets/spatial-world --feedback-iterations 0
uv run python -m evals.run datasets/spatial-world --feedback-iterations 1
uv run python -m evals.generalization --feedback-iterations 1 --report reports/generalization.json
```

Compare value accuracy, answer candidate retention, evaluated groups across
all passes, changed layouts and selected refinements. The two spatial-world
runs use the same improved data, isolating the additional refinement pass.
Historical comparisons with #9 also include the changed semantic knowledge
and possibility representation, so cannot isolate data effects alone.

The merge and option counters sum decisions across evaluated refinement passes,
excluding discarded layout proposals before evaluation. Improved best scores
count strict increases over the initial pass. A different layout or a higher
score does not imply a correct prediction. Compare value accuracy separately.

## SpatialWorld element importance experiment

The phrasing association describes an interrogative, a copula and a nominal
with gaps of one or two positions. It can match a subsequence. It specifies
neither an output nor a particular entity. The nominal carries full importance,
the interrogative half and the copula one quarter. These are experimental
relative strengths chosen after inspecting development and challenge failures.
The 37 value turns therefore measure regression behavior, not blind accuracy.

To isolate the effect of importance, try all combinations below with fresh
memory and the default policy. Compare the original pairs, the added sequence
with all importances set to one and the authored weights.

- Use (key, drum), (rabbit, table) or (hammer, notebook) as (A, B).
- Use (office, library) or (library, office) as (X, Y).
- Present “A at X” and “B is at Y” in either order.
- Ask “where is A?” and check for the single concept X.

These probes exercise distractor resistance within one phrasing family.

## Semantic diagnostics

Run `uv run python -m evals.diagnostics` to record 81 target turns separately
from the frozen generalization suite. Cross the six entities with the six
origins in the extended minimal vocabulary. Ask about a move with the
destination first and about a move stating only the origin. Replay the
spatial-world challenge histories for five incompatible and four ambiguous
inputs. The artifact includes first-step scores and termination to distinguish
a fallback from an explicit uncertainty prediction. Counts are diagnostic.

### Output dispersion

With `--trace`, each prediction includes `output_axis_statistics` keyed by
semantic depth. Project the same retained fine output candidates at every
depth and weight them by their final scores. For each axis, mass sums the
scores of candidates defining it. Coverage divides this by total candidate
score. Mean and population variance use only the defined mass, including
explicit zero coordinates. Omit axes with zero mass.

For example, two equally weighted candidates with values 0 and 1 have
mean 0.5, variance 0.25 and full coverage. If the first value is missing,
mean becomes 1 and variance becomes zero, with coverage 0.5. A small
variance alone does not establish certainty. These diagnostics describe
the retained output distribution only. Output policy can use them at the final selection step.

The `decision` trace records the best score margin and the rejection
reason. At each depth, report mean coverage across the leading candidate's
defined axes and the largest conditional variance across all output axes.
`--minimum-coverage` and `--maximum-variance` optionally reject a continuation
if any depth fails the limit. Both checks are disabled by default pending
calibration. These measures do not estimate a joint distribution of input
interpretations. Low variance on a pruned frontier may be misleading.

The diagnostic suite also reports 36 arrival-departure histories separately.
The final question should yield uncertainty when a later departure has no
destination. These histories are outside the frozen 321-dialogue suite.
