# Structured knowledge and evaluation

The spatial-world dataset is an authored research fixture for controlled English,
not a complete English lexicon. All coordinates, projections, priors and
relations are provisional, manually inspectable data. No WordNet import or
parameter learning is used.

## Dataset layout

```text
datasets/spatial-world/
  knowledge.json                 # root settings: unknown response predicate
  axes/
    core.json
    physical.json
    spatial.json
    properties.json
    context.json
  concepts/                      # ID -> sparse semantic vector
    objects.json
    living.json
    places.json
    actions.json
    properties.json
    grammar.json
    abstract.json
  lexicon/                       # spelling -> complete list of senses
    ambiguous.json
    ...
  compositions/                  # arrays of ordered rule schemas
  background/                    # arrays of editable reference vectors
  composition_projection.json
  evaluations.json
  scoring.json
  cases/
    development/
    challenge/
```

Pass the directory itself to load_knowledge or the CLI. The legacy monolithic
JSON model remains supported. Nested JSON fragments are read recursively in
sorted path order; mapping fragments cannot redefine an existing ID. Duplicate
keys in a JSON document are errors. Rule and background IDs are checked by the
existing Knowledge validation. Composition file order also determines which
applicable rule is used for canonical realization.

Directory names are an editorial grouping, not the semantic abstraction graph.
Axis IDs are global within a dataset, and references may cross directories.
Each word has a single lexical entry containing all its senses and normalized
priors, even when its concepts are defined in unrelated files. The vocabulary
includes controlled compounds such as what-color and baseball-bat; lower-case
whitespace tokenization remains unchanged.

Missing coordinates mean unknown, not zero. Coordinates are mainly 0 or 1.
Context axes encode typical associations, not universal facts. The typical
location rule uses a soft similarity preference across context axes. Ordinary
location assignment deliberately does not use it: a fish can be moved to an
office even if a pond is more typical. Current location, typical location and
color are separate memory relations. Origin is an observed binding, not an
assertion checked against the current location. Several different senses may
share the same canonical surface form; evaluation therefore compares predicate
and role bindings as well as generated text.

## Evaluation

Each case is a sequence of labeled turns. Each case starts with empty memory.
A turn specifies its input, expected semantic expression (or null for
abstention), and expected output (including null for an observation without a
response). Cases are authored independently of the search result and are never
loaded into the knowledge index. Development and challenge are separately
selectable fixtures, not a statistically independent train/test corpus.
Challenge includes unsupported constructions, ambiguities, non-typical
locations, and distinct senses that require nonlocal compatibility.

```sh
uv run slang datasets/spatial-world --search multiscale --trace
uv run python -m evals.run datasets/spatial-world
uv run python -m evals.run datasets/spatial-world --split challenge
uv run python -m evals.run datasets/spatial-world --search multiscale --background-weight 0.5
```

The evaluator reports exact expression and output accuracy, joint accuracy,
gold candidate recall, gold reachability within retained coarse derivations,
rejections, per-tag results, elapsed turn latency, and individual failures.
Candidate evaluations and local pairs are different work units and must not
be interpreted as directly equivalent. By default background_weight is zero
to compare the same final scoring objective across the search strategies.
Enable the background bonus explicitly to evaluate its effect. The runner is
diagnostic, not an accuracy threshold in CI; smoke tests check basic supported
behavior. It does not measure process peak memory or native NumPy allocations.

This fixture tests present mechanisms; it does not validate unrestricted
natural-language understanding, general deduction, typo correction, or
learning. Failures are useful research evidence and should not be hidden by
rewriting the gold labels or tuning on the challenge set.
