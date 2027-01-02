# Architecture

The [conceptual model](conceptual-model.md) defines concepts and worldlines.
[Possibility evaluation](possibility-evaluation.md) defines weights and stage
boundaries. [Development](development.md) maps those responsibilities to code.

## Packages

```mermaid
flowchart TD
    CLI["CLI"] --> Language["Language"]
    Evaluation["Evaluation tools"] --> Language
    Evaluation --> Core["Core"]
    Language --> Core
```

| Component | Responsibility |
| --- | --- |
| Core | Semantic concepts, relations, possibilities and branch-local memory |
| Language | Lexicon, word order, grammar, text preparation and rendering |
| CLI | Interactive input and inspection |
| Evaluation tools | Test datasets, benchmarks and reports |

The core does not depend on language or applications. Other adapters can supply
non-text concepts and relations to the same core.

## Core layers

| Layer | Responsibility | Dependencies |
| --- | --- | --- |
| Models | Meaning, relations, possibilities, branch-local memory and their mathematical rules | Other models |
| Inference | Concept recognition, relation and meaning evaluation, continuation and publication; contracts for technical strategies | Models |
| Implementations | Storage, indexes, numerical representations, replay caches and scheduling | Models and inference contracts |

The package entry point composes the default implementations. Models and
inference never import those concrete implementations. Optimization is one
technical concern within implementations, not a separate layer.

```mermaid
flowchart TD
    Entry["Public entry point"] --> Inference["Inference"]
    Entry --> Implementations["Implementations"]
    Implementations --> Inference
    Implementations --> Models["Models"]
    Inference --> Models
```

## Inference lifecycle

```mermaid
flowchart TD
    A["Input"] --> B["Possibility storage"]
    B --> C["Possibility search"]
    C --> D{"Work available within budget?"}
    D -->|Yes| E["Relation evaluation"]
    E --> I["Concept recognition"]
    I --> F["Semantic evaluation"]
    F --> G["Result storage"]
    G --> C
    D -->|No| H["Result retrieval"]
```

| Responsibility | Boundary |
| --- | --- |
| Input | Supply possible concepts and connections without executing meanings |
| Possibility storage | Retain alternatives and dependencies without expanding their full product |
| Relation evaluation | Evaluate operand requirements using branch-local attribute ownership |
| Concept recognition | Weight existing/new interpretations and inferred attributes, using relation results as contextual evidence |
| Possibility search | Select compatible combinations to evaluate next |
| Semantic evaluation | Execute selected operations and compare meanings with memory |
| Continuation | Pass an evaluated world to the next input while its siblings remain pending |
| Result retrieval | Return evaluated candidates and completion status |

Ordinary, incremental and budgeted execution share this flow. Time budgets and
priority queues belong to execution, not the concept model or weight equations.
The search strategy controls work order; it never compensates candidate weights.
The language adapter extends observed prefixes; the core supplies provisional
meaning weights using the same rules as completed interpretations. Those weights
guide further exploration without publishing facts or adding another factor.
Input preparation is shared work, while value-dependent priorities belong to
the selected memory world. [Incremental understanding](incremental-understanding.md)
defines how prefix factors are replaced as observations arrive.

Relation evaluation returns fitness, including when an attribute is missing.
Concept recognition owns the alternatives and their weights. A concept with no
outer slot still participates in recognition. Formations covering the same input
extent supply competing interpretations; an existing compound can therefore
lower the weight of a new atomic interpretation of that extent. Project only
dependencies affecting this calculation and preserve shared selections. Choices
that change neither ownership nor recognition do not need a Cartesian product.

## Rules and implementation strategies

Core interfaces expose retained alternatives, dependency information, computed
meanings and resumable work. Concrete stores, search strategies, schedulers and
comparison caches implement these interfaces.

Indexing, memoization, batching and vectorization may improve execution without
changing meanings, alternatives or raw weights. Direct implementations remain
available for small specification tests. Equality of cached computations does
not imply equality of worldlines.

## Computing meaning

A defined or formed concept holds attribute axes with signed numeric values.
Inheritance resolves those attributes through the same rule. A concept's own ID
is an implicit attribute; labels describe inheritance rather than separate
comparison scores.

Slot expressions identify operations and operands. The shared semantic evaluator
computes each result, which becomes a value in its selected world. Reading a
stored value does not replay the operation. Provenance remains distinct from
that value.

Comparison uses requested attributes, inherited information and relative
resolution. Already-computed numeric coordinates are preserved. Parent paths
supply information scales; they do not reconstruct coordinates removed by an
operation. See [scoring](scoring.md) and [semantic operations](semantic-operations.md).

## Memory and inferred concepts

Only the common prefix before a fork is shared. Later facts, concept existence
and parent hypotheses belong to individual worlds. Identical facts never cause
worlds or weights to merge.

Registering an unknown description makes it available to interpretation; it does
not publish an individual or observed attributes. Parent inference proposes
existing concepts that explain observed attribute ownership. It also retains
the no-parent alternative. Static vocabulary remains unchanged.

Each input retains the facts and comparison operands needed to reevaluate its
weight if inferred inheritance changes. Reevaluation replaces the affected
factors. It does not replay writes, count the input again or use later facts as
if they had been available earlier.

## Partial results

An evaluated outcome can continue immediately. It retains its raw weight rather
than waiting to divide an incoming weight among sibling outcomes. New-concept
weights still need the best eligible existing fit for their comparison scope.

Result normalization concerns evaluated alternatives and does not certify
complete confidence. Finalizing a request publishes its evaluated statement
worlds, including when the exploration budget is exhausted. Explicitly pausing
retains pending work; cancellation preserves previously published memory.
A question or verification does not invalidate another interpretation. Each
world continues independently. Answer selection reads evaluated candidates;
publication stores evaluated statement worlds. Neither operation decides the
other interpretation's validity.

## Shared results and world priorities

A shared input calculation excludes the incoming world's weight. Exploration
combines that input contribution with each world's own weight. Equal facts can
reuse a calculation, but cannot replace one world's priority with another's.

Inference ports live under `inference/ports`; model-facing knowledge contracts
remain in models to preserve inward dependencies. Language models contain the
lexicon and grammar; parsing and data loading are technical implementations.
Unit tests mirror the package and layer they exercise. Formation evaluation uses
one shared relation/recognition context and one meaning-application boundary;
search strategies select formations without reimplementing those stages.

## Connection validity

The relational model owns connection, argument replacement and validation for
both pending and completed formations. Search selects positions and order; it
does not implement another acceptance rule or repair a rejected connection by
writing arguments directly. Completing an operand can change its exposed result
shape without invalidating the connection through which its target was shared.
Validation checks that connection and the shared target together. It does not
reconstruct a completed formation by replaying binding against already-bound
children. A conflicting shared target remains invalid.

Prediction: incrementally completing a nested property and assembling the same
completed property bottom-up produce equal validity, meanings and weights.
Counterexample: changing only one of two shared targets must be rejected. All
search routes use this rule before evaluating completed meanings.

Connection indexes obtain possible operand shapes from the relational model,
including inherited pending results and shared-target operation contracts.
They do not return every pending formation for every requested shape. Candidate
retrieval still leaves target compatibility to binding. A pending result that can
become a requested shape must remain available; an unrelated pending result
must not be offered merely because it is incomplete.
