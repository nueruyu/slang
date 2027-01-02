# Conceptual model

See [domain terminology](terminology.md) and the [possibility-evaluation
boundary](possibility-evaluation.md). Measured scope and remaining limits are
recorded in [production validation](production-feedback.md).

An observation can have several interpretations before anything changes
in memory. Three spaces describe different aspects of the same input.

| Space | Question | Example |
| --- | --- | --- |
| Semantic | What properties can hold together? | A cup can be blue and red. |
| Relational | What can connect, and what does the connection do? | A position relates a subject to a location. |
| Possibility | Which readings exclude one another? | A mention of a crane might refer to a bird or a machine. |

```mermaid
flowchart TD
    O["Observation"] --> A["Possible interpretations"]
    S["Semantic space"] -->|Meanings| A
    R["Relational space"] -->|Connections| A
    A --> P["Possibility space"]
    M["Compatible prior facts"] --> P
    P -->|Statement| W["Branch-local updates"]
    P -->|Question| Q["Answer candidates"]
```

## Meaning and connection

A concept is one coherent meaning. A dog can be both a mammal and a pet.
Both labels belong on one concept. A river bank and a financial institution
need distinct concepts even when a language uses the same spelling.
Otherwise evidence about a river could support a claim about a loan.

### What a concept inherits

Labels point to parents. Following those links supplies inherited attributes.
Every concept also has an implicit attribute for its own ID. A label string
has no independent weight just because it appears in a definition.

```mermaid
flowchart TD
    C["Cup"] -->|Parent link| A["Artifact"]
    A -->|Parent link| P["Physical object"]
    C -->|Own ID| M["Meaning of cup"]
    A -->|Inherited ID| M
    P -->|Inherited attributes| M
    M --> R["Meaning of red cup"]
    V["Red"] -->|Value on color axis| R
    I["Compound ID"] --> R
```

A cup can carry red on its color axis without inheriting every property
of the standalone concept red. The scope of a value matters.

### Named and formed concepts

```mermaid
flowchart TD
    N["Named red cup"] -->|Vocabulary ID| A["Concept"]
    F["Cup modified by red"] -->|Turn-local ID| B["Materialized concept"]
    A --> L["Parent cup"]
    B --> L
    A --> V["Color includes red"]
    B --> V
    L --> M["Shared comparison rules"]
    V --> M
```

Equivalent descriptions should supply the same evidence even when their
IDs differ. The ID lets the engine refer to a concept. It does not establish
that two mentions refer to the same individual. The design goal is to use
general concept operations for reference across modalities.

Resolution depends on the inheritance path. A request for a cup can fully
match a red cup because the request leaves color open. Finer detail cannot raise
specificity above the requested resolution. Reversing the request leaves
the color unanswered. The
[scoring model](scoring.md) gives the current quantitative interpretation.

### Connections, operations and values

A shape describes how an occurrence can connect to others. Each slot
constrains a related occurrence and can carry an operation. The adapter
defines how to find those connections. English uses word order and
grammatical categories. The core can also receive
[fully specified interpretations](development.md#core-input).

An operation specifies how to calculate a meaning from selected inputs.
Binding its slots identifies the concrete target and operand. The evaluated
result is an attribute value, held separately from the operation and its inputs.
Different operations can produce the same value; their provenance remains
available when comparing interpretations. Reading a stored result does not
execute its operation again.

```mermaid
flowchart TD
    S["Subject and location"] --> B["Bind slots"]
    O["Slot expression"] --> B
    B --> V{"Applicable in this branch?"}
    M["Branch facts"] --> V
    V -->|Yes| E["Evaluate expression"]
    E --> U["Store each result in its possibility"]
    V -->|No| X["No partial write"]
```

Slots select operands and [expressions](dataset.md#slot-expressions).
Each coordinate has one finite signed numeric value in each possibility.
The same value is retained through formation, memory and comparison. Zero separates
the two directions. An omitted coordinate supplies zero to arithmetic.

| Operation | Result on one coordinate |
| --- | --- |
| INTERSECT | The weaker magnitude with the common sign, or zero if signs differ |
| UNION | The strongest value in each represented direction. Opposite signs yield two possibilities |
| ADD | The sum, without clipping |
| MULTIPLY | The product, including multiplication by a scalar |

A connected UNION expression makes one choice per conflicting coordinate.
For example, both groupings of `0.5, 1, -1` yield `1` and `-1`. Adding
`2` to those results yields `3` and `1`. No sign restriction survives
the expression. These operators assign no probabilities and never merge paths.
The [equations and worked examples](semantic-operations.md) specify the
coordinate calculation separately from the weights of possibilities.
A modifier and a predicate use the same field operation. In `red cup is
not red`, the operand changes sign, the color field stays in place, and
the two possible signs of red remain separate.

## Alternatives and memory

An observation groups competing readings of one input. Operations within
one reading apply together. Each reading extends one parent at a time
and can see only that parent’s facts. Consider two possible assignments
of a cup and a key to rooms.

```mermaid
flowchart TD
    F["Shared fact — cup is red"] --> A["Reading A"]
    F --> B["Reading B"]
    A --> MA["Cup in kitchen, key in garden"]
    B --> MB["Cup in garden, key in kitchen"]
    MA --> NA["After moving key to office — cup in kitchen"]
    MB --> NB["After moving key to office — cup in garden"]
    NA --> CA["A / Cup and key in office"]
    NB --> CB["B / Cup and key in office"]
```

Initially no reading puts both objects in the kitchen. Choosing a room
independently for each object would invent that result. Moving the key to the
office writes its location separately in each branch. Moving the cup
there too gives both branches the same facts. A and B still have separate
memories and weights. Each can branch again on the next observation.

Only the prefix preceding a fork can be shared. Memory stores the current
consequences of observations. It also retains comparison inputs for reevaluating
world weights when an inferred parent changes; operations are not replayed.
Replacing memory starts a fresh session. Identical constructions can occupy distinct
addresses. A write can refer to a previous subject or establish another
one with the same description. The [concept-selection factors](scoring.md#choosing-a-subject-for-a-read-or-write)
weight these alternatives using the current attributes in each history.
For example, after `cup at kitchen`, the statement `red cup at garden`
can update that cup or introduce another. Both readings put a red cup in
the garden. Only the second leaves the original cup in the kitchen.
Reads and writes compare descriptions against subjects visible in each
world, including subjects with different direct labels. A read can also
retrieve an explicitly requested vocabulary fact. A query treats the
fresh alternative as an unanswered request and allocates nothing. Exact
verification of a stated proposition remains distinct from retrieval.
An operation can introduce its destination attribute on the selected subject.
An absent field supplies an empty vector to the same expression used for a
declared field. The result, including an empty field, belongs only to the
executing possibility. An operand reference does not have to own the target's
attribute: assigning a location does not describe the location's own location.

## Updating and reading

- Omitting an update preserves the previous value in that branch.
  Clearing an attribute masks it. Assigning a new value replaces it.
- A positive and a negative observation of the same value fork under
  UNION. A different value on the same field can coexist with either sign.
- A missing required operand prevents a partial update in that reading.
  Other viable readings remain eligible.
- An accepted statement can leave several branches open. A single-attribute
  question uses the [highest-weight world](scoring.md). Worlds that agree
  do not pool their weights. Tied leaders with different answers or a
  leading unknown leave the question unanswered. Selection preserves
  all alternatives. The language adapter needs a lexical form to render
  the selected value.

## Unknown concepts

Concept recognition evaluates existing and new interpretations. A lexicon can
provide known concepts for an input; existing operations can form compound
concepts. Neither requires an outer slot to be recognized. Connections supply
additional evidence about expected roles and attributes. Operand fitness reports
that evidence without deciding which concepts or attribute inferences to retain.

The possibility of a new concept is weighted against existing interpretations
of the same input extent in the same world's context. A missing attribute can
support an attribute-inference alternative as well as a new concept. These
possibilities remain separate. A compound produced by known operations is not
automatically an uninterpreted new concept.

The language adapter registers an empty description for an unrecognized word
and offers the atomic roles requested by its existing grammar. Grammar still
has to connect the complete input. No operator meaning or attribute axis is invented. Parent hypotheses use
existing concepts and remain separate possibilities. A registry entry associates a spelling with a description;
it does not publish an individual or any observed attributes.

A statement such as `x move to kitchen` can introduce the existing `location`
attribute on a possible subject. Later occurrences reuse the description and
use the ordinary existing-versus-new reference alternatives. They do not force
individual identity. `x where?` considers the remembered location and the
unanswered alternative without writing either one to memory.

Input confidence and concept-selection weights remain separate. A description without a
parent uses the common unknown-scale rule: borrow calibration from the comparison
partner and do not penalize specificity when calibration is unavailable.
A parent hypothesis supplies inherited attributes and the existing relative
scales; it does not copy individual observed values into the definition.

### Inferring parents from examples

Collect the explicitly observed attribute axes for a new description in one
world. A parent candidate can explain any nonempty subset of those axes,
including inherited declarations. Discard a candidate only if an ancestor
already explains its entire subset. Partial ancestors and more complete children
can both remain; an exact-valued child adding no observed axis is redundant.

For example, the current data supplies `physical_object` and `location` as
candidates after `unseen move to kitchen`. Adding `unseen is red` keeps both:
`physical_object` explains position and color, while `location` explains position.
Color-owning concepts can also explain the color subset. Ordinary semantic
comparison weighs these candidates. The possibility with no existing parent remains alongside
the inferred parents. An added axis triggers a fresh candidate search; values
in an existing field do not repeatedly fork the same parent choices.

Examples about different individuals stay separate. Their attribute ownership
can support the shared description, but their values are neither merged into
one individual nor promoted into universal properties. Parent inference uses
only observations in the selected world. Attributes inherited from a guessed
parent never count as further observations supporting that guess.

Parent hypotheses condition the ordinary semantic comparisons for each input.
The world weight is the product of the input factors, including the choices of
which individual each input describes. There is no separate parent score and no
sum of per-individual scores. The same three inputs provide three factors for
all five assignments: one individual, any of the three two-individual patterns,
or three distinct individuals.

Changing a parent replaces the affected input evaluations. Each input keeps
its original confidence and preceding facts; later observations cannot leak
into earlier comparisons. Scores are uncalibrated relative weights. Existing
semantic comparison uses the selected inheritance for reference, field evaluation
and connection scoring.
