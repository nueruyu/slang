# Conceptual model

An observation can have several interpretations before anything changes
in memory. Three spaces describe different aspects of the same input.

| Space | Question | Example |
| --- | --- | --- |
| Semantic | What properties can hold together? | A cup can be blue and red. |
| Relational | What can connect, and what does the connection do? | A position relates a subject to a location. |
| Possibility | Which readings exclude one another? | A mention of a crane might refer to a bird or a machine. |

```mermaid
flowchart TD
    O["Observation"] -->|contains| I["Alternative interpretations"]
    S["Semantic space"] -->|concepts and attributes| I
    R["Relational space"] -->|bindings and operations| I
    P["Possibility space"] -->|compatible choices and weights| I
    I --> E["Effects within each interpretation"]
    M["Memory before observation"] --> X["Evaluate each reading"]
    E --> X
    X -->|statement| W["Updated branch-local facts"]
    X -->|question| Q["Answer candidates"]
```

## Meaning and connection

A concept is one coherent meaning. A dog can be both a mammal and a pet.
Both labels belong on one concept. A river bank and a financial institution
need distinct concepts even when a language uses the same spelling.
Otherwise evidence about a river could support a claim about a loan.

A shape describes how an occurrence can connect to others. Each slot
constrains a related occurrence and can carry an operation. The adapter
defines how to find those connections. English uses word order and
grammatical categories. The core can also receive
[fully specified interpretations](architecture.md#using-core-without-text).

## Alternatives and memory

An observation groups competing readings of one input. Effects within
one reading apply together. Every reading starts from the same preceding
memory and sees only compatible facts. Consider two possible assignments
of a cup and a key to rooms.

```mermaid
flowchart TD
    F["Shared fact — cup is red"] --> A["Reading A"]
    F --> B["Reading B"]
    A --> MA["Cup in kitchen, key in garden"]
    B --> MB["Cup in garden, key in kitchen"]
    MA --> NA["After moving key to office — cup in kitchen"]
    MB --> NB["After moving key to office — cup in garden"]
```

Initially no reading puts both objects in the kitchen. Choosing a room
independently for each object would invent that result. After an explicit
move in both branches, the key's location is shared. The cup's location
still differs. A question about its color can be answered throughout.

The diagram shows logical alternatives. Memory shares common facts and
keeps correlated differences together. It stores the current consequences
of observations without recording a replayable timeline. Replacing memory
starts a fresh session. [Open descriptions](dataset.md#resolving-a-description-in-memory)
can introduce distinct addresses for identical descriptions. A fixed
construction still reuses its address. General cross-observation identity
remains open.

## Updating and reading

- Omitting an update preserves the previous value in that branch.
  Clearing an attribute masks it. Assigning a new value replaces it.
- Removing one member preserves other members. Explicit removal can mask
  an inherited value. Adding the member again cancels its removal.
  An unrelated positive fact alone cannot prove a negative.
- Arithmetic needs both inputs. A missing operand prevents a partial
  update in that reading. Other viable readings remain eligible.
- An accepted statement can leave several branches open. A question
  requires agreement across supported readings. A leading
  [candidate weight](scoring.md) alone cannot settle it. The language
  adapter also needs a lexical form to render the agreed value.
