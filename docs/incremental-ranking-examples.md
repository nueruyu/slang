# Incremental ranking examples

These are provisional expectations for an experiment, written before changing
the search algorithm. They describe which interpretations should become useful
as words arrive. They are not new weight equations, grammar rules, or claims
about the current implementation.

The examples use the existing spatial-world vocabulary. A prefix is evaluated
using only its observed words and the explicitly supplied initial memory.
Expected interpretations never guide search. A successful final answer alone
does not establish that the intermediate interpretations were appropriate.

## How to read the expectations

An upper group contains interpretations worth exploring first. Membership does
not prescribe an exact rank or equal numeric weights. Where evidence does not
distinguish meanings, no unique leader is required. Lower-ranked interpretations
remain possible, including new concepts and newly inferred attributes.

Relation expectations specify connections, operands and pending slots. Meaning
expectations specify the result of the connections already supplied and its
compatibility with the initial memory. An unfilled operand is pending, not
evidence of a semantic mismatch. A noun description alone does not establish
whether a general concept or a particular individual is intended.

The experiment measures whether available semantic results can influence the
next work selected. It does not require all meanings to be computed before
accepting another word. It must not add the same comparison evidence again
merely because another word arrived.

## A. A modifier followed by a statement

Input: `red cup is light`. Initial memory: no observed facts.

| New word | Observed prefix | Expected upper relation group | Meaning and retained alternatives |
| --- | --- | --- | --- |
| `red` | `red` | A red modifier awaiting its target; red as a standalone concept also remains | No cup or other unseen target is introduced. No unique leader is required. |
| `cup` | `red cup` | Red modifying cup should be readily available in the upper group | A cup with red on its color attribute. A new concept for the whole phrase and general-versus-individual interpretations remain possible. |
| `is` | `red cup is` | The formed red-cup meaning supplies the target; the predicate is pending | Preserve the red-cup meaning. No predicate property has arrived yet. |
| `light` | `red cup is light` | Light supplies a property of the red cup | Retain both a lightweight red cup and a bright red cup in the upper group; the input provides no reason to demand a unique winner between them. |

The complete red-cup connection should not be displaced solely because the
statement still lacks its predicate. Equivalent connection groupings may be
retained; the expected property is that the formed target participates in the
next operation. The literal-concept use of `is` is a separate interpretation,
not an additional subject meaning inside its operator interpretation.

## B. The same question in two memories

Input: `light cup where?`.

- Memory W: one cup in the kitchen, known to be lightweight.
- Memory B: one cup in the kitchen, known to be bright.

The memories differ only in the supplied property. An unspecified property is
not an explicit negation. These memories are separate test runs.

| New word | Expected relation progression | Meaning expectation with W | Meaning expectation with B |
| --- | --- | --- | --- |
| `light` | Keep property meanings awaiting a target, and standalone light meanings | No unique leader required | No unique leader required |
| `cup` | Light can modify cup; compare the resulting descriptions in their own possibilities | The lightweight-cup interpretation matching the remembered cup should enter the upper group | The bright-cup interpretation matching the remembered cup should enter the upper group |
| `where` | The formed cup description supplies the target of a location question | The matching lightweight-cup interpretation supports kitchen | The matching bright-cup interpretation supports kitchen |
| `?` | Recognize the end of the question | Preserve the leading interpretation and its answer | Preserve the leading interpretation and its answer |

Both runs answer kitchen, so correctness must include the interpreted property,
not just the output word. Unmatched descriptions and new-concept possibilities
remain available. Repeat both runs with lexical meanings in reversed declaration
order; the expected meanings do not change.

This is a ranking hypothesis about descriptions matching memory, not a rule
that any assertion inconsistent with memory must lose. New observations may
describe a different object or change a remembered property.

## C. A later operand distinguishes earlier meanings

Input: `light cup move from garden to office`.

Initial memory contains two distinct cups in the same world:

- Cup A is lightweight and in the kitchen.
- Cup B is bright and in the garden.

These are simultaneous objects, not facts pooled from alternative worlds.
The ordinary grammar defines `from` as a source premise of the movement.

| New word | Observed prefix | Expected upper relation group | Meaning and ranking expectation |
| --- | --- | --- | --- |
| `light` | `light` | Keep light meanings and pending modifier connections | No cup is yet observed in the input; no unique interpretation is required. |
| `cup` | `light cup` | Light modifies cup | Both lightweight cup A and bright cup B have supporting memory. Retain both without imposing an exact tie. |
| `move` | `light cup move` | The formed cup meaning supplies the moving subject | Keep both subjects while movement operands remain pending. |
| `from` | `light cup move from` | A source location is pending | Do not infer garden or office before those words arrive. |
| `garden` | `light cup move from garden` | The source premise is now available; a destination can still follow | Within the existing-cup interpretations, the bright cup in the garden gains support over the lightweight cup in the kitchen. Make this usable before the destination arrives. |
| `to` | `light cup move from garden to` | Preserve subject and source; wait for destination | Keep the source-based preference; do not execute a movement without its destination. |
| `office` | `light cup move from garden to office` | Complete the movement relation | The bright cup moving from garden to office is the supported existing-cup interpretation. Other subjects and a new cup remain possible. The destination is an update, not evidence that the cup was already in the office. |

This case tests revision of an earlier lexical preference from a later operand.
It also distinguishes a genuine premise from a newly asserted result. It does
not require memory evidence to choose a subject with certainty.

## D. An unknown subject acquires an existing attribute

Input: `unseen move to kitchen`. Initial memory: no observed facts; `unseen` is
not in the supplied vocabulary.

| New word | Observed prefix | Expected upper relation group | Meaning and retained alternatives |
| --- | --- | --- | --- |
| `unseen` | `unseen` | Retain an unknown concept in the roles supplied by the grammar | Its description starts without invented attributes or a selected parent. |
| `move` | `unseen move` | The unknown concept can be the moving subject; movement operands remain pending | Retain the possibility of introducing the existing location attribute when required. Missing ownership must not remove every usable subject interpretation. |
| `to` | `unseen move to` | Wait for a destination while retaining the subject | No destination value is invented. |
| `kitchen` | `unseen move to kitchen` | Kitchen supplies the destination of the movement | The unknown subject can acquire location kitchen. Kitchen does not become the moving subject in that interpretation. Parent hypotheses and the no-parent possibility remain distinct. |

No exact ranking of possible parents is specified here. This case primarily
checks that prioritization does not erase an unknown but usable subject.

## E. Eight pending modifiers

Input: `light light light light light light light light cup where?`. Run once
with memory W and once with memory B from case B, in both lexical orders.

| Word position | Newly observed word | Expected relation progression | Meaning available for prioritization |
| ---: | --- | --- | --- |
| 1 | `light` | Retain modifier and standalone meanings | No target for the modifier yet |
| 2 | `light` | Retain two pending modifiers as one possible continuation | No cup has arrived; neither light meaning is forced |
| 3 | `light` | Retain the three-modifier continuation | Same pending-target constraint |
| 4 | `light` | Retain the four-modifier continuation | Same pending-target constraint |
| 5 | `light` | Retain the five-modifier continuation | Same pending-target constraint |
| 6 | `light` | Retain the six-modifier continuation | Same pending-target constraint |
| 7 | `light` | Retain the seven-modifier continuation | Same pending-target constraint |
| 8 | `light` | Retain the eight-modifier continuation | Same pending-target constraint |
| 9 | `cup` | Cup can complete all eight nested modifiers | The all-lightweight interpretation is useful with W; the all-brightness interpretation is useful with B. Mixed meanings remain possible. |
| 10 | `where` | Use the formed cup meaning as the question target | A matching remembered cup supports kitchen. Record which eight meanings supplied that target. |
| End | `?` | End the question | Preserve the interpretation and answer; do not wait for all alternatives. |

Each pending modifier need not acquire a new individual. Repeating a fitting
modifier must not reduce its relation weight through competitor-count division,
nor create extra evidence of identity. All eight occurrences must be accounted
for: silently dropping modifiers does not satisfy the expected interpretation.

## F. A possible name made from known words

Input: `red blue is light`. Initial memory: no observed facts.

| New word | Observed prefix | Possibilities that must remain |
| --- | --- | --- |
| `red` | `red` | A red modifier, the standalone red concept, and new-concept possibilities |
| `blue` | `red blue` | A compositional reading and one new concept spanning both words |
| `is` | `red blue is` | Both target interpretations can wait for a property |
| `light` | `red blue is light` | The whole-phrase concept can acquire a light-related property; compositional alternatives remain |

There is no required winner between a newly coined name and a compositional
reading in this context. This guards against defining success as always
preferring the ordinary modifier chain. Additional context would be needed to
establish a particular name's meaning.

## Verification sequence

1. Start with A, B and D. They cover a pending operand, memory-dependent meaning
   and unknown-attribute inference using short inputs.
2. Add C to test whether a later operand changes the priority of an earlier
   meaning while the overall relation is still incomplete.
3. Scale B to E and repeat the lexical-order controls. Include F as a retention
   counterexample to an overly greedy search.

At every word, record the observed prefix, initial memory, pending connections,
computed meanings and their available factors. Keep an unevaluated factor
distinct from zero. Record membership in the expected upper group, conflicting
leaders, and alternatives retained for later work. Do not invent a combined
ranking if the implementation has not calculated one.

For performance, measure elapsed work after each newly supplied word and total
elapsed work until the intended interpretation and answer reach the upper
group. Input delivery delays are excluded. Also measure uninterrupted complete
input for comparison. Do not compare an early answer with exhaustive completion
or require every alternative to be enumerated.

Classify a mismatch before changing anything:

| Observation | Question to investigate |
| --- | --- |
| Expected interpretation is absent | Was it never represented, removed, or merely not reached within the budget? |
| Interpretation exists but has low weight | Which existing factors lower it, and does the example actually provide the assumed evidence? |
| High-weight interpretation is explored late | Does work selection use the evaluation already available? |
| Preference depends on declaration order | Are equal candidates being explored fairly enough to expose meaningful differences? |
| Several meanings remain equally defensible | Keep an upper group instead of inventing a unique expected winner. |

## Current baseline boundary

The current incremental input interface can append words and expose connected
forms and computed meanings. Its inspection path does not supply the complete
memory-weighted ranking of a still-open input. Starting the resumable world
evaluation closes that input to further words. Semantic results also do not
currently feed a new priority back into the relation search for that prefix.

Consequently, prefix inspection can establish presence, pending operands and
available relation factors. It cannot yet establish the full progression
specified above. A fresh complete evaluation of each prefix would be a useful
separate baseline, but it must not be reported as continuous understanding.
The continuation experiment likewise tests complete supplied input; it has
not implemented these word-by-word feedback expectations.
