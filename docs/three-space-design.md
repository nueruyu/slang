# Meaning, time and alternative interpretations

This document records design intent. [Architecture](architecture.md) describes
the implementation. Treat the experiments below as hypotheses.

## Decisions

- A concept has a scalar specificity. Its sparse coordinates refer to other
  concepts and give the strength of each property. These are distinct from
  the probability of selecting an interpretation. At the finest resolution
  a concept denotes itself with strength one, even without a stored self edge.
- Compare near the most specific level both sides can support. For example,
  when comparing "it" with "cat", a strong match on a broad property can
  still contribute little to the answer. Missing coordinates remain unknown.
  Aggregate properties with relevance weights and temporal elements with
  importance weights. Avoid applying a relevance factor twice.
- Keep alternative senses and alternative cluster boundaries separate.
  A single sense can have several simultaneous properties. Split meanings
  that compete for the same occurrence. Preserve uncertainty until output.
  Low fit is not a logical contradiction and must not erase input history.
- Temporal patterns describe recurring ordered shapes. Each element has
  importance. Each connection has direction, a distance range and strength.
  An ordered path suffices for storage initially. Overlapping paths can
  represent a graph. A shared observation must retain a consistent sense
  across a join. Keep temporal distance decay and a temporary dialogue
  boundary guard while the pattern inventory is incomplete.

## Experiments and acceptance criteria

1. Separate observed agreement, coverage and specificity. Check missing,
   weak and fully unsupported evidence independently. Test comparisons
   across unequal hierarchy depths in both directions.
2. Express shared properties and dialogue markers as ordinary elements.
   Compare existing and migrated scores before tuning link strengths.
   Migration weights are provisional, not learned probabilities.
3. Measure retrieval separately from ranking. Record whether a distant
   subject is in memory, survives coarse selection and reaches the answer.
   Compare exact matches and semantic answers on fixed histories.
4. For each axis and level, report the weighted mean and variance conditional
   on defined values, plus their share of candidate mass. Do not infer high
   certainty from low variance with little coverage. Measure before using
   dispersion to reject outputs.

## Open design

For overlapping paths, first test two paths sharing an observation.
Joining them must not double its evidence, combine incompatible senses,
or discard alternatives at a branch. Compare alternative ways of combining
edge support against a single equivalent longer path. The normalization,
search budget and criteria for learning paths from text remain open.
