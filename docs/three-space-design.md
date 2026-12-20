# Meaning, relations and alternative interpretations

Time is one possible relation. The temporal experiments below describe design intent. [Architecture](architecture.md) describes
the implementation. Treat the experiments below as hypotheses.

## Current representation

Concepts supply sparse semantic features. Grammatical slots constrain
adjacent constituents and preserve their order. Independent readings
carry competing meanings through execution. A later assertion can
supersede pending changes to the same attribute.

The experiments below describe research questions, including approaches
outside the current implementation.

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
