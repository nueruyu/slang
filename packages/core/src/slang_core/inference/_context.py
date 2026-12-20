"""Project evidence onto a reference without changing the joint history."""

from collections import defaultdict

from slang_core.memory import Address, Memory, Support
from slang_core.scoring import context_gain


def reference_evidence(state: Memory, relevant: set[Address]):
    """Keep competing bindings of each observation together.

    Joint histories already contain the likelihood of each included turn.
    Other turns can inform the conditional reading of a single reference.
    No contribution is stored on a vocabulary or heap address.
    """
    observations = defaultdict(set)
    for e in state.observations(relevant):
        observations[e.turn].add(e)
    result = {}
    for turn, evidence in observations.items():
        paths = defaultdict(list)
        for e in evidence:
            for subject, gain in e.gains:
                paths[subject].append((e.log_prior, gain))
        if relevant.intersection(paths) and any(e.affinities for e in evidence):
            result[turn] = {s: context_gain(p) for s, p in paths.items()}
    return result


def projected_context(
    observations: dict[int, dict[Address, float]],
    support: Support,
    choices: set[Address],
):
    """Condition on a shared reference only where that interpretation exists."""
    included = {e.turn for e in support.evidence}
    selected = {s for e in support.evidence for s, _ in e.gains}
    scores = defaultdict(float)
    adjustment = 0.0
    for turn, gains in observations.items():
        if turn in included:
            continue
        bound = selected.intersection(gains)
        if bound:
            # Marginalize possible references without repeating this turn.
            adjustment += context_gain(
                [
                    (e.log_prior, gains[s])
                    for e in support.evidence
                    for s, _ in e.gains
                    if s in bound
                ]
            )
        else:
            for subject in choices.intersection(gains):
                scores[subject] += gains[subject]
    return adjustment, scores
