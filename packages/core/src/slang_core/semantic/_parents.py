"""Find the broadest existing explanations of observed attribute ownership."""


def parent_candidates(space, axes, *, exclude=frozenset()):
    if not axes:
        return ()
    concepts = space.concepts
    owners = {
        key
        for key, concept in concepts.items()
        if key not in exclude
        and set(axes) <= concept.resolved_attributes(concepts).keys()
    }
    return tuple(
        sorted(
            key
            for key in owners
            if not (set(concepts[key].identities(concepts)) - {key}) & owners
        )
    )
