"""Find broadest explanations of each observed subset of attribute ownership."""


def parent_candidates(space, axes, *, exclude=frozenset()):
    if not axes:
        return ()
    concepts = space.concepts
    owned = {
        key: set(axes) & concept.resolved_attributes(concepts).keys()
        for key, concept in concepts.items()
        if key not in exclude
    }
    return tuple(
        sorted(
            key
            for key, explained in owned.items()
            if explained
            and not any(
                explained <= owned.get(parent, set())
                for parent in concepts[key].identities(concepts)
                if parent != key
            )
        )
    )
