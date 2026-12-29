"""Project inherited attributes and local edits into signed information."""

from dataclasses import dataclass, field
from graphlib import TopologicalSorter

from ._composition import Composition
from ._concept import Concept
from ._scale import additional_bits, direct_bindings, direct_refinements, value_range
from ._space import SemanticSpace
from ._vector import SemanticVector, pooled


@dataclass
class _Profile:
    bits: dict[tuple[str | None, str | int], float] = field(default_factory=dict)
    refinements: set[tuple[str | None, str | int]] = field(default_factory=set)
    coordinates: dict[tuple[str | None, str | int], float] = field(default_factory=dict)
    bindings: set[tuple[str, str]] = field(default_factory=set)
    unset: set[str] = field(default_factory=set)
    scopes: set[str | None] = field(default_factory=set)

    children: dict[str, list[tuple["_Profile", float]]] = field(default_factory=dict)

    def unscaled_fields(self, space, fields):
        return {
            key
            for key, value in self.bindings
            if key in fields
            and (key, value) not in self.refinements
            and value_range(space, value, key) is None
        }

    def constraints(self, space: SemanticSpace):
        """Only independent requests carry mass. All ancestors can supply evidence."""
        if not self.bindings:
            return self.coordinates
        # A compound name adds no structural condition beyond its parents
        # and values unless it contributes an independent refinement.
        subject = set()
        for scope, key in self.coordinates:
            if scope is not None:
                continue
            node = space.concepts.get(key)
            if (
                node
                and node.labels
                and any(node.attributes.values())
                and (None, key) not in self.refinements
            ):
                continue
            subject.add(key)
        keys = self.bindings | {
            (None, key) for key in direct_refinements(space, subject)
        }
        return {key: self.coordinates[key] for key in keys if key in self.coordinates}

    def add(
        self,
        space: SemanticSpace,
        concept: Concept,
        scope: str | None,
        *,
        value=False,
        activation=1.0,
    ):
        identities = concept.identities(space.concepts)
        if scope is not None and scope not in identities and not value:
            return
        # An attribute binding can point outside the axis hierarchy.
        reference = scope if scope in identities else None
        strengths = {
            k: v
            for k, v in identities.items()
            if reference is None
            or k == reference
            or k == concept.id
            or space.has_axis(k, reference)
        }
        self.scopes.add(scope)
        for key, strength in strengths.items():
            # Structural comparison uses the selected branch or the bound
            # value. A temporary handle adds no constraint of its own.
            if key == concept.id and key not in space.concepts:
                continue
            if key == concept.id and concept.labels:
                if reference is not None and not value and key != reference:
                    continue
            coordinate = scope, key
            self.coordinates[coordinate] = (
                strength if value and key == scope else strength * activation
            )
        # A selected subject axis includes its own ancestry. Bound values
        # stop at the field, so a color does not also charge the color axis.
        if reference is not None and not value:
            axis = space.concepts[reference]
            strengths.update(
                {
                    k: v * strengths[reference]
                    for k, v in axis.identities(space.concepts).items()
                }
            )
        lengths, steps = _paths(space, concept, strengths)
        if value:
            # Each field uses the increments of its values. A shared prefix
            # contributes once even when one side has several refinements.
            for key, bits in _increments(concept.id, steps):
                pair = scope, key
                self.bits[pair] = activation * bits
        else:
            for key, length in lengths.items():
                if length and key in space.concepts:
                    self.bits[scope, key] = length * strengths[key] * activation
        self.refinements.update((scope, k) for k, (_, _, v) in steps.items() if v)


def _paths(space, concept, strengths):
    nodes = {k: concept if k == concept.id else space.concepts[k] for k in strengths}
    graph = {
        k: direct_refinements(space, node.labels.intersection(strengths))
        for k, node in nodes.items()
    }
    lengths = {}
    steps = {}
    for key in TopologicalSorter(graph).static_order():
        node = nodes[key]
        longest = 0.0
        for parent in sorted(graph[key]):
            increment = additional_bits(space, node, parent)
            strength = node.parent_links.coordinates[parent]
            length = strength * (increment + lengths[parent])
            if length > longest:
                longest = length
                steps[key] = parent, strength, increment
        lengths[key] = longest
    return lengths, steps


def _increments(key, steps):
    activation = 1.0
    while key in steps:
        parent, strength, increment = steps[key]
        activation *= strength
        if increment:
            yield key, activation * increment
        key = parent


def ownership(space, fields):
    """A shared ancestor of two requested fields counts only once."""
    bits = {}
    for axis in sorted(fields):
        node = space.concepts[axis]
        _, steps = _paths(space, node, node.identities(space.concepts))
        for key, increment in _increments(axis, steps):
            bits[key] = max(bits.get(key, 0), increment)
    return bits


def _labels(term):
    if isinstance(term, Composition):
        return term.labels
    if isinstance(term, SemanticVector):
        return {key for key in term.coordinates if isinstance(key, str)}
    return {term}


def information(
    projections, term, axis, overrides=None, resolve=None, path=frozenset()
):
    space = projections.space
    result = _Profile()
    if isinstance(term, SemanticVector):
        # Arithmetic already resolved inheritance. Preserve the signs of
        # the surviving coordinates without replaying the source facts.
        links = {k: 1.0 for k in direct_refinements(space, _labels(term))}
        subject = Concept(-1, SemanticVector(links))
        properties = {k: v for k, v in term.coordinates.items() if isinstance(k, tuple)}
    else:
        subject = projections.concept(term)
        properties = subject.signed_properties(space.concepts)
    for key in subject.identities(space.concepts):
        node = subject if key == subject.id else space.concepts[key]
        result.unset.update(node.attributes)
    if overrides:
        properties = {k: v for k, v in properties.items() if k[0] not in overrides}
        result.unset.update(overrides)
        for scope, values in overrides.items():
            for value, present in values.items():
                properties[scope, value] = present
    result.unset.difference_update(k for k, _ in properties)
    bindings = {}
    # A bound scalar stops at its field. An independent referent retains
    # its own scope, so two endpoints never pool their colors or labels.
    for (key, value), activation in sorted(
        properties.items(), key=lambda item: repr(item[0])
    ):
        if axis is not None and key != axis:
            continue
        child, edits = (value, None)
        if resolve is not None and isinstance(value, int):
            child, edits = resolve(value)
        if child is None:
            continue
        # Resolve the value before deciding whether its ancestry reaches
        # the field. A stored address and its description share one scope.
        bound = {v for v in _labels(child) if v == key or space.has_axis(v, key)}
        if bound:
            for v in bound:
                weight = (
                    child.coordinates[v] if isinstance(child, SemanticVector) else 1
                )
                bindings[key, v] = activation * weight
            continue
        if value in path:
            continue
        if resolve is not None and isinstance(value, str):
            child, edits = resolve(value)
        nested = information(projections, child, None, edits, resolve, path | {value})
        result.children.setdefault(key, []).append((nested, activation))
        result.scopes.add(key)
    for sign in (-1, 1):
        result.bindings.update(
            direct_bindings(space, {k for k, v in bindings.items() if v * sign > 0})
        )
    subject_scope = axis is None or not (result.bindings or result.children)
    if subject_scope:
        result.add(space, subject, axis)
    components = []
    increments = []
    for key, value in sorted(result.bindings):
        projection = _Profile()
        projection.add(
            space,
            space.concepts[value],
            key,
            value=True,
            activation=bindings[key, value],
        )
        result.scopes.update(projection.scopes)
        result.refinements.update(projection.refinements)
        components.extend(projection.coordinates.items())
        increments.extend(projection.bits.items())
    result.coordinates.update(pooled(components))
    result.bits.update(pooled(increments))
    if isinstance(term, SemanticVector):
        # Projection recovers the information weights, not erased coordinates.
        # Only explicit edits may add new values after arithmetic.
        for values in (result.coordinates, result.bits):
            for pair in tuple(values):
                scope, name = pair
                if scope in (overrides or {}):
                    continue
                source = name if subject_scope and scope == axis else pair
                activation = term.coordinates.get(source, 0)
                if not activation:
                    del values[pair]
                else:
                    if source == name:
                        values[pair] = (
                            activation
                            if values is result.coordinates
                            else abs(values[pair]) * activation
                        )
    # Prefer the qualified occurrence so the same refinement can match a
    # property on another subject without contributing twice on this one.
    if axis is None:
        for scope, child in tuple(result.bits):
            if scope is not None and (None, scope) in result.coordinates:
                result.bits.pop((None, child), None)
    return result
