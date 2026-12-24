"""Directional overlap of calibrated information and observed attributes."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
from math import fsum

from ._composition import Composition
from ._concept import Concept
from ._fit import SemanticFit
from ._scale import additional_bits, direct_bindings, direct_refinements, value_range
from ._space import SemanticSpace, TurnProjections


@dataclass
class _Profile:
    bits: dict[tuple[str | None, str | int], float] = field(default_factory=dict)
    increments: dict[tuple[str, str], float] = field(default_factory=dict)
    refinements: set[tuple[str | None, str | int]] = field(default_factory=set)
    coordinates: dict[tuple[str | None, str | int], float] = field(default_factory=dict)
    bindings: set[tuple[str, str]] = field(default_factory=set)
    excluded: set[tuple[str, str]] = field(default_factory=set)
    scopes: set[str | None] = field(default_factory=set)

    def information(self, multiple):
        """Separate declared values on a field, without repeating their prefixes."""
        if not multiple:
            return self.bits
        return {k: v for k, v in self.bits.items() if k[0] not in multiple} | {
            k: v for k, v in self.increments.items() if k[0] in multiple
        }

    def has_unscaled_values(
        self, space: SemanticSpace, fields: dict[str, set[str]]
    ) -> bool:
        if not self.bindings:
            return False
        return any(
            key in fields
            and (key, value) not in self.refinements
            and value_range(space, value, key) is None
            for key, value in self.bindings
        )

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
                and node.attributes
                and (None, key) not in self.refinements
            ):
                continue
            subject.add(key)
        keys = self.bindings | {
            (None, key) for key in direct_refinements(space, subject)
        }
        return {key: self.coordinates[key] for key in keys}

    def add(
        self, space: SemanticSpace, concept: Concept, scope: str | None, *, value=False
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
            if key == concept.id and concept.labels:
                if reference is not None and not value and key != reference:
                    continue
                if key not in space.concepts:
                    continue
            coordinate = scope, key
            self.coordinates[coordinate] = max(
                self.coordinates.get(coordinate, 0), strength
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
        self._record(space, concept, scope, strengths)

    def _record(self, space, concept, scope, strengths):
        # Resolve each prefix once. A path is extended using its own activation
        # instead of borrowing a stronger route into a shared ancestor.
        nodes = {
            k: concept if k == concept.id else space.concepts[k] for k in strengths
        }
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
                if increment:
                    self.refinements.add((scope, key))
                strength = node.parent_links.coordinates[parent]
                length = strength * (increment + lengths[parent])
                if length > longest:
                    longest = length
                    steps[key] = parent, strength, increment
            lengths[key] = longest
            bits = lengths[key] * strengths[key]
            if bits and key in space.concepts:
                coordinate = scope, key
                self.bits[coordinate] = max(self.bits.get(coordinate, 0.0), bits)

        if scope is not None:
            # Each explicitly bound value is a separate constraint. Trace its
            # strongest path and share common prefixes with other values.
            key = concept.id
            activation = 1.0
            while key in steps:
                parent, strength, increment = steps[key]
                activation *= strength
                if increment:
                    self.increments[scope, key] = max(
                        self.increments.get((scope, key), 0.0), activation * increment
                    )
                key = parent


def _information(projections, term, axis, overrides=None):
    space = projections.space
    subject = projections.concept(term)
    result = _Profile()
    properties = set(projections.properties(term))
    # A later inclusion restores the value. Keep exclusions local to their
    # binding, without negating the subject or its other attributes.
    excluded = {
        pair
        for key in subject.identities(space.concepts)
        for pair in (subject if key == subject.id else space.concepts[key]).exclusions
    } - properties
    if overrides:
        # A cleared attribute masks its inherited values without asserting
        # their negation. Only explicit removals carry negative evidence.
        properties = {pair for pair in properties if pair[0] not in overrides}
        excluded = {pair for pair in excluded if pair[0] not in overrides}
        for scope, values in overrides.items():
            for value, present in values.items():
                (properties if present else excluded).add((scope, value))
    result.excluded = direct_bindings(space, excluded)
    result.bindings = direct_bindings(space, properties) | result.excluded
    if axis is not None:
        result.bindings = {pair for pair in result.bindings if pair[0] == axis}
    if axis is None or not result.bindings:
        result.add(space, subject, axis)
    for key, value in result.bindings:
        result.add(space, space.concepts[value], key, value=True)
    # Prefer the qualified occurrence so the same refinement can match a
    # property on another subject without contributing twice on this one.
    if axis is None:
        for scope, child in tuple(result.bits):
            if scope is not None and (None, scope) in result.coordinates:
                result.bits.pop((None, child), None)
    return result


def match_terms(
    projections: TurnProjections,
    left: str | Composition,
    right: str | Composition,
    axis: str | None = None,
    *,
    candidate_attributes: dict[str, dict[str, bool]] | None = None,
) -> SemanticFit | None:
    request = _information(projections, left, axis)
    if not request.scopes:
        return None
    candidate = _information(projections, right, axis, candidate_attributes)
    fields = defaultdict(set)
    for key, value in request.bindings:
        fields[key].add(value)
    space = projections.space
    opposed = request.excluded ^ candidate.excluded
    multiple = {
        scope
        for profile in (request, candidate)
        for scope, count in Counter(k for k, _ in profile.bindings).items()
        if count > 1
    }
    requested = request.information(multiple)
    actual = candidate.information(multiple)
    wanted = _totals(requested, multiple)
    supplied = _totals(actual, multiple)
    overlap = {k: min(v, actual.get(k, 0.0)) for k, v in requested.items()}
    common = _totals(overlap, multiple)
    competing = _totals(
        {
            (scope, child): bits
            for (scope, child), bits in actual.items()
            if scope in fields
            and not any(space.has_axis(child, v) for v in fields[scope])
        },
        multiple,
    )
    total = fsum(wanted.values())
    extra = fsum(v - common.get(k, 0.0) for k, v in supplied.items())
    within = fsum(max(0.0, v - common.get(k, 0.0)) for k, v in competing.items())
    specificity = (total + within) / (total + extra) if total else 0.0
    if (
        not requested
        or request.has_unscaled_values(space, fields)
        or candidate.has_unscaled_values(space, fields)
    ):
        # Uncalibrated comparisons use independent structural constraints.
        requested = request.constraints(space)
        wanted = _totals(requested)
        supplied = _totals(candidate.constraints(space))
        overlap = {
            k: min(v, candidate.coordinates.get(k, 0.0)) for k, v in requested.items()
        }
        multiple = None
    shared = _totals({k: v for k, v in overlap.items() if k not in opposed}, multiple)
    return SemanticFit(_signed_score(wanted, supplied, shared, fields), specificity)


def _totals(coordinates, additive=None):
    """Pool alternate routes by maximum and independent constraints by sum."""
    groups = defaultdict(list)
    for (scope, _), bits in coordinates.items():
        groups[scope].append(bits)
    return {
        scope: fsum(values) if additive is None or scope in additive else max(values)
        for scope, values in groups.items()
    }


def _signed_score(wanted, supplied, shared, fields):
    """Only residuals on the same requested property can oppose each other."""
    total = fsum(wanted.values())
    if not total:
        return 0.0
    penalty = fsum(
        max(0.0, min(wanted.get(k, 0.0), supplied.get(k, 0.0)) - shared.get(k, 0.0))
        for k in fields
    )
    return (fsum(shared.values()) - penalty) / total
