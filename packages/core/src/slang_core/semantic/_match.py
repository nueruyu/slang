"""Directional overlap of calibrated information and observed attributes."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import fsum

from ._composition import Composition
from ._concept import Concept
from ._fit import SemanticFit
from ._scale import additional_bits, direct_bindings, direct_refinements, value_range
from ._space import SemanticSpace, TurnProjections


@dataclass
class _Profile:
    bits: dict[tuple[str | None, str | int, str], float] = field(default_factory=dict)
    coordinates: dict[tuple[str | None, str | int], float] = field(default_factory=dict)
    bindings: set[tuple[str, str]] = field(default_factory=set)
    excluded: set[tuple[str, str]] = field(default_factory=set)
    scopes: set[str | None] = field(default_factory=set)

    def has_unscaled_values(
        self, space: SemanticSpace, fields: dict[str, set[str]]
    ) -> bool:
        if not self.bindings:
            return False
        calibrated = {(scope, child) for scope, child, _ in self.bits}
        return any(
            key in fields
            and (key, value) not in calibrated
            and value_range(space, value, key) is None
            for key, value in self.bindings
        )

    def constraints(self, space: SemanticSpace):
        """Only independent requests carry mass. All ancestors can supply evidence."""
        if not self.bindings:
            return self.coordinates
        # A compound name adds no structural condition beyond its parents
        # and values unless it contributes an independent refinement.
        independent = {child for scope, child, _ in self.bits if scope is None}
        subject = set()
        for scope, key in self.coordinates:
            if scope is not None:
                continue
            node = space.concepts.get(key)
            if node and node.labels and node.attributes and key not in independent:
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
        self._record(space, concept, scope, strengths)
        if reference is not None and not value:
            # Inherit the selected axis's own information without reopening
            # unrelated paths from the subject into its ancestors.
            axis = space.concepts[reference]
            inherited = {
                k: v * strengths[reference]
                for k, v in axis.identities(space.concepts).items()
            }
            self._record(space, axis, scope, inherited)

    def _record(self, space, concept, scope, strengths):
        for key, strength in strengths.items():
            node = concept if key == concept.id else space.concepts[key]
            links = node.labels.intersection(strengths)
            for parent in direct_refinements(space, links):
                activation = strength * node.parent_links.coordinates[parent]
                bits = additional_bits(space, node, parent) * activation
                if not bits:
                    continue
                feature = scope, key, parent
                self.bits[feature] = max(self.bits.get(feature, 0.0), bits)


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
        for scope, child, parent in tuple(result.bits):
            if scope is not None and (None, scope) in result.coordinates:
                result.bits.pop((None, child, parent), None)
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
    requested, actual = request.bits, candidate.bits

    # An inherited ID is its own axis. Only a bound field groups different
    # values into one requested axis. Other details affect specificity alone.
    within = _requested_union(space, requested, actual, fields)
    union = fsum(
        max(requested.get(k, 0.0), actual.get(k, 0.0))
        for k in requested.keys() | actual.keys()
    )
    specificity = fsum(within.values()) / union if requested else 0.0

    observed = actual
    if (
        not requested
        or request.has_unscaled_values(space, fields)
        or candidate.has_unscaled_values(space, fields)
    ):
        # Compare one representation throughout. Never mix counts with bits.
        requested = request.constraints(space)
        actual = candidate.coordinates
        observed = candidate.constraints(space)

    total = fsum(requested.values())
    known = fsum(mass for key, mass in requested.items() if key[0] in candidate.scopes)
    signed = _signed_overlap(
        requested, actual, observed, fields, request.excluded ^ candidate.excluded
    )
    return SemanticFit(signed / known if known else None, known / total, specificity)


def _signed_overlap(requested, actual, observed, fields, opposed):
    """Only residuals on the same requested property can oppose each other."""
    shared = defaultdict(list)
    missing = defaultdict(list)
    supplied = defaultdict(list)
    for key, mass in requested.items():
        overlap = 0.0 if key[:2] in opposed else min(mass, actual.get(key, 0.0))
        shared[key[0]].append(overlap)
        if key[0] in fields:
            missing[key[0]].append(mass - overlap)
    for key, mass in observed.items():
        if key[0] in missing:
            supplied[key[0]].append(mass)

    # In structural comparisons inherited coordinates can satisfy a request
    # even though only independent constraints count toward supplied mass.
    penalties = []
    for scope, gaps in missing.items():
        remaining = max(0.0, fsum(supplied[scope]) - fsum(shared[scope]))
        penalties.append(min(fsum(gaps), remaining))
    return fsum(v for group in shared.values() for v in group) - fsum(penalties)


def _requested_union(space, requested, actual, fields):
    """Charge alternatives on a requested field, leaving finer details outside."""
    within = requested.copy()
    if not fields:
        return within
    for key, mass in actual.items():
        scope, child = key[:2]
        values = fields.get(scope)
        if not values or any(space.has_axis(child, value) for value in values):
            continue
        within[key] = max(within.get(key, 0.0), mass)
    return within
