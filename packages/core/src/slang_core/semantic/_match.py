"""Directional overlap of calibrated information and observed attributes."""

from dataclasses import dataclass, field
from math import fsum

from ._composition import Composition
from ._concept import Concept
from ._fit import SemanticFit
from ._scale import additional_bits, direct_bindings, direct_refinements
from ._space import SemanticSpace, TurnProjections


@dataclass
class _Profile:
    bits: dict[tuple[str | None, str | int, str], float] = field(default_factory=dict)
    coordinates: dict[tuple[str | None, str | int], float] = field(default_factory=dict)
    bindings: set[tuple[str, str]] = field(default_factory=set)
    scopes: set[str | None] = field(default_factory=set)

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


def _information(projections, term, axis):
    space = projections.space
    subject = projections.concept(term)
    result = _Profile()
    result.bindings = direct_bindings(
        space,
        (
            (key, value)
            for key, value in projections.properties(term)
            if axis is None or key == axis
        ),
    )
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
) -> SemanticFit | None:
    request = _information(projections, left, axis)
    if not request.scopes:
        return None
    candidate = _information(projections, right, axis)
    requested, actual = request.bits, candidate.bits
    parts = []
    specificity = 0.0
    if requested:
        union = fsum(
            max(requested.get(k, 0.0), actual.get(k, 0.0))
            for k in requested.keys() | actual.keys()
        )
        specificity = fsum(requested.values()) / union
        fit = _overlap(requested, actual, candidate.scopes, specificity)
        # Refining an edge into several steps does not create more scopes.
        parts.append((fit, len({scope for scope, _, _ in requested})))

    # A missing scale never adds bits. Retain the requested value as a
    # structural observation, even when other refinements are calibrated.
    unscaled = request.bindings - {(scope, child) for scope, child, _ in requested}
    if unscaled:
        structural = _overlap(
            {key: request.coordinates[key] for key in unscaled},
            candidate.coordinates,
            candidate.scopes,
            specificity,
        )
        parts.append((structural, len(unscaled)))
    if not parts:
        return _overlap(
            request.coordinates, candidate.coordinates, candidate.scopes, 0.0
        )
    if len(parts) == 1:
        return parts[0][0]
    return SemanticFit.combine(parts)


def _overlap(requested, actual, scopes, specificity):
    total = fsum(requested.values())
    known = fsum(mass for key, mass in requested.items() if key[0] in scopes)
    common = fsum(min(mass, actual.get(key, 0.0)) for key, mass in requested.items())
    return SemanticFit(common / known if known else None, known / total, specificity)
