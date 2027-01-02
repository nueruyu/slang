"""Reuse comparisons only across identical reachable facts."""

from slang_core.inference._concept_lookup import StoredConceptComparison


class CachedConceptComparison(StoredConceptComparison):
    def __init__(self, state):
        super().__init__(state)
        self._inputs = {}
        self._fits = {}

    def compare(self, term, address, local):
        if not local:
            return super().compare(term, address, local)
        pair = term, address
        if pair not in self._inputs:
            self._inputs[pair] = tuple(self.dependencies(term, address))
        signature = tuple(
            (key, local[key]) for key in self._inputs[pair] if key in local
        )
        key = pair, signature
        if key not in self._fits:
            self._fits[key] = super().compare(term, address, local)
        return self._fits[key]
