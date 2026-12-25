"""Turn-local reuse across worlds with identical reachable reference facts."""


class ReferenceFits:
    def __init__(self, dependencies, compare):
        self._dependencies = dependencies
        self._compare = compare
        self._inputs = {}
        self._fits = {}

    def __call__(self, term, address, local):
        if not local:
            return self._compare(term, address, local)
        pair = term, address
        if pair not in self._inputs:
            self._inputs[pair] = tuple(self._dependencies(term, address))
        keys = self._inputs[pair]
        # An absent override is distinct from an explicit clear.
        signature = tuple((key, local[key]) for key in keys if key in local)
        key = pair, signature
        if key not in self._fits:
            self._fits[key] = self._compare(term, address, local)
        return self._fits[key]
