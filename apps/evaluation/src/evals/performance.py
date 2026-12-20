"""Repeatable dialogue stress probes. Timings exclude trace materialization."""

import gc
import json
import tracemalloc
from statistics import median
from time import perf_counter

from slang_core.memory import ConceptHeap, State
from slang_language import Engine, load_knowledge
from slang_language.language import LexicalSense, Lexicon


def _measure(run):
    times = []
    for _ in range(5):
        start = perf_counter()
        run()
        times.append((perf_counter() - start) * 1000)
    gc.collect()
    tracemalloc.start()
    try:
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return result, {"median_ms": round(median(times), 5), "peak_bytes": peak}


def _static_update():
    from slang_core.semantic import Concept, SemanticVector

    vector = SemanticVector({})
    heap = ConceptHeap({str(i): Concept(str(i), vector) for i in range(10001)})
    heap.commit({(str(i), "0"): "0" for i in range(10000)})
    with heap.temporary():
        address = heap.allocate(vector)
        heap.commit({("10000", "0"): address})

    def update():
        heap.commit({("1", "0"): "1"})
        heap.commit({("1", "0"): "0"})
        return heap.read("10000", "0")

    retained, metrics = _measure(update)
    assert retained == address and heap.meaning(address) == vector
    return metrics


def benchmark():
    knowledge = load_knowledge("datasets/spatial-world")
    report = {}
    for count in (4, 8, 10):
        text = "light " * count + "cup"
        turn, metrics = _measure(lambda: Engine(knowledge).interact(text))
        readings = turn.execution.readings
        assert len(readings) == 2**count and turn.execution.unresolved
        report[f"ambiguity_{count}"] = {
            **metrics,
            "readings": len(readings),
            "expressions": len({r.expression for r in readings}),
            "effect_sets": len({frozenset(r.effects) for r in readings}),
        }

        statement = text + " is red"

        def run_statement():
            engine = Engine(knowledge)
            result = engine.infer(statement)
            return result, engine.memory.state(knowledge).pending

        (result, pending), metrics = _measure(run_statement)
        assert (
            result.execution.unresolved and len(pending) == 1 and len(pending[0]) == 3
        )
        report[f"shared_target_{count}"] = {**metrics, "alternatives": len(pending[0])}

    engine = Engine(knowledge)
    for _ in range(1000):
        engine.interact("mouse is white")
    for question in ("cup where?", "white mouse where?"):
        result, metrics = _measure(lambda: engine.interact(question))
        assert result.output == "unknown"
        report[question] = metrics

    entries = {f"term{i}": (LexicalSense(str(i), 1),) for i in range(50000)}
    lexicon = Lexicon(entries)
    answer, report["realize_50000"] = _measure(lambda: lexicon.realize("49999"))
    assert answer == "term49999"

    state = State(ConceptHeap(knowledge.concepts))
    keys = {(key, "color_value") for key in list(knowledge.concepts)[:12]}
    for key in keys:
        state.publish([{key: "white"}, {key: "red"}])
    answer, report["consensus_12"] = _measure(lambda: state.resolve(keys))
    assert answer is None
    report["static_write_pair_10000"] = _static_update()
    return report


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
