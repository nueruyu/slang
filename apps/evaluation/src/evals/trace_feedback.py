"""Record prefix hypotheses against separately supplied provisional targets."""

import argparse
import json
from dataclasses import replace
from math import exp, isclose
from pathlib import Path
from time import perf_counter

from evals.feedback_search import FeedbackSession
from slang_core.semantic import Composition
from slang_language import Engine, load_knowledge
from slang_language.language import Lexicon


def describe(node):
    return {
        "concept": str(node.source.concept.id),
        "positions": sorted(node.extent),
        "arguments": [describe(child) for child in node.arguments if child is not None],
    }


def occurrences(node):
    result = {}
    if isinstance(node.source.key, int):
        result[node.source.key] = str(node.source.concept.id)
    for child in node.arguments:
        if child is not None:
            result.update(occurrences(child))
    return result


def matches(row, expected, subjects):
    term = row.term
    labels = term.labels if isinstance(term, Composition) else {term}
    fields = term.attributes if isinstance(term, Composition) else {}
    if not set(expected.get("labels", ())) <= labels:
        return False
    if any(
        dict(fields.get(axis, {})) != values
        for axis, values in expected.get("attributes", {}).items()
    ):
        return False
    if "subject" in expected and row.subject != subjects.get(
        expected["subject"], expected["subject"]
    ):
        return False
    if "root" in expected and row.formation.source.concept.id != expected["root"]:
        return False
    if "pending" in expected and row.pending != expected["pending"]:
        return False
    if expected.get("meaning_absent") and term is not None:
        return False
    for wanted in expected.get("operations", ()):
        if not any(
            all(getattr(op, key) == value for key, value in wanted.items())
            for op in row.operations
        ):
            return False
    seen = occurrences(row.formation)
    if any(
        seen.get(int(position))
        not in (concept if isinstance(concept, list) else [concept])
        for position, concept in expected.get("occurrences", {}).items()
    ):
        return False
    return True


def record(row, subjects):
    names = {value: key for key, value in subjects.items()}
    term = row.term
    return {
        "formation": describe(row.formation),
        "labels": sorted(map(str, term.labels))
        if isinstance(term, Composition)
        else [str(term)]
        if term is not None
        else [],
        "attributes": {str(k): dict(v) for k, v in term.attributes.items()}
        if isinstance(term, Composition)
        else {},
        "subject": names.get(row.subject, row.subject)
        if not isinstance(row.subject, int) or row.subject >= 0
        else "new",
        "pending": row.pending,
        "world": row.world_index,
        "weight": exp(row.log_weight),
        "relation_factor": exp(row.relation_log_weight),
        "selection_factor": exp(row.selection_log_weight),
        "comparison_contribution": row.comparison_contribution,
        "operations": [
            {
                "attribute": str(op.attribute),
                "value": str(op.value),
                "kind": str(op.kind),
            }
            for op in row.operations
        ],
        "expectations": [
            {"attribute": str(op.attribute), "value": str(op.value)}
            for op in row.expectations
        ],
    }


def run_case(case, seconds):
    knowledge = load_knowledge("datasets/spatial-world")
    if case.get("reverse"):
        knowledge = replace(
            knowledge,
            lexicon=Lexicon(
                {
                    word: tuple(reversed(senses))
                    for word, senses in knowledge.lexicon.entries.items()
                }
            ),
        )
    engine = Engine(knowledge)
    subjects = {}
    facts = {}
    with engine.memory.heap.temporary():
        for item in case.get("memory", ()):
            address = (
                engine.memory.heap.create(Composition({item["concept"]}))
                if item.get("instance")
                else item["concept"]
            )
            subjects[item["id"]] = address
            facts.update(
                {(address, axis): value for axis, value in item["attributes"].items()}
            )
        if facts:
            engine.memory.publish([facts])
    session = FeedbackSession(engine)
    initial = engine.memory.heap.facts()
    initial_worlds = tuple(engine.memory.parents())
    records = []
    for step in case["steps"]:
        started = perf_counter()
        session.add(step["word"])
        rows = session.run(seconds=seconds)
        elapsed = perf_counter() - started
        top = rows[0].log_weight if rows else None
        checks = []
        for expected in step.get("expect", ()):
            selected = [r for r in rows if matches(r, expected, subjects)]
            best = max(selected, key=lambda r: r.log_weight) if selected else None
            upper = best is not None and isclose(best.log_weight, top, abs_tol=1e-10)
            checks.append(
                {
                    "expectation": expected,
                    "found": bool(selected),
                    "upper": upper,
                    "passed": bool(selected)
                    and (upper or expected.get("mode") == "retain"),
                    "best": record(best, subjects) if best else None,
                }
            )
        pending = []
        for position in range(len(session.words)):
            if any(
                tuple(node.openings("after"))
                for node in session.parser._seeds(position)
            ):
                pending.append(position)
        if "pending_positions" in step:
            checks.append(
                {
                    "expectation": {"pending_positions": step["pending_positions"]},
                    "passed": set(step["pending_positions"]) <= set(pending),
                }
            )
        representatives = []
        seen = set()
        for row in rows:
            value = record(row, subjects)
            key = json.dumps(
                {k: v for k, v in value.items() if k != "formation"}, sort_keys=True
            )
            if key not in seen:
                seen.add(key)
                representatives.append(value)
            if len(representatives) == 6:
                break
        records.append(
            {
                "word": step["word"],
                "prefix": list(session.words),
                "seconds": elapsed,
                "evaluated_forms": len(session.formations),
                "meaning_computations": session.meanings.evaluations,
                "pending_positions": pending,
                "checks": checks,
                "leading_representatives": representatives,
            }
        )
    assert engine.memory.heap.facts() == initial
    assert tuple(engine.memory.parents()) == initial_worlds
    return {
        "case": case["id"],
        "reverse": case.get("reverse", False),
        "seconds_per_word": seconds,
        "steps": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--seconds", type=float, default=0.05)
    parser.add_argument("--case")
    args = parser.parse_args()
    for case in json.loads(args.cases.read_text()):
        if args.case is None or case["id"] == args.case:
            print(json.dumps(run_case(case, args.seconds)), flush=True)


if __name__ == "__main__":
    main()
