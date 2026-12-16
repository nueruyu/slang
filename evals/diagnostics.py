"""Report direction and interpretation failures separately from the frozen suite."""

import json
from dataclasses import asdict
from pathlib import Path

from slang import Engine, load_knowledge

from .evaluation import load_cases
from .spatial_cases import departure_cases, direction_cases, extend_vocabulary

_SPATIAL = Path("datasets/spatial-world")
_PROBES = {
    "ambiguous-bank": ("ambiguity", {1}),
    "ambiguous-bat-location": ("ambiguity", {1}),
    "ambiguous-mouse-color": ("ambiguity", {1}),
    "nonlocal-context": ("ambiguity", {2}),
    "incompatible-slot-types": ("incompatible", {1, 2, 3, 4}),
    "rejected-input-does-not-update": ("incompatible", {2}),
}


def diagnostics() -> dict:
    base = load_knowledge("examples/minimal-world/knowledge.json")
    spatial = load_knowledge(_SPATIAL)
    cases = [c for c in load_cases(_SPATIAL, "challenge") if c["id"] in _PROBES]
    records = []
    for knowledge, suite in (
        (extend_vocabulary(base), direction_cases() + departure_cases()),
        (spatial, cases),
    ):
        for case in suite:
            engine = Engine(knowledge)
            for i, turn in enumerate(case["turns"]):
                result = engine.interact(turn["text"])
                if case["id"] in _PROBES:
                    group, turns = _PROBES[case["id"]]
                    if i + 1 not in turns:
                        continue
                    if turn["output"] != "unknown":
                        raise ValueError(f"Expected rejection probe in {case['id']}")
                else:
                    if i != len(case["turns"]) - 1:
                        continue
                    group = case["tags"][0]
                first = result.predictions[0] if result.predictions else None
                records.append(
                    {
                        "group": group,
                        "case": case["id"],
                        "turn": i + 1,
                        "text": turn["text"],
                        "expected": turn["output"],
                        "actual": result.output,
                        "termination": result.termination,
                        "decision": asdict(first.decision) if first else None,
                        "candidates": [
                            {
                                "id": c.concept_id,
                                "score": c.score,
                                "pattern": c.pattern_score,
                                "support": c.context_support,
                                "evidence": c.evidence,
                            }
                            for c in first.candidates
                        ]
                        if first
                        else [],
                    }
                )
    summary = {}
    for group in sorted({row["group"] for row in records}):
        rows = [row for row in records if row["group"] == group]
        summary[group] = {
            "correct": sum(r["actual"] == r["expected"] for r in rows),
            "total": len(rows),
        }
    if len(records) != 117:
        raise ValueError("Expected 72 direction, 36 departure and nine interpretation probes")
    return {"summary": summary, "records": records}


if __name__ == "__main__":
    report = diagnostics()
    print(json.dumps(report["summary"]))
    path = Path("reports/diagnostics.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
