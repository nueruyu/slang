"""Opt-in request budgets; ordinary assertions judge the returned results."""

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import pytest
from slang_core import Inference
from slang_core.inference import SearchBudget
from slang_language import Engine


def pytest_addoption(parser):
    parser.addoption(
        "--evaluation-steps",
        type=int,
        help="Default exploration budget per finalized evaluation request",
    )
    parser.addoption(
        "--evaluation-trace", type=Path, help="Write per-test work as JSONL"
    )


def pytest_configure(config):
    limit = config.getoption("--evaluation-steps")
    if limit is not None and limit < 0:
        raise pytest.UsageError("--evaluation-steps must be nonnegative")
    trace = config.getoption("--evaluation-trace")
    if trace is not None:
        if limit is None:
            raise pytest.UsageError("--evaluation-trace requires --evaluation-steps")
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text("")


def _details(task):
    # Diagnostic inspection only: read already evaluated collections.
    return [
        {
            "input_worlds": len(stage.parents),
            "ownership_contexts": len(stage.entries),
            "interpretations": len(stage.readings),
            "outcomes": len(stage.outcomes),
            "answers": sum(len(parent.query.answers) for parent in stage.parents),
        }
        for stage in task._stages
    ]


@pytest.fixture(autouse=True)
def _evaluation_step_limit(request, monkeypatch):
    maximum = request.config.getoption("--evaluation-steps")
    if maximum is None:
        yield
        return
    total_steps = 0
    original = Inference.finish
    trace = request.config.getoption("--evaluation-trace")
    records = []
    labels = {}
    if trace is not None:
        original_evaluate = Engine.evaluate

        def evaluate(engine, text, **kwargs):
            task = original_evaluate(engine, text, **kwargs)
            labels[task] = text
            return task

        monkeypatch.setattr(Engine, "evaluate", evaluate)

    def finish(task, budget=SearchBudget(), **kwargs):
        nonlocal total_steps
        if budget.max_steps is None:
            budget = replace(budget, max_steps=maximum)
        before = task.steps
        started = perf_counter()
        result = original(task, budget, **kwargs)
        total_steps += task.steps - before
        if trace is not None:
            records.append(
                {
                    "text": labels.get(task, "prepared interpretations"),
                    "steps": task.steps - before,
                    "seconds": perf_counter() - started,
                    "exhaustive": result.exhaustive,
                    "stages": _details(task),
                }
            )
        return result

    monkeypatch.setattr(Inference, "finish", finish)
    yield
    request.node.user_properties.append(("evaluation_steps", total_steps))
    if trace is not None:
        with trace.open("a") as output:
            output.write(
                json.dumps({"test": request.node.nodeid, "calls": records}) + "\n"
            )
