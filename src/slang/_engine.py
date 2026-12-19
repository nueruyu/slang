from dataclasses import dataclass, replace
from typing import Literal

from .inference import (
    Execution,
    InferencePolicy,
    Interpretation,
    Prediction,
    Predictor,
    execute,
    interpret,
)
from .inference.slots import Formation, SlotChart
from .language import tokenize
from .memory import Knowledge, Memory, certain


@dataclass(frozen=True)
class TurnResult:
    output: str | None
    concepts: tuple[str, ...]
    predictions: tuple[Prediction, ...]
    termination: Literal["end", "abstained", "limit", "unknown_input"]
    unrecognized_words: tuple[str, ...] = ()
    execution: Execution | None = None


class Engine:
    def __init__(
        self,
        knowledge: Knowledge,
        memory: Memory | None = None,
        *,
        policy: InferencePolicy = InferencePolicy(),
    ) -> None:
        self.knowledge = knowledge
        self.policy = policy
        self.memory = memory if memory is not None else Memory()
        self._predictor = None
        if not policy.observation_only and any(
            b.operation for b in knowledge.bindings.values()
        ):
            return
        candidate_ids = tuple(
            sorted(knowledge.lexicon.concept_ids | {knowledge.symbols.end})
        )
        self._predictor = Predictor(
            knowledge.space,
            knowledge.alignment_paths,
            candidate_ids,
            knowledge.symbols,
            knowledge.composition_projection,
            policy,
        )

    def compose(self, text: str) -> frozenset[Formation]:
        chart = SlotChart(self.knowledge)
        results = frozenset()
        for word in tokenize(text):
            results = chart.add(word)
        return results

    def interpret(self, text: str) -> tuple[Interpretation, ...]:
        return tuple(
            interpret(item, self.knowledge.space)
            for item in self.compose(text)
            if item.complete
        )

    def _finish(
        self,
        concepts: tuple[str, ...],
        predictions: tuple[Prediction, ...],
        termination: Literal["end", "abstained", "limit", "unknown_input"],
        unknown: tuple[str, ...] = (),
    ) -> TurnResult:
        self.memory.append_output(concepts, self.knowledge.symbols)
        return TurnResult(None, concepts, predictions, termination, unknown)

    def render(self, result: TurnResult, *, fallback: str | None = None) -> str | None:
        """Realize the chosen concepts or supply presentation text for abstention."""
        if result.termination != "end":
            if fallback is not None:
                return fallback
            return self.knowledge.lexicon.realize(self.knowledge.unknown_response)
        return (
            " ".join(self.knowledge.lexicon.realize(key) for key in result.concepts)
            or None
        )

    def interact(self, text: str) -> TurnResult:
        result = self.infer(text)
        return replace(result, output=self.render(result))

    def infer(self, text: str) -> TurnResult:
        """Advance the dialogue without injecting fallback text into the observations."""
        words = tokenize(text)
        choices = tuple(self.knowledge.lexicon.lookup(word) for word in words)
        unknown = tuple(
            word for word, senses in zip(words, choices, strict=True) if not senses
        )
        self.memory.append_input(choices, self.knowledge.symbols)
        if unknown:
            return self._finish((), (), "unknown_input", unknown)

        if self._predictor is None:
            state = self.memory.state(self.knowledge)
            result = execute(state, self.interpret(text))
            output = ()
            if result.query:
                value = result.answer
                output = (
                    value
                    if value in self.knowledge.lexicon.concept_ids
                    else self.knowledge.unknown_response,
                )
            status = "abstained" if result.unresolved else "end"
            return replace(self._finish(output, (), status), execution=result)

        context = self.memory.context(self.policy.context_limit)
        output: list[str] = []
        predictions: list[Prediction] = []
        for _ in range(self.policy.max_output_tokens + 1):
            prediction = self._predictor.predict(context)
            predictions.append(prediction)
            if prediction.selected is None:
                return self._finish(
                    (),
                    tuple(predictions),
                    "abstained",
                )
            concept = prediction.selected.concept_id
            if concept == self.knowledge.symbols.end:
                return self._finish(tuple(output), tuple(predictions), "end")
            if len(output) == self.policy.max_output_tokens:
                break
            output.append(concept)
            context = (*context, certain(concept))[-self.policy.context_limit :]

        return self._finish((), tuple(predictions), "limit")
