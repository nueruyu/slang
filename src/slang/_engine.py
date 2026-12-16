from dataclasses import dataclass
from typing import Literal

from ._knowledge import Knowledge
from .inference import InferencePolicy, InputIssue, Prediction, Predictor
from .language import tokenize
from .memory import Memory, certain


@dataclass(frozen=True)
class TurnResult:
    output: str | None
    concepts: tuple[str, ...]
    predictions: tuple[Prediction, ...]
    termination: Literal["end", "abstained", "limit", "unknown_input"]
    unrecognized_words: tuple[str, ...] = ()
    input_issue: InputIssue | None = None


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
        candidate_ids = tuple(
            sorted(knowledge.lexicon.concept_ids | {knowledge.symbols.end})
        )
        self._predictor = Predictor(
            knowledge.space,
            knowledge.temporal_patterns,
            candidate_ids,
            knowledge.symbols,
            knowledge.composition_projection,
            policy,
        )

    def _finish(
        self,
        concepts: tuple[str, ...],
        predictions: tuple[Prediction, ...],
        termination: Literal["end", "abstained", "limit", "unknown_input"],
        unknown: tuple[str, ...] = (),
        issue: InputIssue | None = None,
    ) -> TurnResult:
        self.memory.append_output(concepts, self.knowledge.symbols)
        output = " ".join(self.knowledge.lexicon.realize(key) for key in concepts)
        return TurnResult(
            output or None, concepts, predictions, termination, unknown, issue
        )

    def interact(self, text: str) -> TurnResult:
        words = tokenize(text)
        choices = tuple(self.knowledge.lexicon.lookup(word) for word in words)
        unknown = tuple(
            word for word, senses in zip(words, choices, strict=True) if not senses
        )
        self.memory.append_input(choices, self.knowledge.symbols)
        fallback = (self.knowledge.unknown_response,)
        if unknown:
            return self._finish(fallback, (), "unknown_input", unknown)

        context = self.memory.inference_context(self.policy.context_limit)
        output: list[str] = []
        predictions: list[Prediction] = []
        for _ in range(self.policy.max_output_tokens + 1):
            prediction = self._predictor.predict(
                context,
                alternatives=self.memory.alternatives(len(context), len(output)),
            )
            predictions.append(prediction)
            if prediction.selected is None:
                if (
                    prediction.input_issue
                    and prediction.input_issue.reason == "incompatible"
                ):
                    self.memory.exclude_input(len(choices))
                else:
                    visible = min(len(choices), len(context) - 1)
                    for issue in prediction.input_issues:
                        self.memory.remember_alternatives(
                            visible, issue.position, issue.alternatives
                        )
                return self._finish(
                    fallback,
                    tuple(predictions),
                    "abstained",
                    issue=prediction.input_issue,
                )
            concept = prediction.selected.concept_id
            if concept == self.knowledge.symbols.end:
                return self._finish(tuple(output), tuple(predictions), "end")
            if len(output) == self.policy.max_output_tokens:
                break
            output.append(concept)
            context = (*context, certain(concept))[-self.policy.context_limit :]

        return self._finish(fallback, tuple(predictions), "limit")
