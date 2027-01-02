from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

from slang_language.implementations.parsing._tokenization import tokenize
from slang_language.models import Lexicon


@dataclass(frozen=True)
class Example:
    words: tuple[str, ...]
    position: int
    target: str

    @property
    def context(self) -> frozenset[str]:
        return frozenset(self.words) - {self.words[self.position]}


def _held_out(words: tuple[str, ...]) -> bool:
    key = " ".join(words).casefold()
    return int.from_bytes(sha256(key.encode()).digest()) % 5 == 0


def split_examples(
    examples: dict, lexicon: Lexicon
) -> tuple[list[Example], list[Example], dict[str, int]]:
    train, test = [], []
    counts = Counter()
    for target, entries in examples.items():
        for entry in entries:
            words = tokenize(entry if isinstance(entry, str) else entry["text"])
            choices = [lexicon.lookup(word) for word in words]
            counts["tokens"] += len(words)
            counts["recognized_tokens"] += sum(bool(row) for row in choices)
            positions = [
                i
                for i, row in enumerate(choices)
                if any(s.concept_id == target for s in row)
            ]
            if len(positions) != 1:
                counts["ambiguous_position" if positions else "missing_target"] += 1
                continue
            pos = positions[0]
            item = Example(words, pos, target)
            if not _held_out(words):
                train.append(item)
            elif len(choices[pos]) > 1:
                test.append(item)
            else:
                counts["held_out_single_sense"] += 1
    counts["train"] = len(train)
    counts["held_out_polysemous"] = len(test)
    return train, test, dict(counts)
