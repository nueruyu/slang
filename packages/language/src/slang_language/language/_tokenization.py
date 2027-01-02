_TERMINATORS = ".!"


def scan(text: str, marks: str = "?"):
    """Yield lexical observations and explicit language boundaries separately."""
    word = []
    for char in text:
        if char.isspace() or char in _TERMINATORS + marks:
            if word:
                yield "".join(word)
                word.clear()
            if char in _TERMINATORS + marks:
                yield char
        else:
            word.append(char)
    if word:
        yield "".join(word)


def is_question(text: str, marks: str = "?") -> bool:
    stripped = text.rstrip()
    suffix = stripped[len(stripped.rstrip(_TERMINATORS + marks)) :]
    return any(c in marks for c in suffix)


def tokenize(text: str, marks: str = "?") -> tuple[str, ...]:
    """The reference experiment assumes known, whitespace-delimited boundaries."""
    return tuple(text.strip().rstrip(_TERMINATORS + marks).split())
