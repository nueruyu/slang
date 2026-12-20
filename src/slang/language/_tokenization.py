_TERMINATORS = ".!"


def is_question(text: str, marks: str = "?") -> bool:
    stripped = text.rstrip()
    suffix = stripped[len(stripped.rstrip(_TERMINATORS + marks)) :]
    return any(c in marks for c in suffix)


def tokenize(text: str, marks: str = "?") -> tuple[str, ...]:
    """The reference experiment assumes known, whitespace-delimited boundaries."""
    return tuple(text.strip().rstrip(_TERMINATORS + marks).split())
