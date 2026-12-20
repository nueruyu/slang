_TERMINATORS = ".?!"


def is_question(text: str) -> bool:
    stripped = text.rstrip()
    return "?" in stripped[len(stripped.rstrip(_TERMINATORS)) :]


def tokenize(text: str) -> tuple[str, ...]:
    """The reference experiment assumes known, whitespace-delimited boundaries."""
    return tuple(text.strip().rstrip(_TERMINATORS).split())
