def tokenize(text: str) -> tuple[str, ...]:
    """The reference experiment assumes known, whitespace-delimited boundaries."""
    return tuple(text.strip().rstrip(".?!").split())
