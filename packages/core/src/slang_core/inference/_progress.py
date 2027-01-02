"""Resumable execution phase boundaries."""

from enum import IntEnum


class InferencePhase(IntEnum):
    RELATION = 0
    SEMANTIC = 1
