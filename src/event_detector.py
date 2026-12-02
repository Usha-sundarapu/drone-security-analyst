"""Automatic security event detection.

Stage 1 does not decide whether a frame contains a security event. The two
assignment scenes are stored as scripted sample events. A later stage can
replace this function with real detection rules or model output.
"""

from __future__ import annotations

from src.models import FrameRecord


def detect_events(frame: FrameRecord) -> list[dict]:
    """Inspect one frame and return newly detected events.

    Not implemented. Scripted events are loaded with the sample scenarios.
    """
    if frame is None:
        raise ValueError("A frame record is required.")
    raise NotImplementedError(
        "Automatic security-event detection is not implemented in stage 1. "
        "The sample events in the database are scripted scenarios."
    )
