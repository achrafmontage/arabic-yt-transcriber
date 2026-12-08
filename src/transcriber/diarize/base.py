from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str  # تسمية خام من المحرك (مثل SPEAKER_00)


class Diarizer(Protocol):
    def diarize(self, wav_path: str) -> list[SpeakerTurn]: ...
