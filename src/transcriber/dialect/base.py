"""عقد محدِّدات اللهجة: نص ← DialectResult. أي محدِّد (معجم، n-gram، أو غيرهما) يحققه."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class DialectResult:
    dialect: str  # msa | ma | eg | gulf | levant ...
    confidence: float  # احتمال اللهجة الفائزة (0 عند غياب الأدلة)
    scores: dict[str, float] = field(default_factory=dict)  # احتمال كل لهجة (مجموعها 1)
    evidence: float = 0.0  # كمية الأدلة (مجموع أوزان العلامات / عدد السمات)
    reason: str | None = None  # insufficient_evidence عند الامتناع عن الحكم


class DialectIdentifier(Protocol):
    @property
    def labels(self) -> list[str]: ...

    def identify(self, text: str) -> DialectResult: ...
