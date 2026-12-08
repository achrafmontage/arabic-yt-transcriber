"""الأنواع المشتركة بين كل مراحل الأنبوب. كل محرك ASR يجب أن يُخرج هذه الأنواع."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class Word(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str
    confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _check_order(self) -> Word:
        if self.end < self.start:
            raise ValueError(f"word end ({self.end}) < start ({self.start})")
        return self


class Segment(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str
    words: list[Word] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0, le=1)
    speaker: str | None = None
    language: str | None = None
    dialect: str | None = None  # msa | ma | eg | gulf | levant ...
    needs_review: bool = False  # يُعلَّم عند انخفاض الثقة
    meta: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_order(self) -> Segment:
        if self.end < self.start:
            raise ValueError(f"segment end ({self.end}) < start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start


class Transcript(BaseModel):
    segments: list[Segment] = Field(default_factory=list)
    language: str | None = None
    source: str | None = None  # رابط يوتيوب أو مسار الملف
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())

    @property
    def duration(self) -> float:
        return max((s.end for s in self.segments), default=0.0)

    def review_queue(self) -> list[Segment]:
        """المقاطع التي تحتاج مراجعة بشرية (تغذّي محرر المراجعة لاحقاً)."""
        return [s for s in self.segments if s.needs_review]

    def to_json(self, **kwargs: Any) -> str:
        return self.model_dump_json(indent=2, **kwargs)

    @classmethod
    def from_json(cls, data: str) -> Transcript:
        return cls.model_validate_json(data)
