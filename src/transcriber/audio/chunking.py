"""تحويل مقاطع الكلام من VAD إلى chunks مناسبة لـ ASR (<= 30 ثانية).

دالة نقية (بلا I/O) كي يسهل اختبارها بدقة.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Chunk:
    index: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def _merge_overlaps(spans: list[Span]) -> list[Span]:
    out: list[Span] = []
    for s in sorted(spans, key=lambda x: x.start):
        if out and s.start <= out[-1].end:
            out[-1] = Span(out[-1].start, max(out[-1].end, s.end))
        else:
            out.append(s)
    return out


def _split_long(span: Span, max_len: float) -> list[Span]:
    """احتياطي: تقسيم متساوٍ لمقطع أطول من الحد (Silero يقسّم عند الصمت عادةً قبل هذا)."""
    if span.duration <= max_len:
        return [span]
    n = math.ceil(span.duration / max_len)
    step = span.duration / n
    return [Span(span.start + i * step, span.start + (i + 1) * step) for i in range(n)]


def build_chunks(
    spans: Iterable[Span],
    *,
    max_chunk_s: float = 30.0,
    merge_gap_s: float = 1.0,
    min_chunk_s: float = 0.3,
    total_duration: float | None = None,
) -> list[Chunk]:
    """ادمج المقاطع المتقاربة حتى حد max_chunk_s، وقسّم الطويل، وأهمل القصير جداً."""
    prepared: list[Span] = []
    for s in _merge_overlaps([s for s in spans if s.end > s.start]):
        prepared.extend(_split_long(s, max_chunk_s))

    groups: list[Span] = []
    for s in prepared:
        if groups:
            cur = groups[-1]
            gap = s.start - cur.end
            if gap <= merge_gap_s and s.end - cur.start <= max_chunk_s:
                groups[-1] = Span(cur.start, s.end)
                continue
        groups.append(s)

    chunks: list[Chunk] = []
    for g in groups:
        start = max(0.0, g.start)
        end = min(total_duration, g.end) if total_duration is not None else g.end
        if end - start >= min_chunk_s:
            chunks.append(Chunk(index=len(chunks), start=start, end=end))
    return chunks
