"""فلترة الهلوسة المعروفة في Whisper (خصوصاً على الصمت والموسيقى) وحلقات التكرار."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from transcriber.types import Segment

# عبارات يُعرف أن Whisper يخترعها على الصمت/الموسيقى في العربية.
KNOWN_HALLUCINATIONS = {
    "ترجمة نانسي قنقر",
    "اشتركوا في القناة",
    "اشترك في القناة",
    "شكرا للمشاهدة",
    "شكرا لكم على المشاهدة",
    "نشوفكم في الفيديو القادم",
}


@dataclass
class Assessment:
    drop: bool = False
    flags: list[str] = field(default_factory=list)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text)).strip()


def longest_repeat_run(tokens: list[str]) -> int:
    """أطول تكرار متتالٍ لوحدة من 1 إلى 4 كلمات (يعيد عدد مرات التكرار)."""
    best = 1
    n = len(tokens)
    for size in range(1, 5):
        i = 0
        while i + size <= n:
            unit = tokens[i : i + size]
            run = 1
            j = i + size
            while j + size <= n and tokens[j : j + size] == unit:
                run += 1
                j += size
            best = max(best, run)
            i += 1
    return best


def assess_segment(seg: Segment) -> Assessment:
    a = Assessment()
    text = seg.text.strip()
    if not text:
        a.drop = True
        a.flags.append("empty")
        return a

    no_speech = seg.meta.get("no_speech_prob")
    avg_logprob = seg.meta.get("avg_logprob")
    if no_speech is not None and avg_logprob is not None and no_speech > 0.6 and avg_logprob < -1.0:
        a.drop = True
        a.flags.append("no_speech")
        return a

    run = longest_repeat_run(_norm(text).split())
    if run >= 20:
        a.drop = True
        a.flags.append("repetition_loop")
        return a
    if run >= 5:
        a.flags.append("repetition")

    if _norm(text) in KNOWN_HALLUCINATIONS:
        if seg.confidence is not None and seg.confidence < 0.6:
            a.drop = True
        a.flags.append("known_hallucination")

    ratio = seg.meta.get("compression_ratio")
    if ratio is not None and ratio > 2.4:
        a.flags.append("high_compression")
    return a
