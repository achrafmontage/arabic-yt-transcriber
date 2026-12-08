"""بناء ترجمات (cues) من Transcript: تقسيم بحسب الأحرف والمدة والترقيم، ثم SRT/VTT."""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

from transcriber.config import ExportConfig
from transcriber.types import Segment, Transcript

_SENTENCE_END = re.compile(r"[.!?؟…]+[\"'»)]*$")
_SOFT_BREAK = re.compile(r"[،,؛;:.!?؟…]+[\"'»)]*$")
_ARABIC = re.compile(r"[\u0600-\u06ff]")
RLM = "\u200f"


@dataclass
class Cue:
    start: float
    end: float
    text: str  # الأسطر مفصولة بـ \n


@dataclass
class _Unit:
    text: str
    start: float
    end: float


def _units(seg: Segment) -> list[_Unit]:
    """كلمات المقطع بأزمنتها: من Word إن حاذت النص، وإلا توزيع نسبي على عدد الأحرف."""
    toks = seg.text.split()
    if not toks:
        return []
    if seg.words and len(seg.words) == len(toks) and seg.meta.get("words_aligned", True):
        return [_Unit(t, w.start, w.end) for t, w in zip(toks, seg.words, strict=True)]
    weights = [len(t) + 1 for t in toks]
    total = sum(weights)
    span = max(seg.end - seg.start, 0.001)
    out, acc = [], 0.0
    for t, w in zip(toks, weights, strict=True):
        s = seg.start + span * acc / total
        acc += w
        out.append(_Unit(t, s, seg.start + span * acc / total))
    return out


def wrap_lines(text: str, max_chars: int, max_lines: int) -> str:
    if len(text) <= max_chars or max_lines == 1:
        return text
    words = text.split()
    if max_lines == 2 and len(words) > 1:
        best, best_cost = 1, float("inf")
        for i in range(1, len(words)):
            a, b = " ".join(words[:i]), " ".join(words[i:])
            cost = max(len(a), len(b))
            if cost < best_cost:
                best, best_cost = i, cost
        return " ".join(words[:best]) + "\n" + " ".join(words[best:])
    lines = textwrap.wrap(text, width=max_chars, break_long_words=False) or [text]
    if len(lines) > max_lines:
        lines = [*lines[: max_lines - 1], " ".join(lines[max_lines - 1 :])]
    return "\n".join(lines)


def build_cues(transcript: Transcript, cfg: ExportConfig | None = None) -> list[Cue]:
    cfg = cfg or ExportConfig()
    limit = cfg.max_chars_per_line * cfg.max_lines
    cues: list[Cue] = []

    last_speaker: list[str | None] = [None]
    cur_speaker: list[str | None] = [None]

    def flush(units: list[_Unit]) -> None:
        if not units:
            return
        text = " ".join(u.text for u in units)
        sp = cur_speaker[0]
        if cfg.subtitle_speakers and sp and sp != last_speaker[0]:
            text = f"[{sp}] {text}"  # بادئة عند تغيّر المتحدث فقط
        if sp:
            last_speaker[0] = sp
        cues.append(
            Cue(units[0].start, max(units[-1].end, units[0].start + 0.05),
                wrap_lines(text, cfg.max_chars_per_line, cfg.max_lines))
        )  # fmt: skip

    for seg in transcript.segments:
        cur_speaker[0] = seg.speaker
        cur: list[_Unit] = []
        for u in _units(seg):
            if cur:
                length = len(" ".join(x.text for x in cur)) + 1 + len(u.text)
                if (
                    length > limit
                    or u.end - cur[0].start > cfg.max_cue_s
                    or u.start - cur[-1].end > 1.0
                ):
                    # فضّل القطع عند آخر علامة ترقيم في النصف الثاني من الـ cue
                    cut = next(
                        (
                            i
                            for i in range(len(cur) - 1, -1, -1)
                            if i + 1 >= len(cur) * 0.4 and _SOFT_BREAK.search(cur[i].text)
                        ),
                        len(cur) - 1,
                    )
                    flush(cur[: cut + 1])
                    cur = cur[cut + 1 :]
            cur.append(u)
            if _SENTENCE_END.search(u.text) and len(" ".join(x.text for x in cur)) >= limit * 0.5:
                flush(cur)
                cur = []
        flush(cur)

    # زمن العرض: حدّ أدنى دون تداخل مع الـ cue التالي
    for i, c in enumerate(cues):
        nxt = cues[i + 1].start if i + 1 < len(cues) else float("inf")
        if c.end - c.start < cfg.min_cue_s:
            c.end = min(c.start + cfg.min_cue_s, nxt)
        if c.end > nxt > c.start:
            c.end = nxt
    return cues


def _ts(seconds: float, sep: str) -> str:
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def srt_timestamp(seconds: float) -> str:
    return _ts(seconds, ",")


def vtt_timestamp(seconds: float) -> str:
    return _ts(seconds, ".")


def _rtl(text: str, enabled: bool) -> str:
    if not enabled:
        return text
    return "\n".join(RLM + ln if _ARABIC.search(ln) else ln for ln in text.split("\n"))


def render_srt(cues: list[Cue], rtl_marks: bool = True) -> str:
    blocks = [
        f"{i}\n{srt_timestamp(c.start)} --> {srt_timestamp(c.end)}\n{_rtl(c.text, rtl_marks)}\n"
        for i, c in enumerate(cues, 1)
    ]
    return "\n".join(blocks)


def render_vtt(cues: list[Cue], rtl_marks: bool = True) -> str:
    def esc(t: str) -> str:
        return t.replace("&", "&amp;").replace("<", "&lt;")

    blocks = [
        f"{vtt_timestamp(c.start)} --> {vtt_timestamp(c.end)}\n{_rtl(esc(c.text), rtl_marks)}\n"
        for c in cues
    ]
    return "WEBVTT\n\n" + "\n".join(blocks)


def write_srt(transcript: Transcript, path: str | Path, cfg: ExportConfig | None = None) -> Path:
    cfg = cfg or ExportConfig()
    p = Path(path)
    p.write_text(render_srt(build_cues(transcript, cfg), cfg.rtl_marks), encoding="utf-8")
    return p


def write_vtt(transcript: Transcript, path: str | Path, cfg: ExportConfig | None = None) -> Path:
    cfg = cfg or ExportConfig()
    p = Path(path)
    p.write_text(render_vtt(build_cues(transcript, cfg), cfg.rtl_marks), encoding="utf-8")
    return p
