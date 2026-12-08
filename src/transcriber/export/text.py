"""تصدير TXT: فقرات مبنية على الصمت وتغيّر المتحدث، وبطوابع زمنية اختيارية."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from transcriber.config import ExportConfig
from transcriber.types import Segment, Transcript


@dataclass
class Paragraph:
    start: float
    speaker: str | None
    segments: list[Segment] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())

    @property
    def needs_review(self) -> bool:
        return any(s.needs_review for s in self.segments)


def build_paragraphs(transcript: Transcript, cfg: ExportConfig | None = None) -> list[Paragraph]:
    cfg = cfg or ExportConfig()
    paras: list[Paragraph] = []
    for seg in transcript.segments:
        if not seg.text.strip():
            continue
        if paras:
            last = paras[-1]
            gap = seg.start - last.segments[-1].end
            if gap <= cfg.paragraph_gap_s and seg.speaker == last.speaker:
                last.segments.append(seg)
                continue
        paras.append(Paragraph(seg.start, seg.speaker, [seg]))
    return paras


def format_clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def render_txt(transcript: Transcript, cfg: ExportConfig | None = None) -> str:
    cfg = cfg or ExportConfig()
    lines: list[str] = []
    for p in build_paragraphs(transcript, cfg):
        head = ""
        if cfg.txt_timestamps:
            head += f"[{format_clock(p.start)}] "
        if p.speaker:
            head += f"{p.speaker}: "
        lines.append(head + p.text)
    return "\n\n".join(lines) + "\n"


def write_txt(transcript: Transcript, path: str | Path, cfg: ExportConfig | None = None) -> Path:
    p = Path(path)
    p.write_text(render_txt(transcript, cfg), encoding="utf-8")
    return p
