"""تصدير DOCX (يتطلب python-docx) مع اتجاه RTL صحيح وتظليل المقاطع المشكوك فيها."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transcriber.config import ExportConfig
from transcriber.errors import MissingDependencyError
from transcriber.export.text import build_paragraphs, format_clock
from transcriber.types import Transcript

FONT = "Arial"


def _rtl_paragraph(p: Any) -> None:
    from docx.oxml import OxmlElement

    pPr = p._p.get_or_add_pPr()
    pPr.append(OxmlElement("w:bidi"))


def _rtl_run(run: Any, size_pt: float = 13) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    run.font.name = FONT
    run.font.size = Pt(size_pt)
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:cs"), FONT)
    rPr.append(OxmlElement("w:rtl"))
    sz = OxmlElement("w:szCs")
    sz.set(qn("w:val"), str(int(size_pt * 2)))
    rPr.append(sz)


def _bold(run: Any) -> None:
    """غامق للنص اللاتيني (w:b) والعربي/المعقّد (w:bCs)؛ الثاني ما يقرؤه Word للعربية."""
    from docx.oxml import OxmlElement

    run.bold = True
    run._r.get_or_add_rPr().append(OxmlElement("w:bCs"))


def write_docx(transcript: Transcript, path: str | Path, cfg: ExportConfig | None = None) -> Path:
    try:
        from docx import Document
        from docx.enum.text import WD_COLOR_INDEX
    except ImportError as e:
        raise MissingDependencyError(
            "python-docx غير مثبت: `pip install python-docx` (أو `pip install -e .[export]`)"
        ) from e

    cfg = cfg or ExportConfig()
    doc = Document()
    title = str(transcript.metadata.get("title") or "")
    if title:
        h = doc.add_paragraph()
        _rtl_paragraph(h)
        _rtl_run(h.add_run(title), 18)
        _bold(h.runs[0])

    for para in build_paragraphs(transcript, cfg):
        p = doc.add_paragraph()
        _rtl_paragraph(p)
        if cfg.txt_timestamps or para.speaker:
            head = f"[{format_clock(para.start)}] " if cfg.txt_timestamps else ""
            head += f"{para.speaker}: " if para.speaker else ""
            r = p.add_run(head)
            _rtl_run(r)
            _bold(r)
        for seg in para.segments:
            if not seg.text.strip():
                continue
            r = p.add_run(seg.text.strip() + " ")
            _rtl_run(r)
            if cfg.highlight_review and seg.needs_review:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    out = Path(path)
    doc.save(str(out))
    return out
