import pytest

from transcriber.config import ExportConfig
from transcriber.export import export_transcript
from transcriber.export.text import build_paragraphs, render_txt
from transcriber.types import Segment, Transcript


def _t():
    return Transcript(
        metadata={"title": "درس تجريبي"},
        segments=[
            Segment(start=0, end=2, text="الجملة الأولى."),
            Segment(start=2.5, end=4, text="الجملة الثانية.", needs_review=True),
            Segment(start=10, end=12, text="فقرة جديدة بعد صمت."),
            Segment(start=12.5, end=14, text="متحدث آخر.", speaker="س2"),
            Segment(start=15, end=16, text="   "),
        ],
    )


def test_paragraphs_split_on_gap_speaker_and_skip_blank():
    paras = build_paragraphs(_t(), ExportConfig(paragraph_gap_s=2.0))
    assert [p.text for p in paras] == [
        "الجملة الأولى. الجملة الثانية.",
        "فقرة جديدة بعد صمت.",
        "متحدث آخر.",
    ]
    assert paras[0].needs_review and not paras[1].needs_review


def test_render_txt_with_timestamps_and_speakers():
    txt = render_txt(_t(), ExportConfig(txt_timestamps=True))
    lines = txt.strip().split("\n\n")
    assert lines[0].startswith("[00:00:00] الجملة الأولى.")
    assert lines[1].startswith("[00:00:10]")
    assert lines[2] == "[00:00:12] س2: متحدث آخر."
    assert "[" not in render_txt(_t(), ExportConfig())


def test_export_transcript_writes_requested_formats(tmp_path):
    cfg = ExportConfig(formats=["srt", "vtt", "txt", "json"])
    files = export_transcript(_t(), tmp_path / "o", "درس", cfg)
    assert set(files) == {"srt", "vtt", "txt", "json"}
    assert all(p.exists() and p.name.startswith("درس.") for p in files.values())
    assert Transcript.from_json(files["json"].read_text("utf-8")).metadata["title"] == "درس تجريبي"


def test_docx_is_rtl_and_highlights_review(tmp_path):
    docx = pytest.importorskip("docx")
    from docx.enum.text import WD_COLOR_INDEX
    from docx.oxml.ns import qn

    files = export_transcript(_t(), tmp_path, "d", ExportConfig(formats=["docx"]))
    doc = docx.Document(str(files["docx"]))
    paras = doc.paragraphs
    assert paras[0].text == "درس تجريبي"
    title_rpr = paras[0].runs[0]._r.rPr
    assert title_rpr.find(qn("w:b")) is not None and title_rpr.find(qn("w:bCs")) is not None
    assert all(p._p.pPr.find(qn("w:bidi")) is not None for p in paras)
    body = [p for p in paras[1:]]
    assert "الجملة الأولى." in body[0].text and "الجملة الثانية." in body[0].text
    highlighted = [r.text for r in body[0].runs if r.font.highlight_color == WD_COLOR_INDEX.YELLOW]
    assert highlighted == ["الجملة الثانية. "]
    assert all(r._r.rPr.find(qn("w:rtl")) is not None for r in body[0].runs)


def test_docx_highlight_can_be_disabled(tmp_path):
    docx = pytest.importorskip("docx")
    cfg = ExportConfig(formats=["docx"], highlight_review=False)
    files = export_transcript(_t(), tmp_path, "d", cfg)
    doc = docx.Document(str(files["docx"]))
    assert all(r.font.highlight_color is None for p in doc.paragraphs for r in p.runs)
