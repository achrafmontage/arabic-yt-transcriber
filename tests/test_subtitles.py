import pytest

from transcriber.config import ExportConfig
from transcriber.export.subtitles import (
    RLM,
    build_cues,
    render_srt,
    render_vtt,
    srt_timestamp,
    vtt_timestamp,
    wrap_lines,
)
from transcriber.types import Segment, Transcript, Word


def _t(*segs):
    return Transcript(segments=list(segs))


def _words(text, start=0.0, step=0.5):
    return [
        Word(start=start + i * step, end=start + (i + 1) * step, text=w)
        for i, w in enumerate(text.split())
    ]


def test_timestamp_formats():
    assert srt_timestamp(3661.5) == "01:01:01,500"
    assert vtt_timestamp(0.0004) == "00:00:00.000"
    assert srt_timestamp(59.9996) == "00:01:00,000"  # التقريب لا يُنتج 60 ثانية
    assert srt_timestamp(-1) == "00:00:00,000"


def test_wrap_lines_balances_two_lines():
    out = wrap_lines("هذه جملة طويلة نسبيا تحتاج إلى سطرين", 20, 2)
    a, b = out.split("\n")
    assert (
        abs(len(a) - len(b)) <= 12
        and " ".join(out.split()) == "هذه جملة طويلة نسبيا تحتاج إلى سطرين"
    )
    assert wrap_lines("قصير", 20, 2) == "قصير"
    assert "\n" not in wrap_lines("كلام طويل جدا جدا جدا جدا جدا", 10, 1)


def test_cues_split_by_chars_and_respect_limits():
    text = " ".join(["كلمة"] * 40)
    seg = Segment(start=0, end=20, text=text, words=_words(text))
    cfg = ExportConfig(max_chars_per_line=20, max_lines=2, max_cue_s=30)
    cues = build_cues(_t(seg), cfg)
    assert len(cues) > 1
    for c in cues:
        assert len(c.text.replace("\n", " ")) <= 40
        assert all(len(line) <= 20 for line in c.text.split("\n"))
    assert " ".join(c.text.replace("\n", " ") for c in cues) == text


def test_cues_split_by_duration():
    text = " ".join(["كلمة"] * 20)
    seg = Segment(start=0, end=20, text=text, words=_words(text, step=1.0))
    cues = build_cues(_t(seg), ExportConfig(max_cue_s=5, max_chars_per_line=500))
    assert len(cues) >= 4 and all(c.end - c.start <= 6 for c in cues)


def test_prefers_breaking_at_punctuation():
    text = "هذا كلام أول مهم، وهذا كلام ثان طويل بعض الشيء جدا"
    seg = Segment(start=0, end=10, text=text, words=_words(text))
    cues = build_cues(_t(seg), ExportConfig(max_chars_per_line=14, max_lines=2))
    assert cues[0].text.replace("\n", " ").endswith("مهم،")


def test_gap_between_words_breaks_cue():
    w = [Word(start=0, end=1, text="أول"), Word(start=5, end=6, text="ثان")]
    cues = build_cues(_t(Segment(start=0, end=6, text="أول ثان", words=w)))
    assert [c.text for c in cues] == ["أول", "ثان"]


def test_unaligned_words_fall_back_to_proportional_timing():
    seg = Segment(start=10, end=14, text="كلمة واحدة اثنتان ثلاث", meta={"words_aligned": False},
                  words=_words("x y"))  # fmt: skip
    [c] = build_cues(_t(seg))
    assert c.start == pytest.approx(10) and c.end == pytest.approx(14)


def test_min_duration_extended_without_overlap():
    segs = [
        Segment(start=0, end=0.2, text="نعم"),
        Segment(start=0.6, end=1.0, text="لا"),
        Segment(start=5, end=6, text="ثم"),
    ]
    cues = build_cues(_t(*segs), ExportConfig(min_cue_s=1.0))
    assert cues[0].end <= cues[1].start  # لم يتجاوز بداية التالي
    assert cues[1].end - cues[1].start == pytest.approx(1.0)
    assert all(a.end <= b.start + 1e-9 for a, b in zip(cues, cues[1:], strict=False))


def test_render_srt_structure_and_rtl_marks():
    cues = build_cues(
        _t(Segment(start=0, end=2, text="مرحبا بكم"), Segment(start=3, end=4, text="Hello"))
    )
    srt = render_srt(cues, rtl_marks=True)
    blocks = srt.strip().split("\n\n")
    assert blocks[0].splitlines()[0] == "1" and "00:00:00,000 --> 00:00:02,000" in blocks[0]
    assert blocks[0].splitlines()[2] == RLM + "مرحبا بكم"
    assert blocks[1].splitlines()[2] == "Hello"  # لا RLM على السطر اللاتيني
    assert RLM not in render_srt(cues, rtl_marks=False)


def test_render_vtt_header_and_escaping():
    cues = build_cues(_t(Segment(start=0, end=2, text="a < b & c")))
    vtt = render_vtt(cues, rtl_marks=False)
    assert vtt.startswith("WEBVTT\n\n") and "a &lt; b &amp; c" in vtt and "00:00:00.000 -->" in vtt


def test_empty_transcript():
    assert build_cues(Transcript()) == [] and render_srt([]) == ""
