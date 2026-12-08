import pytest
from pydantic import ValidationError

from transcriber.types import Segment, Transcript, Word


def test_segment_rejects_reversed_times():
    with pytest.raises(ValidationError):
        Segment(start=5.0, end=2.0, text="x")


def test_word_confidence_bounds():
    with pytest.raises(ValidationError):
        Word(start=0, end=1, text="a", confidence=1.5)


def test_transcript_text_and_duration():
    t = Transcript(
        segments=[
            Segment(start=0, end=2, text="السلام عليكم"),
            Segment(start=2, end=5, text="  ورحمة الله ", needs_review=True),
        ]
    )
    assert t.text == "السلام عليكم ورحمة الله"
    assert t.duration == 5
    assert len(t.review_queue()) == 1


def test_json_roundtrip_preserves_arabic():
    t = Transcript(segments=[Segment(start=0, end=1, text="مرحبا")], language="ar")
    raw = t.to_json()
    assert "مرحبا" in raw or "\\u" in raw
    assert Transcript.from_json(raw) == t
