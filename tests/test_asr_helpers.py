import pytest

from transcriber.asr.device import resolve_device
from transcriber.asr.filters import assess_segment, longest_repeat_run
from transcriber.asr.prompt import build_initial_prompt
from transcriber.ingest.metadata import Chapter, VideoMetadata
from transcriber.types import Segment


def test_resolve_device_matrix():
    assert resolve_device("auto", "float16", cuda=True) == ("cuda", "float16")
    assert resolve_device("auto", "float16", cuda=False) == ("cpu", "int8")
    assert resolve_device("cuda", "float16", cuda=False) == ("cpu", "int8")
    assert resolve_device("cpu", "int8_float16", cuda=True) == ("cpu", "int8")
    assert resolve_device("cpu", "float32", cuda=True) == ("cpu", "float32")


def test_prompt_uses_title_chapters_and_respects_limit():
    meta = VideoMetadata(
        title="شرح الأربعين النووية",
        chapters=[
            Chapter(start=0, end=1, title="مقدمة"),
            Chapter(start=1, end=2, title="الحديث الأول"),
        ],
        tags=["حديث", "مقدمة"],
    )
    p = build_initial_prompt(meta, max_chars=200)
    assert p is not None and p.startswith("شرح الأربعين النووية")
    assert p.count("مقدمة") == 1  # بلا تكرار
    assert len(build_initial_prompt(meta, max_chars=25) or "") <= 25


def test_prompt_none_when_no_metadata():
    assert build_initial_prompt(VideoMetadata()) is None


def test_repeat_run_detection():
    assert longest_repeat_run(["لا", "لا", "لا", "لا", "لا"]) == 5
    assert longest_repeat_run(["قال", "ثم", "قال", "ثم", "قال", "ثم"]) == 3
    assert longest_repeat_run(["كلام", "عادي", "تماما"]) == 1


def _seg(text, conf=0.9, **meta):
    return Segment(start=0, end=1, text=text, confidence=conf, meta=meta)


def test_filter_drops_empty_and_no_speech():
    assert assess_segment(_seg("  ")).drop
    assert assess_segment(_seg("أي شيء", no_speech_prob=0.9, avg_logprob=-1.5)).drop
    assert not assess_segment(_seg("أي شيء", no_speech_prob=0.9, avg_logprob=-0.2)).drop


def test_filter_known_hallucination_depends_on_confidence():
    low = assess_segment(_seg("ترجمة نانسي قنقر", conf=0.3))
    assert low.drop and "known_hallucination" in low.flags
    high = assess_segment(_seg("شكرا للمشاهدة.", conf=0.95))
    assert not high.drop and "known_hallucination" in high.flags  # يُعلَّم للمراجعة فقط


def test_filter_repetition_loop_dropped_and_mild_repetition_flagged():
    assert assess_segment(_seg(" ".join(["نعم"] * 25))).drop
    a = assess_segment(_seg(" ".join(["نعم"] * 6)))
    assert not a.drop and "repetition" in a.flags


def test_filter_compression_flag():
    assert "high_compression" in assess_segment(_seg("نص", compression_ratio=3.0)).flags


@pytest.mark.parametrize("text", ["كلام سليم تماما", "السلام عليكم ورحمة الله"])
def test_clean_text_passes(text):
    a = assess_segment(_seg(text))
    assert not a.drop and a.flags == []
