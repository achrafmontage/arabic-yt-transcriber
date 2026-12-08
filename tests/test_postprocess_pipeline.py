from transcriber.config import load_config
from transcriber.postprocess import postprocess_transcript
from transcriber.types import Segment, Transcript, Word


def _t():
    words = [
        Word(start=0, end=1, text="امم", confidence=0.9),
        Word(start=1, end=2, text="شرح", confidence=0.9),
        Word(start=2, end=3, text="كتاب", confidence=0.9),
        Word(start=3, end=4, text="التوحيذ", confidence=0.3),
    ]
    segs = [
        Segment(start=0, end=4, text="امم شرح كتاب التوحيذ", words=words, confidence=0.55),
        Segment(start=4, end=5, text="ااا", confidence=0.9),  # حشو فقط
        Segment(start=5, end=7, text="كلام سليم عن ٢٠٢٤", confidence=0.95),
    ]
    return Transcript(
        segments=segs,
        metadata={"video": {"title": "شرح كتاب التوحيد", "chapters": [], "tags": []}},
    )


def test_full_pipeline_defaults():
    cfg = load_config(overrides={"writing_policy": {"keep_fillers": False}})
    out = postprocess_transcript(_t(), cfg)
    assert [s.text for s in out.segments] == ["شرح كتاب التوحيد", "كلام سليم عن 2024"]
    first = out.segments[0]
    assert first.meta["original_text"] == "امم شرح كتاب التوحيذ"  # قابل للتراجع
    assert first.needs_review and "low_confidence" in first.meta["flags"]
    assert out.metadata["postprocess"]["dropped_empty"] == 1
    assert out.metadata["postprocess"]["corrections"] >= 1
    assert not out.segments[1].needs_review


def test_input_transcript_is_not_mutated():
    t = _t()
    before = t.to_json()
    postprocess_transcript(t, load_config())
    assert t.to_json() == before


def test_disabling_steps():
    cfg = load_config(overrides={"postprocess": {"normalize": False, "glossary": False}})
    out = postprocess_transcript(_t(), cfg)
    assert out.segments[2].text == "كلام سليم عن ٢٠٢٤"  # لم يُطبَّع
    assert out.segments[0].text.endswith("التوحيذ")  # لم يُصحَّح


def test_llm_step_runs_when_configured():
    class LLM:
        def complete(self, system, user):
            return '[{"id": 0, "before": "التوحيذ", "after": "التوحيد"}]'

    cfg = load_config(
        overrides={"postprocess": {"llm_correction": True, "glossary": False}},
    )
    out = postprocess_transcript(_t(), cfg, llm=LLM())
    assert out.segments[0].text.endswith("التوحيد")
    assert out.segments[0].meta["corrections"][0]["kind"] == "llm"


def test_llm_enabled_without_endpoint_is_skipped_gracefully():
    cfg = load_config(overrides={"postprocess": {"llm_correction": True}})
    out = postprocess_transcript(_t(), cfg)
    assert "llm" not in out.metadata
