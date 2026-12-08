"""سلسلة ما بعد المعالجة: سياسة الكتابة ← القاموس ← علامات الثقة ← تصحيح LLM (اختياري)."""

from __future__ import annotations

from transcriber.config import AppConfig
from transcriber.ingest.metadata import VideoMetadata
from transcriber.logging_utils import get_logger
from transcriber.postprocess.confidence import flag_low_confidence
from transcriber.postprocess.glossary import Glossary, apply_glossary
from transcriber.postprocess.llm_correct import LLMClient, build_llm_client, correct_with_llm
from transcriber.postprocess.normalize import apply_writing_policy
from transcriber.types import Segment, Transcript

log = get_logger("postprocess")


def postprocess_transcript(
    transcript: Transcript,
    cfg: AppConfig,
    *,
    glossary: Glossary | None = None,
    llm: LLMClient | None = None,
) -> Transcript:
    pp = cfg.postprocess
    out = transcript.model_copy(deep=True)

    # القاموس: ميتاداتا الفيديو + ملف المستخدم + ما مُرِّر صراحةً
    gl = glossary or Glossary()
    if pp.glossary:
        video = transcript.metadata.get("video")
        if video:
            gl = gl.merge(Glossary.from_metadata(VideoMetadata.model_validate(video)))
        if pp.glossary_file:
            gl = gl.merge(Glossary.from_yaml(pp.glossary_file))

    segments: list[Segment] = []
    dropped_empty = 0
    for seg in out.segments:
        seg.meta.setdefault("original_text", seg.text)
        if pp.normalize:
            seg = apply_writing_policy(seg, cfg.writing_policy, gl.latin_map)
        if not seg.text.strip():
            dropped_empty += 1
            continue
        if pp.glossary:
            seg = apply_glossary(seg, gl, min_similarity=pp.glossary_min_similarity)
        seg = flag_low_confidence(seg, pp)
        segments.append(seg)
    out.segments = segments

    if pp.llm_correction:
        client = llm or build_llm_client(pp.llm)
        if client is None:
            log.warning("llm_correction مفعّل لكن postprocess.llm.base_url/model غير مضبوطين؛ تخطّي.")
        else:
            out = correct_with_llm(out, client, gl.prompt_terms(), pp)

    corrections = [c for s in out.segments for c in s.meta.get("corrections", [])]
    out.metadata["postprocess"] = {
        "segments": len(out.segments),
        "dropped_empty": dropped_empty,
        "corrections": len(corrections),
        "needs_review": len(out.review_queue()),
        "writing_policy": cfg.writing_policy.model_dump(),
    }
    return out
