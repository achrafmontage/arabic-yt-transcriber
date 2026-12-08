"""شغّل ASR على كل chunks وركّبها في Transcript واحد بزمن الفيديو الكامل.

- تصويت اللغة على أطول N مقاطع (اكتشاف لكل مقطع قصير يخطئ كثيراً).
- تخزين مؤقت لكل مقطع: إن انقطع Colab تستأنف دون إعادة ما اكتمل.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from transcriber.asr.base import ASRBackend
from transcriber.asr.factory import build_asr
from transcriber.asr.filters import assess_segment
from transcriber.asr.prompt import build_initial_prompt
from transcriber.audio.prepare import AudioChunk, PreparedAudio
from transcriber.config import AppConfig
from transcriber.logging_utils import get_logger
from transcriber.types import Segment, Transcript, Word

log = get_logger("asr.runner")


def shift_segment(seg: Segment, offset: float) -> Segment:
    return seg.model_copy(
        update={
            "start": seg.start + offset,
            "end": seg.end + offset,
            "words": [
                Word(
                    start=w.start + offset,
                    end=w.end + offset,
                    text=w.text,
                    confidence=w.confidence,
                )
                for w in seg.words
            ],
        }
    )


def vote_language(backend: ASRBackend, chunks: list[AudioChunk], n: int) -> str | None:
    """صوّت على لغة أطول n مقاطع، موزونةً باحتمالية الاكتشاف. None إن لم يدعم المحرك ذلك."""
    detect = getattr(backend, "detect_language", None)
    if detect is None or not chunks:
        return None
    longest = sorted(chunks, key=lambda c: c.chunk.duration, reverse=True)[:n]
    weights: Counter[str] = Counter()
    for ac in longest:
        lang, prob = detect(str(ac.path))
        weights[lang] += prob
    return weights.most_common(1)[0][0] if weights else None


def _cache_key(
    backend: ASRBackend,
    model: str,
    language: str | None,
    prompt: str | None,
    chunks: list[AudioChunk],
) -> str:
    """يتضمن حدود المقاطع: تغيير VAD يغيّر معنى فهرس كل chunk فلا يجوز إعادة استخدام كاش قديم."""
    sig = [(round(c.chunk.start, 3), round(c.chunk.end, 3)) for c in chunks]
    ident = getattr(backend, "cache_id", None) or f"{backend.name}|{model}"
    raw = json.dumps([ident, language, prompt, sig], ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def transcribe_prepared(
    prepared: PreparedAudio,
    cfg: AppConfig,
    backend: ASRBackend | None = None,
    cache_dir: str | Path | None = None,
) -> Transcript:
    backend = backend or build_asr(cfg)
    language = cfg.asr.language or vote_language(
        backend, prepared.chunks, cfg.asr.language_detect_chunks
    )
    prompt = cfg.asr.initial_prompt
    if prompt is None and cfg.asr.use_metadata_prompt:
        prompt = build_initial_prompt(prepared.metadata)
    log.info("language=%s | prompt=%r | chunks=%d", language, prompt, len(prepared.chunks))

    begin = getattr(backend, "begin", None)  # الموجِّه يقرر نموذجه قبل التفريغ (ويخزّن قراره)
    if begin is not None:
        begin(prepared.chunks, language=language, initial_prompt=prompt, cache_dir=cache_dir)

    cache: Path | None = None
    if cache_dir is not None:
        cache = Path(cache_dir) / _cache_key(
            backend, cfg.asr.model, language, prompt, prepared.chunks
        )
        cache.mkdir(parents=True, exist_ok=True)

    segments: list[Segment] = []
    dropped = 0
    for ac in prepared.chunks:
        cache_file = cache / f"{ac.chunk.index:05d}.json" if cache else None
        if cache_file is not None and cache_file.exists():
            raw = [Segment.model_validate(d) for d in json.loads(cache_file.read_text("utf-8"))]
        else:
            raw = backend.transcribe(str(ac.path), language=language, initial_prompt=prompt)
            if cache_file is not None:
                cache_file.write_text(
                    json.dumps([s.model_dump() for s in raw], ensure_ascii=False), "utf-8"
                )
        for seg in raw:
            seg = shift_segment(seg, ac.offset)
            seg.meta["chunk"] = ac.chunk.index
            if cfg.asr.filter_hallucinations:
                a = assess_segment(seg)
                if a.drop:
                    dropped += 1
                    continue
                if a.flags:
                    seg.meta["flags"] = a.flags
                    seg.needs_review = True
            segments.append(seg)

    if dropped:
        log.info("dropped %d suspected hallucination segments", dropped)
    segments.sort(key=lambda s: s.start)
    metadata: dict[str, Any] = {
        "title": prepared.metadata.title,
        "duration": prepared.duration,
        "backend": backend.name,
        "model": cfg.asr.model,
        "initial_prompt": prompt,
        "video": prepared.metadata.model_dump(),
    }
    decision = getattr(backend, "decision", None)
    if decision is not None:
        metadata["routing"] = decision.to_dict()
    return Transcript(
        segments=segments,
        language=language,
        source=prepared.source,
        metadata=metadata,
    )
