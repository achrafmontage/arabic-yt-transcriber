"""الأنبوب الكامل: مصدر → صوت/VAD → ASR → ما بعد المعالجة → تصدير. قابل للاستئناف."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from transcriber.asr import ASRBackend, transcribe_prepared
from transcriber.audio.prepare import PreparedAudio, load_prepared, prepare_audio
from transcriber.config import AppConfig
from transcriber.diarize import Diarizer, SpeakerTurn, assign_speakers
from transcriber.export import export_transcript
from transcriber.ingest import slugify, source_key
from transcriber.logging_utils import get_logger
from transcriber.postprocess import Glossary, postprocess_transcript
from transcriber.postprocess.llm_correct import LLMClient
from transcriber.types import Transcript

log = get_logger("pipeline")


@dataclass
class PipelineResult:
    transcript: Transcript  # بعد ما بعد المعالجة
    raw: Transcript  # مخرج ASR كما هو (يُحفظ للتقييم والتدريب)
    prepared: PreparedAudio
    files: dict[str, Path]
    workdir: Path


def _diarization_turns(
    prepared: PreparedAudio, cfg: AppConfig, work: Path, diarizer: Diarizer | None, force: bool
) -> list[SpeakerTurn]:
    """أدوار المتحدثين مع كاش في مجلد العمل (المفتاح: المعاملات المؤثرة والصوت)."""
    d = cfg.diarization
    sig = hashlib.sha1(
        json.dumps(
            [d.model, d.min_speakers, d.max_speakers, round(prepared.duration, 2)], sort_keys=True
        ).encode()
    ).hexdigest()[:12]
    cache = work / "diarization.json"
    if not force and cache.is_file():
        try:
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if saved.get("signature") == sig:
                return [SpeakerTurn(**t) for t in saved["turns"]]
        except (ValueError, KeyError, TypeError):
            pass
    if diarizer is None:
        from transcriber.diarize.pyannote_backend import build_diarizer

        diarizer = build_diarizer(d)
    turns = diarizer.diarize(str(prepared.wav_path))
    cache.write_text(
        json.dumps({"signature": sig, "turns": [t.__dict__ for t in turns]}, ensure_ascii=False),
        encoding="utf-8",
    )
    return turns


def transcribe_source(
    source: str,
    cfg: AppConfig,
    *,
    workdir: str | Path | None = None,
    backend: ASRBackend | None = None,
    glossary: Glossary | None = None,
    llm: LLMClient | None = None,
    diarizer: Diarizer | None = None,
    force: bool = False,
) -> tuple[Transcript, Transcript, PreparedAudio, Path]:
    """مصدر → (خام، نهائي، صوت محضَّر، مجلد العمل) دون تصدير. يعاد استخدامه في التقييم."""
    key = source_key(source)
    work = Path(workdir) if workdir else Path(cfg.ingest.workdir) / key
    work.mkdir(parents=True, exist_ok=True)

    prepared = None if force else load_prepared(work, source, cfg)
    if prepared is not None:
        log.info("إعادة استخدام الصوت المحضَّر من %s (استخدم force لإعادته)", work)
    else:
        prepared = prepare_audio(source, cfg, work)

    raw = transcribe_prepared(prepared, cfg, backend, cache_dir=work / "asr_cache")
    raw.metadata["source_key"] = key
    if cfg.diarization.enabled:
        turns = _diarization_turns(prepared, cfg, work, diarizer, force)
        raw = assign_speakers(raw, turns, cfg.diarization)
    (work / "transcript_raw.json").write_text(raw.to_json(), encoding="utf-8")

    final = postprocess_transcript(raw, cfg, glossary=glossary, llm=llm)
    (work / "transcript.json").write_text(final.to_json(), encoding="utf-8")
    return raw, final, prepared, work


def run_pipeline(
    source: str,
    cfg: AppConfig,
    *,
    workdir: str | Path | None = None,
    out_dir: str | Path | None = None,
    backend: ASRBackend | None = None,
    glossary: Glossary | None = None,
    llm: LLMClient | None = None,
    diarizer: Diarizer | None = None,
    force: bool = False,
) -> PipelineResult:
    raw, final, prepared, work = transcribe_source(
        source,
        cfg,
        workdir=workdir,
        backend=backend,
        glossary=glossary,
        llm=llm,
        diarizer=diarizer,
        force=force,
    )
    key = source_key(source)
    basename = slugify(prepared.metadata.title) or key
    files = export_transcript(final, out_dir or cfg.export.output_dir, basename, cfg.export)
    log.info("تم: %s", ", ".join(f"{k}={v}" for k, v in files.items()))
    return PipelineResult(final, raw, prepared, files, work)
