"""مصدر (رابط/ملف) → WAV 16kHz → VAD → chunks مقصوصة على القرص + manifest.json."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from transcriber.audio.chunking import Chunk, build_chunks
from transcriber.audio.ffmpeg import probe_duration, to_wav
from transcriber.audio.vad import VAD, build_vad
from transcriber.audio.wavio import slice_wav
from transcriber.config import AppConfig
from transcriber.errors import AudioError
from transcriber.ingest import ingest
from transcriber.ingest.metadata import VideoMetadata
from transcriber.logging_utils import get_logger

log = get_logger("audio.prepare")


@dataclass
class AudioChunk:
    chunk: Chunk
    path: Path

    @property
    def offset(self) -> float:
        """الإزاحة الزمنية لإعادة الطوابع النسبية إلى زمن الفيديو الكامل."""
        return self.chunk.start


@dataclass
class PreparedAudio:
    source: str
    wav_path: Path
    duration: float
    chunks: list[AudioChunk] = field(default_factory=list)
    metadata: VideoMetadata = field(default_factory=VideoMetadata)

    @property
    def speech_duration(self) -> float:
        return sum(c.chunk.duration for c in self.chunks)


def prepare_audio(
    source: str,
    cfg: AppConfig,
    workdir: str | Path | None = None,
    vad: VAD | None = None,
) -> PreparedAudio:
    workdir = Path(workdir or cfg.ingest.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    if cfg.audio.separate_music or cfg.audio.denoise:
        log.warning("separate_music/denoise غير منفَّذين بعد؛ سيُتجاهلان (مخطط لهما لاحقاً).")

    ing = ingest(source, workdir, cfg.ingest)
    wav_path = to_wav(
        ing.path, workdir / "audio_16k.wav", cfg.audio.sample_rate, cfg.audio.channels
    )
    duration = probe_duration(wav_path)
    if duration <= 0:
        raise AudioError(f"empty audio: {source}")

    vad = vad or build_vad(cfg.vad, cfg.audio.sample_rate)
    spans = vad.detect(str(wav_path))
    chunks = build_chunks(
        spans,
        max_chunk_s=cfg.vad.max_chunk_s,
        merge_gap_s=cfg.vad.merge_gap_s,
        min_chunk_s=cfg.vad.min_chunk_s,
        total_duration=duration,
    )
    if not chunks:
        log.warning("لم يُكتشف أي كلام في %s", source)

    paths = slice_wav(wav_path, [(c.start, c.end) for c in chunks], workdir / "chunks")
    result = PreparedAudio(
        source=ing.source,
        wav_path=wav_path,
        duration=duration,
        chunks=[AudioChunk(c, p) for c, p in zip(chunks, paths, strict=True)],
        metadata=ing.metadata,
    )
    _write_manifest(result, workdir / "manifest.json", fingerprint(source, cfg))
    log.info(
        "audio %.1fs → %d chunks (speech %.1fs)", duration, len(chunks), result.speech_duration
    )
    return result


def fingerprint(source: str, cfg: AppConfig) -> str:
    """بصمة تتغير إذا تغيّر المصدر أو إعدادات الصوت/VAD (فتُبطل إعادة الاستخدام)."""
    raw = json.dumps(
        [source, cfg.audio.model_dump(), cfg.vad.model_dump()], sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def load_prepared(workdir: str | Path, source: str, cfg: AppConfig) -> PreparedAudio | None:
    """أعد تحضيراً سابقاً من manifest إن كان مطابقاً للمصدر والإعدادات وملفاته كاملة، وإلا None."""
    path = Path(workdir) / "manifest.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("fingerprint") != fingerprint(source, cfg):
            return None
        wav = Path(data["wav"])
        chunks = [
            AudioChunk(Chunk(c["index"], c["start"], c["end"]), Path(c["path"]))
            for c in data["chunks"]
        ]
        if not wav.is_file() or not all(c.path.is_file() for c in chunks):
            return None
        return PreparedAudio(
            source=data["source"],
            wav_path=wav,
            duration=data["duration"],
            chunks=chunks,
            metadata=VideoMetadata.model_validate(data["metadata"]),
        )
    except (KeyError, ValueError, TypeError):
        return None


def _write_manifest(p: PreparedAudio, path: Path, fp: str = "") -> None:
    data = {
        "fingerprint": fp,
        "source": p.source,
        "wav": str(p.wav_path),
        "duration": p.duration,
        "speech_duration": p.speech_duration,
        "metadata": p.metadata.model_dump(),
        "chunks": [
            {
                "index": c.chunk.index,
                "start": c.chunk.start,
                "end": c.chunk.end,
                "path": str(c.path),
            }
            for c in p.chunks
        ],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
