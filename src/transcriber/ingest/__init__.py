from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from transcriber.config import IngestConfig
from transcriber.errors import IngestError
from transcriber.ingest.metadata import VideoMetadata
from transcriber.ingest.youtube import download_audio, is_youtube_url, slugify, source_key

__all__ = [
    "IngestResult",
    "VideoMetadata",
    "ingest",
    "is_youtube_url",
    "slugify",
    "source_key",
]


@dataclass
class IngestResult:
    path: Path
    metadata: VideoMetadata
    source: str


def ingest(source: str, workdir: str | Path, cfg: IngestConfig | None = None) -> IngestResult:
    """مصدر واحد موحّد: رابط يوتيوب أو مسار ملف محلي (صوت/فيديو).

    رفع المستخدم لملفه الخاص هو المسار الأسلم قانونياً للنسخة التجارية.
    """
    cfg = cfg or IngestConfig()
    if is_youtube_url(source):
        path, meta = download_audio(
            source,
            Path(workdir) / "download",
            cookies_file=cfg.cookies_file,
            max_duration_s=cfg.max_duration_s,
        )
        return IngestResult(path=path, metadata=meta, source=source)

    local = Path(source).expanduser()
    if not local.is_file():
        raise IngestError(f"not a YouTube URL and not an existing file: {source}")
    return IngestResult(path=local, metadata=VideoMetadata(title=local.stem), source=str(local))
