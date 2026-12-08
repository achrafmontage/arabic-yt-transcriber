from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from transcriber.errors import IngestError, MissingDependencyError
from transcriber.ingest.metadata import VideoMetadata, metadata_from_info
from transcriber.logging_utils import get_logger

log = get_logger("ingest.youtube")

_YOUTUBE_RE = re.compile(
    r"^(https?://)?((www|m|music)\.)?(youtube\.com|youtube-nocookie\.com|youtu\.be)/",
    re.IGNORECASE,
)


_VIDEO_ID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})")


def slugify(text: str, max_len: int = 60) -> str:
    """اسم ملف آمن يحتفظ بالحروف العربية."""
    slug = re.sub(r"[^\w\-]+", "_", text.strip(), flags=re.UNICODE).strip("_")
    return slug[:max_len].strip("_")


def source_key(source: str) -> str:
    """معرّف ثابت للمصدر (يُستخدم كاسم مجلد عمل لاستئناف التشغيل)."""
    src = source.strip()
    if is_youtube_url(src):
        m = _VIDEO_ID_RE.search(src)
        return f"yt_{m.group(1)}" if m else f"url_{hashlib.sha1(src.encode()).hexdigest()[:10]}"
    p = Path(src).expanduser()
    ident = str(p.resolve()) if p.exists() else src
    stem = slugify(p.stem, 40) or "file"
    return f"{stem}_{hashlib.sha1(ident.encode()).hexdigest()[:8]}"


def is_youtube_url(source: str) -> bool:
    return bool(_YOUTUBE_RE.match(source.strip()))


def download_audio(
    url: str,
    out_dir: str | Path,
    *,
    cookies_file: str | None = None,
    max_duration_s: float | None = None,
) -> tuple[Path, VideoMetadata]:
    """نزّل أفضل مسار صوتي (بدون فيديو) وأعد (المسار، الميتاداتا). فيديو واحد فقط، لا قوائم تشغيل."""
    try:
        import yt_dlp
    except ImportError as e:
        raise MissingDependencyError(
            "yt-dlp غير مثبت: `pip install yt-dlp` (أو `pip install -e .[ingest]`)"
        ) from e

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opts: dict[str, Any] = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    if cookies_file:
        opts["cookiefile"] = cookies_file

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info is None:
                raise IngestError(f"no information returned for {url}")
            duration = info.get("duration")
            if max_duration_s and duration and duration > max_duration_s:
                raise IngestError(
                    f"video is {duration:.0f}s, longer than the configured limit "
                    f"({max_duration_s:.0f}s). Raise ingest.max_duration_s to allow it."
                )
            log.info("downloading: %s (%s s)", info.get("title"), duration)
            done = ydl.process_ie_result(info, download=True)
            downloads = (done or {}).get("requested_downloads") or []
            path = Path(downloads[0]["filepath"]) if downloads else Path(ydl.prepare_filename(info))
    except IngestError:
        raise
    except Exception as e:  # yt-dlp يرمي أنواع أخطاء متعددة
        raise IngestError(f"failed to download {url}: {e}") from e

    if not path.exists():
        raise IngestError(f"download finished but file is missing: {path}")
    return path, metadata_from_info(info)
