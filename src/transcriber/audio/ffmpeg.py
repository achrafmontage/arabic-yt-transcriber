"""أغلفة ffmpeg/ffprobe. كل الصوت داخل الأنبوب يُحوَّل إلى WAV 16kHz mono PCM16."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from transcriber.errors import AudioError, MissingDependencyError


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise MissingDependencyError(
                f"'{tool}' غير موجود. ثبّته: `apt-get install -y ffmpeg` (Colab/Ubuntu) "
                "أو `brew install ffmpeg` (macOS)."
            )


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or "").strip().splitlines()[-5:]
        raise AudioError(f"{cmd[0]} failed: " + " | ".join(tail)) from e


def probe_duration(path: str | Path) -> float:
    require_ffmpeg()
    out = _run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ]
    )  # fmt: skip
    try:
        return float(out.stdout.strip())
    except ValueError as e:
        raise AudioError(f"could not read duration of {path}") from e


def to_wav(
    src: str | Path,
    dst: str | Path,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    """حوّل أي ملف صوت/فيديو إلى WAV PCM16 بالمعدل والقنوات المطلوبة."""
    require_ffmpeg()
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise AudioError(f"input not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
            "-ac", str(channels), "-ar", str(sample_rate),
            "-c:a", "pcm_s16le", str(dst),
        ]
    )  # fmt: skip
    return dst
