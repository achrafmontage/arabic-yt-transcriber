"""قراءة/تقطيع WAV بالمكتبة القياسية فقط (PCM16 mono) — بلا اعتماديات ثقيلة."""

from __future__ import annotations

import wave
from collections.abc import Iterable
from pathlib import Path

from transcriber.errors import AudioError


def wav_info(path: str | Path) -> tuple[int, int, float]:
    """يعيد (sample_rate, channels, duration_s) ويتحقق أن الصيغة PCM16."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise AudioError(f"{path}: expected 16-bit PCM WAV")
        return w.getframerate(), w.getnchannels(), w.getnframes() / w.getframerate()


def slice_wav(
    src: str | Path,
    spans: Iterable[tuple[float, float]],
    out_dir: str | Path,
    prefix: str = "chunk",
) -> list[Path]:
    """اقتطع كل (start, end) بالثواني إلى ملف WAV مستقل. يحافظ على الترتيب."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    with wave.open(str(src), "rb") as r:
        if r.getsampwidth() != 2:
            raise AudioError(f"{src}: expected 16-bit PCM WAV")
        rate, nch, total = r.getframerate(), r.getnchannels(), r.getnframes()
        for i, (start, end) in enumerate(spans):
            a = max(0, min(total, round(start * rate)))
            b = max(a, min(total, round(end * rate)))
            r.setpos(a)
            frames = r.readframes(b - a)
            path = out_dir / f"{prefix}_{i:05d}.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(nch)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(frames)
            paths.append(path)
    return paths
