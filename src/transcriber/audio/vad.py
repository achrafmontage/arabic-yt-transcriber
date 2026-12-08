"""كشف الكلام (VAD). Silero هو الأساس؛ EnergyVAD احتياطي خفيف بلا اعتماديات.

وجود VAD قبل Whisper يقلل الهلوسة على الصمت والموسيقى ويحسّن الطوابع الزمنية.
"""

from __future__ import annotations

import array
import math
import wave
from typing import Protocol

from transcriber.audio.chunking import Span
from transcriber.config import VADConfig
from transcriber.errors import MissingDependencyError


class VAD(Protocol):
    def detect(self, wav_path: str) -> list[Span]: ...


class SileroVAD:
    def __init__(self, cfg: VADConfig, sample_rate: int = 16000) -> None:
        self.cfg = cfg
        self.sample_rate = sample_rate
        self._model = None

    def _load(self):  # type: ignore[no-untyped-def]
        try:
            from silero_vad import load_silero_vad
        except ImportError as e:
            raise MissingDependencyError(
                "silero-vad غير مثبت: `pip install silero-vad` (أو `pip install -e .[audio]`)"
            ) from e
        if self._model is None:
            self._model = load_silero_vad()
        return self._model

    def detect(self, wav_path: str) -> list[Span]:
        from silero_vad import get_speech_timestamps, read_audio

        model = self._load()
        wav = read_audio(wav_path, sampling_rate=self.sample_rate)
        stamps = get_speech_timestamps(
            wav,
            model,
            threshold=self.cfg.threshold,
            sampling_rate=self.sample_rate,
            min_speech_duration_ms=self.cfg.min_speech_ms,
            min_silence_duration_ms=self.cfg.min_silence_ms,
            speech_pad_ms=self.cfg.speech_pad_ms,
            max_speech_duration_s=self.cfg.max_chunk_s,
            return_seconds=True,
        )
        return [Span(float(t["start"]), float(t["end"])) for t in stamps]


def spans_from_flags(
    flags: list[bool],
    frame_s: float,
    *,
    min_speech_ms: int,
    min_silence_ms: int,
    pad_ms: int,
    total_s: float,
) -> list[Span]:
    """حوّل قائمة إطارات (كلام/صمت) إلى مقاطع مع تنعيم: سدّ الفجوات القصيرة وتجاهل الومضات."""
    raw: list[list[float]] = []
    start: float | None = None
    for i, f in enumerate(flags):
        t = i * frame_s
        if f and start is None:
            start = t
        elif not f and start is not None:
            raw.append([start, t])
            start = None
    if start is not None:
        raw.append([start, len(flags) * frame_s])

    merged: list[list[float]] = []
    for s in raw:
        if merged and s[0] - merged[-1][1] < min_silence_ms / 1000:
            merged[-1][1] = s[1]
        else:
            merged.append(s)

    pad = pad_ms / 1000
    return [
        Span(max(0.0, a - pad), min(total_s, b + pad))
        for a, b in merged
        if b - a >= min_speech_ms / 1000
    ]


class EnergyVAD:
    """VAD بسيط بالطاقة (RMS). للاختبارات والعمل دون torch؛ أدنى دقة من Silero."""

    def __init__(self, cfg: VADConfig, energy_threshold: float = 500.0, frame_ms: int = 30) -> None:
        self.cfg = cfg
        self.energy_threshold = energy_threshold
        self.frame_ms = frame_ms

    def detect(self, wav_path: str) -> list[Span]:
        with wave.open(wav_path, "rb") as w:
            rate, nch = w.getframerate(), w.getnchannels()
            data = array.array("h")
            data.frombytes(w.readframes(w.getnframes()))
        step = int(rate * self.frame_ms / 1000) * nch
        flags: list[bool] = []
        for i in range(0, len(data) - step + 1, step):
            frame = data[i : i + step]
            rms = math.sqrt(sum(x * x for x in frame) / len(frame))
            flags.append(rms >= self.energy_threshold)
        total_s = len(data) / nch / rate
        return spans_from_flags(
            flags,
            self.frame_ms / 1000,
            min_speech_ms=self.cfg.min_speech_ms,
            min_silence_ms=self.cfg.min_silence_ms,
            pad_ms=self.cfg.speech_pad_ms,
            total_s=total_s,
        )


def build_vad(cfg: VADConfig, sample_rate: int = 16000) -> VAD:
    if cfg.backend == "silero":
        return SileroVAD(cfg, sample_rate)
    return EnergyVAD(cfg)
