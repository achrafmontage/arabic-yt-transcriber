"""محرك faster-whisper (CTranslate2): الأساس السريع على GPU/CPU."""

from __future__ import annotations

import math
from typing import Any

from transcriber.asr.base import register_backend
from transcriber.asr.device import resolve_device
from transcriber.errors import MissingDependencyError
from transcriber.logging_utils import get_logger
from transcriber.types import Segment, Word

log = get_logger("asr.faster_whisper")


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def segment_from_fw(raw: Any, language: str | None) -> Segment:
    """حوّل مقطع faster-whisper إلى Segment (دالة نقية قابلة للاختبار)."""
    words = [
        Word(
            start=max(0.0, float(w.start)),
            end=max(float(w.start), float(w.end), 0.0),
            text=str(w.word).strip(),
            confidence=_clip01(float(w.probability)) if w.probability is not None else None,
        )
        for w in (getattr(raw, "words", None) or [])
        if str(w.word).strip()
    ]
    avg_logprob = getattr(raw, "avg_logprob", None)
    if words and all(w.confidence is not None for w in words):
        conf: float | None = sum(w.confidence for w in words) / len(words)  # type: ignore[misc]
    elif avg_logprob is not None:
        conf = _clip01(math.exp(float(avg_logprob)))
    else:
        conf = None
    start = max(0.0, float(raw.start))
    return Segment(
        start=start,
        end=max(start, float(raw.end)),
        text=str(raw.text).strip(),
        words=words,
        confidence=conf,
        language=language,
        meta={
            "avg_logprob": avg_logprob,
            "no_speech_prob": getattr(raw, "no_speech_prob", None),
            "compression_ratio": getattr(raw, "compression_ratio", None),
        },
    )


@register_backend("faster-whisper")
class FasterWhisperBackend:
    name = "faster-whisper"

    def __init__(
        self,
        model: str = "large-v3",
        device: str = "auto",
        compute_type: str = "float16",
        beam_size: int = 5,
        word_timestamps: bool = True,
        download_root: str | None = None,
        **_: Any,
    ) -> None:
        self.model_name = model
        self.device, self.compute_type = resolve_device(device, compute_type)
        self.beam_size = beam_size
        self.word_timestamps = word_timestamps
        self.download_root = download_root
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise MissingDependencyError(
                    "faster-whisper غير مثبت: `pip install faster-whisper` "
                    "(أو `pip install -e .[asr]`)"
                ) from e
            log.info("loading %s on %s (%s)", self.model_name, self.device, self.compute_type)
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
                download_root=self.download_root,
            )
        return self._model

    def detect_language(self, audio_path: str) -> tuple[str, float]:
        from faster_whisper import decode_audio

        model = self._load()
        audio = decode_audio(audio_path, sampling_rate=16000)
        lang, prob, _all = model.detect_language(audio)
        return str(lang), float(prob)

    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> list[Segment]:
        model = self._load()
        raw_segments, info = model.transcribe(
            audio_path,
            language=language,
            initial_prompt=initial_prompt,
            beam_size=self.beam_size,
            word_timestamps=self.word_timestamps,
            vad_filter=False,  # التقطيع تم مسبقاً بـ Silero
            condition_on_previous_text=False,  # المقاطع مستقلة: يمنع انتشار الهلوسة
        )
        lang = language or getattr(info, "language", None)
        return [segment_from_fw(s, lang) for s in raw_segments]
