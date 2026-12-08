"""محرك WhisperX (تجريبي): Whisper + محاذاة wav2vec2 لطوابع كلمات أدق.

ملاحظة: واجهة whisperx تتغير بين الإصدارات ولم تُختبر هنا على GPU؛ اختبرها على Colab
وثبّت الإصدار الذي ينجح. الـ initial_prompt يُمرَّر عند البناء فقط (لا لكل مقطع).
"""

from __future__ import annotations

from typing import Any

from transcriber.asr.base import register_backend
from transcriber.asr.device import resolve_device
from transcriber.errors import MissingDependencyError
from transcriber.logging_utils import get_logger
from transcriber.types import Segment, Word

log = get_logger("asr.whisperx")


def segments_from_aligned(aligned: dict[str, Any], language: str | None) -> list[Segment]:
    """حوّل ناتج whisperx.align إلى Segment. بعض الكلمات (أرقام/رموز) بلا طوابع فتُتخطى."""
    out: list[Segment] = []
    for s in aligned.get("segments", []):
        words = []
        for w in s.get("words", []):
            if "start" not in w or "end" not in w:
                continue
            score = w.get("score")
            words.append(
                Word(
                    start=max(0.0, float(w["start"])),
                    end=max(float(w["start"]), float(w["end"])),
                    text=str(w["word"]).strip(),
                    confidence=None if score is None else max(0.0, min(1.0, float(score))),
                )
            )
        scores = [w.confidence for w in words if w.confidence is not None]
        start = max(0.0, float(s["start"]))
        out.append(
            Segment(
                start=start,
                end=max(start, float(s["end"])),
                text=str(s["text"]).strip(),
                words=words,
                confidence=sum(scores) / len(scores) if scores else None,
                language=language,
            )
        )
    return out


@register_backend("whisperx")
class WhisperXBackend:
    name = "whisperx"

    def __init__(
        self,
        model: str = "large-v3",
        device: str = "auto",
        compute_type: str = "float16",
        beam_size: int = 5,
        download_root: str | None = None,
        initial_prompt: str | None = None,
        batch_size: int = 8,
        **_: Any,
    ) -> None:
        self.model_name = model
        self.device, self.compute_type = resolve_device(device, compute_type)
        self.beam_size = beam_size
        self.download_root = download_root
        self.initial_prompt = initial_prompt
        self.batch_size = batch_size
        self._model: Any = None
        self._align: dict[str, tuple[Any, Any]] = {}

    def _wx(self) -> Any:
        try:
            import whisperx
        except ImportError as e:
            raise MissingDependencyError("whisperx غير مثبت: `pip install whisperx`") from e
        return whisperx

    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> list[Segment]:
        wx = self._wx()
        if self._model is None:
            self._model = wx.load_model(
                self.model_name,
                self.device,
                compute_type=self.compute_type,
                download_root=self.download_root,
                asr_options={"beam_size": self.beam_size, "initial_prompt": self.initial_prompt},
            )
        if initial_prompt and initial_prompt != self.initial_prompt:
            log.warning("whisperx: initial_prompt لكل مقطع غير مدعوم؛ مرّره عند البناء.")
        audio = wx.load_audio(audio_path)
        result = self._model.transcribe(audio, batch_size=self.batch_size, language=language)
        lang = result.get("language") or language or "ar"
        if lang not in self._align:
            self._align[lang] = wx.load_align_model(language_code=lang, device=self.device)
        model_a, meta = self._align[lang]
        aligned = wx.align(
            result["segments"], model_a, meta, audio, self.device, return_char_alignments=False
        )
        return segments_from_aligned(aligned, lang)
