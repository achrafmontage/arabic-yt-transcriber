"""تمييز المتحدثين بـ pyannote.audio (يتطلب قبول شروط النموذج على Hugging Face و HF_TOKEN).

تنبيه: واجهة pyannote تغيّرت بين الإصدارات (use_auth_token ← token، وناتج
Annotation ← DiarizeOutput)؛ الكود يتعامل مع الشكلين لكنه لم يُجرَّب هنا على
النموذج الحقيقي (يحتاج GPU وتوكن). اختبره على Colab.
"""

from __future__ import annotations

import os
from typing import Any

from transcriber.config import DiarizationConfig
from transcriber.diarize.base import SpeakerTurn
from transcriber.errors import MissingDependencyError, TranscriberError
from transcriber.logging_utils import get_logger

log = get_logger("diarize.pyannote")


class PyannoteDiarizer:
    def __init__(self, cfg: DiarizationConfig) -> None:
        self.cfg = cfg
        self._pipeline: Any = None

    def _load(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        try:
            from pyannote.audio import Pipeline
        except ImportError as e:
            raise MissingDependencyError(
                "pyannote.audio غير مثبت: `pip install pyannote.audio` ثم اقبل شروط النموذج "
                f"{self.cfg.model} على huggingface.co واضبط {self.cfg.hf_token_env}"
            ) from e
        token = os.environ.get(self.cfg.hf_token_env)
        if not token:
            raise TranscriberError(
                f"متغير البيئة {self.cfg.hf_token_env} غير مضبوط: pyannote يحتاج توكن Hugging Face"
            )
        try:
            pipe = Pipeline.from_pretrained(self.cfg.model, token=token)
        except TypeError:  # إصدارات أقدم
            pipe = Pipeline.from_pretrained(self.cfg.model, use_auth_token=token)
        if pipe is None:
            raise TranscriberError(
                f"تعذّر تحميل {self.cfg.model}: تأكد من قبول شروط النموذج (وأي نماذج تعتمد عليها)"
            )
        try:
            import torch

            if torch.cuda.is_available():
                pipe.to(torch.device("cuda"))
        except ImportError:
            pass
        self._pipeline = pipe
        return pipe

    def diarize(self, wav_path: str) -> list[SpeakerTurn]:
        pipe = self._load()
        kwargs = {
            k: v
            for k, v in {
                "min_speakers": self.cfg.min_speakers,
                "max_speakers": self.cfg.max_speakers,
            }.items()
            if v is not None
        }
        out = pipe(wav_path, **kwargs)
        annotation = getattr(out, "speaker_diarization", out)  # pyannote 4: DiarizeOutput
        return [
            SpeakerTurn(float(turn.start), float(turn.end), str(label))
            for turn, _, label in annotation.itertracks(yield_label=True)
        ]


def build_diarizer(cfg: DiarizationConfig) -> PyannoteDiarizer:
    return PyannoteDiarizer(cfg)
