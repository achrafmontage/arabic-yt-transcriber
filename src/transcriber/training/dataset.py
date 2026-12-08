"""Dataset وCollator ومقاييس Whisper بلا torch (numpy فقط): torch يُستورد عند الحاجة وحسب.

DataLoader يكفيه __len__ و__getitem__ (map-style)، فلا حاجة لوراثة torch.utils.data.Dataset.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from transcriber.evaluation.metrics import char_counts, word_counts
from transcriber.training.config import AugmentSettings
from transcriber.training.data import Example, augment, load_wav16k


class WhisperDataset:
    """يقرأ الصوت عند الطلب (لا تحميل مسبق للذاكرة)، يضخّمه للتدريب فقط، ويحوّله لسمات ووسوم."""

    def __init__(
        self,
        examples: Sequence[Example],
        feature_fn: Callable[[Any], Any],
        tokenize_fn: Callable[[str], list[int]],
        *,
        augment_cfg: AugmentSettings | None = None,
        seed: int = 0,
    ) -> None:
        self.examples = list(examples)
        self.feature_fn = feature_fn
        self.tokenize_fn = tokenize_fn
        self.augment_cfg = augment_cfg
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """تضخيم مختلف في كل epoch لكن قابل لإعادة الإنتاج (البذرة = seed, index, epoch)."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> dict[str, Any]:
        import numpy as np

        ex = self.examples[i]
        audio = load_wav16k(ex.audio)
        if self.augment_cfg is not None and self.augment_cfg.enabled:
            audio = augment(
                audio, np.random.default_rng([self.seed, i, self.epoch]), self.augment_cfg
            )
        return {"input_features": self.feature_fn(audio), "labels": self.tokenize_fn(ex.text)}


class SpeechSeq2SeqCollator:
    """يجمّع دفعة: يكدّس السمات، ويبطّن الوسوم بـ -100 (تُتجاهل في الخسارة).

    وصفة Whisper القياسية: إن بدأت كل الوسوم بـ decoder_start_token_id تُزال لأن النموذج
    يضيفه بنفسه عند إزاحة الوسوم؛ تركه يكرّر البادئة ويفسد التعلّم بصمت.
    """

    def __init__(
        self,
        decoder_start_token_id: int | None,
        to_tensor: Callable[[Any], Any] | None = None,
        label_pad: int = -100,
    ) -> None:
        self.start = decoder_start_token_id
        self.to_tensor = to_tensor
        self.label_pad = label_pad

    def _convert(self, arr: Any) -> Any:
        if self.to_tensor is not None:
            return self.to_tensor(arr)
        import torch

        return torch.as_tensor(arr)

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import numpy as np

        feats = np.stack([np.asarray(b["input_features"], dtype=np.float32) for b in batch])
        width = max(len(b["labels"]) for b in batch)
        labels = np.full((len(batch), width), self.label_pad, dtype=np.int64)
        for r, b in enumerate(batch):
            labels[r, : len(b["labels"])] = b["labels"]
        if (
            self.start is not None
            and labels.shape[1] > 0
            and bool((labels[:, 0] == self.start).all())
        ):
            labels = labels[:, 1:]
        return {"input_features": self._convert(feats), "labels": self._convert(labels)}


def corpus_metrics(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, float]:
    """WER/CER مجمَّعان (micro) بعد normalize_for_eval: مطابقان لمقاييس تقييم الخطوة 6."""
    w = c = None
    for r, h in zip(refs, hyps, strict=True):
        w = word_counts(r, h) if w is None else w + word_counts(r, h)
        c = char_counts(r, h) if c is None else c + char_counts(r, h)
    if w is None or c is None:
        return {"wer": 0.0, "cer": 0.0}
    return {"wer": w.rate, "cer": c.rate}


def make_compute_metrics(tokenizer: Any) -> Callable[[Any], dict[str, float]]:
    """دالة compute_metrics لـ Seq2SeqTrainer: تفكّ التنبؤات والوسوم (بعد استبدال -100) وتقيس."""

    def compute(pred: Any) -> dict[str, float]:
        import numpy as np

        pred_ids = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        label_ids = np.array(pred.label_ids, copy=True)
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        hyps = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        refs = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return corpus_metrics(refs, hyps)

    return compute
