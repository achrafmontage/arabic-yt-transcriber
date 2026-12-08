"""تعليم المقاطع المشكوك فيها للمراجعة البشرية، وتحديد الكلمات التي يجب تظليلها.

القاعدة معامَلة (confidence_rule) كي تستخدمها المعالجة ومعايِر العتبات (review/calibrate.py)
بالكود نفسه تماماً؛ وإلا فالعتبات «المثلى» المحسوبة لن تطابق ما يطبّقه الأنبوب فعلاً.
"""

from __future__ import annotations

from transcriber.config import PostprocessConfig
from transcriber.types import Segment

CONFIDENCE_FLAGS = ("low_confidence", "low_conf_words")


def _add_flag(seg: Segment, flag: str) -> None:
    flags = seg.meta.setdefault("flags", [])
    if flag not in flags:
        flags.append(flag)


def low_word_indices(seg: Segment, word_thr: float) -> list[int]:
    if not seg.words or seg.meta.get("words_aligned") is False:
        return []
    return [
        i for i, w in enumerate(seg.words) if w.confidence is not None and w.confidence < word_thr
    ]


def confidence_rule(
    seg: Segment, *, seg_thr: float, word_thr: float, min_words: int, fraction: float
) -> list[str]:
    """أسباب التعليم بحسب الثقة وحدها: low_confidence (المقطع) و/أو low_conf_words (كلمات)."""
    reasons: list[str] = []
    if seg.confidence is not None and seg.confidence < seg_thr:
        reasons.append("low_confidence")
    low = low_word_indices(seg, word_thr)
    if len(low) >= min_words or (low and len(low) / len(seg.words) >= fraction):
        reasons.append("low_conf_words")
    return reasons


def flag_low_confidence(seg: Segment, cfg: PostprocessConfig) -> Segment:
    out = seg.model_copy(deep=True)
    reasons = confidence_rule(
        out,
        seg_thr=cfg.low_confidence_threshold,
        word_thr=cfg.low_confidence_word_threshold,
        min_words=cfg.low_confidence_min_words,
        fraction=cfg.low_confidence_word_fraction,
    )
    if out.words and out.meta.get("words_aligned") is not False:
        out.meta["low_conf_words"] = low_word_indices(out, cfg.low_confidence_word_threshold)
    for r in reasons:
        _add_flag(out, r)
    if reasons:
        out.needs_review = True
    return out
