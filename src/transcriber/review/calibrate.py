"""معايرة عتبات التعليم (needs_review) من بيانات مراجعة حقيقية.

يعالج ما كشفه تقييم الخطوة 6: العتبات الافتراضية لم تُعاير على أخطاء حقيقية.

المنهج:
- السكان = المقاطع المعلَّمة وقتها (كلها روجعت، وزنها 1) + عيّنة التدقيق ممثِّلةً لغير المعلَّم
  (وزن كل منها n_unflagged/k). بهذا يصح تقدير ما كانت ستلتقطه أي قاعدة بديلة دون انحياز الاختيار.
- نجرّب شبكة قواعد على confidence_rule نفسها التي يطبّقها الأنبوب (لا انجراف بين الحساب والتطبيق).
- التعليم الذي سببه غير الثقة (هلوسة، قاموس تقريبي...) يبقى معلَّماً في كل القواعد.
- المقياس: «أخطاء ملتقَطة» (كلمات خاطئة داخل المعلَّم ÷ كل الكلمات الخاطئة) مقابل «الجهد»
  (كلمات المعلَّم ÷ كل الكلمات). نختار أعلى التقاط ضمن ميزانية جهد.
- تحقق متقاطع بطيّتين: القاعدة المختارة على نصف البيانات تُقيَّم على النصف الآخر (للكشف عن فرط التلاؤم).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

from transcriber.config import PostprocessConfig
from transcriber.postprocess.confidence import CONFIDENCE_FLAGS, confidence_rule
from transcriber.review.session import ReviewSession
from transcriber.types import Segment

GRID: dict[str, list[float]] = {
    "seg_thr": [0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95],  # 0.0 = معطّل
    "word_thr": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    "min_words": [1, 2, 3],
    "fraction": [0.15, 0.25, 0.5, 1.01],  # 1.01 = معطّل
}


@dataclass
class Record:
    seg: Segment
    weight: float
    errors: int
    words: int
    other_flag: bool  # معلَّم لسبب غير الثقة: يبقى معلَّماً دائماً


Rule = tuple[float, float, int, float]  # seg_thr, word_thr, min_words, fraction


def collect(sessions: list[ReviewSession]) -> list[Record]:
    out: list[Record] = []
    for s in sessions:
        for index, st in s.segs.items():
            if not st.reviewed:
                continue
            seg = s.transcript.segments[index]
            flags = [f for f in seg.meta.get("flags", []) if f not in CONFIDENCE_FLAGS]
            out.append(Record(seg, st.weight, st.errors or 0, st.ref_words or 0, bool(flags)))
    return out


def _flags(rec: Record, rule: Rule) -> bool:
    if rec.other_flag:
        return True
    seg_thr, word_thr, min_words, frac = rule
    return bool(
        confidence_rule(
            rec.seg, seg_thr=seg_thr, word_thr=word_thr, min_words=min_words, fraction=frac
        )
    )


def evaluate(recs: list[Record], rule: Rule) -> dict[str, float | None]:
    tot_w = sum(r.weight * r.words for r in recs)
    tot_e = sum(r.weight * r.errors for r in recs)
    fl_w = fl_e = 0.0
    for r in recs:
        if _flags(r, rule):
            fl_w += r.weight * r.words
            fl_e += r.weight * r.errors
    effort = fl_w / tot_w if tot_w else 0.0
    recall = fl_e / tot_e if tot_e else None
    return {
        "effort": effort,
        "error_recall": recall,
        "lift": (recall / effort) if recall is not None and effort else None,
    }


def _rule_dict(rule: Rule) -> dict[str, float | int]:
    return {
        "low_confidence_threshold": rule[0],
        "low_confidence_word_threshold": rule[1],
        "low_confidence_min_words": rule[2],
        "low_confidence_word_fraction": rule[3],
    }


def _best(recs: list[Record], budget: float) -> tuple[Rule, dict[str, float | None]] | None:
    best: tuple[Rule, dict[str, float | None]] | None = None
    for seg_thr, word_thr, min_words, frac in itertools.product(
        GRID["seg_thr"], GRID["word_thr"], GRID["min_words"], GRID["fraction"]
    ):
        r: Rule = (seg_thr, word_thr, int(min_words), frac)
        m = evaluate(recs, r)
        if m["effort"] is None or m["effort"] > budget or m["error_recall"] is None:
            continue
        key = (m["error_recall"], -m["effort"])
        if best is None or key > (best[1]["error_recall"], -best[1]["effort"]):  # type: ignore[operator]
            best = (r, m)
    return best


def calibrate(
    sessions: list[ReviewSession], cfg: PostprocessConfig | None = None, budget: float = 0.3
) -> dict[str, Any]:
    cfg = cfg or PostprocessConfig()
    recs = collect(sessions)
    n_wrong = sum(1 for r in recs if r.errors > 0)
    audit = sum(
        1 for s in sessions for st in s.segs.values() if st.reviewed and st.origin == "audit"
    )
    warnings: list[str] = []
    if len(recs) < 30 or n_wrong < 10:
        warnings.append(
            f"بيانات قليلة ({len(recs)} مقطعاً، {n_wrong} فيها أخطاء): "
            "التوصية إرشادية وقد تكون فرط تلاؤم."
        )
    if audit < 10:
        warnings.append("عيّنة التدقيق أقل من 10: تقدير ما يفوت العلامات غير مستقر.")

    current: Rule = (
        cfg.low_confidence_threshold,
        cfg.low_confidence_word_threshold,
        cfg.low_confidence_min_words,
        cfg.low_confidence_word_fraction,
    )
    result: dict[str, Any] = {
        "reviewed": len(recs),
        "segments_with_errors": n_wrong,
        "budget": budget,
        "current": {"rule": _rule_dict(current), **evaluate(recs, current)},
        "review_everything": {"effort": 1.0, "error_recall": 1.0 if n_wrong else None},
        "warnings": warnings,
        "recommended": None,
    }
    best = _best(recs, budget)
    if best is None:
        result["warnings"].append("لا قاعدة ضمن الميزانية تلتقط أخطاء (لا أخطاء في البيانات؟).")
        return result
    rule, m = best
    # تحقق متقاطع: اختر على طيّة، قيّم على الأخرى
    folds = [recs[0::2], recs[1::2]]
    cv = []
    for a, b in ((0, 1), (1, 0)):
        pick = _best(folds[a], budget)
        if pick and folds[b]:
            cv.append(evaluate(folds[b], pick[0]))
    cv_recall = [c["error_recall"] for c in cv if c["error_recall"] is not None]
    result["recommended"] = {
        "rule": _rule_dict(rule),
        **m,
        "heldout_error_recall": sum(cv_recall) / len(cv_recall) if cv_recall else None,
        "config_overrides": {"postprocess": _rule_dict(rule)},
    }
    return result
