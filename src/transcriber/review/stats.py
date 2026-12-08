"""إحصاءات المراجعة، وأهمها تقدير WER الإنتاج الحقيقي من عيّنة التدقيق (بالأوزان)."""

from __future__ import annotations

import statistics
from typing import Any

from transcriber.review.session import ReviewSession


def _rate(errors: float, words: float) -> float | None:
    return errors / words if words else None


def session_stats(s: ReviewSession) -> dict[str, Any]:
    reviewed = [(i, st) for i, st in s.segs.items() if st.reviewed]
    flagged = [st for _, st in reviewed if st.origin == "flagged"]
    audit = [st for _, st in reviewed if st.origin == "audit"]

    def totals(xs: list[Any]) -> tuple[float, float]:
        return (
            sum(x.weight * (x.errors or 0) for x in xs),
            sum(x.weight * (x.ref_words or 0) for x in xs),
        )

    e_all, w_all = totals([st for _, st in reviewed])
    e_f, w_f = totals(flagged)
    e_a, w_a = totals(audit)
    secs = [st.seconds for _, st in reviewed if st.seconds > 0]
    n_reviewed = len(reviewed)
    return {
        "counts": s.counts(),
        "reviewed": n_reviewed,
        "flagged_reviewed": len(flagged),
        "audit_reviewed": len(audit),
        "corrected_fraction": (
            sum(1 for _, st in reviewed if st.status == "corrected") / n_reviewed
            if n_reviewed
            else None
        ),
        # WER السكان: المعلَّم (وزنه 1) + التدقيق ممثِّلاً لغير المعلَّم (وزنه n_unflagged/k)
        "estimated_wer": _rate(e_all, w_all),
        "flagged_wer": _rate(e_f, w_f),
        "unflagged_wer": _rate(e_a, w_a),  # من عيّنة التدقيق فقط
        "seconds_per_segment": statistics.mean(secs) if secs else None,
        "median_seconds": statistics.median(secs) if secs else None,
        "reliable": len(audit) >= 10,
        "note": None
        if len(audit) >= 10
        else "عيّنة التدقيق أقل من 10 مقاطع: تقدير WER غير مستقر (زد audit_rate أو راجع أكثر).",
    }


def aggregate_stats(sessions: list[ReviewSession]) -> dict[str, Any]:
    """دمج عدة جلسات بجمع الأخطاء والكلمات الموزونة (لا بمتوسط النسب)."""
    e = w = e_f = w_f = e_a = w_a = 0.0
    n_rev = n_cor = n_aud = 0
    secs: list[float] = []
    for s in sessions:
        for st in s.segs.values():
            if not st.reviewed:
                continue
            ee, ww = st.weight * (st.errors or 0), st.weight * (st.ref_words or 0)
            e, w = e + ee, w + ww
            if st.origin == "flagged":
                e_f, w_f = e_f + ee, w_f + ww
            else:
                e_a, w_a, n_aud = e_a + ee, w_a + ww, n_aud + 1
            n_rev += 1
            n_cor += st.status == "corrected"
            if st.seconds > 0:
                secs.append(st.seconds)
    return {
        "sessions": len(sessions),
        "reviewed": n_rev,
        "audit_reviewed": n_aud,
        "corrected_fraction": n_cor / n_rev if n_rev else None,
        "estimated_wer": _rate(e, w),
        "flagged_wer": _rate(e_f, w_f),
        "unflagged_wer": _rate(e_a, w_a),
        "seconds_per_segment": statistics.mean(secs) if secs else None,
        "reliable": n_aud >= 10,
    }
