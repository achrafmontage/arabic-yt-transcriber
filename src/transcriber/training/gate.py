"""بوابة اعتماد نموذج مضبوط: تحسّن مميَّز على لهجته **وبلا تراجع** على بقية اللهجات.

تقرأ report.json الناتج عن `ytt eval run` وفيه مقارنات مقترنة لكل لهجة. القرار ثلاثي لا ثنائي:
promote (اعتمده) / reject (ارفضه) / inconclusive (لا دليل كافٍ: زد ملفات المجموعة الذهبية).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from transcriber.errors import TranscriberError


@dataclass
class GateResult:
    verdict: str  # promote | reject | inconclusive
    reasons: list[str] = field(default_factory=list)
    target: dict[str, Any] = field(default_factory=dict)
    others: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.verdict == "promote"


def _pct(x: float) -> str:
    return f"{x * 100:+.2f}"


def evaluate_gate(
    report: dict[str, Any],
    *,
    variant: str,
    dialect: str,
    baseline: str | None = None,
    min_improvement: float = 0.02,
    max_regression: float = 0.01,
    min_items: int = 5,
) -> GateResult:
    comp = report.get("comparisons", {}).get(variant)
    if comp is None:
        known = sorted(report.get("comparisons", {}))
        raise TranscriberError(
            f"المتغيّر «{variant}» غير موجود في comparisons (المتاح: {known}). "
            "شغّل `ytt eval run` بمتغيّرين على الأقل: الأساس والجديد."
        )
    if baseline and comp["vs"] != baseline:
        raise TranscriberError(f"المقارنة في التقرير مقابل «{comp['vs']}» لا «{baseline}».")
    by_d: dict[str, Any] = comp.get("by_dialect", {})
    if not by_d:
        raise TranscriberError(
            "التقرير بلا مقارنات لكل لهجة: أعد توليده بهذا الإصدار من `ytt eval run`."
        )

    res = GateResult("inconclusive")
    rejects: list[str] = []
    t = by_d.get(dialect)
    if t is None:
        res.reasons.append(f"لا ملفات للهجة «{dialect}» في المجموعة الذهبية.")
    else:
        res.target = {"dialect": dialect, **t}
        gain = -t["delta_wer"]
        if t["items"] < min_items:
            res.reasons.append(
                f"{dialect}: {t['items']} ملفات فقط (< {min_items}): لا يكفي للحكم "
                f"(الفرق {_pct(t['delta_wer'])} نقطة)."
            )
        elif t["delta_wer"] >= 0:
            rejects.append(f"{dialect}: لا تحسّن (الفرق {_pct(t['delta_wer'])} نقطة).")
        elif gain < min_improvement:
            res.reasons.append(
                f"{dialect}: التحسّن {gain * 100:.2f} نقطة دون الحد {min_improvement * 100:.1f}."
            )
        elif not t["significant"]:
            res.reasons.append(
                f"{dialect}: التحسّن {gain * 100:.2f} نقطة لكن فاصل الثقة يشمل الصفر (ضجيج محتمل)."
            )
        else:
            res.reasons.append(f"{dialect}: تحسّن مميَّز {gain * 100:.2f} نقطة ✓")

    for d, o in sorted(by_d.items()):
        if d == dialect:
            continue
        res.others[d] = o
        if o["delta_wer"] > max_regression:
            rejects.append(
                f"{d}: تراجع {_pct(o['delta_wer'])} نقطة (> {max_regression * 100:.1f}): نسيان؟"
            )
        elif o["significant"] and o["delta_wer"] > 0:
            rejects.append(f"{d}: تراجع مميَّز إحصائياً ({_pct(o['delta_wer'])} نقطة).")

    if rejects:
        res.verdict = "reject"
        res.reasons = [*rejects, *res.reasons]
    elif (
        t is not None
        and t["items"] >= min_items
        and t["significant"]
        and -t["delta_wer"] >= min_improvement
    ):
        res.verdict = "promote"
    return res
