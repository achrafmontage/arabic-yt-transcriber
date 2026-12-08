"""قياس دقة محدِّد اللهجة على المجموعة الذهبية (التسمية من manifest.json: حقل dialect).

يقيس بالنص المرجعي (يعزل المحدِّد عن أخطاء ASR) أو بمخرج ASR الخام (ما سيراه الـ Router فعلاً).
مهم: لا تقيس محدِّداً مدرَّباً على المجموعة نفسها، استخدم leave-one-item-out (`ytt dialect train`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from transcriber.dialect import DialectIdentifier
from transcriber.evaluation.dataset import DatasetError, GoldenSet
from transcriber.types import Transcript


def evaluate_identifier(
    dataset: GoldenSet,
    identifier: DialectIdentifier,
    *,
    text_from: str = "reference",
    raw_variant: str = "baseline",
    min_confidence: float = 0.35,
    default: str = "msa",
) -> dict[str, Any]:
    labels = set(identifier.labels)
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for item in dataset.items:
        if item.dialect not in labels:
            skipped.append(item.id)
            continue
        if text_from == "reference":
            text = dataset.reference_text(item)
        else:
            path = dataset.raw_path(item, raw_variant)
            if not path.is_file():
                raise DatasetError(f"missing raw transcript {path} (شغّل eval run --save-raw)")
            text = Transcript.from_json(path.read_text(encoding="utf-8")).text
        res = identifier.identify(text)
        uncertain = res.reason is not None or res.confidence < min_confidence
        rows.append(
            {
                "id": item.id, "label": item.dialect, "quality": item.quality,
                "predicted": res.dialect, "confidence": round(res.confidence, 3),
                "routed": default if uncertain else res.dialect, "uncertain": uncertain,
                "evidence": res.evidence,
            }
        )  # fmt: skip

    n = len(rows)
    confident = [r for r in rows if not r["uncertain"]]
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        confusion[r["label"]][r["routed"]] += 1
    return {
        "identifier": type(identifier).__name__,
        "text_from": text_from,
        "n": n,
        "skipped": skipped,
        "accuracy_routed": sum(r["routed"] == r["label"] for r in rows) / n if n else None,
        "accuracy_argmax": sum(r["predicted"] == r["label"] for r in rows) / n if n else None,
        "coverage": len(confident) / n if n else None,
        "accuracy_when_confident": (
            sum(r["predicted"] == r["label"] for r in confident) / len(confident)
            if confident
            else None
        ),
        "confusion": {k: dict(v) for k, v in sorted(confusion.items())},
        "items": rows,
    }


def render_dialect_markdown(rep: dict[str, Any]) -> str:
    def pct(x: float | None) -> str:
        return "—" if x is None else f"{x * 100:.0f}%"

    lines = [
        f"# تقييم تحديد اللهجة — {rep['identifier']} (نص: {rep['text_from']})",
        "",
        f"- ملفات مقيَّمة: {rep['n']} | مستبعدة (لهجة خارج تسميات المحدِّد): {len(rep['skipped'])}",
        f"- دقة القرار الفعلي (مع الرجوع للافتراضي عند عدم التأكد): "
        f"**{pct(rep['accuracy_routed'])}**",
        f"- دقة argmax الخام: {pct(rep['accuracy_argmax'])}",
        f"- تغطية (نسبة القرارات المؤكَّدة): {pct(rep['coverage'])} "
        f"| دقتها: {pct(rep['accuracy_when_confident'])}",
    ]
    if rep["n"] < 20:
        lines.append("- ⚠️ ملفات قليلة (<20): الأرقام إرشادية فقط.")
    labels = sorted({*rep["confusion"], *{p for c in rep["confusion"].values() for p in c}})
    lines += ["", "## مصفوفة الالتباس (صف = الحقيقة، عمود = القرار)", "",
              "| | " + " | ".join(labels) + " |", "|" + "---|" * (len(labels) + 1)]  # fmt: skip
    for t in sorted(rep["confusion"]):
        lines.append(
            f"| {t} | " + " | ".join(str(rep["confusion"][t].get(p, 0)) for p in labels) + " |"
        )
    wrong = [r for r in rep["items"] if r["routed"] != r["label"]]
    if wrong:
        lines += ["", "## أخطاء", "", "| ملف | الحقيقة | القرار | ثقة |", "|---|---|---|---|"]
        lines += [
            f"| {r['id']} | {r['label']} | {r['routed']} | {r['confidence']} |" for r in wrong
        ]
    return "\n".join(lines) + "\n"
