"""تجميع النتائج، مقارنة المتغيّرات إحصائياً، تقرير Markdown، وبوابة منع التراجع."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transcriber.evaluation.metrics import EditCounts, bootstrap_ci, paired_delta_ci
from transcriber.evaluation.runner import ItemResult

MIN_ITEMS_RELIABLE = 5


def _sum(xs: list[EditCounts]) -> EditCounts:
    total = EditCounts()
    for x in xs:
        total = total + x
    return total


def aggregate(rs: list[ItemResult]) -> dict[str, Any]:
    """WER مجمَّع (micro): مجموع الأخطاء ÷ مجموع كلمات المرجع، فالملف الطويل يزن أكثر."""
    words = _sum([r.words for r in rs])
    raw = _sum([r.raw_words for r in rs])
    hyp = sum(int(r.review["hyp_words"] or 0) for r in rs)
    flagged = sum(int(r.review["flagged_words"] or 0) for r in rs)
    errs = sum(int(r.review["hyp_errors"] or 0) for r in rs)
    in_flag = sum(int(r.review["errors_in_flagged"] or 0) for r in rs)
    density_all = errs / hyp if hyp else 0.0
    lo, hi = bootstrap_ci([(r.words.errors, r.words.ref_len) for r in rs])
    return {
        "items": len(rs),
        "ref_words": words.ref_len,
        "wer": words.rate,
        "wer_ci": [lo, hi],
        "macro_wer": sum(r.words.rate for r in rs) / len(rs) if rs else 0.0,
        "cer": _sum([r.chars for r in rs]).rate,
        "raw_wer": raw.rate,
        "sub": words.sub,
        "del": words.dele,
        "ins": words.ins,
        "review": {
            "flagged_fraction": flagged / hyp if hyp else 0.0,
            "error_recall": in_flag / errs if errs else None,
            "lift": (in_flag / flagged) / density_all if flagged and density_all else None,
        },
    }


def _group(rs: list[ItemResult], key: Callable[[ItemResult], str]) -> dict[str, list[ItemResult]]:
    out: dict[str, list[ItemResult]] = defaultdict(list)
    for r in rs:
        out[key(r)].append(r)
    return dict(sorted(out.items()))


def _dialect_comparisons(base: list[ItemResult], other: list[ItemResult]) -> dict[str, Any]:
    """فرق WER مقترن لكل لهجة. بملف واحد لا فاصل ثقة (إعادة السحب بلا معنى) فلا «دلالة»."""
    out: dict[str, Any] = {}
    for d in sorted({r.dialect for r in base} & {r.dialect for r in other}):
        b = {r.item_id: (r.words.errors, r.words.ref_len) for r in base if r.dialect == d}
        c = {r.item_id: (r.words.errors, r.words.ref_len) for r in other if r.dialect == d}
        common = sorted(set(b) & set(c))
        if not common:
            continue
        if len(common) < 2:
            tb, tc = b[common[0]], c[common[0]]
            delta = tc[0] / tc[1] - tb[0] / tb[1] if tb[1] and tc[1] else 0.0
            out[d] = {"delta_wer": delta, "ci": None, "significant": False, "items": 1}
            continue
        delta, lo, hi = paired_delta_ci([b[i] for i in common], [c[i] for i in common])
        out[d] = {
            "delta_wer": delta,
            "ci": [lo, hi],
            "significant": not (lo <= 0 <= hi),
            "items": len(common),
        }
    return out


def summarize(results: list[ItemResult], baseline_variant: str | None = None) -> dict[str, Any]:
    by_variant = _group(results, lambda r: r.variant)
    variants: dict[str, Any] = {}
    for name, rs in by_variant.items():
        conf: Counter[str] = Counter()
        for r in rs:
            conf.update(r.confusions)
        variants[name] = {
            "overall": aggregate(rs),
            "by_dialect": {d: aggregate(x) for d, x in _group(rs, lambda r: r.dialect).items()},
            "by_quality": {q: aggregate(x) for q, x in _group(rs, lambda r: r.quality).items()},
            "top_confusions": [{"pair": p, "count": c} for p, c in conf.most_common(15)],
        }

    names = list(by_variant)
    base = baseline_variant or (names[0] if names else None)
    comparisons: dict[str, Any] = {}
    if base and base in by_variant:
        base_items = {r.item_id: (r.words.errors, r.words.ref_len) for r in by_variant[base]}
        for name in names:
            if name == base:
                continue
            cur = {r.item_id: (r.words.errors, r.words.ref_len) for r in by_variant[name]}
            common = sorted(set(base_items) & set(cur))
            if not common:
                continue
            delta, lo, hi = paired_delta_ci(
                [base_items[i] for i in common], [cur[i] for i in common]
            )
            comparisons[name] = {
                "vs": base,
                "delta_wer": delta,
                "ci": [lo, hi],
                "significant": not (lo <= 0 <= hi),
                "items": len(common),
                "by_dialect": _dialect_comparisons(by_variant[base], by_variant[name]),
            }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "baseline_variant": base,
        "variants": variants,
        "comparisons": comparisons,
    }


def _pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def render_markdown(summary: dict[str, Any], dataset_name: str = "") -> str:
    variants: dict[str, Any] = summary["variants"]
    lines = [f"# تقرير التقييم {('— ' + dataset_name) if dataset_name else ''}".strip(), ""]
    lines.append(f"- التاريخ: {summary['generated_at']}")
    if variants:
        first = next(iter(variants.values()))["overall"]
        lines.append(f"- الملفات: {first['items']} | كلمات المرجع: {first['ref_words']}")
        if first["items"] < MIN_ITEMS_RELIABLE:
            lines.append(
                f"- ⚠️ الملفات أقل من {MIN_ITEMS_RELIABLE}: الأرقام إرشادية والفروق الصغيرة ضجيج."
            )
    lines += [
        "",
        "## الملخص",
        "",
        "| المتغيّر | WER | فاصل 95% | CER | WER قبل المعالجة | ملفات |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in variants.items():
        o = v["overall"]
        lines.append(
            f"| {name} | {_pct(o['wer'])} | {_pct(o['wer_ci'][0])}–{_pct(o['wer_ci'][1])} "
            f"| {_pct(o['cer'])} | {_pct(o['raw_wer'])} | {o['items']} |"
        )

    for title, key in (("حسب اللهجة", "by_dialect"), ("حسب جودة الصوت", "by_quality")):
        groups = sorted({g for v in variants.values() for g in v[key]})
        if not groups:
            continue
        lines += ["", f"## WER {title}", "", "| " + " | ".join(["المجموعة", *variants]) + " |"]
        lines.append("|" + "---|" * (len(variants) + 1))
        for g in groups:
            cells = []
            for v in variants.values():
                a = v[key].get(g)
                cells.append("—" if a is None else f"{_pct(a['wer'])} (n={a['items']})")
            lines.append("| " + " | ".join([g, *cells]) + " |")

    if summary["comparisons"]:
        lines += ["", f"## مقارنة بـ «{summary['baseline_variant']}» (فرق WER؛ سالب = أفضل)", "",
                  "| المتغيّر | الفرق | فاصل 95% | الحكم |", "|---|---|---|---|"]  # fmt: skip
        for name, c in summary["comparisons"].items():
            verdict = (
                ("✅ تحسّن حقيقي" if c["delta_wer"] < 0 else "❌ تراجع حقيقي")
                if c["significant"]
                else "≈ غير مميّز عن الضجيج"
            )
            lines.append(
                f"| {name} | {c['delta_wer'] * 100:+.2f} نقطة | "
                f"{c['ci'][0] * 100:+.2f} إلى {c['ci'][1] * 100:+.2f} | {verdict} |"
            )

    lines += [
        "",
        "## كفاءة قائمة المراجعة",
        "",
        "| المتغيّر | نسبة النص المعلَّم | أخطاء ملتقَطة | lift |",
        "|---|---|---|---|",
    ]
    for name, v in variants.items():
        r = v["overall"]["review"]
        lift = "—" if r["lift"] is None else f"{r['lift']:.1f}×"
        lines.append(
            f"| {name} | {_pct(r['flagged_fraction'])} | {_pct(r['error_recall'])} | {lift} |"
        )
    lines += ["", "> المراجعة الجيدة: نسبة معلَّمة صغيرة، وأخطاء ملتقَطة كبيرة، وlift أعلى من 1."]

    base = summary["baseline_variant"]
    if base and base in variants and variants[base]["top_confusions"]:
        lines += [
            "",
            f"## أكثر الاستبدالات تكراراً ({base})",
            "",
            "| مرجع → مخرج | مرات |",
            "|---|---|",
        ]
        lines += [f"| {c['pair']} | {c['count']} |" for c in variants[base]["top_confusions"]]
    return "\n".join(lines) + "\n"


def write_reports(
    summary: dict[str, Any], out_dir: str | Path, dataset_name: str = ""
) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    js, md = out / "report.json", out / "report.md"
    js.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md.write_text(render_markdown(summary, dataset_name), encoding="utf-8")
    return js, md


# ---------- بوابة منع التراجع ----------


def baseline_from_summary(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "variants": {
            name: {
                "overall": round(v["overall"]["wer"], 4),
                "by_dialect": {d: round(a["wer"], 4) for d, a in v["by_dialect"].items()},
            }
            for name, v in summary["variants"].items()
        }
    }


def check_regression(
    summary: dict[str, Any], baseline: dict[str, Any], tolerance: float = 0.01
) -> tuple[bool, list[str]]:
    """افشل إن ارتفع WER عن خط الأساس بأكثر من tolerance (مطلقاً، مثلاً 0.01 = نقطة مئوية)."""
    problems: list[str] = []
    notes: list[str] = []
    for name, base in baseline["variants"].items():
        cur = summary["variants"].get(name)
        if cur is None:
            problems.append(f"المتغيّر «{name}» غائب عن النتائج الحالية")
            continue
        pairs = [("overall", base["overall"], cur["overall"]["wer"])]
        for d, bw in base.get("by_dialect", {}).items():
            a = cur["by_dialect"].get(d)
            if a is None:
                problems.append(f"{name}/{d}: غائب عن النتائج الحالية")
            else:
                pairs.append((d, bw, a["wer"]))
        for label, bw, cw in pairs:
            if cw > bw + tolerance:
                problems.append(
                    f"{name}/{label}: WER {_pct(bw)} → {_pct(cw)} (تراجع > {_pct(tolerance)})"
                )
            elif cw < bw - tolerance:
                notes.append(
                    f"{name}/{label}: تحسّن {_pct(bw)} → {_pct(cw)} — فكّر في تحديث خط الأساس"
                )
    return (not problems), [*(f"✗ {p}" for p in problems), *(f"ℹ {n}" for n in notes)]
