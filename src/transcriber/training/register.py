"""تسجيل نموذج مضبوط في خريطة اللهجات، وتوليد متغيّرات القياس المناسبة."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import yaml

from transcriber.asr.routing import load_routes


def register_dialect_model(
    dialect: str,
    model: str,
    out_file: str | Path,
    *,
    dialects_file: str | Path = "dialects.yaml",
    backend: str = "faster-whisper",
    compute_type: str | None = None,
) -> Path:
    """اكتب خريطة جديدة فيها نموذج هذه اللهجة؛ لا تعدّل الملف الأصلي.

    ⚠ إعادة الكتابة بـ PyYAML تُسقط تعليقات الملف الأصلي. الأصل يبقى كما هو للرجوع.
    """
    table = load_routes(dialects_file)  # يتحقق من صحة المصدر أيضاً
    routes = {
        name: {
            "backend": r.backend,
            "model": r.model,
            **({"compute_type": r.compute_type} if r.compute_type else {}),
        }
        for name, r in table.routes.items()
    }
    entry: dict[str, str] = {"backend": backend, "model": str(model)}
    if compute_type:
        entry["compute_type"] = compute_type
    routes[dialect] = entry
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# مُولَّد بـ `ytt train register` في {datetime.now(timezone.utc).date()}: "
        f"{dialect} ← {model}\n# الأصل: {dialects_file}\n"
    )
    out.write_text(
        header
        + yaml.safe_dump(
            {"default": table.default, "dialects": routes}, allow_unicode=True, sort_keys=False
        ),
        encoding="utf-8",
    )
    load_routes(out)  # تحقق ذاتي: الملف المكتوب صالح لما سيقرؤه الـ Router
    return out


def benchmark_variants(name: str, model: str, dialects_out: str | Path) -> str:
    """متغيّران: النموذج الجديد لكل الملفات (يكشف النسيان)، ثم عبر الـ Router (سلوك المنتج)."""
    doc = {
        "variants": {
            "baseline": {"overrides": {}},
            f"{name}_all": {"overrides": {"asr": {"model": str(model)}}},
            f"{name}_routed": {
                "overrides": {"routing": {"enabled": True, "dialects_file": str(dialects_out)}}
            },
        }
    }
    return (
        "# ضعها في ملف variants ثم: ytt eval run --dataset <golden> --variants <هذا> --save-raw\n"
        + yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)
    )
