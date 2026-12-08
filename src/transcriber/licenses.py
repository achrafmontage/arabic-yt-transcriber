"""تدقيق تراخيص الحزم المثبّتة: يقرأ بيانات الحزم الفعلية ويعلّم ما يستحق مراجعة قانونية.

⚠ فحص آلي أولي لا استشارة قانونية: حقل الترخيص في بيانات الحزمة قد يكون ناقصاً أو مضللاً،
وتراخيص **أوزان النماذج** (Whisper، pyannote، أي نموذج دارجة) لا تظهر هنا أصلاً؛
راجعها يدوياً (docs/LEGAL.md).
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

# (الخطورة، الاسم، النمط): الأشد أولاً
_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    ("high", "non-commercial", re.compile(r"non[- ]?commercial|\bCC[- ]BY[- ]NC|\bCC-NC", re.I)),
    (
        "high",
        "source-available",
        re.compile(r"\bSSPL\b|\bBUSL\b|business source|commons clause|elastic license", re.I),
    ),
    (
        "high",
        "strong-copyleft",
        re.compile(r"\bAGPL|(?<!L)\bGPL|GNU (Affero )?General Public", re.I),
    ),
    (
        "medium",
        "weak-copyleft",
        re.compile(r"\bLGPL|lesser general public|\bMPL\b|mozilla public|\bEPL\b|\bCDDL\b", re.I),
    ),
]
PROJECT = "arabic-yt-transcriber"
_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_EXTRA = re.compile(r"extra\s*==\s*['\"]([^'\"]+)['\"]")


@dataclass
class PackageLicense:
    name: str
    version: str
    license: str
    flags: list[str] = field(default_factory=list)
    severity: str = "none"  # none | medium | high


def _first(meta: Any, key: str) -> str:
    value = meta.get(key)
    return (value or "").strip() if isinstance(value, str) else ""


def license_text(meta: Any) -> str:
    """أفضل وصف ترخيص: التعبير SPDX ثم حقل License (إن كان قصيراً) ثم تصنيفات OSI."""
    expr = _first(meta, "License-Expression")
    if expr:
        return expr
    lic = _first(meta, "License")
    if lic and "\n" not in lic and len(lic) <= 100 and lic.upper() != "UNKNOWN":
        return lic
    classifiers = [
        c.split("::")[-1].strip() for c in meta.get_all("Classifier", []) if "License ::" in c
    ]
    if classifiers:
        return "; ".join(dict.fromkeys(classifiers))
    if lic and lic.upper() != "UNKNOWN":  # نص ترخيص كامل: خذ سطره الأول المفيد
        first = next((ln.strip() for ln in lic.splitlines() if ln.strip()), "")
        return first[:100]
    return ""


def classify(text: str) -> tuple[list[str], str]:
    if not text:
        return ["unknown"], "medium"
    flags: list[str] = []
    severity = "none"
    for sev, name, pat in _RULES:
        if pat.search(text):
            flags.append(name)
            if sev == "high" or severity == "none":
                severity = sev
    return flags, severity


def collect(distributions: Iterable[Any] | None = None) -> list[PackageLicense]:
    out: list[PackageLicense] = []
    seen: set[str] = set()
    for d in distributions if distributions is not None else metadata.distributions():
        meta = d.metadata
        name = _first(meta, "Name")
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        text = license_text(meta)
        flags, sev = classify(text)
        out.append(PackageLicense(name, d.version or "", text or "(غير مذكور)", flags, sev))
    order = {"high": 0, "medium": 1, "none": 2}
    return sorted(out, key=lambda p: (order[p.severity], p.name.lower()))


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirements(dist: Any, extras: set[str]) -> list[str]:
    """اعتماديات تنطبق: الأساسية + ما اشترطه extra مطلوب. شروط البيئة تُعتبر منطبقة (متحفظ)."""
    out = []
    for req in dist.requires or []:
        m = _NAME.match(req)
        if not m:
            continue
        marker = _EXTRA.search(req)
        if marker and marker.group(1) not in extras:
            continue
        out.append(m.group(1))
    return out


def collect_tree(
    root: str = PROJECT,
    extras: Iterable[str] = (),
    distributions: Iterable[Any] | None = None,
) -> tuple[list[PackageLicense], list[str]]:
    """الإغلاق المتعدّي لاعتماديات المشروع المثبّتة فعلاً: (الحزم، أسماء مطلوبة غير مثبّتة).

    هذا ما يهمّك قانونياً: ما يُشحن مع منتجك، لا كل ما في بيئتك. الجذر (مشروعك) يُستثنى: ترخيصه قرارك.
    شغّله في venv نظيف ثُبِّت فيه المشروع بالـ extras التي ستنشرها.
    """
    pool = {
        _norm(_first(d.metadata, "Name")): d
        for d in (distributions if distributions is not None else metadata.distributions())
        if _first(d.metadata, "Name")
    }
    start = _norm(root)
    if start not in pool:
        return [], [root]
    wanted = set(extras)
    seen: dict[str, Any] = {}
    missing: list[str] = []
    queue: deque[str] = deque([start])
    while queue:
        key = queue.popleft()
        if key in seen:
            continue
        dist = pool.get(key)
        if dist is None:
            missing.append(key)
            continue
        seen[key] = dist
        # extras تُطبَّق على الجذر وحده؛ المتعدّية تؤخذ بلا extras (كما يفعل pip)
        queue.extend(_norm(n) for n in _requirements(dist, wanted if key == start else set()))
    seen.pop(start)
    return collect(seen.values()), sorted(set(missing))


def render_markdown(pkgs: list[PackageLicense], only_flagged: bool = False) -> str:
    rows = [p for p in pkgs if p.severity != "none"] if only_flagged else pkgs
    lines = ["| الحزمة | الإصدار | الترخيص | علامات |", "|---|---|---|---|"]
    for p in rows:
        mark = {"high": "🔴", "medium": "🟠", "none": ""}[p.severity]
        lic = p.license.replace("|", "/")
        lines.append(f"| {p.name} | {p.version} | {lic} | {mark} {', '.join(p.flags)} |")
    high = sum(p.severity == "high" for p in pkgs)
    med = sum(p.severity == "medium" for p in pkgs)
    lines += [
        "",
        f"المجموع {len(pkgs)} حزمة: 🔴 {high} عاجلة، 🟠 {med} للمراجعة، والباقي بلا علامات.",
        "⚠ فحص آلي أولي لا يغني عن مراجعة قانونية؛ أوزان النماذج غير مشمولة.",
    ]
    return "\n".join(lines) + "\n"
