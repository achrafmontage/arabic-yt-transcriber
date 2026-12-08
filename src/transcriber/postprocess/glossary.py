"""قاموس مصطلحات وأسماء أعلام لتصحيح أخطاء ASR على الكلمات النادرة.

مبدأ الأمان:
- تطابق تام بعد التطبيع (اختلاف إملائي فقط: ة/ه، أ/ا...) ← يُصحَّح دائماً.
- تطابق تقريبي ← فقط إن كانت ثقة الكلمة منخفضة، والكلمة ليست مجرد تصريف (سابقة/لاحقة) للمصطلح.
- كل تعديل يُسجَّل في seg.meta["corrections"] ويمكن التراجع عنه من meta["original_text"].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from transcriber.ingest.metadata import VideoMetadata
from transcriber.postprocess.normalize import normalize_for_eval
from transcriber.postprocess.textdist import similarity
from transcriber.postprocess.tokens import Tok, rebuild, replace_span, tokenize
from transcriber.types import Segment

# كلمات عامة شائعة في عناوين الفيديوهات؛ لا تصلح مصطلحات للتصحيح.
_STOP = {
    "شرح", "درس", "حلقة", "الحلقة", "كتاب", "باب", "مقدمة", "فيديو", "محاضرة", "الجزء",
    "الاول", "الأول", "الثاني", "الثالث", "كامل", "كاملة", "جديد", "مباشر", "بث", "الدرس",
    "المحاضرة", "الفصل", "قصة", "عن", "حول", "كيف", "ماذا", "لماذا", "هذا", "هذه",
}  # fmt: skip

_CLITICS = set("وفبلك")


@dataclass(frozen=True)
class _Term:
    canonical: str
    norm: str
    n: int


@dataclass
class Glossary:
    terms: list[str] = field(default_factory=list)
    replacements: dict[str, str] = field(default_factory=dict)
    latin_map: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._rebuild()

    def _rebuild(self) -> None:
        seen: set[str] = set()
        self._by_n: dict[int, list[_Term]] = {1: [], 2: [], 3: []}
        for t in self.terms:
            canon = " ".join(t.split())
            norm = normalize_for_eval(canon)
            n = len(norm.split())
            if not norm or len(norm) < 3 or n not in self._by_n or norm in seen:
                continue
            seen.add(norm)
            self._by_n[n].append(_Term(canon, norm, n))
        self._repl = {normalize_for_eval(k): v for k, v in self.replacements.items()}

    @classmethod
    def from_metadata(cls, meta: VideoMetadata, extra_terms: list[str] | None = None) -> Glossary:
        terms: list[str] = list(extra_terms or [])
        sources = [meta.title, *(c.title for c in meta.chapters), *meta.tags]
        for src in sources:
            words = [w for w in (src or "").split() if len(normalize_for_eval(w)) >= 4]
            terms.extend(w.strip(".,:;!?()[]\"'«»-–—،؛؟") for w in words if w not in _STOP)
        return cls(terms=terms)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Glossary:
        data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            terms=[str(t) for t in data.get("terms", [])],
            replacements={str(k): str(v) for k, v in (data.get("replacements") or {}).items()},
            latin_map={str(k): str(v) for k, v in (data.get("latin_map") or {}).items()},
        )

    def merge(self, other: Glossary) -> Glossary:
        return Glossary(
            terms=[*self.terms, *other.terms],
            replacements={**self.replacements, **other.replacements},
            latin_map={**self.latin_map, **other.latin_map},
        )

    def prompt_terms(self, limit: int = 40) -> list[str]:
        return [t.canonical for n in (3, 2, 1) for t in self._by_n[n]][:limit]


def _is_affix_variant(a: str, b: str) -> bool:
    """أحدهما بداية/نهاية الآخر (مثل الحديث/الحديثة): تصريف لا خطأ تعرّف."""
    return a != b and (a.startswith(b) or b.startswith(a) or a.endswith(b) or b.endswith(a))


def _match_term(window: list[Tok], term: _Term) -> tuple[float, str] | None:
    """يعيد (التشابه، سابقة الواو/الباء... إن وُجدت) أو None."""
    wnorm = " ".join(normalize_for_eval(t.core) for t in window)
    if wnorm == term.norm:
        return 1.0, ""
    first = window[0].core
    clitic = first[0] if first and normalize_for_eval(first[0]) in _CLITICS else ""
    candidates = [(wnorm, "")]
    if clitic and len(wnorm) > 1:
        candidates.append((wnorm[1:], clitic))
    best: tuple[float, str] | None = None
    for cand, pre in candidates:
        sim = 1.0 if cand == term.norm else similarity(cand, term.norm)
        if best is None or sim > best[0]:
            best = (sim, pre)
    return best


def apply_glossary(
    seg: Segment,
    glossary: Glossary,
    *,
    min_similarity: float = 0.85,
    fuzzy_conf_max: float = 0.8,
) -> Segment:
    toks, aligned = tokenize(seg)
    corrections: list[dict[str, str]] = []
    fuzzy = False
    i = 0
    while i < len(toks):
        done = False
        for n in (3, 2, 1):
            if i + n > len(toks):
                continue
            window = toks[i : i + n]
            if any(not t.core for t in window):
                continue
            before = " ".join(t.core for t in window)
            wnorm = " ".join(normalize_for_eval(t.core) for t in window)

            if wnorm in glossary._repl:  # استبدال صريح من المستخدم
                new_words = glossary._repl[wnorm].split()
                if new_words and new_words != before.split():
                    toks = replace_span(toks, i, n, new_words)
                    corrections.append(
                        {"kind": "glossary_replace", "before": before, "after": " ".join(new_words)}
                    )
                i += len(new_words) if new_words else n
                done = True
                break

            best: tuple[float, str, _Term] | None = None
            for term in glossary._by_n[n]:
                m = _match_term(window, term)
                if m and (best is None or m[0] > best[0]):
                    best = (m[0], m[1], term)
            if best is None:
                continue
            sim, clitic, term = best
            tw = term.canonical.split()
            new_words = [clitic + tw[0], *tw[1:]] if clitic else tw
            conf = window[0].confidence if window[0].confidence is not None else seg.confidence
            if sim == 1.0:
                kind = "glossary_exact"
            elif (
                sim >= min_similarity
                and len(term.norm) >= 5
                and (conf is not None and conf < fuzzy_conf_max)
                and not _is_affix_variant(wnorm.replace(" ", ""), term.norm.replace(" ", ""))
            ):
                kind = "glossary_fuzzy"
            else:
                continue
            if new_words != [t.core for t in window]:
                toks = replace_span(toks, i, n, new_words)
                corrections.append({"kind": kind, "before": before, "after": " ".join(new_words)})
                fuzzy = fuzzy or kind == "glossary_fuzzy"
            i += len(new_words)
            done = True
            break
        if not done:
            i += 1

    if not corrections:
        return seg
    out = rebuild(seg, toks, aligned)
    out.meta.setdefault("corrections", []).extend(corrections)
    if fuzzy:
        out.needs_review = True
        out.meta.setdefault("flags", []).append("glossary_fuzzy")
    return out
