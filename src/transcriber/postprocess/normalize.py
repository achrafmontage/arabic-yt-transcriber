"""التطبيع العربي في مستويين منفصلين عمداً:

1. سياسة الكتابة (writing policy): تغيّر المخرج النهائي للمستخدم (تشكيل، أرقام، حشو، ترقيم).
2. تطبيع التقييم (normalize_for_eval): يُستخدم للمقارنة فقط (WER/CER والقاموس)؛ لا يظهر للمستخدم.
"""

from __future__ import annotations

import re

from transcriber.config import WritingPolicyConfig
from transcriber.postprocess.tokens import Tok, rebuild, tokenize
from transcriber.types import Segment

DIACRITICS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
TATWEEL = "\u0640"
_ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
_PERSIAN = "۰۱۲۳۴۵۶۷۸۹"
_TO_WESTERN = str.maketrans(_ARABIC_INDIC + _PERSIAN, "0123456789" * 2)
_TO_ARABIC_INDIC = str.maketrans("0123456789", _ARABIC_INDIC)

# أصوات تردد فقط. «اه»/«يعني» عمداً ليست هنا لأنها كلمات ذات معنى في اللهجات.
_FILLER_RE = re.compile(r"^(?:[اأإآ]{2,}|[اأإآ]?م{2,}|ه+م{2,}|[اأإآ]ه{2,})$")

_ALEF = str.maketrans("أإآٱ", "اااا")


def strip_diacritics(text: str) -> str:
    return DIACRITICS.sub("", text).replace(TATWEEL, "")


def to_western_digits(text: str) -> str:
    return text.translate(_TO_WESTERN)


def normalize_for_eval(
    text: str,
    *,
    unify_alef: bool = True,
    unify_ya: bool = True,
    unify_ta_marbuta: bool = True,
    drop_punct: bool = True,
) -> str:
    """تطبيع للمقارنة: بلا تشكيل/تطويل، ألف موحدة، ى→ي، ة→ه، أرقام غربية، بلا ترقيم."""
    t = strip_diacritics(text)
    t = to_western_digits(t)
    if unify_alef:
        t = t.translate(_ALEF)
    if unify_ya:
        t = t.replace("ى", "ي")
    if unify_ta_marbuta:
        t = t.replace("ة", "ه")
    if drop_punct:
        t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t.lower()).strip()


def is_filler(core: str) -> bool:
    return bool(_FILLER_RE.match(strip_diacritics(core)))


def fix_punctuation(text: str) -> str:
    """مسافات الترقيم وتحويل , ? ; اللاتينية إلى ، ؟ ؛ بعد حرف عربي."""
    t = re.sub(r"\s+([،؟؛,.!?;:])", r"\1", text)
    t = re.sub(r"(?<=[\u0600-\u06ff])\?", "؟", t)
    t = re.sub(r"(?<=[\u0600-\u06ff]),", "،", t)
    t = re.sub(r"(?<=[\u0600-\u06ff]);", "؛", t)
    t = re.sub(r"([،؟؛])(?=[^\s\d،؟؛.!:\"'»)\]])", r"\1 ", t)
    return re.sub(r"\s+", " ", t).strip()


def _collapse_repeats(toks: list[Tok]) -> list[Tok]:
    """وضع clean: تكرار ≥3 يُختزل لواحد؛ وتكرار اثنين يُختزل إن كانت الكلمة قصيرة (تلعثم)."""
    out: list[Tok] = []
    i = 0
    while i < len(toks):
        key = normalize_for_eval(toks[i].core)
        j = i + 1
        while j < len(toks) and key and normalize_for_eval(toks[j].core) == key:
            j += 1
        run = j - i
        if run >= 3 or (run == 2 and len(key) <= 3):
            keep = toks[j - 1]  # نُبقي الأخير: يحمل علامة الترقيم الختامية
            out.append(keep)
        else:
            out.extend(toks[i:j])
        i = j
    return out


def apply_writing_policy(
    seg: Segment,
    policy: WritingPolicyConfig,
    latin_map: dict[str, str] | None = None,
) -> Segment:
    toks, aligned = tokenize(seg)
    remove_fillers = policy.mode == "clean" or not policy.keep_fillers
    latin = {k.lower(): v for k, v in (latin_map or {}).items()}

    kept: list[Tok] = []
    for t in toks:
        core = t.core.replace(TATWEEL, "")
        if not policy.diacritics:
            core = strip_diacritics(core)
        core = core.translate(_TO_ARABIC_INDIC if policy.digits == "arabic_indic" else _TO_WESTERN)
        if policy.latin_words == "arabize" and core.lower() in latin:
            core = latin[core.lower()]
        t.set_core(core)

        if remove_fillers and is_filler(core):
            if kept and t.suffix.strip() and not kept[-1].suffix.strip():
                kept[-1].suffix = t.suffix  # لا نضيّع نقطة/فاصلة كانت ملتصقة بالحشو
                kept[-1].set_core(kept[-1].core)
            continue
        kept.append(t)

    if policy.mode == "clean":
        kept = _collapse_repeats(kept)

    out = rebuild(seg, kept, aligned)
    out.text = fix_punctuation(out.text)
    return out
