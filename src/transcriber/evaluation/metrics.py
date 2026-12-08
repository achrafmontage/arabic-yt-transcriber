"""مقاييس التقييم: WER/CER، أزواج الخلط، كفاءة قائمة المراجعة، وفترات الثقة بالـ bootstrap.

كل المقارنات تتم على نص مُطبَّع بـ normalize_for_eval (على المرجع والمخرج معاً)،
وإلا فاختلاف ة/ه أو أ/ا يُحتسب خطأً وهمياً ويضلّل القياس.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from transcriber.postprocess.normalize import normalize_for_eval
from transcriber.types import Transcript

Opcode = tuple[str, int, int, int, int]  # (tag, i1, i2, j1, j2) كـ difflib/rapidfuzz


def _opcodes_dp(a: Sequence[Any], b: Sequence[Any]) -> list[Opcode]:
    """احتياطي نقي بلا اعتماديات (O(n·m)): استخدمه فقط للنصوص القصيرة أو عند غياب rapidfuzz."""
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(
                d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1])
            )
    ops: list[Opcode] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] and d[i][j] == d[i - 1][j - 1]:
            ops.append(("equal", i - 1, i, j - 1, j))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + 1:
            ops.append(("replace", i - 1, i, j - 1, j))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("delete", i - 1, i, j, j))
            i -= 1
        else:
            ops.append(("insert", i, i, j - 1, j))
            j -= 1
    ops.reverse()
    merged: list[Opcode] = []
    for op in ops:  # ادمج العمليات المتتالية من نفس النوع في كتل
        if merged and merged[-1][0] == op[0]:
            t, i1, _, j1, _ = merged[-1]
            merged[-1] = (t, i1, op[2], j1, op[4])
        else:
            merged.append(op)
    return merged


def opcodes(a: Sequence[Any], b: Sequence[Any]) -> list[Opcode]:
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        return _opcodes_dp(a, b)
    return [
        (o.tag, o.src_start, o.src_end, o.dest_start, o.dest_end) for o in Levenshtein.opcodes(a, b)
    ]


@dataclass(frozen=True)
class EditCounts:
    sub: int = 0
    dele: int = 0
    ins: int = 0
    hits: int = 0

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def ref_len(self) -> int:
        return self.sub + self.dele + self.hits

    @property
    def rate(self) -> float:
        """معدل الخطأ. مرجع فارغ: 0 إن كان المخرج فارغاً وإلا 1 (لا يمكن القسمة على صفر)."""
        if self.ref_len == 0:
            return 0.0 if self.errors == 0 else 1.0
        return self.errors / self.ref_len

    def __add__(self, other: EditCounts) -> EditCounts:
        return EditCounts(
            self.sub + other.sub,
            self.dele + other.dele,
            self.ins + other.ins,
            self.hits + other.hits,
        )


def count_ops(ops: list[Opcode]) -> EditCounts:
    """عدّ العمليات. ملاحظة: مجموع الأخطاء وWER ثابتان دائماً، لكن تفصيل استبدال/حذف/إضافة
    غير فريد عند وجود عدة محاذاات مثالية، فقد يختلف قليلاً بين بيئة وأخرى (rapidfuzz أو الاحتياطي).
    لذلك تعتمد بوابة التراجع على WER فقط، لا على التفصيل."""
    sub = dele = ins = hits = 0
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            hits += i2 - i1
        elif tag == "replace":
            sub += i2 - i1  # كتل الاستبدال متساوية الطول في Levenshtein
        elif tag == "delete":
            dele += i2 - i1
        elif tag == "insert":
            ins += j2 - j1
    return EditCounts(sub, dele, ins, hits)


def tokens(text: str) -> list[str]:
    return normalize_for_eval(text).split()


def word_counts(ref: str, hyp: str) -> EditCounts:
    return count_ops(opcodes(tokens(ref), tokens(hyp)))


def char_counts(ref: str, hyp: str) -> EditCounts:
    return count_ops(opcodes(normalize_for_eval(ref), normalize_for_eval(hyp)))


def wer(ref: str, hyp: str) -> float:
    return word_counts(ref, hyp).rate


def cer(ref: str, hyp: str) -> float:
    return char_counts(ref, hyp).rate


def confusions(ref: str, hyp: str) -> Counter[tuple[str, str]]:
    """أزواج (كلمة المرجع ← كلمة المخرج) في الاستبدالات: خام لتحسين القاموس وقواعد الاستبدال."""
    r, h = tokens(ref), tokens(hyp)
    out: Counter[tuple[str, str]] = Counter()
    for tag, i1, i2, j1, _ in opcodes(r, h):
        if tag == "replace":
            for k in range(i2 - i1):
                out[(r[i1 + k], h[j1 + k])] += 1
    return out


def review_efficiency(ref: str, transcript: Transcript) -> dict[str, float | int | None]:
    """هل قائمة المراجعة (needs_review) تلتقط الأخطاء فعلاً؟

    - flagged_fraction: نسبة الكلمات التي سيراجعها الإنسان (الجهد).
    - error_recall: نسبة أخطاء المخرج (استبدال/إضافة) الواقعة داخل المقاطع المعلَّمة (الفائدة).
    - lift: كثافة الخطأ في المعلَّم ÷ كثافته الكلية (>1 يعني أن العلامات أفضل من العشوائية).
    الحذف لا يُنسب لمقطع (لا كلمة في المخرج) فيُستثنى هنا.
    """
    ref_tokens = tokens(ref)
    hyp_tokens: list[str] = []
    seg_of: list[int] = []
    for i, seg in enumerate(transcript.segments):
        t = tokens(seg.text)
        hyp_tokens += t
        seg_of += [i] * len(t)

    bad = [False] * len(hyp_tokens)
    for tag, _i1, _i2, j1, j2 in opcodes(ref_tokens, hyp_tokens):
        if tag in ("replace", "insert"):
            for j in range(j1, j2):
                bad[j] = True
    flagged_segs = {i for i, s in enumerate(transcript.segments) if s.needs_review}
    in_flag = [seg_of[j] in flagged_segs for j in range(len(hyp_tokens))]

    n, n_err = len(hyp_tokens), sum(bad)
    n_flag = sum(in_flag)
    err_flag = sum(1 for j in range(n) if bad[j] and in_flag[j])
    density_all = n_err / n if n else 0.0
    density_flag = err_flag / n_flag if n_flag else 0.0
    return {
        "hyp_words": n,
        "hyp_errors": n_err,
        "flagged_words": n_flag,
        "errors_in_flagged": err_flag,
        "flagged_fraction": n_flag / n if n else 0.0,
        "error_recall": err_flag / n_err if n_err else None,
        "lift": density_flag / density_all if density_all else None,
    }


def bootstrap_ci(
    items: list[tuple[int, int]],
    iters: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """فترة ثقة لـ WER المجمَّع (micro) بإعادة سحب *الملفات* (لا الكلمات) مع الإرجاع.

    items: [(errors, ref_len)] لكل ملف. مع ملفات قليلة تكون الفترة واسعة، وهذا مقصود: يمنع
    الاحتفاء بفروق صغيرة هي ضجيج.
    """
    if not items:
        return (0.0, 0.0)
    rnd = random.Random(seed)
    n = len(items)
    samples = []
    for _ in range(iters):
        pick = [items[rnd.randrange(n)] for _ in range(n)]
        total = sum(r for _, r in pick)
        samples.append(sum(e for e, _ in pick) / total if total else 0.0)
    samples.sort()
    return (samples[int(alpha / 2 * iters)], samples[min(iters - 1, int((1 - alpha / 2) * iters))])


def paired_delta_ci(
    base: list[tuple[int, int]],
    other: list[tuple[int, int]],
    iters: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """فرق WER (other − base) على نفس الملفات: (الفرق، أدنى، أعلى). سالب = تحسّن.
    إن لم تشمل الفترة الصفر فالفرق مرجَّح أنه حقيقي."""
    if len(base) != len(other) or not base:
        raise ValueError("paired comparison needs equal, non-empty item lists")

    def rate(xs: list[tuple[int, int]]) -> float:
        t = sum(r for _, r in xs)
        return sum(e for e, _ in xs) / t if t else 0.0

    point = rate(other) - rate(base)
    rnd = random.Random(seed)
    n = len(base)
    deltas = []
    for _ in range(iters):
        idx = [rnd.randrange(n) for _ in range(n)]
        deltas.append(rate([other[i] for i in idx]) - rate([base[i] for i in idx]))
    deltas.sort()
    return (
        point,
        deltas[int(alpha / 2 * iters)],
        deltas[min(iters - 1, int((1 - alpha / 2) * iters))],
    )
