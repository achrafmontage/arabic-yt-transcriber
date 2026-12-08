"""محدِّد لهجة معجمي: يعدّ كلمات وظيفية مميِّزة لكل لهجة. شفاف وبلا تدريب ولا اعتماديات.

إعادة بناء بعد فقدان الملف الأصلي (انظر ملاحظة الخطوة 7)؛ العقد مأخوذ من tests/test_dialect.py
وasr/routing.py. نقاطه ضعف معروفة: الكلمات المشتركة بين لهجات ضعيفة الدلالة، والنص القصير المحايد
لا يحمل دليلاً، فنمتنع عن الحكم (reason=insufficient_evidence) بدل التخمين. للدقة الأعلى درّب
NgramIdentifier على بياناتك، وقِس كليهما بـ `ytt eval dialect`.

الأوزان: 2 علامة قوية، 1 ضعيفة أو مشتركة. **قاعدة تصميم:** أي كلمة شائعة في الفصحى أو النصوص الدينية
الكلاسيكية بعد التطبيع تكون ضعيفة (1) أو تُحذف، مثل «أبي» (كنى: أبي بكر/أبي هريرة، تُطبَّع إلى «ابي» وهي
«أريد» خليجياً)، و«زين» (اسم)، و«دول» (دول العالم)، و«خالص» (خالصاً لله). وقد كشف التقييم هذا الخطأ فعلاً.
ولا يُحكم بلهجة إلا بدليلين مستقلين على الأقل (min_hits) كي لا تقرّر كلمة واحدة المصير. الكلمات بالإملاء الأصلي وتُطبَّع (ة/ه، أ/ا، ى/ي) عند المطابقة.
"""

from __future__ import annotations

import copy

from transcriber.dialect.base import DialectResult
from transcriber.postprocess.normalize import normalize_for_eval

_RAW: dict[str, dict[int, str]] = {
    "ma": {
        2: "دابا دبا بغيت بغيتي بغينا ديال ديالي ديالك ديالو ديالها ديالنا كاين كاينة علاش مزيان "
        "بزاف غادي واش هادشي واخا ديما دغيا خويا",
        1: "شنو فين باش حيت ماشي هاد ملي صافي شحال كيفاش نتا نتي حنا",
    },
    "eg": {
        2: "ده دي دا ازاي عايز عايزة عايزين دلوقتي دلوقت كده كدة برضو برضه اوي امبارح "
        "النهارده بتاع بتاعت بتاعة ازيك لسه",
        1: "ليه احنا مش فين اللي طب يلا خلاص كمان بقى ماشي دول خالص",
    },
    "gulf": {
        2: "شلون شلونك وش ابغى ابغا ابغي يبي يبغى وايد الحين هالحين جذي جذا شفيك تكفى",
        1: "ايش ليش ياخي شنو ابي زين ابشر",
    },
    "levant": {
        2: "شو كيفك هيك هلق بدي بدك بده بدنا منيح كتير هاي قديش ايمتى زلمة عنجد لسا",
        1: "شي هاد وين اشي ولك ليش",
    },
    "msa": {
        1: "الذي التي الذين لقد ليس لن سوف حيث عندما بينما هؤلاء لكن كما أيضا لماذا ماذا",
    },
}

_SMOOTHING = 0.1  # يمنع احتمالاً صفرياً ويخفّض الثقة عند قلة الأدلة


def default_markers() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for dialect, by_weight in _RAW.items():
        table: dict[str, float] = {}
        for weight, words in by_weight.items():
            for w in words.split():
                table[normalize_for_eval(w)] = float(weight)
        out[dialect] = table
    return out


class LexiconIdentifier:
    def __init__(
        self,
        markers: dict[str, dict[str, float]] | None = None,
        min_evidence: float = 2.0,
        default: str = "msa",
        min_hits: int = 2,
    ) -> None:
        # نسخة مستقلة لكل كائن: بصمة التوجيه تُحسب من markers، فتعديل كائن لا يجوز أن يمسّ غيره
        self.markers: dict[str, dict[str, float]] = copy.deepcopy(markers or default_markers())
        self.min_evidence = min_evidence
        self.default = default
        self.min_hits = min_hits  # أقل عدد كلمات مطابِقة (مستقلة) للحكم

    @property
    def labels(self) -> list[str]:
        return sorted(self.markers)

    def identify(self, text: str) -> DialectResult:
        tokens = normalize_for_eval(text).split()
        # يُبنى الجدول المطبَّع عند كل استدعاء ليشمل علامات أُضيفت بعد البناء (جداول صغيرة)
        tables = {
            d: {normalize_for_eval(w): wt for w, wt in words.items()}
            for d, words in self.markers.items()
        }
        raw = dict.fromkeys(tables, 0.0)
        hits = 0
        for tok in tokens:
            matched = False
            for d, table in tables.items():
                w = table.get(tok, 0.0)
                if w:
                    raw[d] += w
                    matched = True
            hits += matched
        evidence = sum(raw.values())
        if evidence < self.min_evidence or hits < self.min_hits:
            return DialectResult(self.default, 0.0, {}, evidence, "insufficient_evidence")
        z = evidence + _SMOOTHING * len(raw)
        probs = {d: (s + _SMOOTHING) / z for d, s in raw.items()}
        best = max(probs, key=lambda d: probs[d])
        return DialectResult(best, probs[best], probs, evidence)
