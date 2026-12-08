"""محدِّد لهجة مدرَّب: Naive Bayes على n-grams حروف + كلمات، بلا اعتماديات خارجية.

يُدرَّب على نصوص مصنَّفة بلهجتها (مراجع مجموعتك الذهبية، أو نصوص راجعها بشر لاحقاً من محرر المراجعة).
الثقة المُرجَعة **غير معايَرة**: هي softmax على متوسط log-likelihood لكل ميزة بمقياس ثابت (`scale`)،
فاضبط `routing.min_confidence` بالتقييم (`ytt eval dialect`) لا بالحدس.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from transcriber.dialect.base import DialectResult
from transcriber.errors import TranscriberError
from transcriber.postprocess.normalize import normalize_for_eval


def features(text: str, ns: tuple[int, ...] = (2, 3, 4)) -> list[str]:
    feats: list[str] = []
    for tok in normalize_for_eval(text).split():
        feats.append(f"w:{tok}")
        padded = f"^{tok}$"
        for n in ns:
            feats.extend(f"c{n}:{padded[i : i + n]}" for i in range(len(padded) - n + 1))
    return feats


class NgramIdentifier:
    def __init__(
        self,
        alpha: float = 0.5,
        scale: float = 20.0,
        min_features: int = 20,
        default: str = "msa",
        ns: tuple[int, ...] = (2, 3, 4),
    ) -> None:
        self.alpha, self.scale, self.min_features = alpha, scale, min_features
        self.default, self.ns = default, ns
        self.counts: dict[str, Counter[str]] = {}
        self.totals: dict[str, int] = {}
        self._vocab_size = 0

    @property
    def labels(self) -> list[str]:
        return sorted(self.counts)

    @property
    def signature(self) -> str:
        """بصمة المحتوى: تتغير بإعادة التدريب فتُبطل قرارات توجيه مخزَّنة قديمة."""
        raw = json.dumps(
            [self.alpha, self.scale, self.min_features, self.default, self.ns, self.totals],
            sort_keys=True,
        )
        return hashlib.sha1(raw.encode()).hexdigest()[:12]

    def fit(self, samples: Iterable[tuple[str, str]]) -> NgramIdentifier:
        """samples: [(نص، لهجة)]."""
        self.counts, self.totals = {}, {}
        for text, label in samples:
            feats = features(text, self.ns)
            self.counts.setdefault(label, Counter()).update(feats)
            self.totals[label] = self.totals.get(label, 0) + len(feats)
        if len(self.counts) < 2:
            raise TranscriberError("تدريب محدِّد اللهجة يحتاج لهجتين مختلفتين على الأقل")
        self._vocab_size = len({f for c in self.counts.values() for f in c})
        return self

    def _avg_loglik(self, feats: list[str]) -> dict[str, float]:
        out = {}
        for label, counts in self.counts.items():
            denom = self.totals[label] + self.alpha * self._vocab_size
            ll = sum(math.log((counts.get(f, 0) + self.alpha) / denom) for f in feats)
            out[label] = ll / len(feats)
        return out

    def identify(self, text: str) -> DialectResult:
        if not self.counts:
            raise TranscriberError("المحدِّد غير مدرَّب: استدعِ fit() أو load()")
        feats = features(text, self.ns)
        if len(feats) < self.min_features:
            return DialectResult(self.default, 0.0, {}, float(len(feats)), "insufficient_evidence")
        avg = self._avg_loglik(feats)
        top = max(avg.values())
        exp = {k: math.exp(self.scale * (v - top)) for k, v in avg.items()}
        z = sum(exp.values())
        probs = {k: v / z for k, v in exp.items()}
        best = max(probs, key=lambda k: probs[k])
        return DialectResult(best, probs[best], probs, float(len(feats)))

    # ---- حفظ/تحميل ----
    def save(self, path: str | Path) -> None:
        data: dict[str, Any] = {
            "alpha": self.alpha, "scale": self.scale, "min_features": self.min_features,
            "default": self.default, "ns": list(self.ns), "totals": self.totals,
            "counts": {k: dict(v) for k, v in self.counts.items()},
        }  # fmt: skip
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> NgramIdentifier:
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            self = cls(d["alpha"], d["scale"], d["min_features"], d["default"], tuple(d["ns"]))
            self.counts = {k: Counter(v) for k, v in d["counts"].items()}
            self.totals = {k: int(v) for k, v in d["totals"].items()}
        except (OSError, KeyError, ValueError) as e:
            raise TranscriberError(f"نموذج لهجة غير صالح {path}: {e}") from e
        self._vocab_size = len({f for c in self.counts.values() for f in c})
        return self


def leave_one_item_out(
    items: dict[str, tuple[str, str]],
    windows: dict[str, list[str]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """دقة على مستوى الملف مع استبعاد الملف المختبَر كاملاً من التدريب (لا تسرّب بين نوافذ الملف نفسه).

    items: {id: (النص الكامل، اللهجة)}، windows: {id: [نوافذ نصية للتدريب]} (الافتراضي: النص كاملاً).
    """
    results: dict[str, tuple[str, str]] = {}
    for test_id, (text, label) in items.items():
        train = [
            (w, items[i][1])
            for i in items
            if i != test_id
            for w in (windows or {}).get(i, [items[i][0]])
        ]
        if len({lab for _, lab in train}) < 2:
            continue
        pred = NgramIdentifier(**kwargs).fit(train).identify(text).dialect
        results[test_id] = (label, pred)
    correct = sum(1 for lab, pred in results.values() if lab == pred)
    return {
        "n": len(results),
        "accuracy": correct / len(results) if results else None,
        "items": results,
    }
