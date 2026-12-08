"""شغّل المتغيّرات (variants) على المجموعة الذهبية واجمع النتائج لكل ملف."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from transcriber.asr import ASRBackend
from transcriber.asr.factory import build_asr
from transcriber.config import AppConfig, deep_merge, load_config
from transcriber.errors import TranscriberError
from transcriber.evaluation.dataset import DatasetError, GoldenItem, GoldenSet
from transcriber.evaluation.metrics import (
    EditCounts,
    char_counts,
    confusions,
    review_efficiency,
    word_counts,
)
from transcriber.logging_utils import get_logger
from transcriber.pipeline import transcribe_source
from transcriber.postprocess import postprocess_transcript
from transcriber.types import Transcript

log = get_logger("evaluation")


@dataclass
class Variant:
    name: str
    overrides: dict[str, Any] = field(default_factory=dict)
    raw_from: str | None = None  # وضع --from-raw: اقرأ المخرج الخام من raw/<raw_from>/


@dataclass
class ItemResult:
    item_id: str
    variant: str
    dialect: str
    quality: str
    words: EditCounts  # بعد ما بعد المعالجة (ما يراه المستخدم)
    chars: EditCounts
    raw_words: EditCounts  # مخرج ASR الخام (لقياس أثر ما بعد المعالجة)
    review: dict[str, float | int | None]
    confusions: dict[str, int]  # "مرجع→مخرج": عدد
    hyp_text: str


def load_variants(path: str | Path | None) -> list[Variant]:
    if path is None:
        return [Variant("baseline")]
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw = data.get("variants")
    if not isinstance(raw, dict) or not raw:
        raise TranscriberError(f"{path}: expected a non-empty 'variants' mapping")
    return [
        Variant(
            name=n,
            overrides=(v or {}).get("overrides", {}) or {},
            raw_from=(v or {}).get("raw_from"),
        )
        for n, v in raw.items()
    ]


def _score(
    item: GoldenItem, variant: str, ref: str, raw: Transcript, final: Transcript
) -> ItemResult:
    conf = Counter(
        f"{a}→{b}" for (a, b), c in confusions(ref, final.text).items() for _ in range(c)
    )
    return ItemResult(
        item_id=item.id,
        variant=variant,
        dialect=item.dialect,
        quality=item.quality,
        words=word_counts(ref, final.text),
        chars=char_counts(ref, final.text),
        raw_words=word_counts(ref, raw.text),
        review=review_efficiency(ref, final),
        confusions=dict(conf),
        hyp_text=final.text,
    )


def run_benchmark(
    dataset: GoldenSet,
    variants: list[Variant],
    *,
    base_config: str | Path | None = None,
    workdir: str | Path = "data/eval_work",
    from_raw: bool = False,
    save_raw: bool = False,
    limit: int | None = None,
    backend_cache: dict[tuple[Any, ...], ASRBackend] | None = None,
) -> list[ItemResult]:
    """نفّذ كل variant على كل ملف.

    - الوضع الكامل: صوت ← ASR ← معالجة (الصوت المحضَّر وكاش ASR مشتركان بين المتغيّرات المتشابهة).
    - --from-raw: يعيد المعالجة فقط على مخرجات ASR محفوظة؛ سريع وحتمي وبلا GPU (مناسب لـ CI).
    """
    items = dataset.items[:limit] if limit else dataset.items
    cache = backend_cache if backend_cache is not None else {}
    results: list[ItemResult] = []

    for variant in variants:
        cfg: AppConfig = load_config(
            base_config, deep_merge({"export": {"formats": []}}, variant.overrides)
        )
        for item in items:
            ref = dataset.reference_text(item)
            if from_raw:
                path = dataset.raw_path(item, variant.raw_from or variant.name)
                if not path.is_file():
                    raise DatasetError(
                        f"--from-raw: missing {path}. شغّل أولاً التقييم الكامل مع --save-raw."
                    )
                raw = Transcript.from_json(path.read_text(encoding="utf-8"))
                final = postprocess_transcript(raw, cfg)
            else:
                source = dataset.resolve(item)
                if source is None:
                    raise DatasetError(f"item '{item.id}' has neither audio nor source")
                key = (
                    json.dumps(cfg.asr.model_dump(), sort_keys=True),
                    json.dumps(cfg.routing.model_dump(), sort_keys=True),
                )
                if key not in cache:  # حمّل النموذج الثقيل مرة واحدة لكل إعداد
                    cache[key] = build_asr(cfg)
                raw, final, _, _ = transcribe_source(
                    source, cfg, workdir=Path(workdir) / item.id, backend=cache[key]
                )
                if save_raw:
                    out = dataset.raw_path(item, variant.name)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(raw.to_json(), encoding="utf-8")
            r = _score(item, variant.name, ref, raw, final)
            log.info("%-12s %-18s WER=%.3f", variant.name, item.id, r.words.rate)
            results.append(r)
    return results
