"""توليد مسودات مراجع لتسريع بناء المجموعة الذهبية: تصحيح مسودة أسرع بكثير من الكتابة من الصفر.

تُكتب المسودة باسم <id>.draft.txt عمداً، لا <id>.txt: قياس النموذج على مرجع ولّده هو نفسه
يعطي WER مخادعاً. بعد التصحيح اليدوي أعد تسميتها إلى <id>.txt.
"""

from __future__ import annotations

from pathlib import Path

from transcriber.asr import ASRBackend
from transcriber.config import deep_merge, load_config
from transcriber.evaluation.dataset import GoldenSet
from transcriber.logging_utils import get_logger
from transcriber.pipeline import transcribe_source

log = get_logger("evaluation.draft")


def draft_references(
    dataset: GoldenSet,
    *,
    base_config: str | Path | None = None,
    workdir: str | Path = "data/eval_work",
    backend: ASRBackend | None = None,
) -> list[Path]:
    written: list[Path] = []
    cfg = load_config(
        base_config,
        deep_merge({"writing_policy": {"mode": dataset.policy}}, {}),
    )
    for item in dataset.items:
        if (dataset.root / item.reference).is_file():
            continue
        source = dataset.resolve(item)
        if source is None:
            continue
        _, final, _, _ = transcribe_source(
            source, cfg, workdir=Path(workdir) / item.id, backend=backend
        )
        out = (dataset.root / item.reference).with_suffix(".draft.txt")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(s.text for s in final.segments) + "\n", encoding="utf-8")
        log.info("مسودة: %s (راجعها ثم أعد تسميتها إلى %s)", out.name, Path(item.reference).name)
        written.append(out)
    return written
