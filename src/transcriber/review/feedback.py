"""حلقة التغذية الراجعة: تصحيحات المراجعين ← مجموعة تدريب (audiofolder من Hugging Face).

كل مقطع روجع = زوج (صوت، نص موثَّق بشرياً). الحمايات المقصودة:
- الانقسام تدريب/تحقق **بحسب الفيديو** لا المقطع (مقاطع الفيديو الواحد متشابهة؛ الخلط يسرّب).
- استبعاد أي فيديو ينتمي للمجموعة الذهبية: تدريب النموذج عليها يُبطل كل قياس لاحق.
- أخذ المقاطع المراجَعة فقط (accepted/corrected)، بمدة مناسبة لـ Whisper، وبلا تكرار.
- تسجيل سياسة الكتابة: خلط verbatim وclean يعلّم النموذج أسلوباً متناقضاً.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from transcriber.audio.wavio import slice_wav
from transcriber.evaluation.dataset import load_golden
from transcriber.evaluation.metrics import tokens
from transcriber.ingest import slugify, source_key
from transcriber.logging_utils import get_logger
from transcriber.review.session import ReviewSession

log = get_logger("review.feedback")


def split_of(key: str, val_fraction: float) -> str:
    """تعيين ثابت للفيديو إلى train/validation من بصمة اسمه (يتكرر نفسه عند إعادة التصدير)."""
    bucket = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) % 1000
    return "validation" if bucket < val_fraction * 1000 else "train"


def golden_exclusions(root: str | Path) -> tuple[set[str], set[str]]:
    """(مفاتيح مصدر، جذوع أسماء) لعناصر المجموعة الذهبية.

    ⚠ ملف نُسخ وأُعيدت تسميته يفلت من الكشف؛ مرّر مفتاحه صراحةً بـ --exclude-key في هذه الحالة.
    """
    ds = load_golden(root, require_references=False)
    keys: set[str] = set()
    stems: set[str] = set()
    for item in ds.items:
        keys.add(item.id)
        src = ds.resolve(item) if (item.audio or item.source) else None
        if src:
            keys.add(source_key(src))
            if item.audio:
                stems.add(slugify(Path(item.audio).stem, 40))
    return keys, {s for s in stems if s}


def is_excluded(key: str, keys: Iterable[str], stems: Iterable[str]) -> bool:
    return key in set(keys) or any(key.startswith(f"{st}_") for st in stems)


def export_training_set(
    workdirs: list[str | Path],
    out_dir: str | Path,
    *,
    exclude_keys: Iterable[str] = (),
    exclude_stems: Iterable[str] = (),
    val_fraction: float = 0.1,
    min_s: float = 1.0,
    max_s: float = 30.0,
    include_accepted: bool = True,
    pad_s: float = 0.0,
) -> dict[str, Any]:
    out = Path(out_dir)
    skipped: Counter[str] = Counter()
    per_split: Counter[str] = Counter()
    hours: Counter[str] = Counter()
    by_status: Counter[str] = Counter()
    by_dialect: Counter[str] = Counter()
    policies: Counter[str] = Counter()
    excluded_sources: list[str] = []
    seen: set[tuple[str, float, float]] = set()
    meta_lines: dict[str, list[str]] = {"train": [], "validation": []}

    for wd in workdirs:
        session = ReviewSession.open(wd)
        t = session.transcript
        key = str(t.metadata.get("source_key") or Path(wd).name)
        if is_excluded(key, exclude_keys, exclude_stems):
            excluded_sources.append(key)
            log.warning("استُبعد %s: ينتمي للمجموعة الذهبية/القائمة المستبعدة", key)
            continue
        policy = t.metadata.get("postprocess", {}).get("writing_policy", {}).get("mode", "unknown")
        split = split_of(key, val_fraction)
        for index, st in sorted(session.segs.items()):
            seg = t.segments[index]
            if not st.reviewed:
                skipped["not_reviewed"] += 1
                continue
            if st.status == "accepted" and not include_accepted:
                skipped["accepted_excluded"] += 1
                continue
            dur = seg.end - seg.start
            if not (min_s <= dur <= max_s):
                skipped["duration"] += 1
                continue
            text = st.final_text
            if not tokens(text):
                skipped["empty_text"] += 1
                continue
            sig = (key, round(seg.start, 3), round(seg.end, 3))
            if sig in seen:
                skipped["duplicate"] += 1
                continue
            seen.add(sig)

            name = f"{key}__{index:05d}.wav"
            audio_dir = out / split / "audio"
            slice_wav(
                session.wav,
                [(max(0.0, seg.start - pad_s), seg.end + pad_s)],
                audio_dir,
                prefix=f"{key}__{index:05d}",
            )
            (audio_dir / f"{key}__{index:05d}_00000.wav").rename(audio_dir / name)
            wer_before = ((st.errors or 0) / st.ref_words) if st.ref_words else None
            meta_lines[split].append(
                json.dumps(
                    {
                        "file_name": f"audio/{name}",
                        "transcription": text,
                        "asr_text": st.text_before,
                        "status": st.status,
                        "dialect": seg.dialect,
                        "source_key": key,
                        "start": round(seg.start, 3),
                        "end": round(seg.end, 3),
                        "duration": round(dur, 3),
                        "wer_before": wer_before,
                        "reviewer": session.reviewer,
                        "policy": policy,
                    },
                    ensure_ascii=False,
                )
            )
            per_split[split] += 1
            hours[split] += int(dur * 1000)
            by_status[st.status] += 1
            by_dialect[seg.dialect or "unknown"] += 1
            policies[policy] += 1

    for split, lines in meta_lines.items():
        if lines:
            (out / split).mkdir(parents=True, exist_ok=True)
            (out / split / "metadata.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    warnings: list[str] = []
    if len(policies) > 1:
        warnings.append(f"سياسات كتابة مختلطة {dict(policies)}: وحّدها قبل التدريب.")
    if not per_split:
        warnings.append("لا مقاطع مؤهَّلة للتصدير.")
    elif not per_split.get("validation"):
        warnings.append("لا مقاطع تحقق (فيديو واحد أو قليل): لن تستطيع تتبّع التدريب.")
    manifest = {
        "segments": dict(per_split),
        "hours": {k: round(v / 3_600_000, 3) for k, v in hours.items()},
        "by_status": dict(by_status),
        "by_dialect": dict(by_dialect),
        "policies": dict(policies),
        "skipped": dict(skipped),
        "excluded_sources": excluded_sources,
        "filters": {"min_s": min_s, "max_s": max_s, "include_accepted": include_accepted},
        "warnings": warnings,
        "usage": 'datasets.load_dataset("audiofolder", data_dir="<out>")',
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
