"""بيانات التدريب: قراءة ناتج `ytt review export`، فحص صارم، تضخيم، ومزج replay.

المنطق هنا نقي (stdlib + numpy) فيُختبر بلا torch؛ transformers لا تظهر إلا في finetune.py.
"""

from __future__ import annotations

import json
import random
import wave
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transcriber.errors import MissingDependencyError, TranscriberError
from transcriber.evaluation.metrics import tokens
from transcriber.training.config import AugmentSettings

SAMPLE_RATE = 16000
MAX_SECONDS = 30.0
MIN_SECONDS = 0.5
SPLITS = ("train", "validation")


class DataError(TranscriberError):
    pass


@dataclass(frozen=True)
class Example:
    audio: Path
    text: str
    source_key: str
    dialect: str | None = None
    status: str = ""
    duration: float = 0.0
    wer_before: float | None = None
    policy: str = ""


def read_split(data_dir: str | Path, split: str) -> list[Example]:
    root = Path(data_dir) / split
    meta = root / "metadata.jsonl"
    if not meta.is_file():
        return []
    out: list[Example] = []
    for n, line in enumerate(meta.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            out.append(
                Example(
                    audio=root / r["file_name"],
                    text=str(r["transcription"]),
                    source_key=str(r.get("source_key", "")),
                    dialect=r.get("dialect"),
                    status=str(r.get("status", "")),
                    duration=float(r.get("duration", 0.0)),
                    wer_before=r.get("wer_before"),
                    policy=str(r.get("policy", "")),
                )
            )
        except (KeyError, ValueError, json.JSONDecodeError) as e:
            raise DataError(f"{meta}:{n}: سطر غير صالح ({e!r})") from e
    return out


def load_wav16k(path: str | Path) -> Any:
    """WAV PCM16 أحادي 16kHz ← float32 في [-1, 1]. يرفض غير ذلك برسالة صريحة (لا تحويل صامت)."""
    try:
        import numpy as np
    except ImportError as e:
        raise MissingDependencyError("numpy غير مثبت: `pip install numpy`") from e
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise DataError(
                f"{path}: المطلوب WAV أحادي 16kHz/16bit، الموجود "
                f"{w.getframerate()}Hz/{w.getnchannels()}ch/{8 * w.getsampwidth()}bit"
            )
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def augment(audio: Any, rng: Any, cfg: AugmentSettings) -> Any:
    """تضخيم خفيف: سرعة (استيفاء خطي)، ضجيج أبيض بنسبة SNR، وكسب. يعيد نسخة ولا يعدّل الأصل.

    تغيير السرعة يُتخطى إن جعل المقطع أطول من 30ث (القطع كان سيحذف نهاية الكلام عن نصه).
    """
    import numpy as np

    x = audio.astype(np.float32, copy=True)
    if not cfg.enabled or x.size == 0:
        return x
    if rng.random() < cfg.p_speed:
        speed = float(rng.uniform(*cfg.speed_range))
        new_len = int(round(x.size / speed))
        if 0 < new_len <= MAX_SECONDS * SAMPLE_RATE:
            x = np.interp(np.linspace(0, x.size - 1, new_len), np.arange(x.size), x).astype(
                np.float32
            )
    if rng.random() < cfg.p_noise:
        snr = float(rng.uniform(*cfg.snr_db_range))
        power = float(np.mean(x**2))
        if power > 0:
            noise = rng.standard_normal(x.size).astype(np.float32) * np.sqrt(
                power / 10 ** (snr / 10)
            )
            x = x + noise
    if rng.random() < cfg.p_gain:
        x = x * float(10 ** (rng.uniform(*cfg.gain_db_range) / 20))
    return np.clip(x, -1.0, 1.0).astype(np.float32)  # الضرب بـ np.float64 يرقّي النوع: ثبّته


def mix_replay(
    main: list[Example], replay: list[Example], ratio: float, seed: int = 0
) -> list[Example]:
    """أضف إلى بيانات الهدف عيّنة من بيانات لهجات أخرى بنسبة ratio من حجمها (يخفّف النسيان)."""
    k = min(len(replay), round(ratio * len(main)))
    rnd = random.Random(seed)
    return [*main, *rnd.sample(replay, k)] if k else list(main)


# ---------------- الفحص قبل التدريب ----------------


def _wav_meta(path: Path) -> tuple[int, int, int, float] | None:
    try:
        with wave.open(str(path), "rb") as w:
            return (
                w.getframerate(),
                w.getnchannels(),
                w.getsampwidth(),
                w.getnframes() / w.getframerate(),
            )
    except (wave.Error, EOFError, FileNotFoundError):
        return None


def validate_dataset(
    data_dir: str | Path,
    *,
    golden_dir: str | Path | None = None,
    token_counter: Callable[[str], int] | None = None,
    max_label_tokens: int = 440,
) -> dict[str, Any]:
    """فحص شامل. `errors` تمنع التدريب، و`warnings` للانتباه. لا يحتاج torch.

    token_counter: دالة نص ← عدد وحدات المفكِّك الفعلي (يمرّرها finetune)؛ وإلا يُقدَّر الطول بالأحرف.
    """
    root = Path(data_dir)
    errors: list[str] = []
    warnings: list[str] = []
    per_split: dict[str, list[Example]] = {s: read_split(root, s) for s in SPLITS}
    if not per_split["train"]:
        errors.append(f"لا بيانات تدريب في {root}/train (شغّل `ytt review export` أولاً).")

    stats: dict[str, Any] = {}
    for split, exs in per_split.items():
        bad_audio = bad_dur = empty = too_long = 0
        hours = 0.0
        for ex in exs:
            info = _wav_meta(ex.audio)
            if info is None:
                bad_audio += 1
                continue
            rate, ch, width, dur = info
            if (rate, ch, width) != (SAMPLE_RATE, 1, 2):
                bad_audio += 1
                continue
            if not (MIN_SECONDS <= dur <= MAX_SECONDS):
                bad_dur += 1
            hours += dur / 3600
            if not tokens(ex.text):
                empty += 1
            n_tok = token_counter(ex.text) if token_counter else int(len(ex.text) / 2.5) + 5
            too_long += n_tok > max_label_tokens
        for label, n in (
            ("ملفات صوت مفقودة/غير 16kHz-mono-PCM16", bad_audio),
            ("مقاطع خارج 0.5–30 ثانية", bad_dur),
            ("نصوص فارغة", empty),
            (f"نصوص أطول من {max_label_tokens} وحدة", too_long),
        ):
            if n:
                errors.append(f"{split}: {n} {label}")
        stats[split] = {"examples": len(exs), "hours": round(hours, 3)}

    train, val = per_split["train"], per_split["validation"]
    t_src, v_src = {e.source_key for e in train}, {e.source_key for e in val}
    if t_src & v_src:
        errors.append(f"تسرّب: فيديوهات في التدريب والتحقق معاً: {sorted(t_src & v_src)[:5]}")
    dup = {e.text for e in val} & {e.text for e in train}
    if val and len(dup) / max(1, len({e.text for e in val})) > 0.05:
        warnings.append(f"{len(dup)} نصاً مكرراً بين التدريب والتحقق: قد يضخّم WER التحقق.")

    if golden_dir is not None:
        from transcriber.review.feedback import golden_exclusions, is_excluded

        keys, stems = golden_exclusions(golden_dir)
        leaked = sorted(
            {e.source_key for e in [*train, *val] if is_excluded(e.source_key, keys, stems)}
        )
        if leaked:
            errors.append(
                f"تسرّب من المجموعة الذهبية: {leaked[:5]} (استخدم --exclude-golden عند التصدير)"
            )

    policies = Counter(e.policy for e in [*train, *val] if e.policy)
    if len(policies) > 1:
        errors.append(f"سياسات كتابة مختلطة {dict(policies)}: وحّدها قبل التدريب.")

    if train:
        hours_train = stats["train"]["hours"]
        if hours_train < 10:
            warnings.append(
                f"ساعات التدريب {hours_train:.1f} < 10: LoRA على أقل من ذلك غالباً يفرط في التلاؤم "
                "ولا يحسّن اللهجة. اجمع المزيد أو أضف replay."
            )
        stats["val_examples_ok"] = len(val) >= 50
        if len(val) < 50:
            warnings.append(
                f"أمثلة التحقق {len(val)} < 50: WER التحقق غير مستقر (الإيقاف المبكر عشوائي)."
            )
        corrected = sum(1 for e in train if e.status == "corrected") / len(train)
        stats["corrected_fraction"] = round(corrected, 3)
        if corrected < 0.2:
            warnings.append(
                f"المصحَّح {corrected:.0%} فقط: معظم البيانات «مقبولة كما أنتجها النموذج»؛ "
                "إشارة التعلّم ضعيفة. زد المقاطع المعلَّمة/المصحَّحة."
            )
        d = Counter(e.dialect or "unknown" for e in train)
        stats["dialects"] = dict(d)
        if len(d) > 1 and max(d.values()) / len(train) > 0.9:
            warnings.append(f"لهجة واحدة تشكّل >90% من التدريب {dict(d)}: خطر نسيان اللهجات الأخرى.")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "stats": stats}
