"""دمج LoRA في النموذج الأساسي ثم التحويل إلى CTranslate2 (الصيغة التي يقرؤها faster-whisper)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from transcriber.errors import MissingDependencyError, TranscriberError
from transcriber.logging_utils import get_logger

log = get_logger("training.convert")

REQUIRED_CT2_FILES = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json")


def merge_lora(
    adapter_dir: str | Path, base_model: str, out_dir: str | Path, dtype: str = "float16"
) -> Path:
    """ادمج adapter في نموذج أساسي كامل الدقة واحفظه مع المعالج (tokenizer + preprocessor).

    النموذج الأساسي يُحمَّل بدقة 16-bit لا 8-bit حتى لو دُرِّب adapter على 8-bit: الدمج في أوزان
    مكمَّمة يضيف خطأ تقريب.
    """
    try:
        import torch
        from peft import PeftModel
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except ImportError as e:
        raise MissingDependencyError("ثبّت: `pip install -e .[train]`") from e
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = WhisperForConditionalGeneration.from_pretrained(
        base_model, torch_dtype=getattr(torch, dtype)
    )
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(str(out), safe_serialization=True)
    WhisperProcessor.from_pretrained(base_model).save_pretrained(str(out))
    return out


def ct2_command(
    model_dir: str | Path, out_dir: str | Path, quantization: str = "float16"
) -> list[str]:
    """أمر المحوِّل. يُنسخ tokenizer/preprocessor: faster-whisper يحتاجهما بجانب النموذج."""
    exe = shutil.which("ct2-transformers-converter")
    base = [exe] if exe else [sys.executable, "-m", "ctranslate2.converters.transformers"]
    return [
        *base,
        "--model", str(model_dir),
        "--output_dir", str(out_dir),
        "--copy_files", "tokenizer.json", "preprocessor_config.json",
        "--quantization", quantization,
        "--force",
    ]  # fmt: skip


def missing_ct2_files(path: str | Path) -> list[str]:
    p = Path(path)
    missing = [f for f in REQUIRED_CT2_FILES if not (p / f).is_file()]
    if not any((p / v).is_file() for v in ("vocabulary.json", "vocabulary.txt")):
        missing.append("vocabulary.json|txt")
    return missing


def convert_to_ct2(
    model_dir: str | Path, out_dir: str | Path, quantization: str = "float16"
) -> Path:
    cmd = ct2_command(model_dir, out_dir, quantization)
    log.info("تشغيل: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise MissingDependencyError("ctranslate2 غير مثبت: `pip install ctranslate2`") from e
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or e.stdout or "").strip().splitlines()[-6:]
        raise TranscriberError("فشل تحويل CTranslate2: " + " | ".join(tail)) from e
    missing = missing_ct2_files(out_dir)
    if missing:
        raise TranscriberError(f"التحويل انتهى لكن ينقص: {missing}. faster-whisper لن يعمل بدونها.")
    return Path(out_dir)
