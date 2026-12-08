"""إعدادات الضبط الدقيق (LoRA على Whisper). كل القيم الافتراضية نقاط انطلاق لا أرقام مثبتة:
اضبطها بقياس WER التحقق، لا بالتخمين."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from transcriber.config import deep_merge
from transcriber.errors import TranscriberError


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoraSettings(_S):
    r: int = Field(default=32, ge=1)
    alpha: int = Field(default=64, ge=1)
    dropout: float = Field(default=0.05, ge=0, lt=1)
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])
    bias: Literal["none", "all", "lora_only"] = "none"


class AugmentSettings(_S):
    enabled: bool = True
    p_speed: float = Field(default=0.5, ge=0, le=1)
    speed_range: tuple[float, float] = (0.9, 1.1)
    p_noise: float = Field(default=0.3, ge=0, le=1)
    snr_db_range: tuple[float, float] = (10.0, 30.0)
    p_gain: float = Field(default=0.5, ge=0, le=1)
    gain_db_range: tuple[float, float] = (-6.0, 6.0)


class TrainConfig(_S):
    base_model: str = "openai/whisper-large-v3-turbo"
    data_dir: str  # ناتج `ytt review export` (فيه train/ و validation/)
    output_dir: str = "models/whisper-lora"
    language: str = "arabic"  # اسم لغة Whisper لبادئة المفكِّك
    golden_dir: str | None = None  # إن وُضع: يُرفض التدريب عند أي تسرّب منها
    replay_dir: str | None = None  # بيانات لهجات أخرى لمنع «النسيان الكارثي»
    replay_ratio: float = Field(default=0.2, ge=0, le=1)  # نسبتها من حجم بيانات التدريب

    lora: LoraSettings = Field(default_factory=LoraSettings)
    augment: AugmentSettings = Field(default_factory=AugmentSettings)

    learning_rate: float = Field(default=3e-4, gt=0)
    num_train_epochs: float = Field(default=3.0, gt=0)
    max_steps: int | None = None  # يتجاوز epochs إن وُضع
    per_device_train_batch_size: int = Field(default=8, ge=1)
    per_device_eval_batch_size: int = Field(default=8, ge=1)
    gradient_accumulation_steps: int = Field(default=2, ge=1)
    warmup_steps: int = Field(default=50, ge=0)
    weight_decay: float = Field(default=0.0, ge=0)
    eval_steps: int = Field(default=200, ge=1)
    save_steps: int = Field(default=200, ge=1)
    logging_steps: int = Field(default=25, ge=1)
    early_stopping_patience: int = Field(default=5, ge=1)  # عدد تقييمات متتالية دون تحسّن

    torch_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    fp16: bool | None = None  # None = تلقائي (cuda ولا bf16)
    bf16: bool = False
    load_in_8bit: bool = False  # يتطلب bitsandbytes؛ لتوفير ذاكرة النماذج الكبيرة
    gradient_checkpointing: bool = True
    max_label_tokens: int = Field(default=440, ge=8, le=448)  # حد Whisper 448
    generation_max_length: int = Field(default=225, ge=8)
    num_workers: int = Field(default=2, ge=0)
    seed: int = 42
    resume: bool = True  # استأنف من آخر checkpoint إن وُجد (انقطاع Colab)
    report_to: list[str] = Field(default_factory=lambda: ["none"])


def load_train_config(
    path: str | Path | None, overrides: dict[str, Any] | None = None
) -> TrainConfig:
    data: dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise TranscriberError(f"ملف إعدادات التدريب غير موجود: {p}")
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if overrides:
        data = deep_merge(data, {k: v for k, v in overrides.items() if v is not None})
    try:
        return TrainConfig.model_validate(data)
    except Exception as e:
        raise TranscriberError(f"إعدادات تدريب غير صالحة: {e}") from e
