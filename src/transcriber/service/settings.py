"""إعدادات الخدمة (YAML + متغيرات بيئة للأسرار). كل القيم الافتراضية متحفظة."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from transcriber.errors import TranscriberError


class Quotas(BaseModel):
    model_config = ConfigDict(extra="forbid")
    monthly_minutes: float | None = 600  # None = بلا حد
    max_file_minutes: float | None = 120
    max_concurrent_jobs: int = Field(default=5, ge=1)


class ServiceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_dir: str = "service_data"
    pipeline_config: str | None = (
        None  # إعدادات الأنبوب (النموذج، الـ routing): يحدّدها الخادم لا المستخدم
    )

    max_upload_mb: int = Field(default=500, ge=1)
    allowed_extensions: list[str] = [
        ".wav", ".mp3", ".m4a", ".mp4", ".webm", ".ogg", ".flac", ".aac", ".mov", ".mkv",
    ]  # fmt: skip
    allowed_formats: list[str] = ["srt", "vtt", "txt", "json", "docx"]
    default_formats: list[str] = ["srt", "txt", "json"]
    allow_diarization: bool = False  # ثقيل؛ الخادم يقرّر لا المستخدم
    max_glossary_terms: int = Field(default=200, ge=0)

    default_quotas: Quotas = Field(default_factory=Quotas)
    rate_limit_per_minute: int = Field(default=60, ge=1)  # لكل مستخدم (في الذاكرة، لكل عملية API)

    lease_seconds: int = Field(default=300, ge=10)  # مهلة العامل قبل اعتباره ميتاً
    max_attempts: int = Field(default=3, ge=1)
    retention_hours: float = Field(default=72, gt=0)  # حذف المخرجات والصوت بعد انتهاء المهمة
    consented_retention_days: float = Field(default=365, gt=0)  # لمهام وافق أصحابها على التدريب
    cors_origins: list[str] = Field(default_factory=list)

    @property
    def db_path(self) -> Path:
        return Path(self.data_dir) / "service.db"


def load_settings(path: str | Path | None = None) -> ServiceSettings:
    path = path or os.environ.get("YTT_SETTINGS")
    data: dict[str, Any] = {}
    if path:
        p = Path(path)
        if not p.is_file():
            raise TranscriberError(f"ملف إعدادات الخدمة غير موجود: {p}")
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if os.environ.get("YTT_DATA_DIR"):
        data["data_dir"] = os.environ["YTT_DATA_DIR"]
    try:
        return ServiceSettings.model_validate(data)
    except Exception as e:
        raise TranscriberError(f"إعدادات خدمة غير صالحة: {e}") from e
