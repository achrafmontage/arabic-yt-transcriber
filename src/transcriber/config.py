"""إعدادات مُتحقَّق منها (pydantic) مع دمج: default.yaml < ملف المستخدم < overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")  # يمنع أخطاء الإملاء في ملفات YAML


class AudioConfig(_Section):
    sample_rate: int = 16000
    channels: int = 1
    separate_music: bool = False
    denoise: bool = False


class IngestConfig(_Section):
    workdir: str = "data/work"
    cookies_file: str | None = None  # لفيديوهات تتطلب تسجيل دخول (استخدمها بحذر)
    max_duration_s: float | None = None  # حد أمان لتفادي معالجة فيديوهات ضخمة بالخطأ


class VADConfig(_Section):
    backend: Literal["silero", "energy"] = "silero"  # energy: احتياطي بسيط للاختبارات
    threshold: float = Field(default=0.5, ge=0, le=1)
    min_speech_ms: int = Field(default=250, ge=0)
    min_silence_ms: int = Field(default=500, ge=0)
    max_chunk_s: float = Field(default=30, gt=0, le=30)
    speech_pad_ms: int = Field(default=200, ge=0)
    merge_gap_s: float = Field(default=1.0, ge=0)  # فجوة أقصاها لدمج مقطعين متجاورين
    min_chunk_s: float = Field(default=0.3, ge=0)  # يُهمل ما هو أقصر (ضجيج غالباً)


class ASRConfig(_Section):
    backend: str = "faster-whisper"
    model: str = "large-v3"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    compute_type: str = "float16"
    beam_size: int = Field(default=5, ge=1)
    language: str | None = None
    initial_prompt: str | None = None
    word_timestamps: bool = True
    download_root: str | None = None  # مجلد تخزين النماذج (مثلاً على Drive)
    use_metadata_prompt: bool = True  # حقن العنوان/الفصول كـ initial_prompt
    filter_hallucinations: bool = True
    language_detect_chunks: int = Field(default=3, ge=1)  # عدد المقاطع لتصويت اللغة


class WritingPolicyConfig(_Section):
    mode: Literal["verbatim", "clean"] = "verbatim"
    keep_fillers: bool = True
    latin_words: Literal["keep", "arabize"] = "keep"
    diacritics: bool = False
    digits: Literal["western", "arabic_indic"] = "western"


class LLMConfig(_Section):
    """أي خادم متوافق مع OpenAI API (vLLM، Ollama، llama.cpp server...) لنموذج مفتوح."""

    base_url: str | None = None  # مثال: http://localhost:11434/v1
    model: str | None = None
    api_key_env: str | None = "LLM_API_KEY"
    temperature: float = Field(default=0.0, ge=0, le=2)
    batch_size: int = Field(default=8, ge=1)
    timeout_s: float = Field(default=120, gt=0)


class PostprocessConfig(_Section):
    normalize: bool = True
    glossary: bool = True
    glossary_file: str | None = None
    glossary_min_similarity: float = Field(default=0.85, ge=0.5, le=1)
    llm_correction: bool = False
    llm_max_edit_ratio: float = Field(default=0.15, ge=0, le=1)
    low_confidence_threshold: float = Field(default=0.6, ge=0, le=1)
    low_confidence_word_threshold: float = Field(default=0.4, ge=0, le=1)
    low_confidence_min_words: int = Field(default=2, ge=1)  # كلمات منخفضة تكفي لتعليم المقطع
    low_confidence_word_fraction: float = Field(default=0.25, gt=0, le=1)  # أو هذه النسبة منها
    llm: LLMConfig = Field(default_factory=LLMConfig)


class ExportConfig(_Section):
    formats: list[Literal["srt", "vtt", "txt", "json", "docx"]] = ["srt", "txt", "json"]
    output_dir: str = "outputs"
    # الترجمة (SRT/VTT)
    max_chars_per_line: int = Field(default=42, ge=10)
    max_lines: int = Field(default=2, ge=1, le=4)
    max_cue_s: float = Field(default=7.0, gt=1)
    min_cue_s: float = Field(default=1.0, ge=0)
    rtl_marks: bool = True  # علامة اتجاه (RLM) في بداية كل سطر عربي
    # النص (TXT/DOCX)
    paragraph_gap_s: float = Field(default=2.0, ge=0)  # صمت أطول من هذا يبدأ فقرة جديدة
    txt_timestamps: bool = False
    highlight_review: bool = True  # DOCX: تظليل المقاطع المشكوك فيها
    subtitle_speakers: bool = False  # SRT/VTT: بادئة [المتحدث n] عند تغيّر المتحدث


class RoutingConfig(_Section):
    """اختيار نموذج ASR حسب لهجة الفيديو (قرار واحد لكل فيديو من تفريغ استكشافي قصير)."""

    enabled: bool = False
    dialects_file: str = "dialects.yaml"  # يُبحث عنه في configs/ إن لم يوجد كما هو
    identifier: Literal["lexicon", "ngram"] = "lexicon"
    model_path: str | None = None  # لمصنِّف ngram المدرَّب
    probe_chunks: int = Field(default=3, ge=1)  # أطول N مقاطع تُفرَّغ استكشافياً
    min_confidence: float = Field(default=0.35, ge=0, le=1)  # دونها: لهجة افتراضية
    force_dialect: str | None = None  # تجاوز يدوي (يلغي التحديد الآلي)
    tag_segments: bool = True  # وسم لهجة كل مقطع (للمراجعة والتقييم)
    segment_min_words: int = Field(default=5, ge=1)


class DiarizationConfig(_Section):
    enabled: bool = False
    backend: Literal["pyannote"] = "pyannote"
    model: str = "pyannote/speaker-diarization-3.1"
    hf_token_env: str = "HF_TOKEN"
    min_speakers: int | None = None
    max_speakers: int | None = None
    label: str = "المتحدث {n}"
    min_run_words: int = Field(default=2, ge=1)  # مقاطع متحدث أقصر من هذا تُدمج بالجار (تنعيم)


class ReviewConfig(_Section):
    """محرر المراجعة وحلقة التغذية الراجعة."""

    audit_rate: float = Field(default=0.1, ge=0, le=1)  # نسبة غير المعلَّم التي تُراجَع عشوائياً
    order: Literal["time", "risk"] = "time"  # time = بتسلسل الفيديو (أفضل للسياق)
    seed: int = 0
    context_pad_s: float = Field(default=0.3, ge=0)  # صوت إضافي حول المقطع عند الاستماع
    reviewer: str = "reviewer"


class AppConfig(_Section):
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    writing_policy: WritingPolicyConfig = Field(default_factory=WritingPolicyConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    return data


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """حمّل الإعدادات: القيم الافتراضية ← ملف المستخدم (اختياري) ← overrides."""
    data: dict[str, Any] = {}
    default_file = REPO_CONFIG_DIR / "default.yaml"
    if default_file.exists():
        data = _read_yaml(default_file)
    if path is not None:
        data = deep_merge(data, _read_yaml(Path(path)))
    if overrides:
        data = deep_merge(data, overrides)
    return AppConfig.model_validate(data)
