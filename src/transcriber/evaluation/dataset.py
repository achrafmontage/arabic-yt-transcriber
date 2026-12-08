"""المجموعة الذهبية: manifest.json + references/*.txt (+ audio/ اختياري + raw/<variant>/*.json).

الصوت والـ raw كبيران فلا يُرفعان لـ GitHub عادةً؛ أما manifest والمراجع فنعم.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from transcriber.errors import TranscriberError


class DatasetError(TranscriberError):
    pass


class GoldenItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[\w\-]+$")
    reference: str  # مسار نسبي لملف النص المرجعي
    dialect: str = "msa"  # msa | ma | eg | gulf | levant | other
    quality: str = "clean"  # clean | noisy | music | phone
    audio: str | None = None  # مسار نسبي لملف صوت/فيديو محلي
    source: str | None = None  # أو رابط يوتيوب (يُفضَّل audio: أثبت وأسرع)
    title: str | None = None
    tags: list[str] = Field(default_factory=list)
    code_switching: bool = False  # خلط عربي/فرنسي/إنجليزي
    notes: str = ""

    @property
    def input_source(self) -> str | None:
        return self.audio or self.source


class GoldenSet(BaseModel):
    root: Path
    name: str
    policy: str = "verbatim"  # سياسة كتابة المراجع: يجب أن تطابق writing_policy.mode
    items: list[GoldenItem]

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def _unique_ids(self) -> GoldenSet:
        ids = [i.id for i in self.items]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"duplicate item ids: {sorted(dup)}")
        return self

    def reference_text(self, item: GoldenItem) -> str:
        path = self.root / item.reference
        if not path.is_file():
            raise DatasetError(f"missing reference file for '{item.id}': {path}")
        return path.read_text(encoding="utf-8")

    def resolve(self, item: GoldenItem) -> str | None:
        """مصدر الإدخال: مسار الصوت المطلق إن وُجد، وإلا رابط المصدر."""
        if item.audio:
            p = self.root / item.audio
            if not p.is_file():
                raise DatasetError(f"audio for '{item.id}' not found: {p}")
            return str(p)
        return item.source

    def raw_path(self, item: GoldenItem, variant: str) -> Path:
        return self.root / "raw" / variant / f"{item.id}.json"


def load_golden(root: str | Path, require_references: bool = True) -> GoldenSet:
    root = Path(root)
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise DatasetError(f"manifest.json not found in {root}")
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        gs = GoldenSet(
            root=root,
            name=data.get("name", root.name),
            policy=data.get("policy", "verbatim"),
            items=data["items"],
        )
    except (KeyError, ValueError) as e:
        raise DatasetError(f"invalid manifest {manifest}: {e}") from e
    for item in gs.items if require_references else []:
        if not (root / item.reference).is_file():
            raise DatasetError(f"missing reference file for '{item.id}': {root / item.reference}")
    return gs
