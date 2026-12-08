"""ميتاداتا الفيديو: العنوان والوصف والفصول مصدر مصطلحات وأسماء أعلام (الخطوة 4)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Chapter(BaseModel):
    start: float
    end: float
    title: str


class VideoMetadata(BaseModel):
    id: str | None = None
    title: str = ""
    description: str = ""
    uploader: str | None = None
    duration: float | None = None
    language: str | None = None
    webpage_url: str | None = None
    tags: list[str] = Field(default_factory=list)
    chapters: list[Chapter] = Field(default_factory=list)


def metadata_from_info(info: dict[str, Any]) -> VideoMetadata:
    """حوّل قاموس yt-dlp إلى VideoMetadata (دالة نقية قابلة للاختبار)."""
    chapters = [
        Chapter(
            start=float(c.get("start_time") or 0),
            end=float(c.get("end_time") or 0),
            title=str(c.get("title") or ""),
        )
        for c in (info.get("chapters") or [])
    ]
    return VideoMetadata(
        id=info.get("id"),
        title=info.get("title") or "",
        description=info.get("description") or "",
        uploader=info.get("uploader") or info.get("channel"),
        duration=float(info["duration"]) if info.get("duration") else None,
        language=info.get("language"),
        webpage_url=info.get("webpage_url"),
        tags=list(info.get("tags") or []),
        chapters=chapters,
    )
