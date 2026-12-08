"""بناء initial_prompt من ميتاداتا الفيديو (أسماء أعلام ومصطلحات) لرفع دقة الكلمات النادرة.

تحذير: الـ prompt قد يجعل Whisper "يردد" نصه؛ لذلك نبقيه قصيراً ونقيس أثره في benchmark.
"""

from __future__ import annotations

from transcriber.ingest.metadata import VideoMetadata


def build_initial_prompt(meta: VideoMetadata, max_chars: int = 200) -> str | None:
    parts: list[str] = []
    if meta.title.strip():
        parts.append(meta.title.strip())
    parts.extend(c.title.strip() for c in meta.chapters if c.title.strip())
    parts.extend(t.strip() for t in meta.tags[:10] if t.strip())

    seen: set[str] = set()
    out: list[str] = []
    length = 0
    for p in parts:
        if p in seen:
            continue
        if length + len(p) + 2 > max_chars:
            break
        seen.add(p)
        out.append(p)
        length += len(p) + 2
    return "، ".join(out) if out else None
