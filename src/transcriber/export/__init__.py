from __future__ import annotations

from pathlib import Path

from transcriber.config import ExportConfig
from transcriber.export.subtitles import build_cues, render_srt, render_vtt, write_srt, write_vtt
from transcriber.export.text import render_txt, write_txt
from transcriber.types import Transcript

__all__ = [
    "build_cues",
    "export_transcript",
    "render_srt",
    "render_txt",
    "render_vtt",
    "write_srt",
    "write_txt",
    "write_vtt",
]


def export_transcript(
    transcript: Transcript,
    out_dir: str | Path,
    basename: str,
    cfg: ExportConfig | None = None,
) -> dict[str, Path]:
    """اكتب كل الصيغ المطلوبة في cfg.formats وأعد {الصيغة: المسار}."""
    cfg = cfg or ExportConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    for fmt in cfg.formats:
        path = out / f"{basename}.{fmt}"
        if fmt == "srt":
            write_srt(transcript, path, cfg)
        elif fmt == "vtt":
            write_vtt(transcript, path, cfg)
        elif fmt == "txt":
            write_txt(transcript, path, cfg)
        elif fmt == "json":
            path.write_text(transcript.to_json(), encoding="utf-8")
        elif fmt == "docx":
            from transcriber.export.docx_export import write_docx

            write_docx(transcript, path, cfg)
        files[fmt] = path
    return files
