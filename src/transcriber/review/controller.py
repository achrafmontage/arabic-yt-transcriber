"""منطق واجهة المراجعة بلا Gradio: قابل للاختبار بلا متصفح، وتربطه app.py بالمكوّنات فقط."""

from __future__ import annotations

import html
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from transcriber.config import ExportConfig
from transcriber.export import export_transcript
from transcriber.ingest import slugify
from transcriber.review.session import ReviewSession, SegmentView

FLAG_LABELS = {
    "low_confidence": "ثقة منخفضة",
    "low_conf_words": "كلمات مشكوك فيها",
    "known_hallucination": "عبارة هلوسة معروفة",
    "repetition": "تكرار",
    "high_compression": "نص مضغوط/مكرر",
    "glossary_fuzzy": "صُحِّح تقريبياً بالقاموس",
    "llm_corrected": "عدّله النموذج اللغوي",
}
MAX_SECONDS = 300.0  # سقف زمن المقطع الواحد: الانقطاع الطويل ليس «وقت مراجعة»


def render_words_html(
    words: list[tuple[str, float | None]], low: float = 0.4, mid: float = 0.6
) -> str:
    """نص RTL بتظليل الكلمات بحسب الثقة: أحمر < low، برتقالي < mid."""
    spans = []
    for text, conf in words:
        style = ""
        if conf is not None and conf < low:
            style = "background:#ffb3b3;"
        elif conf is not None and conf < mid:
            style = "background:#ffe0b3;"
        tip = f' title="ثقة {conf:.2f}"' if conf is not None else ""
        spans.append(
            f'<span style="{style}padding:0 2px;border-radius:3px"{tip}>{html.escape(text)}</span>'
        )
    return (
        '<div dir="rtl" style="font-size:1.35em;line-height:2.1;text-align:right">'
        + " ".join(spans)
        + "</div>"
    )


@dataclass
class Frame:
    progress: str
    audio: str | None
    words_html: str
    raw_text: str
    text: str
    info: str
    done: bool = False


class ReviewController:
    def __init__(
        self,
        session: ReviewSession,
        export_cfg: ExportConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        word_low: float = 0.4,
    ) -> None:
        self.session = session
        self.word_low = word_low
        self.export_cfg = export_cfg or ExportConfig()
        self._clock = clock
        first = session.next_pending()
        self.pos = first if first is not None else 0
        self._shown_at = clock()
        self.finished_all = first is None and session.total > 0

    # ---------- عرض ----------
    def _elapsed(self) -> float:
        return min(MAX_SECONDS, max(0.0, self._clock() - self._shown_at))

    def _progress(self) -> str:
        c = self.session.counts()
        done = c["accepted"] + c["corrected"]
        return (
            f"**مقطع {self.pos + 1} / {self.session.total}** — تمّت مراجعة {done}، "
            f"تخطّي {c['skipped']}، معلّق {c['pending']}"
        )

    def _info(self, v: SegmentView) -> str:
        flags = "، ".join(FLAG_LABELS.get(f, f) for f in v.flags) or "—"
        conf = "—" if v.confidence is None else f"{v.confidence:.2f}"
        status = {
            "pending": "لم يُراجَع",
            "accepted": "✔ مقبول",
            "corrected": "✎ مصحَّح",
            "skipped": "⏭ مخطّى",
        }
        return (
            f"الزمن: {v.start:.1f}–{v.end:.1f}ث | الثقة: {conf} | الملاحظات: {flags} | "
            f"الحالة: {status[v.status]}"
        )

    def current(self, done: bool = False) -> Frame:
        if self.session.total == 0:
            return Frame("لا مقاطع للمراجعة.", None, "", "", "", "", True)
        v = self.session.view(self.pos)
        self._shown_at = self._clock()
        return Frame(
            progress=self._progress(),
            audio=str(v.audio),
            words_html=render_words_html(v.words, self.word_low),
            raw_text=v.raw_text,
            text=v.text,
            info=self._info(v),
            done=done,
        )

    # ---------- أفعال ----------
    def _advance(self) -> Frame:
        nxt = self.session.next_pending(after=self.pos)
        if nxt is None:
            self.finished_all = True
            return self.current(done=True)
        self.pos = nxt
        return self.current()

    def accept(self) -> Frame:
        v = self.session.view(self.pos)
        self.session.submit(self.pos, v.text, self._elapsed())
        return self._advance()

    def save(self, text: str) -> Frame:
        self.session.submit(self.pos, text, self._elapsed())
        return self._advance()

    def skip(self) -> Frame:
        self.session.skip(self.pos, self._elapsed())
        return self._advance()

    def go(self, delta: int) -> Frame:
        if self.session.total:
            self.pos = max(0, min(self.session.total - 1, self.pos + delta))
        return self.current()

    def finish(self) -> str:
        """احفظ transcript_reviewed.json وصدِّر الصيغ المطلوبة إلى reviewed_outputs/."""
        path = self.session.save_reviewed()
        reviewed = self.session.apply()
        title = str(reviewed.metadata.get("title") or "")
        base = slugify(title) or self.session.workdir.name
        files = export_transcript(
            reviewed, self.session.workdir / "reviewed_outputs", base, self.export_cfg
        )
        names = "، ".join(Path(p).name for p in files.values())
        return f"حُفظ {path.name} وصُدِّر: {names} (في reviewed_outputs/)"
