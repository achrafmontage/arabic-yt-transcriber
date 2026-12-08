"""جلسة مراجعة: طابور مقاطع + تصحيحات المراجع، تُحفظ ذرّياً بعد كل خطوة وتُستأنف.

طابور المراجعة = كل المقاطع المعلَّمة + **عيّنة تدقيق عشوائية** من غير المعلَّمة.
لماذا العيّنة؟ لو راجع الإنسان المعلَّم فقط لما عرفنا أبداً كم خطأً فاتته العلامات (لا نرى ما لم يُعرض
علينا). كل مقطع مدقَّق يمثّل n_unflagged/k مقطعاً غير معلَّم (وزنه)، فنقدّر WER الإنتاج الحقيقي
ونعاير العتبات بلا انحياز. المراجع لا يُخبَر أيّ المقاطع تدقيق (لئلا يتغيّر سلوكه).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transcriber.audio.wavio import slice_wav
from transcriber.config import ReviewConfig
from transcriber.errors import TranscriberError
from transcriber.evaluation.metrics import tokens, word_counts
from transcriber.types import Segment, Transcript

STATE_FILE = "review_state.json"
REVIEWED = ("accepted", "corrected")


class ReviewError(TranscriberError):
    pass


@dataclass
class SegmentState:
    status: str = "pending"  # pending | accepted | corrected | skipped
    origin: str = "flagged"  # flagged | audit  (لا يُعرض للمراجع)
    weight: float = 1.0  # كم مقطعاً من السكان يمثّل
    text_before: str = ""
    text_after: str | None = None
    errors: int | None = None  # أخطاء الكلمات في النص قبل المراجعة (بعد التطبيع)
    ref_words: int | None = None  # كلمات النص المصحَّح
    seconds: float = 0.0
    updated: str | None = None

    @property
    def reviewed(self) -> bool:
        return self.status in REVIEWED

    @property
    def final_text(self) -> str:
        return self.text_after if self.text_after is not None else self.text_before


@dataclass
class SegmentView:
    pos: int
    total: int
    index: int
    start: float
    end: float
    audio: Path
    text: str  # النص الحالي القابل للتحرير
    raw_text: str  # مخرج ASR قبل ما بعد المعالجة
    flags: list[str]
    confidence: float | None
    words: list[tuple[str, float | None]]  # (كلمة، ثقتها) للتظليل
    status: str


def fingerprint(transcript: Transcript) -> str:
    """بصمة النص والأزمنة: إن أُعيد توليد transcript.json فلا تنطبق حالة مراجعة قديمة عليه."""
    raw = json.dumps(
        [(round(s.start, 3), round(s.end, 3), s.text) for s in transcript.segments],
        ensure_ascii=False,
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def build_queue(
    transcript: Transcript, audit_rate: float, seed: int, order: str = "time"
) -> tuple[list[int], dict[int, tuple[str, float]], int]:
    """يعيد (الطابور، {فهرس: (المنشأ، الوزن)}، عدد غير المعلَّم)."""
    usable = [i for i, s in enumerate(transcript.segments) if s.text.strip()]
    flagged = [i for i in usable if transcript.segments[i].needs_review]
    unflagged = [i for i in usable if not transcript.segments[i].needs_review]
    info: dict[int, tuple[str, float]] = {i: ("flagged", 1.0) for i in flagged}
    if audit_rate > 0 and unflagged:
        k = min(len(unflagged), max(1, round(audit_rate * len(unflagged))))
        weight = len(unflagged) / k
        for i in random.Random(seed).sample(unflagged, k):
            info[i] = ("audit", weight)
    queue = sorted(info)
    if order == "risk":
        queue.sort(
            key=lambda i: (info[i][0] != "flagged", transcript.segments[i].confidence or 0.0)
        )
    return queue, info, len(unflagged)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ReviewSession:
    def __init__(
        self,
        workdir: Path,
        transcript: Transcript,
        state: dict[str, Any],
        cfg: ReviewConfig,
    ) -> None:
        self.workdir = workdir
        self.transcript = transcript
        self.cfg = cfg
        self.state = state
        self.queue: list[int] = list(state["queue"])
        self.segs: dict[int, SegmentState] = {
            int(k): SegmentState(**v) for k, v in state["segments"].items()
        }
        self.wav = workdir / "audio_16k.wav"

    # ---------- إنشاء/فتح ----------
    @classmethod
    def open(
        cls,
        workdir: str | Path,
        cfg: ReviewConfig | None = None,
        *,
        reviewer: str | None = None,
        transcript_file: str = "transcript.json",
    ) -> ReviewSession:
        cfg = cfg or ReviewConfig()
        wd = Path(workdir)
        tpath = wd / transcript_file
        if not tpath.is_file():
            raise ReviewError(f"{tpath} غير موجود. شغّل `ytt transcribe` أولاً.")
        if not (wd / "audio_16k.wav").is_file():
            raise ReviewError(f"{wd / 'audio_16k.wav'} غير موجود: المراجعة تحتاج الصوت المحضَّر.")
        transcript = Transcript.from_json(tpath.read_text(encoding="utf-8"))
        fp = fingerprint(transcript)

        sfile = wd / STATE_FILE
        if sfile.is_file():
            state = json.loads(sfile.read_text(encoding="utf-8"))
            if state.get("fingerprint") != fp:
                raise ReviewError(
                    f"{sfile.name} لا يطابق transcript.json الحالي (أُعيد توليده بعد بدء المراجعة). "
                    "أرشِف الحالة القديمة (غيّر اسمها) إن أردت البدء من جديد؛ لن أدمجها آلياً."
                )
            if reviewer:
                state["reviewer"] = reviewer
            return cls(wd, transcript, state, cfg)

        queue, info, n_unflagged = build_queue(transcript, cfg.audit_rate, cfg.seed, cfg.order)
        segments = {
            str(i): asdict(
                SegmentState(
                    origin=info[i][0], weight=info[i][1], text_before=transcript.segments[i].text
                )
            )
            for i in queue
        }
        state = {
            "version": 1,
            "fingerprint": fp,
            "reviewer": reviewer or cfg.reviewer,
            "audit_rate": cfg.audit_rate,
            "seed": cfg.seed,
            "n_unflagged": n_unflagged,
            "queue": queue,
            "segments": segments,
            "created": _now(),
        }
        s = cls(wd, transcript, state, cfg)
        s.save()
        return s

    # ---------- حفظ ----------
    def save(self) -> None:
        self.state["queue"] = self.queue
        self.state["segments"] = {str(i): asdict(s) for i, s in self.segs.items()}
        self.state["updated"] = _now()
        path = self.workdir / STATE_FILE
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)  # ذرّي: انقطاع الكهرباء لا يترك ملفاً نصف مكتوب

    # ---------- العرض ----------
    @property
    def total(self) -> int:
        return len(self.queue)

    @property
    def reviewer(self) -> str:
        return str(self.state.get("reviewer", ""))

    def counts(self) -> dict[str, int]:
        out = {"pending": 0, "accepted": 0, "corrected": 0, "skipped": 0}
        for s in self.segs.values():
            out[s.status] += 1
        return out

    def next_pending(self, after: int = -1) -> int | None:
        """أول موضع معلَّق بعد after، ثم من البداية (التفاف). None إن اكتمل كل شيء."""
        n = self.total
        for step in range(1, n + 1):
            pos = (after + step) % n
            if self.segs[self.queue[pos]].status == "pending":
                return pos
        return None

    def segment_audio(self, index: int) -> Path:
        seg = self.transcript.segments[index]
        pad = self.cfg.context_pad_s
        out_dir = self.workdir / "review_audio"
        path = out_dir / f"seg{index:05d}_00000.wav"
        if not path.is_file():
            slice_wav(
                self.wav,
                [(max(0.0, seg.start - pad), seg.end + pad)],
                out_dir,
                prefix=f"seg{index:05d}",
            )
        return path

    def view(self, pos: int) -> SegmentView:
        if not 0 <= pos < self.total:
            raise ReviewError(f"موضع خارج الطابور: {pos}")
        index = self.queue[pos]
        seg, st = self.transcript.segments[index], self.segs[index]
        toks = seg.text.split()
        aligned = (
            st.text_after is None
            and seg.meta.get("words_aligned") is not False
            and len(seg.words) == len(toks)
        )
        words: list[tuple[str, float | None]] = (
            [(t, w.confidence) for t, w in zip(toks, seg.words, strict=True)]
            if aligned
            else [(t, None) for t in st.final_text.split()]
        )
        return SegmentView(
            pos=pos,
            total=self.total,
            index=index,
            start=seg.start,
            end=seg.end,
            audio=self.segment_audio(index),
            text=st.final_text,
            raw_text=str(seg.meta.get("original_text", seg.text)),
            flags=list(seg.meta.get("flags", [])),
            confidence=seg.confidence,
            words=words,
            status=st.status,
        )

    # ---------- التعديل ----------
    def submit(self, pos: int, text: str, seconds: float = 0.0) -> SegmentState:
        """سجّل قرار المراجع: النص كما هو ⇒ accepted، وإلا corrected."""
        index = self.queue[pos]
        st = self.segs[index]
        new = " ".join(text.split())
        if not new:
            raise ReviewError("النص فارغ. إن كان المقطع بلا كلام فاستخدم «تخطٍّ».")
        before = st.text_before
        counts = word_counts(new, before)  # المرجع = ما صحّحه الإنسان، المخرج = ما أنتجه النظام
        st.text_after = new
        st.status = "accepted" if new == " ".join(before.split()) else "corrected"
        st.errors = counts.errors
        st.ref_words = len(tokens(new))
        st.seconds = round(st.seconds + max(0.0, seconds), 2)
        st.updated = _now()
        self.save()
        return st

    def skip(self, pos: int, seconds: float = 0.0) -> None:
        st = self.segs[self.queue[pos]]
        st.status = "skipped"
        st.seconds = round(st.seconds + max(0.0, seconds), 2)
        st.updated = _now()
        self.save()

    def reopen(self, pos: int) -> None:
        st = self.segs[self.queue[pos]]
        st.status, st.text_after, st.errors, st.ref_words = "pending", None, None, None
        self.save()

    # ---------- النتيجة ----------
    def apply(self) -> Transcript:
        """transcript جديد فيه تصحيحات المراجع؛ المقاطع المراجَعة تُرفع عنها علامة needs_review."""
        out = self.transcript.model_copy(deep=True)
        for index, st in self.segs.items():
            if not st.reviewed:
                continue
            seg: Segment = out.segments[index]
            assert st.text_after is not None
            if st.status == "corrected":
                toks = st.text_after.split()
                if (
                    seg.words
                    and len(seg.words) == len(toks)
                    and seg.meta.get("words_aligned") is not False
                ):
                    seg.words = [
                        w.model_copy(update={"text": t})
                        for w, t in zip(seg.words, toks, strict=True)
                    ]
                elif seg.words:
                    seg.meta["words_aligned"] = False
                seg.text = st.text_after
            seg.needs_review = False
            seg.meta.update(reviewed=True, review_status=st.status, reviewer=self.reviewer)
        out.metadata["review"] = {"reviewer": self.reviewer, **self.counts()}
        return out

    def save_reviewed(self) -> Path:
        path = self.workdir / "transcript_reviewed.json"
        path.write_text(self.apply().to_json(), encoding="utf-8")
        return path
