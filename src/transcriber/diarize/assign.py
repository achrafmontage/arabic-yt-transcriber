"""إسناد المتحدثين إلى الكلمات والمقاطع، وتقسيم المقطع عند تغيّر المتحدث.

الإسناد على مستوى *الكلمة* (بتداخل زمنها مع أدوار المتحدثين) ثم تنعيم: أي «تشغيلة» من كلمات
متحدث واحد أقصر من min_run_words تُدمج في جارتها، لأن الأدوار القصيرة جداً غالباً ضجيج أو تقاطع
(وإلا ينقسم المقطع إلى شظايا). تسميات المتحدثين تُرقَّم بترتيب الظهور في النص: «المتحدث 1، 2…».
"""

from __future__ import annotations

from dataclasses import dataclass

from transcriber.config import DiarizationConfig
from transcriber.diarize.base import SpeakerTurn
from transcriber.types import Segment, Transcript, Word

MAX_SNAP_S = 1.5  # كلمة خارج أي دور: تُسند لأقرب دور إن كان ضمن هذه المسافة


def _speaker_for(start: float, end: float, turns: list[SpeakerTurn]) -> str | None:
    """المتحدث صاحب أكبر تداخل مع [start, end]؛ وإلا أقرب دور ضمن MAX_SNAP_S؛ وإلا None."""
    best, best_ov = None, 0.0
    for t in turns:
        ov = min(end, t.end) - max(start, t.start)
        if ov > best_ov:
            best, best_ov = t.speaker, ov
    if best is not None:
        return best
    mid = (start + end) / 2
    nearest = min(turns, key=lambda t: max(t.start - mid, mid - t.end, 0.0), default=None)
    if nearest is not None and max(nearest.start - mid, mid - nearest.end, 0.0) <= MAX_SNAP_S:
        return nearest.speaker
    return None


def _smooth(labels: list[str | None], min_run: int) -> list[str | None]:
    """ادمج التشغيلات الأقصر من min_run في الجار (الأسبق، وإلا التالي). None تتبع الجار فتُملأ."""
    out = list(labels)
    # املأ None من الجار
    for i, v in enumerate(out):
        if v is None:
            out[i] = next((x for x in out[:i][::-1] if x is not None), None)
    for i in range(len(out) - 1, -1, -1):
        if out[i] is None:
            out[i] = next((x for x in out[i + 1 :] if x is not None), None)

    changed = True
    while changed and min_run > 1:
        changed = False
        runs: list[tuple[int, int]] = []
        s = 0
        for i in range(1, len(out) + 1):
            if i == len(out) or out[i] != out[s]:
                runs.append((s, i))
                s = i
        if len(runs) < 2:
            break
        for k, (a, b) in enumerate(runs):
            if b - a < min_run:
                neighbor = runs[k - 1] if k > 0 else runs[k + 1]
                out[a:b] = [out[neighbor[0]]] * (b - a)
                changed = True
                break
    return out


@dataclass
class _Piece:
    tokens: list[str]
    words: list[Word]
    speaker: str | None


def _split_by_speaker(
    seg: Segment, turns: list[SpeakerTurn], cfg: DiarizationConfig
) -> list[Segment]:
    tokens = seg.text.split()
    aligned = (
        bool(seg.words) and len(seg.words) == len(tokens) and seg.meta.get("words_aligned", True)
    )
    if not aligned:
        sp = _speaker_for(seg.start, seg.end, turns)
        return [seg.model_copy(update={"speaker": sp})]

    labels = _smooth([_speaker_for(w.start, w.end, turns) for w in seg.words], cfg.min_run_words)
    pieces: list[_Piece] = []
    for tok, w, sp in zip(tokens, seg.words, labels, strict=True):
        if pieces and pieces[-1].speaker == sp:
            pieces[-1].tokens.append(tok)
            pieces[-1].words.append(w)
        else:
            pieces.append(_Piece([tok], [w], sp))
    if len(pieces) == 1:
        return [seg.model_copy(update={"speaker": pieces[0].speaker})]

    out: list[Segment] = []
    for p in pieces:
        confs = [w.confidence for w in p.words if w.confidence is not None]
        out.append(
            seg.model_copy(
                deep=True,
                update={
                    "start": p.words[0].start,
                    "end": p.words[-1].end,
                    "text": " ".join(p.tokens),
                    "words": p.words,
                    "speaker": p.speaker,
                    "confidence": sum(confs) / len(confs) if confs else seg.confidence,
                },
            )
        )
        out[-1].meta["split_by_speaker"] = True
    return out


def assign_speakers(
    transcript: Transcript, turns: list[SpeakerTurn], cfg: DiarizationConfig
) -> Transcript:
    """أعد Transcript جديداً بحقل speaker (وبمقاطع مقسومة عند تغيّر المتحدث إن أمكن)."""
    out = transcript.model_copy(deep=True)
    if not turns:
        return out
    segs: list[Segment] = []
    for seg in out.segments:
        segs.extend(_split_by_speaker(seg, turns, cfg))

    names: dict[str, str] = {}
    for s in segs:
        if s.speaker is not None and s.speaker not in names:
            names[s.speaker] = cfg.label.format(n=len(names) + 1)
    for s in segs:
        if s.speaker is not None:
            s.speaker = names[s.speaker]
    out.segments = segs
    out.metadata["diarization"] = {"speakers": len(names), "turns": len(turns)}
    return out
