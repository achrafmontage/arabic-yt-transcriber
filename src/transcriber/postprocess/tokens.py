"""تقسيم المقطع إلى رموز (علامة ترقيم بادئة + جوهر الكلمة + علامة لاحقة) مع الحفاظ على محاذاة Word.

كل تعديل نصي (سياسة الكتابة، القاموس) يمر من هنا كي لا تتشوه الطوابع الزمنية للكلمات.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from transcriber.types import Segment, Word

_EDGE = r"[\s\.,;:!?\-\u060C\u061B\u061F\u066B\u066C\u2026\"'«»()\[\]{}“”‘’]"
_TOKEN_RE = re.compile(rf"^({_EDGE}*)(.*?)({_EDGE}*)$", re.S)


def split_token(token: str) -> tuple[str, str, str]:
    m = _TOKEN_RE.match(token)
    assert m is not None
    return m.group(1), m.group(2), m.group(3)


@dataclass
class Tok:
    prefix: str
    core: str
    suffix: str
    word: Word | None = None

    @property
    def text(self) -> str:
        return f"{self.prefix}{self.core}{self.suffix}"

    def set_core(self, core: str) -> None:
        self.core = core
        if self.word is not None:
            self.word = self.word.model_copy(update={"text": self.text})

    @property
    def confidence(self) -> float | None:
        return self.word.confidence if self.word is not None else None


def tokenize(seg: Segment) -> tuple[list[Tok], bool]:
    """يعيد (الرموز، هل الكلمات Word محاذية للرموز واحداً لواحد)."""
    raw = seg.text.split()
    aligned = bool(seg.words) and len(seg.words) == len(raw)
    toks = []
    for i, t in enumerate(raw):
        p, c, s = split_token(t)
        toks.append(Tok(p, c, s, seg.words[i] if aligned else None))
    return toks, aligned


def rebuild(seg: Segment, toks: list[Tok], aligned: bool) -> Segment:
    text = " ".join(t.text for t in toks if t.text)
    out = seg.model_copy(deep=True)
    out.text = text
    if aligned:
        out.words = [t.word for t in toks if t.word is not None]
        out.meta["words_aligned"] = all(t.word is not None for t in toks)
    elif seg.words and text != seg.text:
        out.meta["words_aligned"] = False  # الأزمنة سليمة لكن نصوص الكلمات لم تعد تطابق النص
    return out


def replace_span(toks: list[Tok], start: int, n: int, new_words: list[str]) -> list[Tok]:
    """استبدل n رمزاً بدءاً من start بكلمات جديدة؛ تُحفظ علامات الترقيم الطرفية والأزمنة."""
    old = toks[start : start + n]
    first, last = old[0], old[-1]
    new = [Tok("", w, "") for w in new_words]
    new[0].prefix = first.prefix
    new[-1].suffix = last.suffix
    if len(new) == n:
        for o, t in zip(old, new, strict=True):
            t.word = o.word.model_copy(update={"text": t.text}) if o.word is not None else None
            if t.word is not None:
                t.word = t.word.model_copy(update={"text": t.text})
    elif all(o.word is not None for o in old):
        confs = [o.word.confidence for o in old if o.word and o.word.confidence is not None]
        assert first.word is not None and last.word is not None
        new[0].word = Word(
            start=first.word.start,
            end=last.word.end,
            text=" ".join(t.text for t in new),
            confidence=min(confs) if confs else None,
        )
    return toks[:start] + new + toks[start + n :]
