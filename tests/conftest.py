import math
import shutil
import struct
import wave

import pytest

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def make_wav(path, segments, rate=16000):
    """segments: [(seconds, amplitude)] — amplitude 0 = صمت، غير ذلك موجة جيبية 220Hz."""
    frames = bytearray()
    t = 0
    for seconds, amp in segments:
        for _ in range(int(seconds * rate)):
            v = int(amp * math.sin(2 * math.pi * 220 * t / rate)) if amp else 0
            frames += struct.pack("<h", v)
            t += 1
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return path


WORDS = ["ذهب", "محمد", "الى", "السوق", "صباحا"]


def make_review_workdir(tmp_path, n=12, low=(), name="wd", source_key="yt_abc", policy="verbatim"):
    """مجلد عمل جاهز للمراجعة: transcript.json (قاعدة الثقة الحقيقية) + audio_16k.wav صامت."""
    from transcriber.config import PostprocessConfig
    from transcriber.postprocess.confidence import flag_low_confidence
    from transcriber.types import Segment, Transcript, Word

    wd = tmp_path / name
    wd.mkdir(parents=True, exist_ok=True)
    segs = []
    for i in range(n):
        words = [
            Word(
                start=i * 3 + k * 0.4,
                end=i * 3 + k * 0.4 + 0.4,
                text=w,
                confidence=0.3 if (i in low and k in (1, 2)) else 0.9,
            )
            for k, w in enumerate(WORDS)
        ]
        text = " ".join(WORDS)
        conf = sum(w.confidence for w in words) / len(words)
        seg = Segment(
            start=i * 3, end=i * 3 + 2.5, text=text, words=words, confidence=conf,
            language="ar", dialect="msa", meta={"original_text": text},
        )  # fmt: skip
        segs.append(flag_low_confidence(seg, PostprocessConfig()))
    t = Transcript(
        segments=segs,
        metadata={
            "title": "درس تجريبي",
            "source_key": source_key,
            "postprocess": {"writing_policy": {"mode": policy}},
        },
    )
    (wd / "transcript.json").write_text(t.to_json(), encoding="utf-8")
    import wave

    rate = 16000
    with wave.open(str(wd / "audio_16k.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int((n * 3 + 1) * rate))
    return wd


@pytest.fixture()
def env(tmp_path):
    """بيئة خدمة كاملة (DB + تخزين + API + مسؤول) لاختبارات service."""
    from svc import Env

    return Env(tmp_path)
