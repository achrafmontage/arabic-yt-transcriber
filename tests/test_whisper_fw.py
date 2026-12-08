import sys
import types
from types import SimpleNamespace as NS

import pytest

from transcriber.asr import build_backend, get_backend, list_backends
from transcriber.asr.whisper_fw import segment_from_fw
from transcriber.asr.whisperx_backend import segments_from_aligned
from transcriber.config import ASRConfig


def _raw(words=True, avg_logprob=-0.2):
    ws = (
        [
            NS(start=0.0, end=0.5, word=" السلام", probability=0.9),
            NS(start=0.5, end=1.0, word=" عليكم", probability=0.7),
            NS(start=1.0, end=1.0, word="  ", probability=0.1),  # كلمة فارغة تُهمل
        ]
        if words
        else None
    )
    return NS(
        start=0.0, end=1.0, text=" السلام عليكم ", words=ws,
        avg_logprob=avg_logprob, no_speech_prob=0.01, compression_ratio=1.1,
    )  # fmt: skip


def test_segment_from_fw_with_words():
    s = segment_from_fw(_raw(), "ar")
    assert s.text == "السلام عليكم"
    assert [w.text for w in s.words] == ["السلام", "عليكم"]
    assert s.confidence == pytest.approx(0.8)
    assert s.language == "ar" and s.meta["no_speech_prob"] == 0.01


def test_segment_from_fw_falls_back_to_logprob():
    s = segment_from_fw(_raw(words=False, avg_logprob=-0.5), "ar")
    assert s.words == [] and s.confidence == pytest.approx(0.6065, abs=1e-3)


def test_backends_registered_and_factory_builds():
    assert {"faster-whisper", "whisperx"} <= set(list_backends())
    b = build_backend(ASRConfig(device="cpu", compute_type="float16"))
    assert b.name == "faster-whisper"
    assert (b.device, b.compute_type) == ("cpu", "int8")


def test_faster_whisper_backend_with_fake_library(monkeypatch, tmp_path):
    calls = {}

    class FakeModel:
        def __init__(self, name, device, compute_type, download_root):
            calls["init"] = (name, device, compute_type)

        def transcribe(self, path, **kw):
            calls["kw"] = kw
            return iter([_raw()]), NS(language="ar")

        def detect_language(self, audio):
            return "ar", 0.97, {}

    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = FakeModel
    fake.decode_audio = lambda p, sampling_rate: b"pcm"
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)

    b = get_backend("faster-whisper", model="m", device="cpu", compute_type="int8")
    segs = b.transcribe("x.wav", language=None, initial_prompt="مصطلح")
    assert len(segs) == 1 and segs[0].language == "ar"
    assert calls["init"] == ("m", "cpu", "int8")
    assert calls["kw"]["vad_filter"] is False
    assert calls["kw"]["condition_on_previous_text"] is False
    assert calls["kw"]["initial_prompt"] == "مصطلح"
    assert b.detect_language("x.wav") == ("ar", 0.97)


def test_whisperx_aligned_mapping_skips_unaligned_words():
    aligned = {
        "segments": [
            {
                "start": 0.0, "end": 2.0, "text": " مرحبا 123 ",
                "words": [
                    {"word": "مرحبا", "start": 0.0, "end": 0.8, "score": 0.9},
                    {"word": "123"},  # بلا طوابع
                ],
            }
        ]
    }  # fmt: skip
    [s] = segments_from_aligned(aligned, "ar")
    assert s.text == "مرحبا 123" and len(s.words) == 1 and s.confidence == pytest.approx(0.9)
