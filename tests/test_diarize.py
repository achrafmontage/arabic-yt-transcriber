import sys
import types
from pathlib import Path

import pytest

from conftest import make_wav, needs_ffmpeg
from transcriber.asr import register_backend
from transcriber.config import DiarizationConfig, ExportConfig, load_config
from transcriber.diarize import SpeakerTurn, assign_speakers
from transcriber.diarize.assign import _smooth, _speaker_for
from transcriber.diarize.pyannote_backend import PyannoteDiarizer
from transcriber.errors import MissingDependencyError, TranscriberError
from transcriber.export.subtitles import build_cues
from transcriber.pipeline import transcribe_source
from transcriber.types import Segment, Transcript, Word

CFG = DiarizationConfig()


def _seg(n=8, start=0.0, step=1.0, conf=0.9):
    words = [
        Word(start=start + i * step, end=start + (i + 1) * step, text=f"ك{i}", confidence=conf)
        for i in range(n)
    ]
    return Segment(
        start=start,
        end=start + n * step,
        text=" ".join(w.text for w in words),
        words=words,
        confidence=conf,
    )


def _t(*segs):
    return Transcript(segments=list(segs))


# ---------- الإسناد والتقسيم ----------


def test_segment_is_split_at_speaker_change_with_word_timings():
    turns = [SpeakerTurn(0, 4, "S0"), SpeakerTurn(4, 8, "S1")]
    out = assign_speakers(_t(_seg()), turns, CFG)
    a, b = out.segments
    assert (a.text, a.speaker) == ("ك0 ك1 ك2 ك3", "المتحدث 1")
    assert (b.text, b.speaker) == ("ك4 ك5 ك6 ك7", "المتحدث 2")
    assert (a.start, a.end, b.start, b.end) == (0, 4, 4, 8)
    assert [w.text for w in b.words] == ["ك4", "ك5", "ك6", "ك7"] and b.words[0].start == 4
    assert b.meta["split_by_speaker"] is True
    assert out.metadata["diarization"] == {"speakers": 2, "turns": 2}


def test_split_recomputes_confidence_from_the_pieces_words():
    s = _seg()
    s.words[5] = s.words[5].model_copy(update={"confidence": 0.1})
    out = assign_speakers(_t(s), [SpeakerTurn(0, 4, "A"), SpeakerTurn(4, 8, "B")], CFG)
    assert out.segments[0].confidence == pytest.approx(0.9)
    assert out.segments[1].confidence == pytest.approx((0.9 * 3 + 0.1) / 4)


def test_short_blip_is_absorbed_by_smoothing_unless_min_run_is_one():
    turns = [SpeakerTurn(0, 3, "A"), SpeakerTurn(3, 4, "B"), SpeakerTurn(4, 8, "A")]
    smooth = assign_speakers(_t(_seg()), turns, CFG)  # min_run_words=2
    assert len(smooth.segments) == 1 and smooth.segments[0].speaker == "المتحدث 1"
    raw = assign_speakers(_t(_seg()), turns, DiarizationConfig(min_run_words=1))
    assert [s.speaker for s in raw.segments] == ["المتحدث 1", "المتحدث 2", "المتحدث 1"]


def test_smooth_terminates_and_handles_edges():
    assert (
        len(set(_smooth(["A", "B", "A", "B", "A", "B"], 2))) == 1
    )  # كلها أدوار قصيرة ← تنهار لواحد
    assert _smooth([None, "A", None, "B", "B"], 1) == [
        "A",
        "A",
        "A",
        "B",
        "B",
    ]  # يملأ None من الجار
    assert _smooth([None, None], 2) == [None, None]
    assert _smooth([], 2) == []


def test_labels_numbered_by_first_appearance_not_raw_names():
    turns = [SpeakerTurn(0, 4, "SPEAKER_07"), SpeakerTurn(4, 8, "SPEAKER_00")]
    out = assign_speakers(_t(_seg()), turns, DiarizationConfig(label="Speaker {n}"))
    assert [s.speaker for s in out.segments] == ["Speaker 1", "Speaker 2"]


def test_unaligned_segment_gets_overlap_majority_and_is_not_split():
    s = Segment(start=0, end=10, text="نص بلا كلمات محاذية", confidence=0.9)
    out = assign_speakers(_t(s), [SpeakerTurn(0, 3, "A"), SpeakerTurn(3, 10, "B")], CFG)
    assert (
        len(out.segments) == 1 and out.segments[0].speaker == "المتحدث 1"
    )  # B الأكبر تداخلاً → أول ظهور
    stale = _seg()
    stale.meta["words_aligned"] = False
    out2 = assign_speakers(_t(stale), [SpeakerTurn(0, 4, "A"), SpeakerTurn(4, 8, "B")], CFG)
    assert len(out2.segments) == 1  # الكلمات لم تعد تطابق النص ← لا تقسيم


def test_no_turns_leaves_transcript_untouched():
    t = _t(_seg())
    out = assign_speakers(t, [], CFG)
    assert out.segments[0].speaker is None and "diarization" not in out.metadata


def test_input_not_mutated():
    t = _t(_seg())
    before = t.to_json()
    assign_speakers(t, [SpeakerTurn(0, 4, "A"), SpeakerTurn(4, 8, "B")], CFG)
    assert t.to_json() == before


def test_speaker_for_overlap_snap_and_distance_limit():
    turns = [SpeakerTurn(0, 2, "A"), SpeakerTurn(10, 12, "B")]
    assert _speaker_for(1.0, 3.0, turns) == "A"  # تداخل
    assert _speaker_for(2.5, 3.0, turns) == "A"  # خارج الأدوار لكن قريب (≤1.5ث)
    assert _speaker_for(5.0, 6.0, turns) is None  # بعيد عن الجميع
    assert _speaker_for(0, 1, []) is None


# ---------- غلاف pyannote (مكتبة وهمية) ----------


class _Ann:
    def __init__(self, tracks):
        self.tracks = tracks

    def itertracks(self, yield_label=False):
        for a, b, lab in self.tracks:
            yield types.SimpleNamespace(start=a, end=b), None, lab


def _fake_pyannote(monkeypatch, *, wrap_output=False, reject_token_kwarg=False, returns_none=False):
    calls = {}

    class Pipeline:
        @classmethod
        def from_pretrained(cls, model, **kw):
            if reject_token_kwarg and "token" in kw:
                raise TypeError("unexpected keyword 'token'")
            calls["load"] = (model, kw)
            return None if returns_none else cls()

        def to(self, device):
            pass

        def __call__(self, wav, **kw):
            calls["call"] = (wav, kw)
            ann = _Ann([(0.0, 2.0, "SPEAKER_00"), (2.0, 5.5, "SPEAKER_01")])
            return types.SimpleNamespace(speaker_diarization=ann) if wrap_output else ann

    audio = types.ModuleType("pyannote.audio")
    audio.Pipeline = Pipeline
    pkg = types.ModuleType("pyannote")
    pkg.audio = audio
    monkeypatch.setitem(sys.modules, "pyannote", pkg)
    monkeypatch.setitem(sys.modules, "pyannote.audio", audio)
    return calls


@pytest.mark.parametrize("wrap", [False, True])
def test_pyannote_wrapper_returns_turns_for_both_output_shapes(monkeypatch, wrap):
    monkeypatch.setenv("HF_TOKEN", "tok")
    calls = _fake_pyannote(monkeypatch, wrap_output=wrap)
    cfg = DiarizationConfig(min_speakers=2, max_speakers=3)
    turns = PyannoteDiarizer(cfg).diarize("a.wav")
    assert turns == [SpeakerTurn(0.0, 2.0, "SPEAKER_00"), SpeakerTurn(2.0, 5.5, "SPEAKER_01")]
    assert calls["load"] == ("pyannote/speaker-diarization-3.1", {"token": "tok"})
    assert calls["call"] == ("a.wav", {"min_speakers": 2, "max_speakers": 3})


def test_pyannote_wrapper_falls_back_to_use_auth_token_and_omits_unset_limits(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "tok")
    calls = _fake_pyannote(monkeypatch, reject_token_kwarg=True)
    PyannoteDiarizer(DiarizationConfig()).diarize("a.wav")
    assert calls["load"][1] == {"use_auth_token": "tok"} and calls["call"][1] == {}


def test_pyannote_wrapper_error_paths(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyannote.audio", None)  # الاستيراد يفشل
    with pytest.raises(MissingDependencyError, match="pyannote"):
        PyannoteDiarizer(DiarizationConfig()).diarize("a.wav")
    _fake_pyannote(monkeypatch)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(TranscriberError, match="HF_TOKEN"):
        PyannoteDiarizer(DiarizationConfig()).diarize("a.wav")
    monkeypatch.setenv("HF_TOKEN", "tok")
    _fake_pyannote(monkeypatch, returns_none=True)
    with pytest.raises(TranscriberError, match="شروط"):
        PyannoteDiarizer(DiarizationConfig()).diarize("a.wav")


# ---------- الأنبوب + الترجمة ----------

DIAR_CALLS: list[str] = []


@register_backend("fake-diar")
class FakeDiarASR:
    name = "fake-diar"

    def __init__(self, **kw):
        pass

    def transcribe(self, audio_path, language=None, initial_prompt=None):
        return [_seg(n=4, step=0.5)]  # 4 كلمات على 2 ثانية داخل المقطع


class FakeDiarizer:
    def __init__(self):
        self.calls = 0

    def diarize(self, wav_path):
        self.calls += 1
        DIAR_CALLS.append(Path(wav_path).name)
        # الصمت ~0.5ث ثم كلام 2ث: نقسم عند ~1.5ث من بداية الملف
        return [SpeakerTurn(0, 1.5, "X"), SpeakerTurn(1.5, 99, "Y")]


def _cfg(tmp_path, **diar):
    return load_config(
        overrides={
            "vad": {"backend": "energy"},
            "asr": {"backend": "fake-diar", "language": "ar"},
            "diarization": {"enabled": True, **diar},
            "export": {"output_dir": str(tmp_path / "o")},
        }
    )


@needs_ffmpeg
def test_pipeline_assigns_speakers_caches_turns_and_survives_postprocess(tmp_path):
    src = make_wav(tmp_path / "a.wav", [(0.5, 0), (2.0, 8000), (0.5, 0)])
    d = FakeDiarizer()
    cfg = _cfg(tmp_path)
    raw, final, _, work = transcribe_source(str(src), cfg, workdir=tmp_path / "w", diarizer=d)
    assert {s.speaker for s in raw.segments} == {"المتحدث 1", "المتحدث 2"}
    assert {s.speaker for s in final.segments} == {"المتحدث 1", "المتحدث 2"}  # تبقى بعد المعالجة
    assert (work / "diarization.json").exists() and d.calls == 1

    d2 = FakeDiarizer()
    transcribe_source(str(src), cfg, workdir=tmp_path / "w", diarizer=d2)
    assert d2.calls == 0  # من الكاش

    transcribe_source(str(src), cfg, workdir=tmp_path / "w", diarizer=d2, force=True)
    assert d2.calls == 1  # force يتجاوز الكاش

    cfg3 = _cfg(tmp_path, min_speakers=2)
    transcribe_source(str(src), cfg3, workdir=tmp_path / "w", diarizer=d2)
    assert d2.calls == 2  # معاملات مختلفة ← بصمة مختلفة


@needs_ffmpeg
def test_pipeline_without_diarization_has_no_speakers(tmp_path):
    src = make_wav(tmp_path / "a.wav", [(0.5, 0), (2.0, 8000), (0.5, 0)])
    cfg = load_config(
        overrides={"vad": {"backend": "energy"}, "asr": {"backend": "fake-diar", "language": "ar"}}
    )
    raw, _, _, _ = transcribe_source(str(src), cfg, workdir=tmp_path / "w")
    assert all(s.speaker is None for s in raw.segments)


def test_subtitle_speaker_prefix_only_on_change_and_only_when_enabled():
    segs = [
        Segment(start=0, end=2, text="أول", speaker="المتحدث 1"),
        Segment(start=2, end=4, text="ثان", speaker="المتحدث 1"),
        Segment(start=4, end=6, text="ثالث", speaker="المتحدث 2"),
        Segment(start=6, end=8, text="رابع", speaker="المتحدث 1"),
    ]
    on = [c.text for c in build_cues(_t(*segs), ExportConfig(subtitle_speakers=True))]
    assert on == ["[المتحدث 1] أول", "ثان", "[المتحدث 2] ثالث", "[المتحدث 1] رابع"]
    off = [c.text for c in build_cues(_t(*segs), ExportConfig(subtitle_speakers=False))]
    assert off == ["أول", "ثان", "ثالث", "رابع"]
