from pathlib import Path

import pytest

from conftest import make_wav, needs_ffmpeg
from transcriber.asr import register_backend
from transcriber.asr.runner import transcribe_prepared
from transcriber.audio.chunking import Chunk
from transcriber.audio.prepare import AudioChunk, PreparedAudio, load_prepared
from transcriber.cli import main
from transcriber.config import load_config
from transcriber.ingest import slugify, source_key
from transcriber.pipeline import run_pipeline
from transcriber.types import Segment, Transcript, Word

CALLS: list[str] = []


@register_backend("fake-pipeline")
class FakeASR:
    name = "fake-pipeline"

    def __init__(self, **kw):
        pass

    def transcribe(self, audio_path, language=None, initial_prompt=None):
        CALLS.append(Path(audio_path).name)
        words = [
            Word(start=0.0, end=0.5, text="السلام", confidence=0.95),
            Word(start=0.5, end=1.0, text="عليكم", confidence=0.95),
        ]
        return [Segment(start=0, end=1, text="السلام عليكم", words=words, confidence=0.95)]


@pytest.fixture(autouse=True)
def _reset_calls():
    CALLS.clear()


def _src(tmp_path):
    return make_wav(tmp_path / "درس.wav", [(0.5, 0), (2.0, 8000), (2.0, 0), (2.0, 8000), (0.5, 0)])


def _cfg(tmp_path, **extra):
    over = {
        "vad": {"backend": "energy"},
        "asr": {"backend": "fake-pipeline", "language": "ar"},
        "export": {"formats": ["srt", "txt", "json"], "output_dir": str(tmp_path / "out")},
    }
    for k, v in extra.items():
        over.setdefault(k, {}).update(v)
    return load_config(overrides=over)


def test_source_key_and_slugify():
    assert source_key("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=5") == "yt_dQw4w9WgXcQ"
    assert source_key("https://youtu.be/dQw4w9WgXcQ") == "yt_dQw4w9WgXcQ"
    assert source_key("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "yt_dQw4w9WgXcQ"
    assert source_key("https://youtube.com/").startswith("url_")
    a, b = source_key("/x/lecture one.mp3"), source_key("/y/lecture one.mp3")
    assert a.startswith("lecture_one_") and a != b
    assert slugify("شرح: الأربعين النووية؟ / الحلقة 1") == "شرح_الأربعين_النووية_الحلقة_1"
    assert len(slugify("ك" * 200)) == 60


@needs_ffmpeg
def test_run_pipeline_end_to_end(tmp_path):
    cfg = _cfg(tmp_path)
    res = run_pipeline(str(_src(tmp_path)), cfg, workdir=tmp_path / "w")
    assert len(CALLS) == 2  # chunk لكل مقطع كلام
    assert set(res.files) == {"srt", "txt", "json"} and all(p.exists() for p in res.files.values())
    assert res.files["srt"].name == "درس.srt"
    srt = res.files["srt"].read_text("utf-8")
    assert "السلام عليكم" in srt and "-->" in srt
    # الزمن الثاني أُزيح إلى موضع المقطع الثاني (≈4.5s) وليس 0
    assert res.transcript.segments[1].start > 4
    assert (tmp_path / "w" / "transcript_raw.json").exists()
    saved = Transcript.from_json((tmp_path / "w" / "transcript.json").read_text("utf-8"))
    assert saved.metadata["postprocess"]["segments"] == 2


@needs_ffmpeg
def test_second_run_reuses_audio_and_asr_cache(tmp_path, monkeypatch):
    cfg, src = _cfg(tmp_path), str(_src(tmp_path))
    run_pipeline(src, cfg, workdir=tmp_path / "w")
    first_calls = len(CALLS)

    import transcriber.pipeline as pl

    def boom(*a, **k):
        raise AssertionError("prepare_audio must not run again")

    monkeypatch.setattr(pl, "prepare_audio", boom)
    run_pipeline(src, cfg, workdir=tmp_path / "w")
    assert len(CALLS) == first_calls  # لا ASR جديد: الكاش كفى


@needs_ffmpeg
def test_force_and_vad_change_invalidate_reuse(tmp_path):
    cfg, src = _cfg(tmp_path), str(_src(tmp_path))
    run_pipeline(src, cfg, workdir=tmp_path / "w")
    assert load_prepared(tmp_path / "w", src, cfg) is not None
    changed = _cfg(tmp_path, vad={"min_silence_ms": 100})
    assert load_prepared(tmp_path / "w", src, changed) is None  # بصمة مختلفة
    assert load_prepared(tmp_path / "w", "other.wav", cfg) is None


def test_asr_cache_key_depends_on_chunk_boundaries(tmp_path):
    cfg = load_config(overrides={"asr": {"backend": "fake-pipeline", "language": "ar"}})
    be = FakeASR()

    def prep(bounds):
        chunks = [
            AudioChunk(Chunk(i, a, b), tmp_path / f"c{i}.wav") for i, (a, b) in enumerate(bounds)
        ]
        return PreparedAudio(source="s", wav_path=tmp_path / "a.wav", duration=50, chunks=chunks)

    transcribe_prepared(prep([(0, 5), (10, 15)]), cfg, be, cache_dir=tmp_path / "c")
    n = len(CALLS)
    transcribe_prepared(prep([(0, 5), (10, 15)]), cfg, be, cache_dir=tmp_path / "c")
    assert len(CALLS) == n  # نفس الحدود ← من الكاش
    transcribe_prepared(prep([(0, 8), (20, 30)]), cfg, be, cache_dir=tmp_path / "c")
    assert len(CALLS) == n + 2  # حدود جديدة ← لا يُعاد استخدام نتائج مقاطع مختلفة


@needs_ffmpeg
def test_cli_transcribe_and_export(tmp_path, capsys):
    src = _src(tmp_path)
    out = tmp_path / "o"
    code = main(
        [
            "transcribe", str(src), "--workdir", str(tmp_path / "w"), "--out-dir", str(out),
            "--backend", "fake-pipeline", "--vad", "energy", "--language", "ar",
            "--formats", "srt,vtt", "--mode", "clean",
        ]
    )  # fmt: skip
    text = capsys.readouterr().out
    assert code == 0 and "srt" in text and (out / "درس.srt").exists() and (out / "درس.vtt").exists()
    assert not (out / "درس.txt").exists()  # فقط الصيغ المطلوبة

    code = main(["export", str(tmp_path / "w" / "transcript.json"), "--out-dir", str(out),
                 "--formats", "txt", "--name", "again"])  # fmt: skip
    assert code == 0 and (out / "again.txt").exists()


def test_cli_unknown_backend_reports_error(tmp_path, capsys):
    f = make_wav(tmp_path / "a.wav", [(1.0, 8000)])
    code = main(
        [
            "transcribe",
            str(f),
            "--workdir",
            str(tmp_path / "w"),
            "--backend",
            "nope",
            "--vad",
            "energy",
        ]
    )
    err = capsys.readouterr().err
    assert code == 1 and "Unknown ASR backend 'nope'" in err and "fake-pipeline" in err


def test_cli_missing_source_exit_code(tmp_path, capsys):
    assert main(["transcribe", "no-such-file", "--workdir", str(tmp_path / "w")]) == 1
    assert "error:" in capsys.readouterr().err
