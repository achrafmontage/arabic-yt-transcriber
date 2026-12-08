from pathlib import Path

from transcriber.asr.runner import shift_segment, transcribe_prepared, vote_language
from transcriber.audio.chunking import Chunk
from transcriber.audio.prepare import AudioChunk, PreparedAudio
from transcriber.config import load_config
from transcriber.ingest.metadata import VideoMetadata
from transcriber.types import Segment, Word


class FakeBackend:
    name = "fake"

    def __init__(self, langs=None):
        self.calls = []
        self.langs = langs or {}

    def detect_language(self, path):
        return self.langs.get(Path(path).name, ("ar", 0.9))

    def transcribe(self, audio_path, language=None, initial_prompt=None):
        self.calls.append((Path(audio_path).name, language, initial_prompt))
        name = Path(audio_path).stem
        if name == "chunk_00001":
            return [Segment(start=0, end=1, text="ترجمة نانسي قنقر", confidence=0.2)]
        return [
            Segment(
                start=1.0, end=3.0, text=f"نص {name}", confidence=0.9,
                words=[Word(start=1.0, end=2.0, text="نص", confidence=0.9)],
            )
        ]  # fmt: skip


def _prepared(tmp_path, n=3, title="درس"):
    chunks = [
        AudioChunk(
            Chunk(index=i, start=10.0 * i, end=10.0 * i + 5), tmp_path / f"chunk_{i:05d}.wav"
        )
        for i in range(n)
    ]
    return PreparedAudio(
        source="src", wav_path=tmp_path / "a.wav", duration=40.0, chunks=chunks,
        metadata=VideoMetadata(title=title),
    )  # fmt: skip


def test_shift_segment_moves_words_too():
    s = Segment(start=1, end=2, text="x", words=[Word(start=1, end=1.5, text="x")])
    t = shift_segment(s, 10)
    assert (t.start, t.end, t.words[0].start, t.words[0].end) == (11, 12, 11, 11.5)


def test_transcribe_prepared_offsets_filters_and_metadata(tmp_path):
    cfg = load_config()
    backend = FakeBackend()
    t = transcribe_prepared(_prepared(tmp_path), cfg, backend)
    # المقطع 1 هلوسة معروفة بثقة منخفضة فسقط
    assert [s.text for s in t.segments] == ["نص chunk_00000", "نص chunk_00002"]
    assert [s.start for s in t.segments] == [1.0, 21.0]
    assert t.segments[1].words[0].start == 21.0
    assert t.language == "ar"  # من تصويت اللغة
    assert t.metadata["initial_prompt"] == "درس"
    assert all(c[1] == "ar" and c[2] == "درس" for c in backend.calls)


def test_explicit_language_and_prompt_override(tmp_path):
    cfg = load_config(overrides={"asr": {"language": "ar", "initial_prompt": "مخصص"}})
    backend = FakeBackend()
    t = transcribe_prepared(_prepared(tmp_path, n=1), cfg, backend)
    assert backend.calls[0][1:] == ("ar", "مخصص") and t.metadata["initial_prompt"] == "مخصص"


def test_language_vote_is_weighted_and_uses_longest_chunks(tmp_path):
    p = _prepared(tmp_path, n=3)
    backend = FakeBackend(
        {
            "chunk_00000.wav": ("fr", 0.4),
            "chunk_00001.wav": ("ar", 0.6),
            "chunk_00002.wav": ("ar", 0.7),
        }
    )
    assert vote_language(backend, p.chunks, 3) == "ar"
    assert vote_language(object(), p.chunks, 3) is None  # لا يدعم detect_language


def test_cache_resumes_without_recomputing(tmp_path):
    cfg = load_config()
    p = _prepared(tmp_path)
    b1 = FakeBackend()
    t1 = transcribe_prepared(p, cfg, b1, cache_dir=tmp_path / "cache")
    assert len(b1.calls) == 3
    b2 = FakeBackend()
    t2 = transcribe_prepared(p, cfg, b2, cache_dir=tmp_path / "cache")
    assert b2.calls == []
    assert [s.text for s in t2.segments] == [s.text for s in t1.segments]


def test_cache_key_changes_with_prompt(tmp_path):
    p = _prepared(tmp_path, n=1)
    b = FakeBackend()
    transcribe_prepared(p, load_config(), b, cache_dir=tmp_path / "c")
    transcribe_prepared(
        p, load_config(overrides={"asr": {"initial_prompt": "آخر"}}), b, cache_dir=tmp_path / "c"
    )
    assert len(b.calls) == 2  # لم يُعاد استخدام كاش بـ prompt مختلف
