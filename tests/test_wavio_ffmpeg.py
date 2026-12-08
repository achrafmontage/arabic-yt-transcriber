import pytest

from conftest import make_wav, needs_ffmpeg
from transcriber.audio.ffmpeg import probe_duration, to_wav
from transcriber.audio.wavio import slice_wav, wav_info
from transcriber.errors import AudioError


def test_slice_wav_produces_expected_durations(tmp_path):
    src = make_wav(tmp_path / "s.wav", [(5.0, 3000)])
    paths = slice_wav(src, [(0.0, 1.0), (2.0, 4.5), (4.9, 99.0)], tmp_path / "out")
    durs = [wav_info(p)[2] for p in paths]
    assert abs(durs[0] - 1.0) < 1e-3
    assert abs(durs[1] - 2.5) < 1e-3
    assert abs(durs[2] - 0.1) < 1e-2  # قُصَّ عند نهاية الملف
    assert [p.name for p in paths] == ["chunk_00000.wav", "chunk_00001.wav", "chunk_00002.wav"]


@needs_ffmpeg
def test_to_wav_resamples_to_16k_mono(tmp_path):
    src = make_wav(tmp_path / "hi.wav", [(1.0, 3000)], rate=44100)
    out = to_wav(src, tmp_path / "o" / "x.wav", 16000, 1)
    rate, ch, dur = wav_info(out)
    assert (rate, ch) == (16000, 1)
    assert abs(dur - 1.0) < 0.05
    assert abs(probe_duration(out) - 1.0) < 0.05


@needs_ffmpeg
def test_to_wav_missing_input(tmp_path):
    with pytest.raises(AudioError):
        to_wav(tmp_path / "nope.mp3", tmp_path / "o.wav")
