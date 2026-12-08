from conftest import make_wav
from transcriber.audio.vad import EnergyVAD, build_vad, spans_from_flags
from transcriber.config import VADConfig


def test_spans_from_flags_bridges_short_gaps_and_drops_blips():
    frame = 0.1
    flags = [True] * 10 + [False] * 2 + [True] * 10 + [False] * 20 + [True] * 1
    spans = spans_from_flags(
        flags, frame, min_speech_ms=300, min_silence_ms=500, pad_ms=0, total_s=len(flags) * frame
    )
    assert len(spans) == 1  # الفجوة 0.2s سُدَّت، والومضة 0.1s أُسقطت
    assert abs(spans[0].start - 0) < 1e-9 and abs(spans[0].end - 2.2) < 1e-9


def test_energy_vad_finds_speech_between_silences(tmp_path):
    wav = make_wav(tmp_path / "a.wav", [(1.0, 0), (2.0, 8000), (1.5, 0), (1.0, 8000), (1.0, 0)])
    spans = EnergyVAD(VADConfig(backend="energy", speech_pad_ms=0)).detect(str(wav))
    assert len(spans) == 2
    assert abs(spans[0].start - 1.0) < 0.1 and abs(spans[0].end - 3.0) < 0.1
    assert abs(spans[1].start - 4.5) < 0.1 and abs(spans[1].end - 5.5) < 0.1


def test_build_vad_selects_backend():
    assert isinstance(build_vad(VADConfig(backend="energy")), EnergyVAD)
