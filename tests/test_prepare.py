import json

from conftest import make_wav, needs_ffmpeg
from transcriber.audio.prepare import prepare_audio
from transcriber.audio.wavio import wav_info
from transcriber.cli import main
from transcriber.config import load_config


@needs_ffmpeg
def test_prepare_audio_end_to_end_with_local_file(tmp_path):
    src = make_wav(
        tmp_path / "in.wav", [(1.0, 0), (3.0, 8000), (3.0, 0), (2.0, 8000), (1.0, 0)], rate=22050
    )
    cfg = load_config(overrides={"vad": {"backend": "energy"}})
    work = tmp_path / "work"
    p = prepare_audio(str(src), cfg, work)

    assert abs(p.duration - 10.0) < 0.1
    assert len(p.chunks) == 2  # الفجوة 3s أكبر من merge_gap
    for ac in p.chunks:
        assert ac.path.exists()
        rate, ch, dur = wav_info(ac.path)
        assert (rate, ch) == (16000, 1)
        assert abs(dur - ac.chunk.duration) < 0.05
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["chunks"]) == 2


@needs_ffmpeg
def test_cli_prepare(tmp_path, capsys):
    src = make_wav(tmp_path / "in.wav", [(0.5, 0), (2.0, 8000), (0.5, 0)])
    code = main(["prepare", str(src), "--workdir", str(tmp_path / "w"), "--vad", "energy"])
    assert code == 0
    assert "المقاطع" in capsys.readouterr().out


def test_cli_reports_errors(tmp_path, capsys):
    assert main(["prepare", "nonexistent-thing", "--workdir", str(tmp_path)]) == 1
    assert "error:" in capsys.readouterr().err
