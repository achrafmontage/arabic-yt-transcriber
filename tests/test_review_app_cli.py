import json
import socket
import wave
from pathlib import Path

import pytest

from conftest import WORDS, make_review_workdir
from transcriber.cli import main
from transcriber.config import AppConfig, ReviewConfig
from transcriber.review import ReviewSession

GOOD = " ".join(WORDS)
FIXED = "ذهب احمد الى السوق صباحا"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_build_app_requires_gradio_message(tmp_path, monkeypatch):
    import sys

    from transcriber.errors import MissingDependencyError
    from transcriber.review.app import build_app

    wd = make_review_workdir(tmp_path, n=4, low={0})
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=0))
    monkeypatch.setitem(sys.modules, "gradio", None)  # يحاكي غياب المكتبة
    with pytest.raises(MissingDependencyError, match="gradio"):
        build_app(s)


def test_real_gradio_server_end_to_end(tmp_path):
    """يشغّل الخادم فعلاً ويضغط الأزرار عبر العميل؛ يلتقط أخطاء الربط التي لا يراها اختبار المنطق."""
    pytest.importorskip("gradio")
    gradio_client = pytest.importorskip("gradio_client")
    from transcriber.review.app import build_app

    wd = make_review_workdir(tmp_path, n=6, low={0, 1, 2})
    cfg = AppConfig()
    cfg.review.audit_rate = 0
    session = ReviewSession.open(wd, cfg.review)
    demo = build_app(session, cfg)
    port = _free_port()
    demo.launch(prevent_thread_lock=True, server_port=port, allowed_paths=[str(wd)], quiet=True)
    try:
        client = gradio_client.Client(f"http://127.0.0.1:{port}", verbose=False)
        progress, audio, words_html, raw, text, info = client.predict(api_name="/current")
        assert "مقطع 1 / 3" in progress and text == GOOD and 'dir="rtl"' in words_html
        with wave.open(audio, "rb") as w:  # الصوت وصل المتصفح فعلاً (allowed_paths يعمل)
            assert w.getnframes() > 0

        out = client.predict(api_name="/accept")  # قبول ← ينتقل للتالي
        assert "مقطع 2 / 3" in out[0]
        out = client.predict(FIXED, api_name="/save")  # حفظ تصحيح
        assert "مقطع 3 / 3" in out[0]
        out = client.predict(api_name="/skip")
        assert "معلّق 0" in out[0]  # لا مقاطع معلّقة بعد الآن

        st = json.loads((wd / "review_state.json").read_text(encoding="utf-8"))["segments"]
        assert [st[k]["status"] for k in ("0", "1", "2")] == ["accepted", "corrected", "skipped"]
        assert st["1"]["text_after"] == FIXED

        back = client.predict(api_name="/prev")
        assert "مقطع 2 / 3" in back[0] and back[4] == FIXED  # يعرض التصحيح المحفوظ
        msg = client.predict(api_name="/finish")
        assert "transcript_reviewed.json" in msg and (wd / "reviewed_outputs").is_dir()
    finally:
        demo.close()


# ---------- CLI ----------


def _workdir_with_reviews(tmp_path, name="wd", key="yt_abc"):
    wd = make_review_workdir(tmp_path, n=40, low=set(range(8)), name=name, source_key=key)
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=1.0))
    for p, idx in enumerate(s.queue):
        s.submit(p, FIXED if idx < 8 or idx in (20, 30) else GOOD, seconds=5)
    return wd


def test_cli_stats_calibrate_export_finalize(tmp_path, capsys):
    wd = _workdir_with_reviews(tmp_path)
    assert main(["review", "stats", str(wd)]) == 0
    out = capsys.readouterr().out
    assert '"estimated_wer"' in out and '"reviewed": 40' in out

    assert main(["review", "calibrate", str(wd), "--budget", "0.3"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["recommended"]["effort"] <= 0.3 and "config_overrides" in res["recommended"]

    ds = tmp_path / "ds"
    assert main(["review", "export", str(wd), "--out", str(ds), "--val-fraction", "0"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["segments"]["train"] == 40
    assert (ds / "train" / "metadata.jsonl").exists()

    assert main(["review", "finalize", str(wd), "--formats", "srt"]) == 0
    assert "reviewed_outputs" in capsys.readouterr().out
    assert any(Path(wd / "reviewed_outputs").glob("*.srt"))


def test_cli_export_excludes_golden(tmp_path, capsys):
    wd = _workdir_with_reviews(tmp_path, key="lecture_one_cafebabe")
    gold = tmp_path / "gold"
    (gold / "audio").mkdir(parents=True)
    (gold / "audio" / "lecture one.wav").write_bytes(b"x")
    (gold / "manifest.json").write_text(
        json.dumps(
            {"items": [{"id": "g1", "reference": "r.txt", "audio": "audio/lecture one.wav"}]}
        ),
        encoding="utf-8",
    )
    code = main(
        ["review", "export", str(wd), "--out", str(tmp_path / "ds"), "--exclude-golden", str(gold)]
    )
    manifest = json.loads(capsys.readouterr().out)
    assert code == 0 and manifest["excluded_sources"] == ["lecture_one_cafebabe"]
    assert manifest["segments"] == {} and "لا مقاطع" in " ".join(manifest["warnings"])


def test_cli_review_errors_are_readable(tmp_path, capsys):
    assert main(["review", "stats", str(tmp_path / "nope")]) == 1
    assert "transcript.json" in capsys.readouterr().err
