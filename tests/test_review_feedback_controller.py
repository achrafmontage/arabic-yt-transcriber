import json
import wave

import pytest

from conftest import WORDS, make_review_workdir
from transcriber.config import ExportConfig, ReviewConfig
from transcriber.review import (
    ReviewController,
    ReviewSession,
    export_training_set,
    golden_exclusions,
)
from transcriber.review.controller import render_words_html
from transcriber.review.feedback import is_excluded, split_of

GOOD = " ".join(WORDS)
FIXED = "ذهب احمد الى السوق صباحا"


def _reviewed(tmp_path, name="wd", key="yt_abc", n=8, low=(0, 1, 2), policy="verbatim", fix=(0,)):
    wd = make_review_workdir(tmp_path, n=n, low=set(low), name=name, source_key=key, policy=policy)
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=0))
    for p, idx in enumerate(s.queue):
        s.submit(p, FIXED if idx in fix else GOOD)
    return wd


def _lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_export_pairs_audio_and_text_with_metadata(tmp_path):
    wd = _reviewed(tmp_path)
    out = tmp_path / "ds"
    m = export_training_set([wd], out, val_fraction=0.0)
    rows = _lines(out / "train" / "metadata.jsonl")
    assert m["segments"] == {"train": 3} and not (out / "validation").exists()
    by_start = {r["start"]: r for r in rows}
    fixed = by_start[0.0]
    assert (
        fixed["transcription"] == FIXED
        and fixed["asr_text"] == GOOD
        and fixed["status"] == "corrected"
    )
    assert fixed["wer_before"] == pytest.approx(0.2) and fixed["policy"] == "verbatim"
    assert by_start[3.0]["status"] == "accepted" and by_start[3.0]["wer_before"] == 0
    with wave.open(str(out / "train" / fixed["file_name"]), "rb") as w:
        assert w.getnframes() / w.getframerate() == pytest.approx(2.5, abs=0.01)
    assert m["by_status"] == {"corrected": 1, "accepted": 2} and m["hours"]["train"] > 0


def test_export_can_keep_only_corrections(tmp_path):
    wd = _reviewed(tmp_path)
    m = export_training_set([wd], tmp_path / "ds", val_fraction=0.0, include_accepted=False)
    assert m["segments"] == {"train": 1} and m["skipped"]["accepted_excluded"] == 2


def test_export_skips_unreviewed_short_and_long_and_empty(tmp_path):
    from transcriber.types import Transcript

    wd = make_review_workdir(tmp_path, n=6, low={0, 1, 2, 3})
    tp = wd / "transcript.json"
    t = Transcript.from_json(tp.read_text(encoding="utf-8"))
    t.segments[2].end = t.segments[2].start + 0.4  # قصير جداً
    t.segments[3].end = t.segments[3].start + 40  # أطول من حد Whisper
    tp.write_text(t.to_json(), encoding="utf-8")  # قبل فتح الجلسة (البصمة تمنع التعديل بعدها)
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=0))
    s.submit(0, GOOD)
    s.skip(1)
    s.submit(2, GOOD)
    s.submit(3, GOOD)
    m = export_training_set([wd], tmp_path / "ds", val_fraction=0.0)
    assert m["segments"] == {"train": 1}
    assert m["skipped"]["not_reviewed"] == 1 and m["skipped"]["duration"] == 2


def test_split_is_by_video_not_by_segment_and_stable(tmp_path):
    keys = [f"yt_{i:03d}" for i in range(40)]
    splits = {k: split_of(k, 0.25) for k in keys}
    assert splits == {k: split_of(k, 0.25) for k in keys}  # ثابت
    assert 4 <= list(splits.values()).count("validation") <= 18  # ≈ 25%
    wd = _reviewed(tmp_path, key=next(k for k in keys if splits[k] == "validation"))
    out = tmp_path / "ds"
    m = export_training_set([wd], out, val_fraction=0.25)
    assert set(m["segments"]) == {"validation"}  # كل مقاطع الفيديو في جانب واحد: لا تسرّب


def test_golden_videos_are_excluded_and_reported(tmp_path):
    wd = _reviewed(tmp_path, key="lecture_one_deadbeef")
    ok = _reviewed(tmp_path, name="wd2", key="yt_other")
    m = export_training_set(
        [wd, ok], tmp_path / "ds", val_fraction=0.0, exclude_stems={"lecture_one"}
    )
    assert m["excluded_sources"] == ["lecture_one_deadbeef"] and m["segments"] == {"train": 3}
    assert is_excluded("yt_x", {"yt_x"}, set()) and not is_excluded("yt_y", {"yt_x"}, {"abc"})
    assert is_excluded("abc_12345678", set(), {"abc"}) and not is_excluded("abcd_1", set(), {"abc"})


def test_golden_exclusions_from_manifest(tmp_path):
    root = tmp_path / "gold"
    (root / "audio").mkdir(parents=True)
    (root / "audio" / "lecture one.wav").write_bytes(b"x")
    (root / "manifest.json").write_text(
        json.dumps({"items": [
            {"id": "g1", "reference": "r.txt", "audio": "audio/lecture one.wav"},
            {"id": "g2", "reference": "r2.txt", "source": "https://youtu.be/dQw4w9WgXcQ"},
        ]}),
        encoding="utf-8",
    )  # fmt: skip
    keys, stems = golden_exclusions(root)
    assert {"g1", "g2", "yt_dQw4w9WgXcQ"} <= keys and stems == {"lecture_one"}


def test_export_warns_on_mixed_policies_and_no_validation(tmp_path):
    a = _reviewed(tmp_path, name="a", key="yt_a", policy="verbatim")
    b = _reviewed(tmp_path, name="b", key="yt_b", policy="clean")
    m = export_training_set([a, b], tmp_path / "ds", val_fraction=0.0)
    text = " ".join(m["warnings"])
    assert "سياسات كتابة مختلطة" in text and "تحقق" in text


def test_export_deduplicates_same_segment_across_workdirs(tmp_path):
    a = _reviewed(tmp_path, name="a", key="yt_same")
    b = _reviewed(tmp_path, name="b", key="yt_same")
    m = export_training_set([a, b], tmp_path / "ds", val_fraction=0.0)
    assert m["segments"] == {"train": 3} and m["skipped"]["duplicate"] == 3


def test_export_with_nothing_reviewed_warns(tmp_path):
    wd = make_review_workdir(tmp_path, n=4, low={0})
    ReviewSession.open(wd, ReviewConfig(audit_rate=0))
    m = export_training_set([wd], tmp_path / "ds")
    assert m["segments"] == {} and "لا مقاطع مؤهَّلة" in " ".join(m["warnings"])


# ---------- المتحكم ----------


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _ctrl(tmp_path, n=6, low=(0, 1, 2), **kw):
    wd = make_review_workdir(tmp_path, n=n, low=set(low))
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=0))
    clock = Clock()
    return (
        ReviewController(s, ExportConfig(formats=["srt", "txt"]), clock=clock, **kw),
        s,
        clock,
        wd,
    )


def test_controller_flow_accept_save_skip_and_done(tmp_path):
    c, s, clock, _ = _ctrl(tmp_path)
    f = c.current()
    assert "مقطع 1 / 3" in f.progress and f.text == GOOD and "المحرّر" not in f.info
    clock.t = 7.0
    f = c.accept()  # يتقدّم للتالي
    assert (
        s.segs[0].status == "accepted" and s.segs[0].seconds == 7.0 and "مقطع 2 / 3" in f.progress
    )
    clock.t = 10.0
    f = c.save(FIXED)
    assert s.segs[1].status == "corrected" and s.segs[1].seconds == 3.0
    f = c.skip()
    assert f.done and c.finished_all and s.segs[2].status == "skipped"


def test_controller_caps_idle_time_and_navigates(tmp_path):
    c, s, clock, _ = _ctrl(tmp_path)
    clock.t = 99999  # المراجع ترك الجهاز
    c.accept()
    assert s.segs[0].seconds == 300.0
    c.go(-5)
    assert c.pos == 0
    c.go(+99)
    assert c.pos == 2
    assert c.current().info.count("الحالة") == 1


def test_controller_resumes_at_first_pending(tmp_path):
    c, s, _, wd = _ctrl(tmp_path)
    c.accept()
    c.accept()
    again = ReviewController(ReviewSession.open(wd, ReviewConfig(audit_rate=0)), ExportConfig())
    assert again.pos == 2


def test_controller_finish_exports_reviewed_outputs(tmp_path):
    c, s, _, wd = _ctrl(tmp_path)
    for _ in range(3):
        c.save(FIXED)
    msg = c.finish()
    assert (wd / "transcript_reviewed.json").exists() and "reviewed_outputs" in msg
    srt = next((wd / "reviewed_outputs").glob("*.srt")).read_text(encoding="utf-8")
    assert "احمد" in srt


def test_controller_with_empty_queue(tmp_path):
    wd = make_review_workdir(tmp_path, n=4, low=())
    c = ReviewController(ReviewSession.open(wd, ReviewConfig(audit_rate=0)))
    f = c.current()
    assert f.done and f.audio is None and "لا مقاطع" in f.progress


def test_render_words_html_colors_and_escapes():
    h = render_words_html([("منخفضة", 0.2), ("متوسطة", 0.5), ("جيدة", 0.9), ("<b>x</b>", None)])
    assert h.count("#ffb3b3") == 1 and h.count("#ffe0b3") == 1 and 'dir="rtl"' in h
    assert "&lt;b&gt;" in h and "<b>x" not in h  # لا حقن HTML من نص الـ ASR
    assert 'title="ثقة 0.20"' in h
