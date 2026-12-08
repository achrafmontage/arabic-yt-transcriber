import json

import pytest

from conftest import WORDS, make_review_workdir
from transcriber.config import ReviewConfig
from transcriber.review import ReviewError, ReviewSession, build_queue
from transcriber.review.session import STATE_FILE
from transcriber.types import Transcript


def _t(wd):
    return Transcript.from_json((wd / "transcript.json").read_text(encoding="utf-8"))


def test_queue_contains_all_flagged_plus_weighted_audit_sample(tmp_path):
    wd = make_review_workdir(tmp_path, n=20, low={0, 1, 2})
    t = _t(wd)
    queue, info, n_unflagged = build_queue(t, audit_rate=0.25, seed=0)
    flagged = {i for i, (o, _) in info.items() if o == "flagged"}
    audit = {i for i, (o, _) in info.items() if o == "audit"}
    assert flagged == {0, 1, 2} and n_unflagged == 17
    assert len(audit) == round(0.25 * 17) == 4 and not (audit & flagged)
    assert all(w == pytest.approx(17 / 4) for i, (o, w) in info.items() if o == "audit")
    # الأوزان تعيد بناء السكان: المعلَّم 3 + التدقيق ممثِّلاً لـ17 غير معلَّم
    assert sum(w for _, w in info.values()) == pytest.approx(20)
    assert queue == sorted(queue)


def test_queue_is_deterministic_by_seed_and_rate_zero_means_no_audit(tmp_path):
    t = _t(make_review_workdir(tmp_path, n=30, low={0}))
    a = build_queue(t, 0.2, seed=1)[0]
    assert a == build_queue(t, 0.2, seed=1)[0] and a != build_queue(t, 0.2, seed=2)[0]
    q, info, _ = build_queue(t, 0.0, seed=0)
    assert q == [0] and info[0][0] == "flagged"


def test_risk_order_puts_flagged_first_lowest_confidence_first(tmp_path):
    t = _t(make_review_workdir(tmp_path, n=10, low={4, 7}))
    t.segments[7].confidence = 0.2
    q, info, _ = build_queue(t, 0.5, seed=0, order="risk")
    assert q[:2] == [7, 4] and all(info[i][0] == "audit" for i in q[2:])


def test_empty_segments_never_queued(tmp_path):
    t = _t(make_review_workdir(tmp_path, n=6, low={1}))
    t.segments[1].text = "  "
    t.segments[2].text = ""
    q, _, _ = build_queue(t, 1.0, seed=0)
    assert 1 not in q and 2 not in q


def test_open_creates_state_and_resumes(tmp_path):
    wd = make_review_workdir(tmp_path, n=12, low={0, 1})
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=0.0), reviewer="سارة")
    assert (wd / STATE_FILE).exists() and s.total == 2 and s.reviewer == "سارة"
    s.submit(0, "ذهب احمد الى السوق صباحا", seconds=12.5)
    again = ReviewSession.open(
        wd, ReviewConfig(audit_rate=0.9)
    )  # الإعداد الجديد لا يغيّر طابوراً قائماً
    assert again.total == 2 and again.counts()["corrected"] == 1
    assert again.next_pending() == 1
    assert not list(wd.glob("*.tmp"))  # الحفظ الذرّي لا يترك ملفات مؤقتة


def test_stale_state_is_refused_not_merged(tmp_path):
    wd = make_review_workdir(tmp_path, n=6, low={0, 1})
    ReviewSession.open(wd, ReviewConfig(audit_rate=0.0))
    t = _t(wd)
    t.segments[0].text = "نص جديد تماما هنا اليوم"  # أُعيد توليد النص
    (wd / "transcript.json").write_text(t.to_json(), encoding="utf-8")
    with pytest.raises(ReviewError, match="لا يطابق"):
        ReviewSession.open(wd)


def test_missing_inputs_give_clear_errors(tmp_path):
    with pytest.raises(ReviewError, match="transcript.json"):
        ReviewSession.open(tmp_path)
    wd = make_review_workdir(tmp_path, n=3, low={0})
    (wd / "audio_16k.wav").unlink()
    with pytest.raises(ReviewError, match="audio_16k"):
        ReviewSession.open(wd)


def test_submit_accept_vs_correct_and_error_counts(tmp_path):
    s = ReviewSession.open(
        make_review_workdir(tmp_path, n=8, low={0, 1, 2}), ReviewConfig(audit_rate=0)
    )
    ok = s.submit(0, " ".join(WORDS))
    assert ok.status == "accepted" and ok.errors == 0 and ok.ref_words == 5
    bad = s.submit(1, "ذهب احمد الى سوق صباحا")  # كلمتان خاطئتان
    assert bad.status == "corrected" and bad.errors == 2
    # فرق ترقيم/تشكيل فقط: يُحتسب تصحيحاً للنص لكن بلا أخطاء كلمات (لا يضلّل القياس)
    punct = s.submit(2, " ".join(WORDS) + ".")
    assert punct.status == "corrected" and punct.errors == 0
    with pytest.raises(ReviewError, match="فارغ"):
        s.submit(2, "   ")


def test_seconds_accumulate_skip_and_reopen(tmp_path):
    s = ReviewSession.open(
        make_review_workdir(tmp_path, n=6, low={0, 1}), ReviewConfig(audit_rate=0)
    )
    s.submit(0, " ".join(WORDS), seconds=4.0)
    s.submit(0, " ".join(WORDS), seconds=-9)  # سالب يُهمل
    assert s.segs[0].seconds == 4.0
    s.skip(1, seconds=2)
    assert s.counts() == {"pending": 0, "accepted": 1, "corrected": 0, "skipped": 1}
    s.reopen(1)
    assert s.segs[1].status == "pending" and s.next_pending() == 1


def test_next_pending_wraps_and_ends(tmp_path):
    s = ReviewSession.open(
        make_review_workdir(tmp_path, n=6, low={0, 1, 2}), ReviewConfig(audit_rate=0)
    )
    s.submit(1, " ".join(WORDS))
    assert s.next_pending(after=1) == 2 and s.next_pending(after=2) == 0
    for p in (0, 2):
        s.submit(p, " ".join(WORDS))
    assert s.next_pending() is None


def test_view_words_confidence_and_audio_slice(tmp_path):
    import wave

    wd = make_review_workdir(tmp_path, n=6, low={2, 3})
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=0, context_pad_s=0.5))
    v = s.view(0)
    assert v.index == 2 and [w for w, _ in v.words] == WORDS
    assert [c for _, c in v.words][1:3] == [0.3, 0.3] and "low_conf_words" in v.flags
    with wave.open(str(v.audio), "rb") as w:
        assert w.getnframes() / w.getframerate() == pytest.approx(2.5 + 1.0, abs=0.01)
    assert s.view(0).audio == v.audio  # من الكاش
    s.submit(0, "ذهب احمد الى السوق صباحا")
    assert all(c is None for _, c in s.view(0).words)  # بعد التصحيح لا ثقة للكلمات الجديدة
    with pytest.raises(ReviewError):
        s.view(99)


def test_apply_updates_text_words_and_flags_only_for_reviewed(tmp_path):
    wd = make_review_workdir(tmp_path, n=6, low={0, 1, 2})
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=0), reviewer="ليلى")
    s.submit(0, "ذهب احمد الى السوق صباحا")  # نفس عدد الكلمات: تُحدَّث نصوص words
    s.submit(1, " ".join(WORDS))
    out = s.apply()
    a, b, c = out.segments[0], out.segments[1], out.segments[2]
    assert (
        a.text == "ذهب احمد الى السوق صباحا"
        and a.words[1].text == "احمد"
        and a.words[1].start == 0.4
    )
    assert (
        not a.needs_review
        and a.meta["review_status"] == "corrected"
        and a.meta["reviewer"] == "ليلى"
    )
    assert not b.needs_review and b.meta["review_status"] == "accepted"
    assert c.needs_review and "reviewed" not in c.meta  # لم تُراجَع: تبقى معلَّمة
    assert out.metadata["review"]["corrected"] == 1
    # لا يمسّ الأصل
    assert _t(wd).segments[0].text == " ".join(WORDS)
    path = s.save_reviewed()
    assert json.loads(path.read_text(encoding="utf-8"))["segments"][0]["text"] == a.text


def test_apply_with_different_token_count_marks_words_unaligned(tmp_path):
    s = ReviewSession.open(make_review_workdir(tmp_path, n=4, low={0}), ReviewConfig(audit_rate=0))
    s.submit(0, "ذهب محمد الى السوق صباحا اليوم")
    seg = s.apply().segments[0]
    assert seg.meta["words_aligned"] is False and len(seg.words) == 5  # الأزمنة سليمة
