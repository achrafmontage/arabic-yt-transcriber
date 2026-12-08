import pytest

from conftest import WORDS, make_review_workdir
from transcriber.config import PostprocessConfig, ReviewConfig
from transcriber.postprocess.confidence import confidence_rule, flag_low_confidence
from transcriber.review import ReviewSession, aggregate_stats, calibrate, session_stats
from transcriber.review.calibrate import collect, evaluate

GOOD = " ".join(WORDS)
ONE_ERR = "ذهب احمد الى السوق صباحا"  # خطأ كلمة واحدة من 5


def test_estimated_wer_uses_audit_weights_exactly(tmp_path):
    # 10 مقاطع: معلَّم 2 (0,1)، غير معلَّم 8، audit_rate .25 → k=2، وزن كل مدقَّق 8/2=4
    wd = make_review_workdir(tmp_path, n=10, low={0, 1})
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=0.25, seed=0))
    audit = [i for i in s.queue if s.segs[i].origin == "audit"]
    assert len(audit) == 2 and all(s.segs[i].weight == 4 for i in audit)
    pos = {idx: p for p, idx in enumerate(s.queue)}
    s.submit(pos[0], ONE_ERR)  # معلَّم: خطأ 1
    s.submit(pos[1], GOOD)  # معلَّم: صحيح
    s.submit(pos[audit[0]], ONE_ERR)  # تدقيق: خطأ 1 (يمثّل 4 مقاطع)
    s.submit(pos[audit[1]], GOOD)
    st = session_stats(s)
    # أخطاء موزونة = 1 + 4 = 5 ؛ كلمات موزونة = 5+5 + 4*5+4*5 = 50 ← 10%
    assert st["estimated_wer"] == pytest.approx(0.10)
    assert st["flagged_wer"] == pytest.approx(1 / 10)  # مقطعان معلَّمان: خطأ من 10 كلمات
    assert st["unflagged_wer"] == pytest.approx(4 / 40)
    assert st["corrected_fraction"] == pytest.approx(0.5) and st["reliable"] is False


def test_naive_wer_over_flagged_only_would_be_biased(tmp_path):
    """يوضّح لماذا العيّنة ضرورية: المعلَّم وحده يبالغ في WER."""
    wd = make_review_workdir(tmp_path, n=10, low={0, 1})
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=0.5))
    for p, idx in enumerate(s.queue):
        s.submit(p, ONE_ERR if idx in (0, 1) else GOOD)  # كل الأخطاء في المعلَّم، غير المعلَّم نظيف
    st = session_stats(s)
    assert st["flagged_wer"] == pytest.approx(0.2) and st["unflagged_wer"] == 0
    assert st["estimated_wer"] == pytest.approx(2 / 50)  # 4% لا 20%


def test_stats_empty_session_and_seconds(tmp_path):
    s = ReviewSession.open(make_review_workdir(tmp_path, n=4, low={0}), ReviewConfig(audit_rate=0))
    assert session_stats(s)["estimated_wer"] is None
    s.submit(0, GOOD, seconds=6)
    st = session_stats(s)
    assert st["seconds_per_segment"] == 6 and st["estimated_wer"] == 0


def test_aggregate_sums_errors_not_rates(tmp_path):
    a = ReviewSession.open(
        make_review_workdir(tmp_path, n=4, low={0, 1}, name="a"), ReviewConfig(audit_rate=0)
    )
    b = ReviewSession.open(
        make_review_workdir(tmp_path, n=4, low={0}, name="b"), ReviewConfig(audit_rate=0)
    )
    a.submit(0, ONE_ERR)
    a.submit(1, ONE_ERR)  # 2 أخطاء / 10 كلمات
    b.submit(0, GOOD)  # 0 / 5
    agg = aggregate_stats([a, b])
    assert agg["estimated_wer"] == pytest.approx(2 / 15)  # لا متوسط (0.2+0)/2
    assert agg["sessions"] == 2 and agg["reviewed"] == 3


def test_calibration_rule_matches_pipeline_flags_exactly(tmp_path):
    """القاعدة في المعايِر هي نفسها التي يطبّقها الأنبوب (لا انجراف بينهما)."""
    wd = make_review_workdir(tmp_path, n=15, low={1, 4, 5, 9})
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=1.0))
    cfg = PostprocessConfig()
    for seg in s.transcript.segments:
        via_rule = bool(
            confidence_rule(
                seg,
                seg_thr=cfg.low_confidence_threshold,
                word_thr=cfg.low_confidence_word_threshold,
                min_words=cfg.low_confidence_min_words,
                fraction=cfg.low_confidence_word_fraction,
            )
        )
        assert via_rule == seg.needs_review == flag_low_confidence(seg, cfg).needs_review


def _calibration_session(tmp_path):
    """60 مقطعاً: 12 منخفضة الثقة وفيها خطأ، و4 خطأ «خفي» بثقة عالية لا تكشفه أي عتبة."""
    low = set(range(12))
    hidden = {20, 30, 40, 50}
    wd = make_review_workdir(tmp_path, n=60, low=low)
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=1.0))  # مراجعة الكل ← أوزان 1
    for p, idx in enumerate(s.queue):
        s.submit(p, ONE_ERR if idx in low | hidden else GOOD)
    return s


def test_calibration_finds_best_rule_within_budget_and_reports_cv(tmp_path):
    s = _calibration_session(tmp_path)
    res = calibrate([s], PostprocessConfig(), budget=0.3)
    cur = res["current"]
    assert cur["effort"] == pytest.approx(12 / 60) and cur["error_recall"] == pytest.approx(12 / 16)
    rec = res["recommended"]
    assert rec["effort"] <= 0.3
    assert rec["error_recall"] == pytest.approx(
        0.75
    )  # الأخطاء الخفية الأربعة لا يلتقطها أي سقف ثقة ≤ ميزانية
    assert rec["lift"] == pytest.approx(rec["error_recall"] / rec["effort"])
    assert set(rec["config_overrides"]["postprocess"]) == {
        "low_confidence_threshold",
        "low_confidence_word_threshold",
        "low_confidence_min_words",
        "low_confidence_word_fraction",
    }
    assert rec["heldout_error_recall"] is not None
    assert res["review_everything"]["effort"] == 1.0
    assert res["warnings"] == []  # 60 مقطعاً و16 خطأً و48 مدقَّقاً: بيانات كافية


def test_calibration_larger_budget_catches_hidden_errors_at_higher_cost(tmp_path):
    s = _calibration_session(tmp_path)
    res = calibrate([s], PostprocessConfig(), budget=1.0)
    assert res["recommended"]["error_recall"] == pytest.approx(1.0)
    assert res["recommended"]["effort"] > 0.5  # الثمن: مراجعة معظم النص


def test_calibration_warns_on_small_data_and_missing_audit(tmp_path):
    s = ReviewSession.open(
        make_review_workdir(tmp_path, n=6, low={0, 1}), ReviewConfig(audit_rate=0)
    )
    s.submit(0, ONE_ERR)
    s.submit(1, GOOD)
    res = calibrate([s], PostprocessConfig(), budget=0.5)
    joined = " ".join(res["warnings"])
    assert "بيانات قليلة" in joined and "التدقيق" in joined


def test_calibration_other_flags_stay_flagged(tmp_path):
    wd = make_review_workdir(tmp_path, n=6, low={0})
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=1.0))
    s.transcript.segments[3].meta["flags"] = ["known_hallucination"]
    for p, idx in enumerate(s.queue):
        s.submit(p, ONE_ERR if idx == 3 else GOOD)
    recs = collect([s])
    # قاعدة تعطّل الثقة كلياً: يبقى المقطع 3 معلَّماً بسبب الهلوسة
    off = (0.0, 0.0, 99, 1.01)
    m = evaluate(recs, off)
    assert m["error_recall"] == 1.0 and m["effort"] == pytest.approx(1 / 6)


def test_calibration_without_errors_returns_no_recommendation(tmp_path):
    s = ReviewSession.open(
        make_review_workdir(tmp_path, n=6, low={0}), ReviewConfig(audit_rate=1.0)
    )
    for p, _ in enumerate(s.queue):
        s.submit(p, GOOD)
    res = calibrate([s], PostprocessConfig())
    assert res["recommended"] is None and any("لا قاعدة" in w for w in res["warnings"])
