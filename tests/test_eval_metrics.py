import random

import pytest

from transcriber.evaluation import metrics as m
from transcriber.types import Segment, Transcript


def test_wer_basic_counts():
    c = m.word_counts("ذهب محمد الى السوق", "ذهب احمد الى سوق")
    assert (c.sub, c.dele, c.ins, c.hits) == (2, 0, 0, 2)
    assert c.rate == 0.5 and c.ref_len == 4
    d = m.word_counts("أ ب ج د", "أ د")
    assert d.dele == 2 and d.errors == 2
    i = m.word_counts("أ ب", "أ ب ج د")
    assert i.ins == 2 and i.rate == 1.0  # WER قد يتجاوز 100%


def test_normalization_prevents_phantom_errors():
    # الفرق إملائي فقط: ة/ه، أ/ا، ى/ي، تشكيل، ترقيم، أرقام هندية
    assert m.wer("إِنَّ الأعمالَ بالنيَّة، ٢٠٢٤.", "ان الاعمال بالنيه 2024") == 0.0
    assert m.cer("مدرسة", "مدرسه") == 0.0


def test_empty_edge_cases():
    assert m.wer("", "") == 0.0
    assert m.wer("", "كلمة") == 1.0  # لا قسمة على صفر
    assert m.wer("كلمة", "") == 1.0
    assert m.word_counts("", "").ref_len == 0


def test_cer_counts_characters():
    c = m.char_counts("كتاب", "كتب")
    assert c.errors == 1 and c.ref_len == 4 and c.rate == 0.25


def test_dp_fallback_matches_rapidfuzz_and_jiwer():
    rnd = random.Random(7)
    vocab = ["السلام", "عليكم", "بغيت", "نمشي", "قال", "النبي", "احنا", "رايحين"]
    for _ in range(300):
        ref = " ".join(rnd.choice(vocab) for _ in range(rnd.randint(1, 12)))
        hyp = " ".join(rnd.choice(vocab) for _ in range(rnd.randint(1, 12)))
        r, h = m.tokens(ref), m.tokens(hyp)
        fast = m.count_ops(m.opcodes(r, h))
        slow = m.count_ops(m._opcodes_dp(r, h))
        # المعدل (الأخطاء وطول المرجع) ثابت؛ أما تفصيل S/D/I فقد يختلف بين محاذاتين مثاليتين
        assert fast.errors == slow.errors and fast.ref_len == slow.ref_len == len(r)
    jiwer = pytest.importorskip("jiwer")
    o = jiwer.process_words("ذهب محمد الى السوق صباحا", "ذهب احمد السوق صباحا اليوم")
    mine = m.word_counts("ذهب محمد الى السوق صباحا", "ذهب احمد السوق صباحا اليوم")
    assert mine.errors == o.substitutions + o.deletions + o.insertions


def test_confusions_pairs():
    c = m.confusions("قال محمد شوية", "قال احمد شويه")
    assert c[("محمد", "احمد")] == 1
    assert sum(c.values()) == 1  # شوية/شويه متطابقتان بعد التطبيع


def _t(*segs):
    return Transcript(
        segments=[
            Segment(start=i, end=i + 1, text=t, needs_review=f) for i, (t, f) in enumerate(segs)
        ]
    )


def test_review_efficiency_perfect_flagging():
    ref = "كلمة سليمة هنا ثم كلمة خاطئة هناك"
    t = _t(("كلمة سليمة هنا", False), ("ثم كلمه خاطيه هناك", True))
    r = m.review_efficiency(ref, t)
    assert r["hyp_errors"] == 1 and r["errors_in_flagged"] == 1  # «خاطئة»→«خاطيه»
    assert r["error_recall"] == 1.0
    assert r["flagged_fraction"] == pytest.approx(4 / 7)
    assert r["lift"] == pytest.approx((1 / 4) / (1 / 7))


def test_review_efficiency_no_errors_and_nothing_flagged():
    r = m.review_efficiency("كلام صحيح", _t(("كلام صحيح", False)))
    assert r["error_recall"] is None and r["lift"] is None and r["flagged_fraction"] == 0.0


def test_bootstrap_ci_is_deterministic_and_brackets_estimate():
    items = [(1, 20), (3, 25), (0, 15), (5, 30), (2, 10)]
    lo, hi = m.bootstrap_ci(items, seed=1)
    assert (lo, hi) == m.bootstrap_ci(items, seed=1)
    point = sum(e for e, _ in items) / sum(r for _, r in items)
    assert lo <= point <= hi
    assert m.bootstrap_ci([]) == (0.0, 0.0)


def test_paired_delta_detects_real_and_noise_differences():
    base = [(5, 50)] * 12
    better = [(2, 50)] * 12
    delta, lo, hi = m.paired_delta_ci(base, better)
    assert delta == pytest.approx(-0.06) and hi < 0  # تحسّن مميّز
    noisy_base = [(5, 50), (1, 50), (6, 50), (2, 50)]
    noisy_other = [(4, 50), (2, 50), (6, 50), (3, 50)]
    _, lo2, hi2 = m.paired_delta_ci(noisy_base, noisy_other)
    assert lo2 <= 0 <= hi2  # فرق صغير على 4 ملفات = ضجيج
    with pytest.raises(ValueError):
        m.paired_delta_ci([(1, 2)], [])
