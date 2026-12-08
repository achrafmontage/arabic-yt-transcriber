from transcriber.config import WritingPolicyConfig
from transcriber.postprocess.normalize import (
    apply_writing_policy,
    fix_punctuation,
    is_filler,
    normalize_for_eval,
    strip_diacritics,
)
from transcriber.types import Segment, Word


def seg(text, words=None, conf=0.9):
    return Segment(start=0, end=5, text=text, words=words or [], confidence=conf)


def test_strip_diacritics_and_tatweel():
    assert strip_diacritics("السَّلَامُ عَلَيْكُمْ") == "السلام عليكم"
    assert strip_diacritics("كـــتاب") == "كتاب"


def test_normalize_for_eval_unifies_orthography():
    a = normalize_for_eval("إِبْنُ تَيْمِيَّةَ، رحمه الله!")
    b = normalize_for_eval("ابن تيميه رحمه الله")
    assert a == b == "ابن تيميه رحمه الله"
    assert normalize_for_eval("سنة ٢٠٢٤ ى") == "سنه 2024 ي"
    assert normalize_for_eval("Hello   WORLD") == "hello world"


def test_filler_detection_is_conservative():
    for f in ["امم", "اممم", "ممم", "ااا", "آآ", "همم"]:
        assert is_filler(f), f
    for w in ["اه", "يعني", "ام", "ال", "ما", "مما", "هم"]:
        assert not is_filler(w), w


def test_fix_punctuation():
    assert fix_punctuation("هل ذهبت ?") == "هل ذهبت؟"
    assert fix_punctuation("أولا,ثانيا") == "أولا، ثانيا"
    assert fix_punctuation("الساعة 3,5 تقريبا") == "الساعة 3,5 تقريبا"
    assert fix_punctuation("كلام   كثير  .") == "كلام كثير."


def test_policy_digits_and_diacritics():
    p = WritingPolicyConfig(digits="western", diacritics=False)
    assert apply_writing_policy(seg("في عام ٢٠٢٤ قَالَ"), p).text == "في عام 2024 قال"
    p2 = WritingPolicyConfig(digits="arabic_indic", diacritics=True)
    assert apply_writing_policy(seg("عام 2024 قَالَ"), p2).text == "عام ٢٠٢٤ قَالَ"


def test_verbatim_keeps_fillers_and_repeats():
    p = WritingPolicyConfig(mode="verbatim", keep_fillers=True)
    assert apply_writing_policy(seg("امم هو هو هو ذهب"), p).text == "امم هو هو هو ذهب"


def test_keep_fillers_false_removes_only_hesitations():
    p = WritingPolicyConfig(mode="verbatim", keep_fillers=False)
    assert apply_writing_policy(seg("امم هو هو ذهب ااا"), p).text == "هو هو ذهب"


def test_clean_mode_collapses_stutters_but_not_meaningful_pairs():
    p = WritingPolicyConfig(mode="clean")
    assert apply_writing_policy(seg("هو هو هو ذهب"), p).text == "هو ذهب"
    assert apply_writing_policy(seg("في في البيت"), p).text == "في البيت"  # كلمة قصيرة مكررة
    assert apply_writing_policy(seg("جميل جميل جدا"), p).text == "جميل جميل جدا"  # توكيد: يبقى


def test_filler_punctuation_is_carried_to_previous_word():
    p = WritingPolicyConfig(keep_fillers=False)
    assert apply_writing_policy(seg("ذهبت امم."), p).text == "ذهبت."


def test_word_alignment_preserved_when_tokens_dropped():
    words = [
        Word(start=0, end=1, text="امم"),
        Word(start=1, end=2, text="ذهبَ"),
        Word(start=2, end=3, text="محمد"),
    ]
    p = WritingPolicyConfig(keep_fillers=False)
    out = apply_writing_policy(seg("امم ذهبَ محمد", words), p)
    assert out.text == "ذهب محمد"
    assert [w.text for w in out.words] == ["ذهب", "محمد"]
    assert [w.start for w in out.words] == [1, 2]
    assert out.meta["words_aligned"] is True


def test_latin_arabize_uses_map_only():
    p = WritingPolicyConfig(latin_words="arabize")
    out = apply_writing_policy(seg("شاهدته على YouTube و Python"), p, {"youtube": "يوتيوب"})
    assert out.text == "شاهدته على يوتيوب و Python"
    keep = apply_writing_policy(seg("على YouTube"), WritingPolicyConfig(), {"youtube": "يوتيوب"})
    assert keep.text == "على YouTube"
