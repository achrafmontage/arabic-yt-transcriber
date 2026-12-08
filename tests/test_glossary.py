from transcriber.ingest.metadata import Chapter, VideoMetadata
from transcriber.postprocess.glossary import Glossary, apply_glossary
from transcriber.postprocess.textdist import levenshtein, similarity
from transcriber.types import Segment, Word


def seg(text, conf=0.9, words=None):
    return Segment(start=0, end=5, text=text, confidence=conf, words=words or [])


def test_distance_helpers():
    assert levenshtein("كتاب", "كتاب") == 0
    assert levenshtein("كتاب", "كتب") == 1
    assert similarity("", "") == 1.0
    assert 0 < similarity("البخاري", "البخاره") < 1


def test_from_metadata_extracts_names_not_stopwords():
    meta = VideoMetadata(
        title="شرح كتاب التوحيد للإمام محمد بن عبد الوهاب",
        chapters=[Chapter(start=0, end=1, title="مقدمة الشيخ")],
        tags=["العقيدة"],
    )
    g = Glossary.from_metadata(meta)
    assert "التوحيد" in g.terms and "العقيدة" in g.terms and "الوهاب" in g.terms
    assert "شرح" not in g.terms and "كتاب" not in g.terms


def test_exact_orthographic_variant_is_corrected_without_review():
    g = Glossary(terms=["ابن تيمية"])
    out = apply_glossary(seg("قال ابن تيميه في ذلك", conf=0.99), g)
    assert out.text == "قال ابن تيمية في ذلك"
    assert out.meta["corrections"][0]["kind"] == "glossary_exact"
    assert out.needs_review is False


def test_clitic_prefix_preserved():
    g = Glossary(terms=["البخاري"])
    out = apply_glossary(seg("رواه والبخاره ومسلم", conf=0.5), g)
    assert out.text == "رواه والبخاري ومسلم"
    assert out.meta["corrections"][0]["kind"] == "glossary_fuzzy"
    assert out.needs_review is True


def test_fuzzy_requires_low_confidence():
    g = Glossary(terms=["البخاري"])
    assert apply_glossary(seg("رواه البخاره", conf=0.95), g).text == "رواه البخاره"
    assert apply_glossary(seg("رواه البخاره", conf=0.4), g).text == "رواه البخاري"


def test_affix_variants_are_not_treated_as_errors():
    g = Glossary(terms=["الحديث"])
    assert apply_glossary(seg("الأحاديث الحديثة", conf=0.3), g).text == "الأحاديث الحديثة"


def test_unrelated_words_untouched_and_same_object_returned():
    g = Glossary(terms=["ابن تيمية"])
    s = seg("كلام عادي تماما", conf=0.2)
    assert apply_glossary(s, g) is s


def test_multiword_term_keeps_punctuation_and_words():
    g = Glossary(terms=["الأربعين النووية"])
    words = [
        Word(start=0, end=1, text="شرح"),
        Word(start=1, end=2, text="الاربعين", confidence=0.5),
        Word(start=2, end=3, text="النوويه،", confidence=0.5),
    ]
    out = apply_glossary(seg("شرح الاربعين النوويه،", words=words), g)
    assert out.text == "شرح الأربعين النووية،"
    assert [w.text for w in out.words] == ["شرح", "الأربعين", "النووية،"]
    assert out.words[1].start == 1


def test_user_replacements_always_apply_even_changing_token_count():
    g = Glossary(replacements={"اب ن تيميه": "ابن تيمية"})
    words = [
        Word(start=i, end=i + 1, text=t, confidence=0.9)
        for i, t in enumerate(["قال", "اب", "ن", "تيميه"])
    ]
    out = apply_glossary(seg("قال اب ن تيميه", words=words), g)
    assert out.text == "قال ابن تيمية"
    assert out.meta["words_aligned"] is False
    assert out.words[1].start == 1 and out.words[1].end == 4  # كلمة مدموجة بأزمنة صحيحة


def test_yaml_roundtrip(tmp_path):
    f = tmp_path / "g.yaml"
    f.write_text(
        'terms: ["الشاطبي"]\nreplacements:\n  "خطأ": "صواب"\nlatin_map:\n  Zoom: زوم\n',
        encoding="utf-8",
    )
    g = Glossary.from_yaml(f)
    assert (
        g.terms == ["الشاطبي"]
        and g.replacements == {"خطأ": "صواب"}
        and g.latin_map == {"Zoom": "زوم"}
    )
    merged = g.merge(Glossary(terms=["مالك"]))
    assert merged.terms == ["الشاطبي", "مالك"]
