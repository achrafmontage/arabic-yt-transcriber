import pytest

from transcriber.config import RoutingConfig
from transcriber.dialect import (
    LexiconIdentifier,
    NgramIdentifier,
    build_identifier,
    leave_one_item_out,
)
from transcriber.errors import TranscriberError

TEXTS = {
    "ma": "واش بغيتي نمشيو للسوق دابا ولا نتسناو شوية باش نديرو القهوة ديال الدار",
    "eg": "احنا رايحين السوق دلوقتي عشان نشتري خضار ازاي كده يا عم ده بتاع امبارح",
    "gulf": "شلونك يبه وايد زين الحين ابغي اروح معك",
    "levant": "هلق شو بدك تعمل كتير منيح هيك ليش",
}


@pytest.mark.parametrize("label", list(TEXTS))
def test_lexicon_identifies_clear_dialect_text(label):
    r = LexiconIdentifier().identify(TEXTS[label])
    assert r.dialect == label and r.reason is None and r.confidence > 0.4
    assert r.scores[label] == max(r.scores.values())


def test_lexicon_no_evidence_falls_back_to_default_with_zero_confidence():
    r = LexiconIdentifier().identify("الحمد لله رب العالمين الرحمن الرحيم")
    assert (r.dialect, r.confidence, r.reason) == ("msa", 0.0, "insufficient_evidence")


def test_lexicon_is_orthography_insensitive():
    # ة/ه وأ/ا تُوحَّد قبل المطابقة
    a = LexiconIdentifier().identify("إحنا رايحين دلوقتي عشان ازّاي")
    b = LexiconIdentifier().identify("احنا رايحين دلوقتي عشان ازاي")
    assert a.dialect == b.dialect


def _corpus():
    rep = 6
    return [(t, k) for k, t in TEXTS.items() for _ in range(rep)]


def test_ngram_learns_and_generalizes_to_unseen_sentences():
    m = NgramIdentifier(min_features=5).fit(_corpus())
    assert m.labels == ["eg", "gulf", "levant", "ma"]
    assert m.identify("واش بغيتي دابا نمشيو ديال").dialect == "ma"
    assert m.identify("دلوقتي ازاي كده ده بتاع").dialect == "eg"
    r = m.identify("شلونك وايد الحين زين")
    assert r.dialect == "gulf" and sum(r.scores.values()) == pytest.approx(1.0)


def test_ngram_short_text_is_insufficient_evidence():
    m = NgramIdentifier(min_features=50).fit(_corpus())
    r = m.identify("واش")
    assert r.reason == "insufficient_evidence" and r.confidence == 0.0 and r.dialect == "msa"


def test_ngram_save_load_roundtrip_and_signature(tmp_path):
    m = NgramIdentifier(min_features=5).fit(_corpus())
    m.save(tmp_path / "m.json")
    m2 = NgramIdentifier.load(tmp_path / "m.json")
    q = "واش بغيتي دابا نمشيو"
    assert m.identify(q).scores == pytest.approx(m2.identify(q).scores)
    assert m.signature == m2.signature
    other = NgramIdentifier(min_features=5).fit(_corpus() + [("كلام جديد تماما هنا", "eg")])
    assert other.signature != m.signature  # إعادة التدريب تُبطل قرارات التوجيه المخزَّنة


def test_ngram_error_paths(tmp_path):
    with pytest.raises(TranscriberError):
        NgramIdentifier().identify("نص")  # غير مدرَّب
    with pytest.raises(TranscriberError):
        NgramIdentifier().fit([("نص", "ma"), ("نص ثان", "ma")])  # لهجة واحدة
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(TranscriberError):
        NgramIdentifier.load(tmp_path / "bad.json")


def test_leave_one_item_out_excludes_the_test_item():
    items = {f"{k}{i}": (TEXTS[k] + f" {i}", k) for k in TEXTS for i in range(3)}
    res = leave_one_item_out(items, min_features=5)
    assert res["n"] == 12 and res["accuracy"] >= 0.9
    # عنصران من لهجتين: بعد الاستبعاد يبقى تدريب بلهجة واحدة فلا قياس (لا نخترع رقماً)
    tiny = leave_one_item_out({"a": ("نص اول", "ma"), "b": ("نص ثان", "eg")})
    assert tiny["accuracy"] is None and tiny["n"] == 0


def test_build_identifier_selection(tmp_path):
    assert isinstance(build_identifier(RoutingConfig()), LexiconIdentifier)
    with pytest.raises(TranscriberError, match="model_path"):
        build_identifier(RoutingConfig(identifier="ngram"))
    NgramIdentifier(min_features=5).fit(_corpus()).save(tmp_path / "m.json")
    ident = build_identifier(RoutingConfig(identifier="ngram", model_path=str(tmp_path / "m.json")))
    assert isinstance(ident, NgramIdentifier)


def test_lexicon_content_changes_routing_signature():
    """قرار توجيه مخزَّن يجب أن يبطل إذا تغيّر محتوى المعجم (لا اسم الصنف فقط)."""
    from transcriber.asr.routing import Route, RouteTable, RoutingBackend

    def sig(ident):
        rt = RouteTable("msa", {"msa": Route("f", "m")})
        return RoutingBackend(
            object(), Route("f", "m"), rt, ident, RoutingConfig(), lambda r: None
        )._signature()  # type: ignore[arg-type]

    a, b = LexiconIdentifier(), LexiconIdentifier()
    assert sig(a) == sig(b)
    b.markers["ma"]["كلمة_جديدة"] = 1.0
    assert sig(a) != sig(b)
