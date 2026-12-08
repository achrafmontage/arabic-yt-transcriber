from pathlib import Path

import pytest

from transcriber.asr import register_backend
from transcriber.asr.factory import build_asr
from transcriber.asr.routing import Route, RouteTable, RoutingBackend, load_routes
from transcriber.asr.runner import transcribe_prepared
from transcriber.audio.chunking import Chunk
from transcriber.audio.prepare import AudioChunk, PreparedAudio
from transcriber.config import RoutingConfig, load_config
from transcriber.dialect.base import DialectResult
from transcriber.errors import TranscriberError
from transcriber.types import Segment


class FakeASR:
    def __init__(self, name, text="نص تجريبي طويل بما يكفي لخمس كلمات"):
        self.name, self.text, self.calls = name, text, []

    def transcribe(self, audio_path, language=None, initial_prompt=None):
        self.calls.append(Path(audio_path).name)
        return [Segment(start=0, end=1, text=f"{self.text} {self.name}", confidence=0.9)]


class FakeIdent:
    labels = ["ma", "eg", "msa"]

    def __init__(self, result, sig=None):
        self.result, self.seen, self._sig = result, [], sig

    @property
    def signature(self):  # محدِّد مختلف ← بصمة مختلفة (كما في النماذج المدرَّبة)
        return self._sig or f"fake-{self.result.dialect}"

    def identify(self, text):
        self.seen.append(text)
        return self.result


def _routes():
    return RouteTable(
        "msa",
        {
            "msa": Route("fake", "base"),
            "ma": Route("fake", "ma-model"),
            "eg": Route("fake", "eg-model"),
        },
    )


def _chunks(tmp_path, n=4):
    return [
        AudioChunk(Chunk(i, 10.0 * i, 10.0 * i + 2 + i), tmp_path / f"chunk_{i:05d}.wav")
        for i in range(n)
    ]


def _router(ident, cfg=None, tmp_path=None):
    default = FakeASR("base")
    built = {}

    def build(route):
        built[route.model] = FakeASR(route.model)
        return built[route.model]

    r = RoutingBackend(
        default, Route("fake", "base"), _routes(), ident, cfg or RoutingConfig(), build
    )
    return r, default, built


def test_load_routes_from_repo_file_and_validation(tmp_path):
    t = load_routes("dialects.yaml")  # يُبحث عنه في configs/
    assert t.default == "msa" and {"ma", "eg"} <= set(t.routes)
    assert t.route_for("unknown").key == t.route_for("msa").key  # لهجة مجهولة ← الافتراضي
    bad = tmp_path / "b.yaml"
    bad.write_text("default: zz\ndialects: {msa: {backend: a, model: b}}", encoding="utf-8")
    with pytest.raises(TranscriberError, match="default"):
        load_routes(bad)
    bad.write_text("dialects: [1, 2]", encoding="utf-8")
    with pytest.raises(TranscriberError, match="تنسيق"):
        load_routes(bad)
    with pytest.raises(TranscriberError, match="غير موجود"):
        load_routes(tmp_path / "nope.yaml")


def test_routes_signature_changes_with_content():
    a = _routes()
    b = _routes()
    b.routes["ma"] = Route("fake", "other")
    assert a.signature != b.signature


def test_specialist_chosen_and_probe_results_discarded(tmp_path):
    r, default, built = _router(FakeIdent(DialectResult("ma", 0.9, {"ma": 5.0}, 5.0)))
    chunks = _chunks(tmp_path)
    d = r.begin(chunks, language="ar", initial_prompt=None)
    assert d.dialect == "ma" and d.route.model == "ma-model" and not d.uncertain
    assert len(default.calls) == 3  # أطول 3 مقاطع (probe_chunks الافتراضي)
    segs = r.transcribe(str(chunks[0].path))
    assert "ma-model" in segs[0].text and segs[0].dialect == "ma"
    assert segs[0].meta["route"] == "fake/ma-model" and r.cache_id.startswith("fake|ma-model")
    assert len(default.calls) == 3  # لم يُستعمل الافتراضي بعد القرار


def test_same_model_reuses_probe_results_without_retranscribing(tmp_path):
    r, default, _ = _router(FakeIdent(DialectResult("msa", 0.9, {}, 5.0)))
    chunks = _chunks(tmp_path)
    r.begin(chunks, language="ar", initial_prompt=None)
    for ac in chunks:
        r.transcribe(str(ac.path))
    assert len(default.calls) == len(chunks)  # كل مقطع مرة واحدة فقط (3 probe + 1 جديد)


def test_low_confidence_and_insufficient_evidence_fall_back(tmp_path):
    for res in (
        DialectResult("ma", 0.2, {}, 5.0),
        DialectResult("ma", 0.0, {}, 0.0, "insufficient_evidence"),
    ):
        r, _, _ = _router(FakeIdent(res), RoutingConfig(min_confidence=0.35))
        d = r.begin(_chunks(tmp_path), language="ar", initial_prompt=None)
        assert d.uncertain and d.dialect == "msa" and d.route.model == "base"


def test_force_dialect_skips_probing(tmp_path):
    ident = FakeIdent(DialectResult("eg", 0.9, {}, 5.0))
    r, default, _ = _router(ident, RoutingConfig(force_dialect="eg"))
    d = r.begin(_chunks(tmp_path), language="ar", initial_prompt=None)
    assert d.forced and d.route.model == "eg-model" and default.calls == [] and ident.seen == []


def test_decision_cached_and_invalidated_by_config_change(tmp_path):
    cache = tmp_path / "c"
    r1, d1, _ = _router(FakeIdent(DialectResult("ma", 0.9, {}, 5.0), sig="same"))
    r1.begin(_chunks(tmp_path), language="ar", initial_prompt=None, cache_dir=cache)
    assert (cache / "routing_decision.json").exists() and len(d1.calls) == 3

    r2, d2, _ = _router(FakeIdent(DialectResult("eg", 0.9, {}, 5.0), sig="same"))  # سيعطي eg لو سُئل
    d = r2.begin(_chunks(tmp_path), language="ar", initial_prompt=None, cache_dir=cache)
    assert d.dialect == "ma" and d2.calls == []  # من الكاش

    r3, d3, _ = _router(
        FakeIdent(DialectResult("eg", 0.9, {}, 5.0), sig="same"), RoutingConfig(probe_chunks=2)
    )
    d = r3.begin(_chunks(tmp_path), language="ar", initial_prompt=None, cache_dir=cache)
    assert d.dialect == "eg" and len(d3.calls) == 2  # توقيع مختلف ← قرار جديد


def test_transcribe_before_begin_is_an_error(tmp_path):
    r, _, _ = _router(FakeIdent(DialectResult("ma", 0.9, {}, 5.0)))
    with pytest.raises(TranscriberError, match="begin"):
        r.transcribe("x.wav")


def test_segment_tagging_overrides_only_when_confident_and_long_enough(tmp_path):
    class PerText(FakeIdent):
        def identify(self, text):
            if "مغربي" in text:
                return DialectResult("ma", 0.9, {}, 9.0)
            return DialectResult("eg", 0.9, {}, 9.0) if len(text.split()) > 1 else self.result

    r, _, built = _router(
        PerText(DialectResult("eg", 0.9, {}, 5.0)), RoutingConfig(segment_min_words=5)
    )
    r.begin(_chunks(tmp_path), language="ar", initial_prompt=None)
    # القرار eg ← النموذج الفعّال هو eg-model (كائن مستقل بُني عند التفعيل)، لا الافتراضي
    active = built["eg-model"]
    active.text = "جملة مغربي طويلة بما يكفي هنا"
    seg = r.transcribe(str(_chunks(tmp_path)[3].path))[0]
    assert seg.dialect == "ma" and seg.meta["dialect_conf"] == 0.9
    active.text = "قصير جدا"  # أقل من 5 كلمات ← يرث لهجة الفيديو
    seg = r.transcribe(str(_chunks(tmp_path)[2].path))[0]
    assert seg.dialect == "eg" and "dialect_conf" not in seg.meta


def test_runner_integration_metadata_and_cache_separated_by_model(tmp_path):
    cfg = load_config(overrides={"asr": {"language": "ar", "use_metadata_prompt": False}})
    prepared = PreparedAudio("s", tmp_path / "a.wav", 50.0, _chunks(tmp_path))
    cache = tmp_path / "cache"

    r1, _, _ = _router(FakeIdent(DialectResult("ma", 0.9, {"ma": 5.0}, 5.0)))
    t1 = transcribe_prepared(prepared, cfg, r1, cache_dir=cache)
    assert (
        t1.metadata["routing"]["dialect"] == "ma"
        and t1.metadata["routing"]["route"]["model"] == "ma-model"
    )
    assert all("ma-model" in s.text for s in t1.segments)

    r2, _, _ = _router(FakeIdent(DialectResult("eg", 0.9, {}, 5.0)))
    t2 = transcribe_prepared(prepared, cfg, r2, cache_dir=cache)
    assert all("eg-model" in s.text for s in t2.segments)  # لم يستعمل كاش النموذج المغربي
    # كاش منفصل لكل نموذج فعلي، ولا يوجد عرض dir لقرار التوجيه ضمن مجلدات النتائج
    assert len([p for p in cache.iterdir() if p.is_dir()]) == 2


@register_backend("fake-route")
class _RouteFake:
    name = "fake-route"
    instances: list = []

    def __init__(self, **kw):
        self.kw = kw
        _RouteFake.instances.append(self)

    def transcribe(self, audio_path, language=None, initial_prompt=None):
        return [Segment(start=0, end=1, text="x")]


def test_build_asr_returns_plain_backend_unless_routing_enabled():
    cfg = load_config(overrides={"asr": {"backend": "fake-route"}})
    assert build_asr(cfg).name == "fake-route"


def test_build_asr_wires_router_with_routes_file(tmp_path):
    f = tmp_path / "d.yaml"
    f.write_text(
        "default: msa\ndialects:\n  msa: {backend: fake-route, model: base}\n"
        "  ma: {backend: fake-route, model: ma-ct2, compute_type: int8}\n",
        encoding="utf-8",
    )
    _RouteFake.instances.clear()
    cfg = load_config(overrides={
        "asr": {"backend": "fake-route", "model": "base", "compute_type": "float16"},
        "routing": {"enabled": True, "dialects_file": str(f), "force_dialect": "ma"},
    })  # fmt: skip
    router = build_asr(cfg)
    assert router.name == "router"
    router.begin([], language="ar", initial_prompt=None)
    spec = [i for i in _RouteFake.instances if i.kw["model"] == "ma-ct2"]
    assert len(spec) == 1 and spec[0].kw["compute_type"] == "int8"  # compute_type خاص بالمسار
    assert router.decision.dialect == "ma"
