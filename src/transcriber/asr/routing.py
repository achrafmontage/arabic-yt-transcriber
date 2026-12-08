"""توجيه نموذج ASR حسب لهجة الفيديو.

القرار **واحد لكل فيديو**: تُفرَّغ أطول N مقاطع (probe) بالنموذج الافتراضي، تُحدَّد اللهجة من نصها،
ثم يُفرَّغ الفيديو كله بالنموذج المسجَّل لتلك اللهجة في dialects.yaml. إن لم يختلف النموذج فلا
إعادة تفريغ (نتائج الـ probe تُستعمل). الثقة المنخفضة أو الأدلة غير الكافية ← المسار الافتراضي.

لماذا لا per-chunk؟ لهجة الفيديو الواحد نادراً ما تتبدل، ومقطع قصير نصه لا يكفي لحكم موثوق، والتبديل
بين نماذج داخل الفيديو يُنتج اتساقاً أسوأ في الإملاء. وسم لهجة كل مقطع (tag_segments) للمراجعة فقط.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from transcriber.asr.base import ASRBackend
from transcriber.audio.prepare import AudioChunk
from transcriber.config import REPO_CONFIG_DIR, RoutingConfig
from transcriber.dialect import DialectIdentifier
from transcriber.errors import TranscriberError
from transcriber.logging_utils import get_logger
from transcriber.types import Segment

log = get_logger("asr.routing")


@dataclass(frozen=True)
class Route:
    backend: str
    model: str
    compute_type: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.backend, self.model)


@dataclass
class RouteTable:
    default: str
    routes: dict[str, Route]

    def route_for(self, dialect: str) -> Route:
        return self.routes.get(dialect) or self.routes[self.default]

    @property
    def signature(self) -> str:
        raw = json.dumps(
            [self.default, {k: asdict(v) for k, v in sorted(self.routes.items())}],
            ensure_ascii=False,
        )
        return hashlib.sha1(raw.encode()).hexdigest()[:12]


def load_routes(path: str | Path) -> RouteTable:
    p = Path(path)
    if not p.is_file() and (REPO_CONFIG_DIR / p.name).is_file():
        p = REPO_CONFIG_DIR / p.name
    if not p.is_file():
        raise TranscriberError(f"ملف التوجيه غير موجود: {path}")
    data: dict[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    try:
        routes = {
            name: Route(v["backend"], v["model"], v.get("compute_type"))
            for name, v in data["dialects"].items()
        }
        default = data.get("default", "msa")
    except (KeyError, TypeError, AttributeError) as e:
        raise TranscriberError(
            f"{p}: تنسيق غير صالح ({e!r}). المطلوب dialects: {{name: {{backend, model}}}}"
        ) from e
    if default not in routes:
        raise TranscriberError(f"{p}: default='{default}' غير معرَّف ضمن dialects")
    return RouteTable(default, routes)


@dataclass
class RoutingDecision:
    dialect: str
    confidence: float
    route: Route
    uncertain: bool = False
    forced: bool = False
    reason: str | None = None
    scores: dict[str, float] = field(default_factory=dict)
    probe_chunks: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["route"] = asdict(self.route)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RoutingDecision:
        return cls(**{**d, "route": Route(**d["route"])})


class RoutingBackend:
    """غلاف ASRBackend: يقرر النموذج في begin() ثم يفوِّض إليه."""

    name = "router"

    def __init__(
        self,
        default: ASRBackend,
        default_route: Route,
        routes: RouteTable,
        identifier: DialectIdentifier,
        cfg: RoutingConfig,
        build: Callable[[Route], ASRBackend],
    ) -> None:
        self.default, self.default_route = default, default_route
        self.routes, self.identifier, self.cfg, self._build = routes, identifier, cfg, build
        self.decision: RoutingDecision | None = None
        self._active: ASRBackend = default
        self._built: dict[tuple[str, str], ASRBackend] = {default_route.key: default}
        self._probe: dict[str, list[Segment]] = {}

    @property
    def cache_id(self) -> str:
        """يتبع النموذج الفعلي المستخدم، فكاش التفريغ يطابق فعلاً ما أُنتج به."""
        r = self.decision.route if self.decision else self.default_route
        return f"{r.backend}|{r.model}|{r.compute_type}"

    def detect_language(self, audio_path: str) -> tuple[str, float]:
        fn = getattr(self.default, "detect_language", None)
        if fn is None:
            raise AttributeError("default backend has no detect_language")
        return fn(audio_path)  # type: ignore[no-any-return]

    # ---- القرار ----
    def _identifier_signature(self) -> str:
        """بصمة محتوى المحدِّد: لو تغيّر المعجم أو النموذج المدرَّب فلا يصح استعمال قرار قديم."""
        sig = getattr(self.identifier, "signature", None)
        if sig:
            return str(sig)
        markers = getattr(self.identifier, "markers", None)  # LexiconIdentifier
        body = json.dumps(markers, sort_keys=True, ensure_ascii=False) if markers else ""
        return type(self.identifier).__name__ + hashlib.sha1(body.encode()).hexdigest()[:8]

    def _signature(self) -> str:
        raw = [
            self.routes.signature,
            self._identifier_signature(),
            self.cfg.probe_chunks,
            self.cfg.min_confidence,
            self.cfg.force_dialect,
            self.default_route.key,
        ]
        return hashlib.sha1(json.dumps(raw).encode()).hexdigest()[:12]

    def begin(
        self,
        chunks: list[AudioChunk],
        *,
        language: str | None,
        initial_prompt: str | None,
        cache_dir: str | Path | None = None,
    ) -> RoutingDecision:
        self._probe.clear()  # الـ backend يُعاد استخدامه بين الفيديوهات (التقييم)
        sig = self._signature()
        cache_file = Path(cache_dir) / "routing_decision.json" if cache_dir else None
        if cache_file is not None and cache_file.is_file():
            try:
                saved = json.loads(cache_file.read_text(encoding="utf-8"))
                if saved.get("signature") == sig:
                    self._activate(RoutingDecision.from_dict(saved["decision"]))
                    log.info("routing: قرار مخزَّن → %s", self.decision.dialect)  # type: ignore[union-attr]
                    return self.decision  # type: ignore[return-value]
            except (ValueError, KeyError, TypeError):
                pass

        decision = self._decide(chunks, language, initial_prompt)
        self._activate(decision)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps({"signature": sig, "decision": decision.to_dict()}, ensure_ascii=False),
                encoding="utf-8",
            )
        return decision

    def _decide(
        self, chunks: list[AudioChunk], language: str | None, prompt: str | None
    ) -> RoutingDecision:
        forced = self.cfg.force_dialect
        if forced:
            return RoutingDecision(forced, 1.0, self.routes.route_for(forced), forced=True)

        probe = sorted(chunks, key=lambda c: c.chunk.duration, reverse=True)[
            : self.cfg.probe_chunks
        ]
        probe.sort(key=lambda c: c.chunk.index)
        texts = []
        for ac in probe:
            segs = self.default.transcribe(str(ac.path), language=language, initial_prompt=prompt)
            self._probe[str(ac.path)] = segs
            texts.append(" ".join(s.text for s in segs))
        res = self.identifier.identify(" ".join(texts))
        idx = [ac.chunk.index for ac in probe]

        uncertain = res.reason is not None or res.confidence < self.cfg.min_confidence
        dialect = self.routes.default if uncertain else res.dialect
        if uncertain:
            log.info("routing غير مؤكَّد (conf=%.2f, %s) ← %s", res.confidence, res.reason, dialect)
        return RoutingDecision(
            dialect, res.confidence, self.routes.route_for(dialect), uncertain, False, res.reason,
            res.scores, idx,
        )  # fmt: skip

    def _activate(self, d: RoutingDecision) -> None:
        self.decision = d
        if d.route.key not in self._built:
            self._built[d.route.key] = self._build(d.route)
        self._active = self._built[d.route.key]
        if d.route.key != self.default_route.key:
            self._probe.clear()  # نتائج النموذج الافتراضي لن تُستعمل
        log.info("routing: %s (conf=%.2f) → %s/%s", d.dialect, d.confidence, *d.route.key)

    # ---- التفريغ ----
    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> list[Segment]:
        if self.decision is None:
            raise TranscriberError("RoutingBackend.begin() لم يُستدعَ قبل transcribe()")
        segs = self._probe.get(audio_path)
        if segs is None:
            segs = self._active.transcribe(
                audio_path, language=language, initial_prompt=initial_prompt
            )
        return [self._tag(s) for s in segs]

    def _tag(self, seg: Segment) -> Segment:
        d = self.decision
        assert d is not None
        out = seg.model_copy(deep=True)
        out.dialect = d.dialect
        out.meta["route"] = f"{d.route.backend}/{d.route.model}"
        if self.cfg.tag_segments and len(seg.text.split()) >= self.cfg.segment_min_words:
            r = self.identifier.identify(seg.text)
            if r.reason is None and r.confidence >= self.cfg.min_confidence:
                out.dialect = r.dialect
                out.meta["dialect_conf"] = round(r.confidence, 3)
        return out
