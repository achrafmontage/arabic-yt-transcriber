from __future__ import annotations

from transcriber.asr.base import ASRBackend, get_backend
from transcriber.config import AppConfig, ASRConfig
from transcriber.logging_utils import get_logger

log = get_logger("asr.factory")


def build_backend(cfg: ASRConfig) -> ASRBackend:
    """ابنِ المحرك المحدد في الإعدادات (أي محرك مسجَّل)."""
    return get_backend(
        cfg.backend,
        model=cfg.model,
        device=cfg.device,
        compute_type=cfg.compute_type,
        beam_size=cfg.beam_size,
        word_timestamps=cfg.word_timestamps,
        download_root=cfg.download_root,
    )


def build_asr(cfg: AppConfig) -> ASRBackend:
    """المحرك المعتمد للأنبوب: عادي، أو موجِّه حسب اللهجة إن كان routing.enabled."""
    base = build_backend(cfg.asr)
    if not cfg.routing.enabled:
        return base

    from transcriber.asr.routing import Route, RoutingBackend, load_routes
    from transcriber.dialect import build_identifier

    routes = load_routes(cfg.routing.dialects_file)
    distinct = {r.key for r in routes.routes.values()}
    if len(distinct) == 1:
        log.warning(
            "routing مفعّل لكن كل اللهجات في %s تشير إلى نموذج واحد %s: لن يتغيّر شيء، وسيُكلّفك "
            "تفريغاً استكشافياً إضافياً. عيّن نماذج مختلفة بعد أن يثبت benchmark تفوقها.",
            cfg.routing.dialects_file,
            next(iter(distinct)),
        )

    def build(route: Route) -> ASRBackend:
        return get_backend(
            route.backend,
            model=route.model,
            device=cfg.asr.device,
            compute_type=route.compute_type or cfg.asr.compute_type,
            beam_size=cfg.asr.beam_size,
            word_timestamps=cfg.asr.word_timestamps,
            download_root=cfg.asr.download_root,
        )

    return RoutingBackend(
        default=base,
        default_route=Route(cfg.asr.backend, cfg.asr.model, cfg.asr.compute_type),
        routes=routes,
        identifier=build_identifier(cfg.routing),
        cfg=cfg.routing,
        build=build,
    )
