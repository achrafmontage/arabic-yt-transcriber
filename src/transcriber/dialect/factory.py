from __future__ import annotations

from transcriber.config import RoutingConfig
from transcriber.dialect.base import DialectIdentifier
from transcriber.dialect.lexicon import LexiconIdentifier
from transcriber.dialect.ngram import NgramIdentifier
from transcriber.errors import TranscriberError


def build_identifier(cfg: RoutingConfig) -> DialectIdentifier:
    if cfg.identifier == "ngram":
        if not cfg.model_path:
            raise TranscriberError(
                "routing.identifier=ngram يتطلب routing.model_path (درّب: ytt dialect train)"
            )
        return NgramIdentifier.load(cfg.model_path)
    return LexiconIdentifier()
