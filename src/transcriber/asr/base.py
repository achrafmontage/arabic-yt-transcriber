"""واجهة ASRBackend الموحدة + سجل المحركات.

المبدأ: إضافة نموذج جديد = ملف واحد يُسجَّل بـ @register_backend، دون لمس بقية الأنبوب.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from transcriber.errors import UnknownBackendError
from transcriber.types import Segment


@runtime_checkable
class ASRBackend(Protocol):
    name: str

    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> list[Segment]:
        """فرّغ ملف صوت (16kHz mono) وأعد مقاطع بطوابع زمنية نسبية لبداية الملف."""
        ...


_REGISTRY: dict[str, Callable[..., ASRBackend]] = {}


def register_backend(name: str) -> Callable[[Callable[..., ASRBackend]], Callable[..., ASRBackend]]:
    def decorator(factory: Callable[..., ASRBackend]) -> Callable[..., ASRBackend]:
        if name in _REGISTRY:
            raise ValueError(f"ASR backend '{name}' is already registered")
        _REGISTRY[name] = factory
        return factory

    return decorator


def get_backend(name: str, **kwargs: Any) -> ASRBackend:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(_REGISTRY)) or "(none)"
        raise UnknownBackendError(f"Unknown ASR backend '{name}'. Available: {available}") from None
    return factory(**kwargs)


def list_backends() -> list[str]:
    return sorted(_REGISTRY)
