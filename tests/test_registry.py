import pytest

from transcriber.asr import ASRBackend, get_backend, list_backends, register_backend
from transcriber.types import Segment


@register_backend("dummy-test")
class _Dummy:
    name = "dummy-test"

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def transcribe(self, audio_path, language=None, initial_prompt=None):
        return [Segment(start=0, end=1, text="تجربة")]


def test_registered_backend_is_listed_and_constructed():
    assert "dummy-test" in list_backends()
    backend = get_backend("dummy-test", model="x")
    assert isinstance(backend, ASRBackend)
    assert backend.transcribe("a.wav")[0].text == "تجربة"


def test_unknown_backend_error_lists_available():
    with pytest.raises(KeyError, match="dummy-test"):
        get_backend("does-not-exist")


def test_duplicate_registration_fails():
    with pytest.raises(ValueError):
        register_backend("dummy-test")(lambda **k: None)
