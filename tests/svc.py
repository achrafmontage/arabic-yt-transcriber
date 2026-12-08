"""أدوات مشتركة لاختبارات الخدمة."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from conftest import make_wav
from transcriber.service import auth
from transcriber.service.api import create_app
from transcriber.service.db import Database
from transcriber.service.settings import Quotas, ServiceSettings
from transcriber.service.storage import Storage
from transcriber.service.worker import Worker
from transcriber.types import Segment, Word


class FakeASR:
    name = "fake-svc"
    calls = 0

    def transcribe(self, audio_path, language=None, initial_prompt=None):
        type(self).calls += 1
        words = [Word(start=0.0, end=0.5, text="السلام", confidence=0.95),
                 Word(start=0.5, end=1.0, text="عليكم", confidence=0.95)]  # fmt: skip
        return [Segment(start=0, end=1, text="السلام عليكم", words=words, confidence=0.95)]


def wav_bytes(tmp_path: Path, name="a.wav", speech=2.0) -> bytes:
    p = make_wav(tmp_path / name, [(0.5, 0), (speech, 8000), (0.5, 0)])
    return p.read_bytes()


def make_settings(tmp_path: Path, **over) -> ServiceSettings:
    cfg = tmp_path / "pipeline.yaml"
    cfg.write_text(
        "vad: {backend: energy}\nasr: {backend: fake-svc, language: ar}\n", encoding="utf-8"
    )
    base = {
        "data_dir": str(tmp_path / "data"),
        "pipeline_config": str(cfg),
        "default_quotas": Quotas(monthly_minutes=60, max_file_minutes=10, max_concurrent_jobs=3),
    }
    return ServiceSettings(**{**base, **over})


class Env:
    def __init__(self, tmp_path: Path, **over) -> None:
        self.tmp = tmp_path
        self.settings = make_settings(tmp_path, **over)
        self.db = Database(self.settings.db_path)
        self.storage = Storage(self.settings.data_dir)
        self.app = create_app(self.settings, db=self.db, storage=self.storage)
        self.client = TestClient(self.app)
        self.admin = auth.create_user(self.db, "admin", role="admin")
        self.admin_key, _ = auth.create_api_key(self.db, self.admin.id)
        self.audio = wav_bytes(tmp_path)

    def user(self, name="u", **quotas):
        q = self.settings.default_quotas.model_copy(update=quotas)
        u = auth.create_user(self.db, name, quotas=q)
        key, kid = auth.create_api_key(self.db, u.id)
        return u, key, kid

    @staticmethod
    def h(key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}"}

    def upload(self, key, *, name="lecture.wav", data=None, content=None, **form):
        return self.client.post(
            "/v1/jobs", headers=self.h(key),
            files={"file": (name, self.audio if content is None else content, "audio/wav")},
            data=form,
        )  # fmt: skip

    def worker(self, **kw) -> Worker:
        return Worker(
            self.db, self.storage, self.settings, backend=FakeASR(), heartbeat_s=0.05, **kw
        )
