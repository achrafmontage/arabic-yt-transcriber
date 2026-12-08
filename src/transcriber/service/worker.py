"""عامل المعالجة: يسحب مهمة، يشغّل الأنبوب، ويثبّت النتيجة. عامل واحد لكل GPU.

- نموذج ASR يُبنى مرة واحدة ويُعاد استخدامه بين المهام (تحميله يستغرق دقائق وجيجابايتات).
- نبضة (heartbeat) في خيط منفصل تجدّد الإيجار أثناء المعالجة؛ إن مات العامل تعود المهمة لغيره.
- فشل المستخدم (ملف تالف): لا إعادة محاولة. فشل عابر (OOM، خطأ غير متوقع): يُعاد.
- الصوت يُحذف بعد المعالجة ما لم يوافق صاحبه على استخدامه للتحسين.
"""

from __future__ import annotations

import os
import socket
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from transcriber.asr import ASRBackend
from transcriber.asr.factory import build_asr
from transcriber.config import AppConfig, deep_merge, load_config
from transcriber.errors import TranscriberError
from transcriber.logging_utils import get_logger
from transcriber.pipeline import PipelineResult, run_pipeline
from transcriber.postprocess import Glossary
from transcriber.service import jobs
from transcriber.service.db import Database
from transcriber.service.settings import ServiceSettings
from transcriber.service.storage import Storage, purge_expired

log = get_logger("service.worker")


def sanitize_error(message: str, settings: ServiceSettings) -> str:
    """لا نُسرّب مسارات الخادم للعميل."""
    root = str(settings.data_dir)
    return message.replace(root, "<data>").replace(os.path.abspath(root), "<data>")[:500]


def job_overrides(
    options: dict[str, Any], out_dir: str, work_dir: str, settings: ServiceSettings
) -> dict[str, Any]:
    """خيارات المستخدم → overrides. الخادم وحده يقرّر النموذج والـ routing."""
    formats = options.get("formats", settings.default_formats)
    o: dict[str, Any] = {
        "ingest": {"workdir": work_dir},
        "export": {
            "output_dir": out_dir,
            "formats": [f for f in formats if f in settings.allowed_formats],
        },
        "writing_policy": {"mode": options.get("mode", "verbatim")},
    }
    if options.get("language"):
        o["asr"] = {"language": options["language"]}
    if options.get("diarize") and settings.allow_diarization:
        o["diarization"] = {"enabled": True}
    return o


class Worker:
    def __init__(
        self,
        db: Database,
        storage: Storage,
        settings: ServiceSettings,
        *,
        backend: ASRBackend | None = None,
        worker_id: str | None = None,
        pipeline: Callable[..., PipelineResult] = run_pipeline,
        heartbeat_s: float | None = None,
    ) -> None:
        self.db, self.storage, self.settings = db, storage, settings
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self._backend = backend
        self._pipeline = pipeline
        self._base_cfg: AppConfig | None = None
        self.heartbeat_s = heartbeat_s if heartbeat_s is not None else settings.lease_seconds / 3
        self._stop = threading.Event()

    @property
    def base_cfg(self) -> AppConfig:
        if self._base_cfg is None:
            self._base_cfg = load_config(self.settings.pipeline_config)
        return self._base_cfg

    @property
    def backend(self) -> ASRBackend:
        if self._backend is None:
            log.info("تحميل نموذج ASR (مرة واحدة)...")
            self._backend = build_asr(self.base_cfg)
        return self._backend

    def stop(self) -> None:
        self._stop.set()

    # ---------- معالجة مهمة ----------
    def _beat(self, job_id: str, stop: threading.Event, lost: threading.Event) -> None:
        while not stop.wait(self.heartbeat_s):
            try:
                if not jobs.heartbeat(self.db, job_id, self.worker_id, self.settings.lease_seconds):
                    lost.set()
                    return
            except Exception:  # قاعدة مشغولة لحظياً: نعيد المحاولة في النبضة التالية
                log.warning("فشل تجديد الإيجار للمهمة %s", job_id)

    def process(self, job: jobs.Job) -> str:
        """يعيد الحالة النهائية: done | failed | queued (أُعيدت للمحاولة) | lost."""
        stop, lost = threading.Event(), threading.Event()
        beat = threading.Thread(target=self._beat, args=(job.id, stop, lost), daemon=True)
        beat.start()
        try:
            overrides = job_overrides(
                job.options,
                str(self.storage.out_dir(job.id)),
                str(self.storage.work_dir(job.id)),
                self.settings,
            )
            cfg = load_config(self.settings.pipeline_config, deep_merge({}, overrides))
            terms = [t for t in job.options.get("glossary", []) if isinstance(t, str)]
            res = self._pipeline(
                job.input_path,
                cfg,
                workdir=self.storage.work_dir(job.id),
                out_dir=self.storage.out_dir(job.id),
                backend=self.backend,
                glossary=Glossary(terms=terms),
            )
            ok = jobs.complete(
                self.db,
                job.id,
                self.worker_id,
                duration_s=res.prepared.duration,
                formats=list(res.files),
            )
            if not ok:  # فقدنا الملكية أثناء العمل (إيجار منتهٍ): غيرنا يتولاها، لا نكتب فوقه
                log.warning("المهمة %s: فُقدت الملكية قبل التثبيت", job.id)
                return "lost"
            if not job.training_consent:
                self.storage.drop_audio(job.id)
            return jobs.DONE
        except TranscriberError as e:  # خطأ بسبب المدخل (ملف تالف...): إعادة المحاولة لا تفيد
            return self._fail(job, str(e), retryable=False)
        except Exception as e:  # عابر/غير متوقع (OOM...): أعد المحاولة حتى max_attempts
            log.exception("مهمة %s فشلت", job.id)
            return self._fail(job, f"{type(e).__name__}: {e}", retryable=True)
        finally:
            stop.set()
            beat.join(timeout=5)

    def _fail(self, job: jobs.Job, message: str, *, retryable: bool) -> str:
        state = jobs.fail(
            self.db, job.id, self.worker_id, sanitize_error(message, self.settings),
            retryable=retryable, max_attempts=self.settings.max_attempts,
        )  # fmt: skip
        if state == jobs.FAILED:
            self.storage.drop_audio(job.id)  # لا نحتفظ بصوت مهمة فاشلة
        return state or "lost"

    # ---------- الحلقة ----------
    def run_once(self) -> bool:
        jobs.requeue_expired(self.db, self.settings.max_attempts)
        job = jobs.claim_next(self.db, self.worker_id, self.settings.lease_seconds)
        if job is None:
            return False
        log.info("معالجة %s (محاولة %d، %.1f دقيقة)", job.id, job.attempts, job.duration_s / 60)
        self.process(job)
        return True

    def run_forever(self, poll_s: float = 2.0, purge_every_s: float = 600.0) -> None:
        last_purge = 0.0
        while not self._stop.is_set():
            worked = False
            try:
                worked = self.run_once()
                if time.time() - last_purge >= purge_every_s:
                    n = purge_expired(self.db, self.storage, self.settings, time.time())
                    last_purge = time.time()
                    if n:
                        log.info("حُذفت بيانات %d مهمة منتهية", n)
            except Exception:
                log.exception("خطأ في حلقة العامل")
            if not worked:
                self._stop.wait(poll_s)
