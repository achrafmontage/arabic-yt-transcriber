"""واجهة HTTP (FastAPI) للخدمة. رفع ملفات فقط (لا تحميل من روابط): انظر docs/LEGAL.md.

الأمان في السطور الأولى:
- مفتاح API في Authorization: Bearer؛ كل مورد مقيَّد بمالكه (مهمة غيرك = 404 لا 403).
- حد حجم الرفع يُفحص من Content-Length قبل تحليل الجسم؛ الرفع المجزّأ يحتاج حداً على الوكيل العكسي.
- أسماء الملفات تُنظَّف ولا تُستخدم كمسارات؛ الامتدادات من قائمة بيضاء؛ المدة تُفحص بـ ffprobe.
- أخطاء بصيغة موحَّدة {"error": {"code", "message"}} بلا مسارات خادم.
"""

from __future__ import annotations

import csv
import io
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from transcriber.audio.ffmpeg import probe_duration
from transcriber.errors import AudioError, MissingDependencyError, TranscriberError
from transcriber.service import auth, jobs
from transcriber.service.db import Database
from transcriber.service.settings import ServiceSettings
from transcriber.service.storage import Storage, safe_name

MEDIA_TYPES = {
    "srt": "application/x-subrip",
    "vtt": "text/vtt",
    "txt": "text/plain; charset=utf-8",
    "json": "application/json",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
LANG_RE = re.compile(r"^[a-z]{2,3}$")
MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
QUOTA_HTTP = {
    "file_too_long": 413,
    "too_many_jobs": 429,
    "monthly_quota": 403,
    "inactive": 403,
}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None):
        self.status, self.code, self.message, self.headers = status, code, message, headers or {}


class RateLimiter:
    """دلو رموز لكل مستخدم (في ذاكرة العملية: لكل عملية API حدّها). الحد الحقيقي يوضع على الوكيل."""

    def __init__(self, per_minute: int, clock: Callable[[], float]) -> None:
        self.cap, self.rate, self.clock = float(per_minute), per_minute / 60.0, clock
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, key: str) -> float:
        """0 إن سُمح، وإلا ثوانٍ للانتظار."""
        now = self.clock()
        with self._lock:
            tokens, last = self._b.get(key, (self.cap, now))
            tokens = min(self.cap, tokens + (now - last) * self.rate)
            if tokens < 1:
                self._b[key] = (tokens, now)
                return (1 - tokens) / self.rate
            self._b[key] = (tokens - 1, now)
            return 0.0


def _iso(ts: int | None) -> str | None:
    return (
        None
        if ts is None
        else datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")
    )


def csv_safe(value: str) -> str:
    """يمنع حقن الصيغ عند فتح CSV في Excel/Sheets (اسم يبدأ بـ = أو + أو - أو @)."""
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


class NewUser(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    role: str = "user"
    monthly_minutes: float | None = None
    max_file_minutes: float | None = None
    max_concurrent_jobs: int | None = Field(default=None, ge=1)


def create_app(
    settings: ServiceSettings,
    *,
    db: Database | None = None,
    storage: Storage | None = None,
    clock: Callable[[], float] = time.time,
) -> FastAPI:
    db = db or Database(settings.db_path)
    storage = storage or Storage(settings.data_dir)
    limiter = RateLimiter(settings.rate_limit_per_minute, clock)
    app = FastAPI(title="Arabic Transcriber API", version="1.0")
    app.state.db, app.state.storage, app.state.settings = db, storage, settings

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["*"],
            allow_headers=["Authorization", "Content-Type"],
        )

    # ---------- أخطاء موحّدة ----------
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, e: ApiError) -> JSONResponse:
        return JSONResponse({"error": {"code": e.code, "message": e.message}}, e.status, e.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, e: RequestValidationError) -> JSONResponse:
        fields = ", ".join(".".join(str(x) for x in err["loc"][1:]) or "body" for err in e.errors())
        msg = f"حقول غير صالحة: {fields}"
        return JSONResponse({"error": {"code": "invalid_request", "message": msg}}, 422)

    @app.middleware("http")
    async def _guards(request: Request, call_next):  # type: ignore[no-untyped-def]
        if request.method == "POST" and request.url.path == "/v1/jobs":
            cl = request.headers.get("content-length")
            limit = settings.max_upload_mb * 1024 * 1024
            if cl and cl.isdigit() and int(cl) > limit + 1024 * 1024:  # +1MB لحقول النموذج
                msg = f"الحد الأقصى {settings.max_upload_mb}MB"
                return JSONResponse({"error": {"code": "file_too_large", "message": msg}}, 413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    # ---------- المصادقة ----------
    bearer = HTTPBearer(auto_error=False)

    def current_user(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> auth.User:
        if creds is None:
            raise ApiError(
                401, "unauthorized", "مفتاح API مطلوب: Authorization: Bearer <key>",
                {"WWW-Authenticate": "Bearer"},
            )  # fmt: skip
        user = auth.authenticate(db, creds.credentials, now=clock())
        if user is None:
            raise ApiError(
                401, "invalid_key", "مفتاح غير صالح أو ملغى", {"WWW-Authenticate": "Bearer"}
            )
        wait = limiter.take(user.id)
        if wait > 0:
            raise ApiError(
                429, "rate_limited", "طلبات كثيرة؛ أعد المحاولة بعد قليل",
                {"Retry-After": str(int(wait) + 1)},
            )  # fmt: skip
        return user

    def admin_user(user: auth.User = Depends(current_user)) -> auth.User:
        if not user.is_admin:
            raise ApiError(403, "forbidden", "هذا المسار للمسؤولين")
        return user

    # ---------- عرض المهمة ----------
    def view(job: jobs.Job) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": job.id, "status": job.status, "filename": job.filename,
            "created_at": _iso(job.created_at), "started_at": _iso(job.started_at),
            "finished_at": _iso(job.finished_at), "duration_minutes": round(job.duration_s / 60, 2),
            "error": job.error, "queue_position": jobs.queue_position(db, job),
        }  # fmt: skip
        if job.status == jobs.DONE and job.purged_at is None:
            out["results"] = {f: f"/v1/jobs/{job.id}/result/{f}" for f in job.result_formats}
        return out

    def own_job(job_id: str, user: auth.User) -> jobs.Job:
        job = jobs.get_job(db, job_id, user.id)
        if job is None:
            raise ApiError(
                404, "not_found", "المهمة غير موجودة"
            )  # لا نُفرّق بين «غير موجودة» و«ليست لك»
        return job

    # ---------- المهام ----------
    @app.post("/v1/jobs", status_code=202)
    def create_job(
        file: UploadFile = File(...),
        formats: str = Form(""),
        language: str | None = Form(None),
        mode: str = Form("verbatim"),
        diarize: bool = Form(False),
        glossary: str = Form(""),
        training_consent: bool = Form(False),
        url: str | None = Form(None),
        user: auth.User = Depends(current_user),
    ) -> dict[str, Any]:
        if url:
            raise ApiError(
                400, "url_not_supported", "تحميل الروابط غير مدعوم؛ ارفع ملف الصوت/الفيديو نفسه."
            )
        fmts = [f.strip().lower() for f in formats.split(",") if f.strip()] or list(
            settings.default_formats
        )
        bad = [f for f in fmts if f not in settings.allowed_formats]
        if bad:
            raise ApiError(
                422, "invalid_request", f"صيغ غير مدعومة: {bad}؛ المتاح: {settings.allowed_formats}"
            )
        if mode not in ("verbatim", "clean"):
            raise ApiError(422, "invalid_request", "mode يجب أن يكون verbatim أو clean")
        if language and not LANG_RE.match(language):
            raise ApiError(422, "invalid_request", "language رمز ISO مثل ar")
        if diarize and not settings.allow_diarization:
            raise ApiError(422, "invalid_request", "تمييز المتحدثين غير متاح في هذه الخدمة")
        terms = [t.strip() for t in re.split(r"[\n,،]", glossary) if t.strip()]
        if len(terms) > settings.max_glossary_terms:
            raise ApiError(
                422, "invalid_request", f"المصطلحات أكثر من {settings.max_glossary_terms}"
            )

        name = safe_name(file.filename or "", settings.allowed_extensions)
        if name is None:
            raise ApiError(
                415, "unsupported_type", f"امتداد غير مدعوم؛ المسموح: {settings.allowed_extensions}"
            )
        job_id = uuid.uuid4().hex
        in_dir = storage.input_dir(job_id)
        in_dir.mkdir(parents=True)
        path = in_dir / f"{name[0]}{name[1]}"
        try:
            limit, size = settings.max_upload_mb * 1024 * 1024, 0
            with path.open("wb") as out:
                while chunk := file.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise ApiError(
                            413, "file_too_large", f"الحد الأقصى {settings.max_upload_mb}MB"
                        )
                    out.write(chunk)
            if size == 0:
                raise ApiError(400, "empty_file", "الملف فارغ")
            try:
                duration = probe_duration(path)
            except (AudioError, MissingDependencyError) as e:
                raise ApiError(400, "unreadable_media", "تعذّر قراءة الملف كصوت/فيديو صالح") from e
            if duration <= 0:
                raise ApiError(400, "unreadable_media", "الملف لا يحوي صوتاً")
            options = {
                "formats": fmts, "language": language, "mode": mode,
                "diarize": diarize, "glossary": terms,
            }  # fmt: skip
            try:
                job = jobs.enqueue(
                    db, user, job_id=job_id, filename=f"{name[0]}{name[1]}", input_path=str(path),
                    options=options, duration_s=duration, training_consent=training_consent,
                    now=clock(),
                )  # fmt: skip
            except jobs.QuotaError as e:
                raise ApiError(QUOTA_HTTP.get(e.code, 403), e.code, str(e)) from e
        except BaseException:
            shutil.rmtree(storage.job_dir(job_id), ignore_errors=True)  # لا نترك ملفاً بلا مهمة
            raise
        return view(job)

    @app.get("/v1/jobs")
    def list_my_jobs(
        limit: int = 50, offset: int = 0, user: auth.User = Depends(current_user)
    ) -> dict[str, Any]:
        limit = max(1, min(limit, 200))
        return {"jobs": [view(j) for j in jobs.list_jobs(db, user.id, limit, max(0, offset))]}

    @app.get("/v1/jobs/{job_id}")
    def get_my_job(job_id: str, user: auth.User = Depends(current_user)) -> dict[str, Any]:
        return view(own_job(job_id, user))

    @app.delete("/v1/jobs/{job_id}")
    def delete_job(job_id: str, user: auth.User = Depends(current_user)) -> dict[str, str]:
        job = own_job(job_id, user)
        if job.status == jobs.RUNNING:
            raise ApiError(
                409, "job_running", "المهمة قيد المعالجة ولا يمكن إيقافها الآن؛ احذفها بعد انتهائها"
            )
        if job.status == jobs.QUEUED:
            jobs.cancel(db, user.id, job_id, now=clock())
        storage.purge(job_id)
        jobs.mark_purged(db, job_id, user.id, now=clock())
        return {"status": "deleted"}

    @app.get("/v1/jobs/{job_id}/result/{fmt}")
    def download(job_id: str, fmt: str, user: auth.User = Depends(current_user)) -> FileResponse:
        job = own_job(job_id, user)
        if job.status != jobs.DONE:
            raise ApiError(409, "not_ready", f"حالة المهمة: {job.status}")
        if job.purged_at is not None:
            raise ApiError(410, "expired", "حُذفت نتائج هذه المهمة بحسب سياسة الاحتفاظ")
        if fmt not in MEDIA_TYPES or fmt not in job.result_formats:
            raise ApiError(404, "not_found", f"صيغة غير متاحة؛ المتاح: {job.result_formats}")
        files = sorted(storage.out_dir(job_id).glob(f"*.{fmt}"))
        if not files:
            raise ApiError(410, "expired", "ملف النتيجة غير موجود")
        stem = Path(job.filename).stem
        return FileResponse(files[0], media_type=MEDIA_TYPES[fmt], filename=f"{stem}.{fmt}")

    @app.get("/v1/usage")
    def my_usage(
        month: str | None = None, user: auth.User = Depends(current_user)
    ) -> dict[str, Any]:
        month = month or jobs.month_of(clock())
        if not MONTH_RE.match(month):
            raise ApiError(422, "invalid_request", "month بصيغة YYYY-MM")
        return jobs.user_usage(db, user, month)

    # ---------- المسؤول ----------
    @app.post("/v1/admin/users", status_code=201)
    def admin_create_user(body: NewUser, _: auth.User = Depends(admin_user)) -> dict[str, Any]:
        keys = ("monthly_minutes", "max_file_minutes", "max_concurrent_jobs")
        q = settings.default_quotas.model_copy(
            update={k: getattr(body, k) for k in body.model_fields_set if k in keys}
        )
        try:
            u = auth.create_user(db, body.name, role=body.role, quotas=q, now=clock())
        except TranscriberError as e:
            raise ApiError(422, "invalid_request", str(e)) from e
        return {
            "id": u.id,
            "name": u.name,
            "role": u.role,
            "monthly_minutes": u.monthly_minutes,
            "max_file_minutes": u.max_file_minutes,
            "max_concurrent_jobs": u.max_concurrent_jobs,
        }

    @app.post("/v1/admin/users/{user_id}/keys", status_code=201)
    def admin_create_key(user_id: str, _: auth.User = Depends(admin_user)) -> dict[str, str]:
        try:
            key, kid = auth.create_api_key(db, user_id, now=clock())
        except TranscriberError as e:
            raise ApiError(404, "not_found", str(e)) from e
        return {"key": key, "key_id": kid, "note": "احفظ المفتاح الآن: لا يمكن عرضه مرة ثانية"}

    @app.delete("/v1/admin/keys/{key_id}")
    def admin_revoke_key(key_id: str, _: auth.User = Depends(admin_user)) -> dict[str, str]:
        if not auth.revoke_key(db, key_id, now=clock()):
            raise ApiError(404, "not_found", "مفتاح غير موجود أو ملغى مسبقاً")
        return {"status": "revoked"}

    @app.post("/v1/admin/users/{user_id}/deactivate")
    def admin_deactivate(user_id: str, _: auth.User = Depends(admin_user)) -> dict[str, str]:
        if not auth.set_user_active(db, user_id, False):
            raise ApiError(404, "not_found", "مستخدم غير موجود")
        return {"status": "deactivated"}

    @app.get("/v1/admin/usage")
    def admin_usage(  # type: ignore[no-untyped-def]
        month: str | None = None, format: str = "json", _: auth.User = Depends(admin_user)
    ):
        month = month or jobs.month_of(clock())
        if not MONTH_RE.match(month):
            raise ApiError(422, "invalid_request", "month بصيغة YYYY-MM")
        rows = jobs.usage_report(db, month)
        if format == "csv":
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["month", "user_id", "name", "jobs", "minutes"])
            for r in rows:
                w.writerow([month, r["user_id"], csv_safe(r["name"]), r["jobs"], r["minutes"]])
            return PlainTextResponse(buf.getvalue(), media_type="text/csv; charset=utf-8")
        return {"month": month, "users": rows}

    @app.get("/v1/admin/stats")
    def admin_stats(_: auth.User = Depends(admin_user)) -> dict[str, Any]:
        return jobs.stats(db, clock())

    # ---------- الصحة ----------
    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        try:
            with db.connect() as c:
                c.execute("SELECT 1").fetchone()
            probe = storage.root / ".ready"
            probe.write_text("ok")
            probe.unlink()
        except Exception as e:
            raise ApiError(503, "not_ready", "الخدمة غير جاهزة") from e
        return {"status": "ready"}

    return app
