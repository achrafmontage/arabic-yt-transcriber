"""طابور المهام والحصص والاستهلاك (SQLite). كل قرار سباق يتم داخل معاملة BEGIN IMMEDIATE.

دورة الحياة: queued → running → done | failed ، و queued → cancelled.
- العدالة: يُختار أولاً مستخدم لديه أقل مهام جارية (لا يحتكر مستخدم ذو دفعة كبيرة العامل).
- الإيجار (lease): العامل يجدّده بنبضات؛ إن مات انتهى الإيجار فتعود المهمة للطابور (حتى max_attempts).
- الفوترة: تُسجَّل عند النجاح فقط، وUNIQUE(job_id) يمنع الفوترة المزدوجة عند إعادة المحاولة.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from transcriber.errors import TranscriberError
from transcriber.service.auth import User
from transcriber.service.db import Database

QUEUED, RUNNING, DONE, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"
TERMINAL = (DONE, FAILED, CANCELLED)


class QuotaError(TranscriberError):
    """code: file_too_long | too_many_jobs | monthly_quota (تُترجم إلى رموز HTTP في الـ API)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Job:
    id: str
    user_id: str
    status: str
    filename: str
    input_path: str
    options: dict[str, Any]
    duration_s: float
    training_consent: bool
    created_at: int
    started_at: int | None = None
    finished_at: int | None = None
    lease_expires: int | None = None
    worker_id: str | None = None
    attempts: int = 0
    error: str | None = None
    result_formats: list[str] = field(default_factory=list)
    purged_at: int | None = None


def _job(r: sqlite3.Row) -> Job:
    return Job(
        id=r["id"], user_id=r["user_id"], status=r["status"], filename=r["filename"],
        input_path=r["input_path"], options=json.loads(r["options"]), duration_s=r["duration_s"],
        training_consent=bool(r["training_consent"]), created_at=r["created_at"],
        started_at=r["started_at"], finished_at=r["finished_at"], lease_expires=r["lease_expires"],
        worker_id=r["worker_id"], attempts=r["attempts"], error=r["error"],
        result_formats=json.loads(r["result_formats"]), purged_at=r["purged_at"],
    )  # fmt: skip


def month_of(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m")


def _now(now: float | None) -> int:
    return int(now if now is not None else time.time())


def used_seconds(c: sqlite3.Connection, user_id: str, month: str) -> float:
    return float(
        c.execute(
            "SELECT COALESCE(SUM(seconds),0) FROM usage WHERE user_id=? AND month=?",
            (user_id, month),
        ).fetchone()[0]
    )


def reserved_seconds(c: sqlite3.Connection, user_id: str) -> float:
    """مهام في الطابور/التنفيذ لم تُفوتَر بعد: تُحجز من الحصة كي لا يتجاوزها طلبان متزامنان."""
    return float(
        c.execute(
            "SELECT COALESCE(SUM(duration_s),0) FROM jobs WHERE user_id=? AND status IN (?,?)",
            (user_id, QUEUED, RUNNING),
        ).fetchone()[0]
    )


def enqueue(
    db: Database,
    user: User,
    *,
    job_id: str,
    filename: str,
    input_path: str,
    options: dict[str, Any],
    duration_s: float,
    training_consent: bool = False,
    now: float | None = None,
) -> Job:
    t = _now(now)
    with db.tx() as c:
        # الحدود تُقرأ من DB لا من كائن User (قد يكون قديماً إن عُدِّلت الحصص)
        u = c.execute("SELECT * FROM users WHERE id=? AND active=1", (user.id,)).fetchone()
        if u is None:
            raise QuotaError("inactive", "الحساب غير نشط")
        if u["max_file_minutes"] is not None and duration_s > u["max_file_minutes"] * 60:
            raise QuotaError(
                "file_too_long",
                f"مدة الملف {duration_s / 60:.1f} دقيقة تتجاوز الحد {u['max_file_minutes']:.0f} دقيقة",
            )
        active = c.execute(
            "SELECT COUNT(*) FROM jobs WHERE user_id=? AND status IN (?,?)",
            (user.id, QUEUED, RUNNING),
        ).fetchone()[0]
        if active >= u["max_concurrent_jobs"]:
            raise QuotaError(
                "too_many_jobs",
                f"لديك {active} مهام قيد المعالجة (الحد {u['max_concurrent_jobs']})",
            )
        if u["monthly_minutes"] is not None:
            need = used_seconds(c, user.id, month_of(t)) + reserved_seconds(c, user.id) + duration_s
            if need > u["monthly_minutes"] * 60:
                raise QuotaError(
                    "monthly_quota",
                    f"تتجاوز حصتك الشهرية ({u['monthly_minutes']:.0f} دقيقة): "
                    f"المطلوب {need / 60:.1f} دقيقة بعد حجز المهام الجارية",
                )
        c.execute(
            "INSERT INTO jobs (id, user_id, status, filename, input_path, options, duration_s,"
            " training_consent, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (job_id, user.id, QUEUED, filename, input_path,
             json.dumps(options, ensure_ascii=False), duration_s, int(training_consent), t),
        )  # fmt: skip
        return _job(c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())


def claim_next(db: Database, worker_id: str, lease_s: int, now: float | None = None) -> Job | None:
    t = _now(now)
    with db.tx() as c:
        row = c.execute(
            "SELECT j.id FROM jobs j WHERE j.status=? ORDER BY"
            " (SELECT COUNT(*) FROM jobs r WHERE r.user_id=j.user_id AND r.status=?), j.created_at"
            " LIMIT 1",
            (QUEUED, RUNNING),
        ).fetchone()
        if row is None:
            return None
        c.execute(
            "UPDATE jobs SET status=?, worker_id=?, started_at=?, lease_expires=?, attempts=attempts+1,"
            " error=NULL WHERE id=?",
            (RUNNING, worker_id, t, t + lease_s, row["id"]),
        )
        return _job(c.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())


def heartbeat(
    db: Database, job_id: str, worker_id: str, lease_s: int, now: float | None = None
) -> bool:
    """False = فقد العامل ملكية المهمة (انتهى إيجاره وأُسندت لغيره): يجب أن يتوقف عن تثبيت نتيجتها."""
    t = _now(now)
    with db.tx() as c:
        return (
            c.execute(
                "UPDATE jobs SET lease_expires=? WHERE id=? AND worker_id=? AND status=?",
                (t + lease_s, job_id, worker_id, RUNNING),
            ).rowcount
            > 0
        )


def complete(
    db: Database,
    job_id: str,
    worker_id: str,
    *,
    duration_s: float,
    formats: list[str],
    now: float | None = None,
) -> bool:
    """ثبّت النجاح وسجّل الاستهلاك (بالمدة الفعلية). False إن لم يعد العامل مالك المهمة."""
    t = _now(now)
    with db.tx() as c:
        row = c.execute(
            "SELECT user_id FROM jobs WHERE id=? AND worker_id=? AND status=?",
            (job_id, worker_id, RUNNING),
        ).fetchone()
        if row is None:
            return False
        c.execute(
            "UPDATE jobs SET status=?, finished_at=?, duration_s=?, result_formats=?, lease_expires=NULL"
            " WHERE id=?",
            (DONE, t, duration_s, json.dumps(formats), job_id),
        )
        c.execute(
            "INSERT OR IGNORE INTO usage (user_id, job_id, seconds, recorded_at, month) VALUES (?,?,?,?,?)",
            (row["user_id"], job_id, duration_s, t, month_of(t)),
        )
        return True


def fail(
    db: Database,
    job_id: str,
    worker_id: str,
    error: str,
    *,
    retryable: bool,
    max_attempts: int,
    now: float | None = None,
) -> str | None:
    """يعيد الحالة الجديدة (queued إن أُعيدت للمحاولة، failed إن لا)، أو None إن فُقدت الملكية."""
    t = _now(now)
    with db.tx() as c:
        row = c.execute(
            "SELECT attempts FROM jobs WHERE id=? AND worker_id=? AND status=?",
            (job_id, worker_id, RUNNING),
        ).fetchone()
        if row is None:
            return None
        if retryable and row["attempts"] < max_attempts:
            c.execute(
                "UPDATE jobs SET status=?, error=?, worker_id=NULL, lease_expires=NULL WHERE id=?",
                (QUEUED, error[:500], job_id),
            )
            return QUEUED
        c.execute(
            "UPDATE jobs SET status=?, error=?, finished_at=?, lease_expires=NULL WHERE id=?",
            (FAILED, error[:500], t, job_id),
        )
        return FAILED


def requeue_expired(db: Database, max_attempts: int, now: float | None = None) -> tuple[int, int]:
    """مهام عاملها مات (انتهى إيجارها): تعود للطابور، أو تفشل إن استُنفدت المحاولات. (أُعيدت، فشلت)."""
    t = _now(now)
    requeued = failed = 0
    with db.tx() as c:
        for r in c.execute(
            "SELECT id, attempts FROM jobs WHERE status=? AND lease_expires IS NOT NULL AND lease_expires<?",
            (RUNNING, t),
        ).fetchall():
            if r["attempts"] >= max_attempts:
                c.execute(
                    "UPDATE jobs SET status=?, error=?, finished_at=?, lease_expires=NULL WHERE id=?",
                    (FAILED, "انتهت مهلة المعالجة مراراً (توقف العامل)", t, r["id"]),
                )
                failed += 1
            else:
                c.execute(
                    "UPDATE jobs SET status=?, worker_id=NULL, lease_expires=NULL WHERE id=?",
                    (QUEUED, r["id"]),
                )
                requeued += 1
    return requeued, failed


def cancel(db: Database, user_id: str, job_id: str, now: float | None = None) -> str:
    """يلغي مهمة في الطابور فقط. المهمة الجارية لا تُقطع (الأنبوب لا يدعم المقاطعة الآمنة)."""
    t = _now(now)
    with db.tx() as c:
        row = c.execute(
            "SELECT status FROM jobs WHERE id=? AND user_id=?", (job_id, user_id)
        ).fetchone()
        if row is None:
            raise TranscriberError("not_found")
        if row["status"] == QUEUED:
            c.execute("UPDATE jobs SET status=?, finished_at=? WHERE id=?", (CANCELLED, t, job_id))
            return CANCELLED
        return row["status"]


def mark_purged(
    db: Database, job_id: str, user_id: str | None = None, now: float | None = None
) -> bool:
    """علّم بيانات مهمة منتهية كمحذوفة (الصف يبقى للتدقيق والفوترة؛ الملفات تُحذف خارجاً)."""
    q, args = "UPDATE jobs SET purged_at=? WHERE id=? AND purged_at IS NULL", [_now(now), job_id]
    if user_id is not None:
        q, args = q + " AND user_id=?", [*args, user_id]
    with db.tx() as c:
        return c.execute(q, args).rowcount > 0


def get_job(db: Database, job_id: str, user_id: str | None = None) -> Job | None:
    q, args = "SELECT * FROM jobs WHERE id=?", [job_id]
    if user_id is not None:
        q, args = q + " AND user_id=?", [job_id, user_id]
    with db.connect() as c:
        row = c.execute(q, args).fetchone()
    return _job(row) if row else None


def list_jobs(db: Database, user_id: str, limit: int = 50, offset: int = 0) -> list[Job]:
    with db.connect() as c:
        rows = c.execute(
            "SELECT * FROM jobs WHERE user_id=? ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            (user_id, limit, offset),
        ).fetchall()
    return [_job(r) for r in rows]


def queue_position(db: Database, job: Job) -> int | None:
    if job.status != QUEUED:
        return None
    with db.connect() as c:
        return int(
            c.execute(
                "SELECT COUNT(*) FROM jobs WHERE status=? AND (created_at<? OR (created_at=? AND rowid<"
                "(SELECT rowid FROM jobs WHERE id=?)))",
                (QUEUED, job.created_at, job.created_at, job.id),
            ).fetchone()[0]
        )


def user_usage(db: Database, user: User, month: str) -> dict[str, Any]:
    with db.connect() as c:
        used = used_seconds(c, user.id, month)
        reserved = reserved_seconds(c, user.id)
        u = c.execute("SELECT monthly_minutes FROM users WHERE id=?", (user.id,)).fetchone()
    limit = u["monthly_minutes"]
    return {
        "month": month,
        "used_minutes": round(used / 60, 2),
        "reserved_minutes": round(reserved / 60, 2),
        "monthly_minutes": limit,
        "remaining_minutes": None
        if limit is None
        else round(max(0.0, limit - (used + reserved) / 60), 2),
    }


def usage_report(db: Database, month: str) -> list[dict[str, Any]]:
    """استهلاك كل مستخدم في شهر: مصدر الفوترة (يُغذّى لنظام الدفع الذي تختاره)."""
    with db.connect() as c:
        rows = c.execute(
            "SELECT u.id AS user_id, u.name, COUNT(g.id) AS jobs, COALESCE(SUM(g.seconds),0) AS seconds"
            " FROM users u LEFT JOIN usage g ON g.user_id=u.id AND g.month=?"
            " GROUP BY u.id ORDER BY seconds DESC",
            (month,),
        ).fetchall()
    return [
        {"user_id": r["user_id"], "name": r["name"], "jobs": r["jobs"],
         "minutes": round(r["seconds"] / 60, 2)}
        for r in rows
    ]  # fmt: skip


def stats(db: Database, now: float | None = None) -> dict[str, Any]:
    t = _now(now)
    with db.connect() as c:
        by_status = {
            r["status"]: r["n"]
            for r in c.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
        }
        failed_24h = c.execute(
            "SELECT COUNT(*) FROM jobs WHERE status=? AND finished_at>=?", (FAILED, t - 86400)
        ).fetchone()[0]
        oldest = c.execute("SELECT MIN(created_at) FROM jobs WHERE status=?", (QUEUED,)).fetchone()[
            0
        ]
    return {
        "by_status": by_status,
        "failed_last_24h": failed_24h,
        "oldest_queued_age_s": None if oldest is None else t - oldest,
    }
