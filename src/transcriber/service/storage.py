"""مسارات المهام على القرص، تسمية آمنة للملفات، وحذف البيانات بحسب سياسة الاحتفاظ.

الخصوصية: صوت العملاء يُحذف بعد المعالجة ما لم يوافق صاحبه صراحةً على استخدامه للتحسين.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from transcriber.ingest import slugify
from transcriber.service.db import Database
from transcriber.service.jobs import TERMINAL
from transcriber.service.settings import ServiceSettings


def safe_name(filename: str, allowed_ext: list[str]) -> tuple[str, str] | None:
    """(الجذع الآمن، الامتداد) أو None إن كان الامتداد غير مسموح. لا نثق بمسار المستخدم أبداً."""
    base = Path(filename.replace("\\", "/")).name  # يُسقط أي مسار مرسَل
    ext = Path(base).suffix.lower()
    if ext not in allowed_ext:
        return None
    return slugify(Path(base).stem, 60) or "audio", ext


class Storage:
    def __init__(self, data_dir: str | Path) -> None:
        self.root = Path(data_dir) / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def input_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "input"

    def work_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "work"

    def out_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "out"

    def purge(self, job_id: str) -> None:
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)

    def drop_audio(self, job_id: str) -> None:
        """احذف الصوت الأصلي والمحضَّر والمقاطع، وأبقِ المخرجات النصية."""
        shutil.rmtree(self.input_dir(job_id), ignore_errors=True)
        shutil.rmtree(self.work_dir(job_id), ignore_errors=True)


def purge_expired(db: Database, storage: Storage, settings: ServiceSettings, now: float) -> int:
    """احذف بيانات المهام المنتهية بعد مدة الاحتفاظ؛ المهام المتبرَّع بها للتدريب لها مدة أطول."""
    marks = ",".join("?" * len(TERMINAL))
    purged = 0
    with db.tx() as c:
        rows = c.execute(
            f"SELECT id, finished_at, training_consent FROM jobs WHERE status IN ({marks})"
            " AND purged_at IS NULL AND finished_at IS NOT NULL",
            TERMINAL,
        ).fetchall()
        for r in rows:
            keep_s = (
                settings.consented_retention_days * 86400
                if r["training_consent"]
                else settings.retention_hours * 3600
            )
            if now - r["finished_at"] >= keep_s:
                storage.purge(r["id"])
                c.execute("UPDATE jobs SET purged_at=? WHERE id=?", (int(now), r["id"]))
                purged += 1
    return purged
