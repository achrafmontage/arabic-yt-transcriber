"""SQLite (stdlib) بوضع WAL: يكفي جهاز GPU واحداً بلا خادم إضافي، وقابل للترقية إلى Postgres لاحقاً.

اتصال جديد لكل عملية (رخيص) ومعاملات BEGIN IMMEDIATE حيث يهم السباق (الحصص، اختيار المهمة).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'user',
    active INTEGER NOT NULL DEFAULT 1,
    monthly_minutes REAL, max_file_minutes REAL, max_concurrent_jobs INTEGER NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id),
    prefix TEXT NOT NULL, key_hash TEXT NOT NULL UNIQUE,
    created_at INTEGER NOT NULL, revoked_at INTEGER, last_used_at INTEGER
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id),
    status TEXT NOT NULL, filename TEXT NOT NULL, input_path TEXT NOT NULL,
    options TEXT NOT NULL DEFAULT '{}', duration_s REAL NOT NULL,
    training_consent INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL, started_at INTEGER, finished_at INTEGER,
    lease_expires INTEGER, worker_id TEXT, attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT, result_formats TEXT NOT NULL DEFAULT '[]', purged_at INTEGER
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, created_at);
CREATE INDEX IF NOT EXISTS jobs_user ON jobs(user_id, created_at);
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL REFERENCES users(id),
    job_id TEXT NOT NULL UNIQUE,  -- UNIQUE: إعادة المحاولة لا تفوتر مرتين
    seconds REAL NOT NULL, recorded_at INTEGER NOT NULL, month TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_user_month ON usage(user_id, month);
"""


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)  # معاملات يدوية
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=10000")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """معاملة بقفل كتابة فوري: تمنع سباق «افحص الحصة ثم أدرج»."""
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")
