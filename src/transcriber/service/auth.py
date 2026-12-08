"""مستخدمون ومفاتيح API. المفتاح الخام يُعرض مرة واحدة ولا يُخزَّن: نخزّن sha256 فقط.

المفاتيح عشوائية عالية الإنتروبيا (256 بت) فلا حاجة لـ bcrypt/argon2 (تلك لكلمات مرور البشر).
"""

from __future__ import annotations

import hashlib
import secrets
import time
import uuid
from dataclasses import dataclass

from transcriber.errors import TranscriberError
from transcriber.service.db import Database
from transcriber.service.settings import Quotas

KEY_PREFIX = "ytt_"
LAST_USED_GRANULARITY_S = 60  # لا نكتب last_used عند كل طلب


@dataclass(frozen=True)
class User:
    id: str
    name: str
    role: str
    active: bool
    monthly_minutes: float | None
    max_file_minutes: float | None
    max_concurrent_jobs: int

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _user(row) -> User:  # type: ignore[no-untyped-def]
    return User(
        row["id"], row["name"], row["role"], bool(row["active"]),
        row["monthly_minutes"], row["max_file_minutes"], row["max_concurrent_jobs"],
    )  # fmt: skip


def create_user(
    db: Database,
    name: str,
    *,
    role: str = "user",
    quotas: Quotas | None = None,
    now: float | None = None,
) -> User:
    if role not in ("user", "admin"):
        raise TranscriberError(f"دور غير معروف: {role}")
    if not name.strip():
        raise TranscriberError("اسم المستخدم فارغ")
    q = quotas or Quotas()
    uid = uuid.uuid4().hex
    with db.tx() as c:
        c.execute(
            "INSERT INTO users (id, name, role, monthly_minutes, max_file_minutes,"
            " max_concurrent_jobs, created_at) VALUES (?,?,?,?,?,?,?)",
            (uid, name.strip(), role, q.monthly_minutes, q.max_file_minutes, q.max_concurrent_jobs,
             int(now if now is not None else time.time())),
        )  # fmt: skip
        row = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    return _user(row)


def create_api_key(db: Database, user_id: str, now: float | None = None) -> tuple[str, str]:
    """يعيد (المفتاح الخام، معرّف المفتاح). الخام لا يمكن استرجاعه لاحقاً."""
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    kid = uuid.uuid4().hex
    with db.tx() as c:
        if c.execute("SELECT 1 FROM users WHERE id=?", (user_id,)).fetchone() is None:
            raise TranscriberError(f"مستخدم غير موجود: {user_id}")
        c.execute(
            "INSERT INTO api_keys (id, user_id, prefix, key_hash, created_at) VALUES (?,?,?,?,?)",
            (kid, user_id, key[:12], hash_key(key), int(now if now is not None else time.time())),
        )
    return key, kid


def authenticate(db: Database, key: str, now: float | None = None) -> User | None:
    if not key.startswith(KEY_PREFIX):
        return None
    t = int(now if now is not None else time.time())
    with db.connect() as c:
        row = c.execute(
            "SELECT u.*, k.id AS key_id, k.last_used_at AS last_used FROM api_keys k"
            " JOIN users u ON u.id = k.user_id"
            " WHERE k.key_hash=? AND k.revoked_at IS NULL AND u.active=1",
            (hash_key(key),),
        ).fetchone()
        if row is None:
            return None
        if row["last_used"] is None or t - row["last_used"] >= LAST_USED_GRANULARITY_S:
            c.execute("UPDATE api_keys SET last_used_at=? WHERE id=?", (t, row["key_id"]))
    return _user(row)


def revoke_key(db: Database, key_id: str, now: float | None = None) -> bool:
    with db.tx() as c:
        cur = c.execute(
            "UPDATE api_keys SET revoked_at=? WHERE id=? AND revoked_at IS NULL",
            (int(now if now is not None else time.time()), key_id),
        )
        return cur.rowcount > 0


def set_user_active(db: Database, user_id: str, active: bool) -> bool:
    with db.tx() as c:
        return (
            c.execute("UPDATE users SET active=? WHERE id=?", (int(active), user_id)).rowcount > 0
        )


def get_user(db: Database, user_id: str) -> User | None:
    with db.connect() as c:
        row = c.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    return _user(row) if row else None


def list_users(db: Database) -> list[User]:
    with db.connect() as c:
        return [_user(r) for r in c.execute("SELECT * FROM users ORDER BY created_at")]
