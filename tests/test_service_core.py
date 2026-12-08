import threading
from pathlib import Path

import pytest

from transcriber.errors import TranscriberError
from transcriber.service import auth, jobs
from transcriber.service.db import Database
from transcriber.service.settings import Quotas, ServiceSettings, load_settings
from transcriber.service.storage import Storage, purge_expired, safe_name

T0 = 1_750_000_000  # ثابت: 2025-06-15 UTC تقريباً


@pytest.fixture()
def db(tmp_path):
    return Database(tmp_path / "s.db")


def _user(db, name="u", **q):
    return auth.create_user(db, name, quotas=Quotas(**q) if q else None, now=T0)


def _enqueue(db, user, jid, minutes=1.0, now=T0, **kw):
    return jobs.enqueue(db, user, job_id=jid, filename="a.wav", input_path=f"/x/{jid}.wav",
                        options={}, duration_s=minutes * 60, now=now, **kw)  # fmt: skip


# ---------- المصادقة ----------


def test_keys_are_hashed_never_stored_and_authenticate(db, tmp_path):
    u = _user(db)
    key, kid = auth.create_api_key(db, u.id, now=T0)
    assert key.startswith("ytt_") and len(key) > 40
    raw = b"".join(p.read_bytes() for p in tmp_path.glob("s.db*"))
    assert key.encode() not in raw  # الخام لا يُخزَّن أبداً
    assert auth.authenticate(db, key, now=T0).id == u.id
    assert auth.authenticate(db, key + "x") is None and auth.authenticate(db, "bad") is None
    assert auth.authenticate(db, "ytt_" + "A" * 43) is None


def test_revoked_key_and_inactive_user_are_rejected(db):
    u = _user(db)
    key, kid = auth.create_api_key(db, u.id)
    assert auth.revoke_key(db, kid) and not auth.revoke_key(db, kid)
    assert auth.authenticate(db, key) is None
    k2, _ = auth.create_api_key(db, u.id)
    assert auth.authenticate(db, k2) is not None
    auth.set_user_active(db, u.id, False)
    assert auth.authenticate(db, k2) is None


def test_create_user_validation_and_roles(db):
    with pytest.raises(TranscriberError):
        auth.create_user(db, "x", role="root")
    with pytest.raises(TranscriberError):
        auth.create_user(db, "   ")
    with pytest.raises(TranscriberError, match="غير موجود"):
        auth.create_api_key(db, "nope")
    assert auth.create_user(db, "boss", role="admin").is_admin and not _user(db).is_admin
    assert len(auth.list_users(db)) == 2


def test_last_used_is_throttled(db):
    u = _user(db)
    key, kid = auth.create_api_key(db, u.id, now=T0)
    auth.authenticate(db, key, now=T0)
    auth.authenticate(db, key, now=T0 + 10)  # أقل من 60ث: لا كتابة جديدة

    def last():
        with db.connect() as c:
            return c.execute("SELECT last_used_at FROM api_keys WHERE id=?", (kid,)).fetchone()[0]

    assert last() == T0
    auth.authenticate(db, key, now=T0 + 120)
    assert last() == T0 + 120


# ---------- الحصص ----------


def test_enqueue_quota_rules(db):
    u = _user(db, monthly_minutes=30, max_file_minutes=20, max_concurrent_jobs=2)
    with pytest.raises(jobs.QuotaError) as e:
        _enqueue(db, u, "j0", minutes=25)
    assert e.value.code == "file_too_long"
    _enqueue(db, u, "j1", minutes=15)
    _enqueue(db, u, "j2", minutes=10)
    with pytest.raises(jobs.QuotaError) as e:
        _enqueue(db, u, "j3", minutes=1)
    assert e.value.code == "too_many_jobs"
    assert jobs.get_job(db, "j3") is None  # الرفض لا يترك أثراً


def test_monthly_quota_counts_reserved_and_billed_minutes(db):
    u = _user(db, monthly_minutes=30, max_file_minutes=None, max_concurrent_jobs=10)
    _enqueue(db, u, "j1", minutes=20)
    with pytest.raises(jobs.QuotaError) as e:  # 20 محجوزة + 15 > 30 رغم أن شيئاً لم يُفوتَر بعد
        _enqueue(db, u, "j2", minutes=15)
    assert e.value.code == "monthly_quota" and "حجز" in str(e.value)
    _enqueue(db, u, "j3", minutes=10)  # 30 بالضبط مسموح


def test_unlimited_quotas_and_inactive_account(db):
    u = _user(db, monthly_minutes=None, max_file_minutes=None, max_concurrent_jobs=50)
    _enqueue(db, u, "big", minutes=100000)
    auth.set_user_active(db, u.id, False)
    with pytest.raises(jobs.QuotaError) as e:
        _enqueue(db, u, "x")
    assert e.value.code == "inactive"


def test_quota_uses_current_db_limits_not_stale_user_object(db):
    u = _user(db, monthly_minutes=100)
    with db.tx() as c:
        c.execute("UPDATE users SET monthly_minutes=5 WHERE id=?", (u.id,))
    with pytest.raises(jobs.QuotaError):  # كائن u قديم (100) لكن DB يقول 5
        _enqueue(db, u, "j", minutes=10)


def test_concurrent_enqueues_cannot_overshoot_monthly_quota(db):
    """سباق حقيقي: 8 خيوط × 10 دقائق لحصة 30 دقيقة ← 3 ناجحة بالضبط، لا 4 ولا 8."""
    u = _user(db, monthly_minutes=30, max_file_minutes=None, max_concurrent_jobs=100)
    results: list[str] = []
    barrier = threading.Barrier(8)

    def go(i):
        barrier.wait()
        try:
            _enqueue(db, u, f"r{i}", minutes=10)
            results.append("ok")
        except jobs.QuotaError as e:
            results.append(e.code)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count("ok") == 3 and results.count("monthly_quota") == 5


# ---------- الطابور ----------


def test_claim_is_fair_across_users_then_fifo(db):
    a, b = _user(db, "a", max_concurrent_jobs=10), _user(db, "b", max_concurrent_jobs=10)
    for i in range(3):
        _enqueue(db, a, f"a{i}", now=T0 + i)
    _enqueue(db, b, "b0", now=T0 + 10)  # أحدث من كل مهام a
    first = jobs.claim_next(db, "w1", 300, now=T0 + 20)
    assert first.id == "a0"  # لا أحد لديه جارٍ: الأقدم
    second = jobs.claim_next(db, "w2", 300, now=T0 + 21)
    assert second.id == "b0"  # a لديه مهمة جارية، فـ b أولى رغم أنها أحدث
    third = jobs.claim_next(db, "w3", 300, now=T0 + 22)
    assert third.id == "a1" and jobs.claim_next(db, "w4", 300, now=T0 + 23).id == "a2"
    assert jobs.claim_next(db, "w5", 300) is None


def test_claim_sets_lease_attempts_and_status(db):
    u = _user(db)
    _enqueue(db, u, "j")
    j = jobs.claim_next(db, "w1", 300, now=T0 + 5)
    assert (j.status, j.worker_id, j.attempts, j.started_at, j.lease_expires) == (
        "running", "w1", 1, T0 + 5, T0 + 305,
    )  # fmt: skip


def test_concurrent_workers_never_claim_the_same_job(db):
    u = _user(db, max_concurrent_jobs=100, monthly_minutes=None)
    for i in range(12):
        _enqueue(db, u, f"j{i}", minutes=1)
    claimed: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def worker(w):
        barrier.wait()
        while (j := jobs.claim_next(db, f"w{w}", 300)) is not None:
            with lock:
                claimed.append(j.id)

    ts = [threading.Thread(target=worker, args=(w,)) for w in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(claimed) == sorted(f"j{i}" for i in range(12))  # كل مهمة مرة واحدة بالضبط


def test_heartbeat_extends_lease_only_for_owner(db):
    _enqueue(db, _user(db), "j")
    jobs.claim_next(db, "w1", 100, now=T0)
    assert jobs.heartbeat(db, "j", "w1", 100, now=T0 + 60)
    assert jobs.get_job(db, "j").lease_expires == T0 + 160
    assert not jobs.heartbeat(db, "j", "other", 100, now=T0 + 61)


def test_complete_records_actual_duration_once_and_only_for_owner(db):
    u = _user(db)
    _enqueue(db, u, "j", minutes=5)
    jobs.claim_next(db, "w1", 100, now=T0)
    assert not jobs.complete(db, "j", "intruder", duration_s=1, formats=["srt"], now=T0)
    assert jobs.complete(db, "j", "w1", duration_s=222.0, formats=["srt", "txt"], now=T0 + 50)
    assert not jobs.complete(
        db, "j", "w1", duration_s=222.0, formats=["srt"], now=T0 + 51
    )  # لا تكرار
    j = jobs.get_job(db, "j")
    assert j.status == "done" and j.duration_s == 222.0 and j.result_formats == ["srt", "txt"]
    with db.connect() as c:
        rows = c.execute("SELECT seconds, month FROM usage").fetchall()
    assert [(r["seconds"], r["month"]) for r in rows] == [(222.0, "2025-06")]  # الفعلية لا المقدَّرة


def test_failed_jobs_are_not_billed_and_retry_logic(db):
    u = _user(db)
    _enqueue(db, u, "j", minutes=5)
    jobs.claim_next(db, "w1", 100, now=T0)
    assert jobs.fail(db, "j", "w1", "oom", retryable=True, max_attempts=3, now=T0) == "queued"
    jobs.claim_next(db, "w2", 100, now=T0 + 1)
    jobs.fail(db, "j", "w2", "oom", retryable=True, max_attempts=3, now=T0 + 1)
    jobs.claim_next(db, "w3", 100, now=T0 + 2)
    assert jobs.fail(db, "j", "w3", "oom", retryable=True, max_attempts=3, now=T0 + 2) == "failed"
    assert jobs.get_job(db, "j").error == "oom" and jobs.get_job(db, "j").attempts == 3
    with db.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM usage").fetchone()[0] == 0
    _enqueue(db, u, "k", minutes=1)
    jobs.claim_next(db, "w1", 100)
    assert jobs.fail(db, "k", "w1", "x" * 900, retryable=False, max_attempts=3) == "failed"
    assert len(jobs.get_job(db, "k").error) == 500  # الخطأ يُقصّ
    assert (
        jobs.fail(db, "k", "w1", "again", retryable=False, max_attempts=3) is None
    )  # فُقدت الملكية


def test_dead_worker_jobs_are_requeued_then_eventually_failed(db):
    u = _user(db, max_concurrent_jobs=10)
    _enqueue(db, u, "dead")
    _enqueue(db, u, "alive", now=T0 + 1)
    jobs.claim_next(db, "w1", 60, now=T0)
    jobs.claim_next(db, "w2", 600, now=T0)
    assert jobs.requeue_expired(db, 3, now=T0 + 100) == (1, 0)  # dead انتهى إيجاره، alive لا
    assert (
        jobs.get_job(db, "dead").status == "queued"
        and jobs.get_job(db, "alive").status == "running"
    )
    for attempt in (2, 3):
        jobs.claim_next(db, f"w{attempt + 5}", 60, now=T0 + 200 * attempt)
        jobs.heartbeat(db, "alive", "w2", 600, now=T0 + 200 * attempt)  # alive حي ينبض
        res = jobs.requeue_expired(db, 3, now=T0 + 200 * attempt + 100)
    assert res == (0, 1)  # المحاولة الثالثة استُنفدت
    assert jobs.get_job(db, "dead").status == "failed" and "توقف" in jobs.get_job(db, "dead").error


def test_cancel_only_queued_and_only_own(db):
    a, b = _user(db, "a"), _user(db, "b")
    _enqueue(db, a, "q")
    _enqueue(db, a, "r", now=T0 + 1)
    jobs.claim_next(db, "w", 60, now=T0 + 2)  # الأقدم "q" يصير جارياً
    assert jobs.cancel(db, a.id, "q") == "running"  # لا تُقطع الجارية
    assert jobs.cancel(db, a.id, "r") == "cancelled"
    with pytest.raises(TranscriberError, match="not_found"):
        jobs.cancel(db, b.id, "q")  # ليست له


def test_queue_position_and_listing_order(db):
    u = _user(db, max_concurrent_jobs=10)
    for i in range(3):
        _enqueue(db, u, f"j{i}", now=T0 + i)
    assert [jobs.queue_position(db, jobs.get_job(db, f"j{i}")) for i in range(3)] == [0, 1, 2]
    assert [j.id for j in jobs.list_jobs(db, u.id)] == ["j2", "j1", "j0"]
    assert [j.id for j in jobs.list_jobs(db, u.id, limit=1, offset=1)] == ["j1"]
    jobs.claim_next(db, "w", 60)
    assert jobs.queue_position(db, jobs.get_job(db, "j0")) is None


def test_usage_views_and_month_boundary(db):
    u = _user(db, monthly_minutes=100, max_concurrent_jobs=10)
    jan31, feb1 = 1_769_900_000, 1_769_900_000 + 20000  # يعبران حدّ الشهر
    assert jobs.month_of(jan31) != jobs.month_of(feb1)
    for jid, ts in (("a", jan31), ("b", feb1)):
        _enqueue(db, u, jid, minutes=10, now=ts)
        jobs.claim_next(db, "w", 60, now=ts)
        jobs.complete(db, jid, "w", duration_s=600, formats=[], now=ts)
    assert jobs.user_usage(db, u, jobs.month_of(jan31))["used_minutes"] == 10
    assert jobs.user_usage(db, u, jobs.month_of(feb1))["used_minutes"] == 10
    _enqueue(db, u, "c", minutes=5, now=feb1)
    now = jobs.user_usage(db, u, jobs.month_of(feb1))
    assert now["reserved_minutes"] == 5 and now["remaining_minutes"] == 85
    rep = jobs.usage_report(db, jobs.month_of(feb1))
    assert rep[0]["name"] == "u" and rep[0]["minutes"] == 10 and rep[0]["jobs"] == 1


def test_stats(db):
    u = _user(db, max_concurrent_jobs=10)
    _enqueue(db, u, "a", now=T0)
    _enqueue(db, u, "b", now=T0 + 1)
    jobs.claim_next(db, "w", 60, now=T0 + 2)
    jobs.fail(db, "a", "w", "x", retryable=False, max_attempts=3, now=T0 + 3)
    s = jobs.stats(db, now=T0 + 100)
    assert s["by_status"] == {"failed": 1, "queued": 1} and s["failed_last_24h"] == 1
    assert s["oldest_queued_age_s"] == 99


def test_mark_purged_is_idempotent_and_owner_scoped(db):
    a, b = _user(db, "a"), _user(db, "b")
    _enqueue(db, a, "j")
    assert not jobs.mark_purged(db, "j", b.id, now=T0)  # ليست له
    assert jobs.mark_purged(db, "j", a.id, now=T0) and not jobs.mark_purged(
        db, "j", a.id, now=T0 + 1
    )
    assert jobs.get_job(db, "j").purged_at == T0


# ---------- التخزين والإعدادات ----------


def test_safe_name_blocks_traversal_and_bad_extensions():
    allowed = [".wav", ".mp3"]
    assert safe_name("../../etc/passwd.wav", allowed) == ("passwd", ".wav")
    assert safe_name("C:\\evil\\درس عربي.MP3", allowed) == ("درس_عربي", ".mp3")
    assert safe_name("virus.exe", allowed) is None and safe_name("noext", allowed) is None
    assert safe_name("???.wav", allowed) == ("audio", ".wav")
    assert len(safe_name("x" * 200 + ".wav", allowed)[0]) == 60


def test_purge_respects_retention_and_consent(db, tmp_path):
    st, s = Storage(tmp_path), ServiceSettings(retention_hours=1, consented_retention_days=2)
    u = _user(db, max_concurrent_jobs=10, monthly_minutes=None)
    # حالات مضبوطة مباشرة: (المعرّف، متبرَّع؟، الحالة، وقت الانتهاء)
    cases = [
        ("plain", False, "done", T0),  # ساعتان مضت > ساعة ← يُحذف
        ("consent", True, "done", T0),  # متبرَّع به: يوماً بعد يومين ← يبقى
        ("fresh", False, "done", T0 + 7000),  # أقل من ساعة ← يبقى
        ("failed", False, "failed", T0),  # الفاشلة تُحذف كالناجحة
        ("running", False, "running", None),  # غير منتهية ← لا تُمَسّ أبداً
    ]
    for jid, consent, status, fin in cases:
        _enqueue(db, u, jid, training_consent=consent)
        st.out_dir(jid).mkdir(parents=True)
        (st.out_dir(jid) / "a.txt").write_text("x")
        with db.tx() as c:
            c.execute("UPDATE jobs SET status=?, finished_at=? WHERE id=?", (status, fin, jid))

    assert purge_expired(db, st, s, T0 + 7200) == 2  # plain + failed فقط
    exists = {jid: st.job_dir(jid).exists() for jid, *_ in cases}
    assert exists == {
        "plain": False,
        "consent": True,
        "fresh": True,
        "failed": False,
        "running": True,
    }
    assert jobs.get_job(db, "plain").purged_at == T0 + 7200
    assert jobs.get_job(db, "consent").purged_at is None
    assert purge_expired(db, st, s, T0 + 7200) == 0  # لا حذف مزدوج

    assert purge_expired(db, st, s, T0 + 3 * 86400) == 2  # الآن consent وfresh (مضى > ساعة)
    assert jobs.get_job(db, "consent").purged_at is not None and not st.job_dir("consent").exists()
    assert st.job_dir("running").exists()


def test_drop_audio_keeps_outputs(tmp_path):
    st = Storage(tmp_path)
    for d in (st.input_dir("j"), st.work_dir("j"), st.out_dir("j")):
        d.mkdir(parents=True)
        (d / "f").write_text("x")
    st.drop_audio("j")
    assert not st.input_dir("j").exists() and not st.work_dir("j").exists()
    assert (st.out_dir("j") / "f").exists()


def test_settings_defaults_yaml_env_and_errors(tmp_path, monkeypatch):
    s = load_settings()
    assert s.allow_diarization is False and ".exe" not in s.allowed_extensions
    f = tmp_path / "s.yaml"
    f.write_text("max_upload_mb: 50\ndefault_quotas: {monthly_minutes: 99}\n", encoding="utf-8")
    monkeypatch.setenv("YTT_DATA_DIR", str(tmp_path / "d"))
    s = load_settings(f)
    assert (
        s.max_upload_mb == 50
        and s.default_quotas.monthly_minutes == 99
        and s.data_dir.endswith("/d")
    )
    assert s.db_path == Path(tmp_path / "d" / "service.db")
    with pytest.raises(TranscriberError, match="غير موجود"):
        load_settings(tmp_path / "nope.yaml")
    f.write_text("typo_key: 1\n", encoding="utf-8")
    with pytest.raises(TranscriberError, match="غير صالحة"):
        load_settings(f)
