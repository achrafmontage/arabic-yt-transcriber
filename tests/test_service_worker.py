import threading
import time

import pytest

from conftest import needs_ffmpeg
from svc import FakeASR
from transcriber.errors import AudioError, TranscriberError
from transcriber.service import auth, jobs
from transcriber.service.worker import Worker, job_overrides, sanitize_error

pytestmark = needs_ffmpeg


def _submit(env, key, **form):
    r = env.upload(key, **form)
    assert r.status_code == 202, r.text
    return r.json()["id"]


# ---------- ترجمة خيارات المستخدم إلى إعدادات الأنبوب ----------


def test_job_overrides_apply_user_options_but_never_server_controlled_ones(env):
    s = env.settings
    o = job_overrides(
        {"formats": ["srt", "exe"], "language": "ar", "mode": "clean", "diarize": True},
        "/o",
        "/w",
        s,
    )
    assert o["export"] == {"output_dir": "/o", "formats": ["srt"]}  # صيغة غير مسموحة تُسقط
    assert o["writing_policy"] == {"mode": "clean"} and o["asr"] == {"language": "ar"}
    assert "diarization" not in o  # الخادم لا يسمح به
    assert o["ingest"] == {"workdir": "/w"}
    for forbidden in ("routing", "postprocess"):
        assert forbidden not in o  # النموذج والـ routing قرار الخادم وحده
    s2 = s.model_copy(update={"allow_diarization": True})
    assert job_overrides({"diarize": True}, "/o", "/w", s2)["diarization"] == {"enabled": True}
    d = job_overrides({}, "/o", "/w", s)
    assert d["export"]["formats"] == s.default_formats and "asr" not in d


def test_options_and_glossary_reach_the_pipeline(env):
    _, key, _ = env.user()
    jid = _submit(
        env, key, formats="vtt", mode="clean", language="ar", glossary="الشاطبي،الموافقات"
    )
    seen = {}

    def spy(source, cfg, **kw):
        seen.update(cfg=cfg, glossary=kw["glossary"], backend=kw["backend"], out=kw["out_dir"])
        raise TranscriberError("stop here")

    env.worker(pipeline=spy).run_once()
    assert seen["cfg"].writing_policy.mode == "clean" and seen["cfg"].export.formats == ["vtt"]
    assert seen["cfg"].asr.language == "ar" and seen["cfg"].vad.backend == "energy"  # من ملف الخادم
    assert seen["glossary"].terms == ["الشاطبي", "الموافقات"]
    assert str(seen["out"]).endswith(f"{jid}/out")


# ---------- الفشل: من المستخدم مقابل العابر ----------


def test_user_error_fails_immediately_without_retry_and_is_not_billed(env):
    _, key, _ = env.user()
    jid = _submit(env, key)

    def boom(*a, **k):
        raise AudioError(f"ffmpeg failed reading {env.settings.data_dir}/jobs/x/input/a.wav")

    w = env.worker(pipeline=boom)
    assert w.run_once() is True
    j = jobs.get_job(env.db, jid)
    assert j.status == "failed" and j.attempts == 1  # لا إعادة محاولة
    assert env.settings.data_dir not in j.error and "<data>" in j.error  # لا تسريب لمسار الخادم
    assert not env.storage.input_dir(jid).exists()  # صوت مهمة فاشلة لا يُحتفظ به
    with env.db.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM usage").fetchone()[0] == 0
    assert w.run_once() is False  # لا شيء آخر في الطابور


def test_transient_error_is_retried_until_attempts_exhausted(env):
    _, key, _ = env.user()
    jid = _submit(env, key)
    calls = []

    def oom(*a, **k):
        calls.append(1)
        raise RuntimeError("CUDA out of memory")

    w = env.worker(pipeline=oom)
    states = []
    for _ in range(5):
        if not w.run_once():
            break
        states.append(jobs.get_job(env.db, jid).status)
    assert states == ["queued", "queued", "failed"] and len(calls) == env.settings.max_attempts == 3
    j = jobs.get_job(env.db, jid)
    assert j.error.startswith("RuntimeError: CUDA out of memory") and j.attempts == 3


def test_transient_failure_then_success_bills_once(env):
    _, key, _ = env.user()
    jid = _submit(env, key)
    real = env.worker()
    n = {"i": 0}

    def flaky(source, cfg, **kw):
        n["i"] += 1
        if n["i"] == 1:
            raise RuntimeError("transient")
        from transcriber.pipeline import run_pipeline

        return run_pipeline(source, cfg, **kw)

    w = Worker(env.db, env.storage, env.settings, backend=real.backend, pipeline=flaky)
    w.run_once()
    assert jobs.get_job(env.db, jid).status == "queued"
    w.run_once()
    j = jobs.get_job(env.db, jid)
    assert j.status == "done" and j.attempts == 2
    with env.db.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM usage WHERE job_id=?", (jid,)).fetchone()[0] == 1


# ---------- الإيجار والملكية ----------


def test_heartbeat_thread_renews_lease_during_long_processing(env):
    _, key, _ = env.user()
    jid = _submit(env, key)
    obs = {}

    def slow(source, cfg, **kw):
        obs["first"] = jobs.get_job(env.db, jid).lease_expires
        time.sleep(2.2)  # أكثر من ثانيتين: الإيجار يُحسب بالثواني الصحيحة
        obs["later"] = jobs.get_job(env.db, jid).lease_expires
        raise TranscriberError("done sleeping")

    env.worker(pipeline=slow).run_once()
    assert obs["later"] > obs["first"]  # النبضات جدّدته أثناء العمل


def test_lost_lease_means_no_commit_and_no_double_billing(env):
    """A بطيء فانتهى إيجاره وتولّى B المهمة؛ A لا يجوز أن يثبّت نتيجته ولا يحذف صوت B."""
    _, key, _ = env.user()
    jid = _submit(env, key)
    a = env.worker(worker_id="A")
    stolen = {}

    def slow_then_stolen(source, cfg, **kw):
        future = time.time() + 10_000  # ينتهي إيجار A فتعود المهمة ويستلمها B
        jobs.requeue_expired(env.db, 3, now=future)
        got = jobs.claim_next(env.db, "B", 300, now=future)
        stolen["worker"] = got.worker_id if got else None
        from transcriber.pipeline import run_pipeline

        return run_pipeline(source, cfg, **kw)  # A يكمل عمله ظاناً أنه المالك

    a._pipeline = slow_then_stolen
    job = jobs.claim_next(env.db, "A", 300)
    assert a.process(job) == "lost"  # لم يثبّت شيئاً
    assert stolen["worker"] == "B"
    j = jobs.get_job(env.db, jid)
    assert j.status == "running" and j.worker_id == "B"  # ملكية B سليمة
    assert env.storage.input_dir(jid).exists()  # A لم يحذف الصوت من تحت B
    assert jobs.complete(env.db, jid, "B", duration_s=3.0, formats=["srt"])
    with env.db.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM usage WHERE job_id=?", (jid,)).fetchone()[0] == 1


def test_dead_worker_job_is_recovered_by_another_worker(env):
    _, key, _ = env.user()
    jid = _submit(env, key)
    jobs.claim_next(env.db, "crashed", 60, now=time.time() - 1000)  # أخذها ومات بلا نبضات
    w = env.worker()
    assert w.run_once() is True  # requeue_expired ثم claim ثم معالجة
    j = jobs.get_job(env.db, jid)
    assert j.status == "done" and j.attempts == 2


# ---------- الأداء والحلقة ----------


def test_asr_backend_is_built_once_for_many_jobs(env, monkeypatch):
    user, key, _ = env.user(max_concurrent_jobs=5)
    for _ in range(3):
        _submit(env, key)
    built = []

    def fake_build(cfg):
        built.append(1)
        return FakeASR()

    import transcriber.service.worker as wmod

    monkeypatch.setattr(wmod, "build_asr", fake_build)
    w = Worker(env.db, env.storage, env.settings)  # بلا backend مُمرَّر: يبني بنفسه
    assert [w.run_once() for _ in range(4)] == [True, True, True, False]
    assert len(built) == 1  # تحميل النموذج مرة واحدة لا ثلاثاً
    assert all(
        j.status == "done" for j in jobs.list_jobs(env.db, auth.authenticate(env.db, key).id)
    )
    del user


def test_run_forever_processes_then_stops_cleanly(env):
    _, key, _ = env.user()
    jid = _submit(env, key)
    w = env.worker()
    t = threading.Thread(target=w.run_forever, kwargs={"poll_s": 0.05, "purge_every_s": 0.05})
    t.start()
    deadline = time.time() + 20
    while jobs.get_job(env.db, jid).status != "done" and time.time() < deadline:
        time.sleep(0.05)
    w.stop()
    t.join(timeout=5)
    assert not t.is_alive() and jobs.get_job(env.db, jid).status == "done"


def test_sanitize_error_hides_server_paths(env):
    root = env.settings.data_dir
    msg = sanitize_error(f"cannot open {root}/jobs/a/input/x.wav: {'y' * 900}", env.settings)
    assert root not in msg and "<data>/jobs/a/input/x.wav" in msg and len(msg) == 500


def test_single_sequential_worker_processes_in_fifo_order(env):
    """بعامل واحد متسلسل لا توجد مهمة «جارية» وقت الاختيار، فالترتيب FIFO. العدالة تظهر مع عدة
    عمّال متزامنين (مغطّاة في test_service_core: test_claim_is_fair_across_users_then_fifo)."""
    _, ka, _ = env.user("a", max_concurrent_jobs=5)
    _, kb, _ = env.user("b", max_concurrent_jobs=5)
    a_ids = [_submit(env, ka) for _ in range(3)]
    b_id = _submit(env, kb)
    order = []
    w = env.worker()
    orig = w.process
    w.process = lambda job: (order.append(job.id), orig(job))[1]  # type: ignore[method-assign]
    while w.run_once():
        pass
    assert order == [*a_ids, b_id]


def test_pipeline_receives_real_audio_and_produces_all_requested_formats(env):
    pytest.importorskip("docx")
    _, key, _ = env.user()
    jid = _submit(env, key, formats="srt,vtt,txt,json,docx")
    env.worker().run_once()
    j = jobs.get_job(env.db, jid)
    assert j.status == "done" and set(j.result_formats) == {"srt", "vtt", "txt", "json", "docx"}
    for f in j.result_formats:
        assert list(env.storage.out_dir(jid).glob(f"*.{f}")), f
