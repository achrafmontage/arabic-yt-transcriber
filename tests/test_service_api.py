import json

import pytest

from conftest import needs_ffmpeg
from svc import Env
from transcriber.service import auth, jobs
from transcriber.service.api import RateLimiter, csv_safe

pytestmark = needs_ffmpeg


def test_health_endpoints_need_no_auth(env):
    assert env.client.get("/healthz").json() == {"status": "ok"}
    assert env.client.get("/readyz").json() == {"status": "ready"}


def test_authentication_errors_are_uniform_and_leak_nothing(env):
    r = env.client.get("/v1/jobs")
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert r.json()["error"]["code"] == "unauthorized"
    assert (
        env.client.get("/v1/jobs", headers=env.h("ytt_nope")).json()["error"]["code"]
        == "invalid_key"
    )
    _, key, kid = env.user()
    assert env.client.get("/v1/jobs", headers=env.h(key)).status_code == 200
    auth.revoke_key(env.db, kid)
    assert env.client.get("/v1/jobs", headers=env.h(key)).status_code == 401


def test_full_flow_upload_worker_download_and_audio_is_deleted(env):
    _, key, _ = env.user()
    r = env.upload(key, formats="srt,txt,json", glossary="الأربعين، النووية")
    assert r.status_code == 202, r.text
    job = r.json()
    assert (
        job["status"] == "queued"
        and job["queue_position"] == 0
        and job["filename"] == "lecture.wav"
    )
    assert (env.storage.input_dir(job["id"]) / "lecture.wav").exists()

    assert env.worker().run_once() is True
    done = env.client.get(f"/v1/jobs/{job['id']}", headers=env.h(key)).json()
    assert done["status"] == "done" and set(done["results"]) == {"srt", "txt", "json"}
    assert done["duration_minutes"] == pytest.approx(3 / 60, abs=0.01)

    srt = env.client.get(done["results"]["srt"], headers=env.h(key))
    assert srt.status_code == 200 and "السلام عليكم" in srt.text and "-->" in srt.text
    assert srt.headers["content-type"].startswith("application/x-subrip")
    assert srt.headers["x-content-type-options"] == "nosniff"
    assert "lecture.srt" in srt.headers["content-disposition"]
    txt = env.client.get(f"/v1/jobs/{job['id']}/result/txt", headers=env.h(key))
    assert "السلام عليكم" in txt.text
    assert json.loads(env.client.get(f"/v1/jobs/{job['id']}/result/json", headers=env.h(key)).text)[
        "segments"
    ]

    assert not env.storage.input_dir(job["id"]).exists()  # الصوت حُذف (لا موافقة تدريب)
    assert not env.storage.work_dir(job["id"]).exists()
    usage = env.client.get("/v1/usage", headers=env.h(key)).json()
    assert usage["used_minutes"] == pytest.approx(0.05, abs=0.02) and usage["reserved_minutes"] == 0


def test_training_consent_keeps_audio_for_review(env):
    _, key, _ = env.user()
    jid = env.upload(key, training_consent="true").json()["id"]
    env.worker().run_once()
    assert (env.storage.input_dir(jid) / "lecture.wav").exists() and env.storage.work_dir(
        jid
    ).exists()
    assert jobs.get_job(env.db, jid).training_consent is True


def test_users_cannot_see_or_touch_each_others_jobs(env):
    _, ka, _ = env.user("a")
    _, kb, _ = env.user("b")
    jid = env.upload(ka).json()["id"]
    env.worker().run_once()
    for method, path in (
        ("get", f"/v1/jobs/{jid}"),
        ("delete", f"/v1/jobs/{jid}"),
        ("get", f"/v1/jobs/{jid}/result/srt"),
    ):
        r = getattr(env.client, method)(path, headers=env.h(kb))
        assert (
            r.status_code == 404 and r.json()["error"]["code"] == "not_found"
        )  # لا 403: لا نكشف وجودها
    assert env.client.get("/v1/jobs", headers=env.h(kb)).json() == {"jobs": []}
    assert env.client.get(f"/v1/jobs/{jid}", headers=env.h(ka)).status_code == 200


@pytest.mark.parametrize(
    "form,code",
    [
        ({"formats": "pdf"}, 422),
        ({"mode": "creative"}, 422),
        ({"language": "Arabic!"}, 422),
        ({"diarize": "true"}, 422),  # معطّل في الخادم
        ({"url": "https://youtube.com/watch?v=x"}, 400),
    ],
)
def test_option_validation(env, form, code):
    _, key, _ = env.user()
    r = env.upload(key, **form)
    assert r.status_code == code and "error" in r.json()
    assert not any(env.storage.root.iterdir())  # لا ملفات يتيمة بعد الرفض


def test_upload_rejections_leave_no_orphan_files(env):
    _, key, _ = env.user()
    assert env.upload(key, name="virus.exe").status_code == 415
    assert env.upload(key, content=b"").status_code == 400
    bad = env.upload(key, content=b"this is not audio at all" * 100)
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "unreadable_media"
    assert not any(env.storage.root.iterdir())
    assert "etc" not in env.upload(key, name="../../etc/passwd.wav", content=b"x").text


def test_traversal_filename_is_neutralised(env):
    _, key, _ = env.user()
    job = env.upload(key, name="../../evil/../x.wav").json()
    assert job["filename"] == "x.wav"
    assert (env.storage.input_dir(job["id"]) / "x.wav").exists()


def test_too_large_upload_rejected_before_parsing(tmp_path):
    e = Env(tmp_path, max_upload_mb=1)
    _, key, _ = e.user()
    r = e.upload(key, content=b"\0" * (3 * 1024 * 1024))
    assert r.status_code == 413 and r.json()["error"]["code"] == "file_too_large"
    assert not any(e.storage.root.iterdir())


def test_glossary_limit(tmp_path):
    e = Env(tmp_path, max_glossary_terms=2)
    _, key, _ = e.user()
    assert e.upload(key, glossary="أ\nب\nج").status_code == 422
    assert e.upload(key, glossary="أ\nب").status_code == 202


def test_quota_errors_map_to_http_codes_and_do_not_orphan(tmp_path):
    e = Env(tmp_path)
    _, key, _ = e.user("small", monthly_minutes=0.1, max_file_minutes=0.01, max_concurrent_jobs=1)
    r = e.upload(key)
    assert r.status_code == 413 and r.json()["error"]["code"] == "file_too_long"
    assert not any(e.storage.root.iterdir())
    _, k2, _ = e.user("busy", max_concurrent_jobs=1)
    assert e.upload(k2).status_code == 202
    r = e.upload(k2)
    assert r.status_code == 429 and r.json()["error"]["code"] == "too_many_jobs"
    _, k3, _ = e.user("monthly", monthly_minutes=0.04, max_file_minutes=10)
    r = e.upload(k3)
    assert r.status_code == 403 and r.json()["error"]["code"] == "monthly_quota"
    assert len(list(e.storage.root.iterdir())) == 1  # مهمة k2 الناجحة فقط


def test_rate_limiter_unit_and_http(tmp_path):
    t = [1000.0]
    lim = RateLimiter(3, lambda: t[0])
    assert [lim.take("u") for _ in range(3)] == [0.0, 0.0, 0.0]
    wait = lim.take("u")
    assert wait == pytest.approx(20, abs=0.1)  # 3/دقيقة ← رمز كل 20ث
    t[0] += 20
    assert lim.take("u") == 0.0
    assert lim.take("other") == 0.0  # مستخدم آخر لا يتأثر

    e = Env(tmp_path, rate_limit_per_minute=2)
    _, key, _ = e.user()
    assert [e.client.get("/v1/jobs", headers=e.h(key)).status_code for _ in range(3)] == [
        200,
        200,
        429,
    ]
    r = e.client.get("/v1/jobs", headers=e.h(key))
    assert r.json()["error"]["code"] == "rate_limited" and int(r.headers["retry-after"]) >= 1


def test_delete_queued_done_and_running(env):
    _, key, _ = env.user()
    q = env.upload(key).json()["id"]
    assert env.client.delete(f"/v1/jobs/{q}", headers=env.h(key)).json() == {"status": "deleted"}
    assert jobs.get_job(env.db, q).status == "cancelled" and not env.storage.job_dir(q).exists()

    d = env.upload(key).json()["id"]
    env.worker().run_once()
    assert env.client.delete(f"/v1/jobs/{d}", headers=env.h(key)).status_code == 200
    r = env.client.get(f"/v1/jobs/{d}/result/srt", headers=env.h(key))
    assert r.status_code == 410 and r.json()["error"]["code"] == "expired"
    assert "results" not in env.client.get(f"/v1/jobs/{d}", headers=env.h(key)).json()
    with env.db.connect() as c:  # الفوترة تبقى رغم حذف الملفات
        assert c.execute("SELECT COUNT(*) FROM usage WHERE job_id=?", (d,)).fetchone()[0] == 1

    r_ = env.upload(key).json()["id"]
    jobs.claim_next(env.db, "w", 60)
    assert env.client.delete(f"/v1/jobs/{r_}", headers=env.h(key)).status_code == 409


def test_download_edge_cases(env):
    _, key, _ = env.user()
    jid = env.upload(key, formats="srt").json()["id"]
    assert (
        env.client.get(f"/v1/jobs/{jid}/result/srt", headers=env.h(key)).status_code == 409
    )  # لم تنتهِ
    env.worker().run_once()
    assert env.client.get(f"/v1/jobs/{jid}/result/srt", headers=env.h(key)).status_code == 200
    assert (
        env.client.get(f"/v1/jobs/{jid}/result/txt", headers=env.h(key)).status_code == 404
    )  # لم يُطلب
    assert env.client.get(f"/v1/jobs/{jid}/result/exe", headers=env.h(key)).status_code == 404
    assert env.client.get(
        f"/v1/jobs/{jid}/result/..%2F..%2Fetc", headers=env.h(key)
    ).status_code in (404, 422)


def test_listing_pagination_and_queue_positions(env):
    _, key, _ = env.user(max_concurrent_jobs=5)
    ids = [env.upload(key).json()["id"] for _ in range(3)]
    lst = env.client.get("/v1/jobs?limit=2", headers=env.h(key)).json()["jobs"]
    assert [j["id"] for j in lst] == [ids[2], ids[1]]
    assert [j["queue_position"] for j in lst] == [2, 1]
    assert len(env.client.get("/v1/jobs?limit=2&offset=2", headers=env.h(key)).json()["jobs"]) == 1
    assert len(env.client.get("/v1/jobs?limit=-5", headers=env.h(key)).json()["jobs"]) == 1  # يُقيَّد


def test_usage_endpoint_validates_month(env):
    _, key, _ = env.user()
    assert env.client.get("/v1/usage?month=2025-13", headers=env.h(key)).status_code == 422
    assert env.client.get("/v1/usage?month=2025-06", headers=env.h(key)).json()["used_minutes"] == 0


# ---------- المسؤول ----------


def test_admin_routes_require_admin_role(env):
    _, key, _ = env.user()
    calls = [
        ("post", "/v1/admin/users", {"json": {"name": "x"}}),
        ("get", "/v1/admin/stats", {}),
        ("get", "/v1/admin/usage", {}),
    ]
    for method, path, kwargs in calls:
        r = getattr(env.client, method)(path, headers=env.h(key), **kwargs)
        assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"


def test_admin_creates_user_with_quota_semantics_and_key_lifecycle(env):
    a = env.h(env.admin_key)
    u = env.client.post("/v1/admin/users", headers=a, json={"name": "عميل"}).json()
    assert u["monthly_minutes"] == 60 and u["max_concurrent_jobs"] == 3  # الافتراضي
    payload = {"name": "vip", "monthly_minutes": None, "max_concurrent_jobs": 9}
    big = env.client.post("/v1/admin/users", headers=a, json=payload).json()
    assert big["monthly_minutes"] is None and big["max_concurrent_jobs"] == 9  # null صريح = بلا حد
    assert (
        env.client.post(
            "/v1/admin/users", headers=a, json={"name": "x", "role": "root"}
        ).status_code
        == 422
    )
    assert env.client.post("/v1/admin/users", headers=a, json={"name": ""}).status_code == 422

    k = env.client.post(f"/v1/admin/users/{u['id']}/keys", headers=a).json()
    assert k["key"].startswith("ytt_")
    assert env.client.get("/v1/jobs", headers=env.h(k["key"])).status_code == 200
    assert env.client.delete(f"/v1/admin/keys/{k['key_id']}", headers=a).status_code == 200
    assert env.client.delete(f"/v1/admin/keys/{k['key_id']}", headers=a).status_code == 404
    assert env.client.get("/v1/jobs", headers=env.h(k["key"])).status_code == 401
    assert env.client.post("/v1/admin/users/nope/keys", headers=a).status_code == 404

    k2 = env.client.post(f"/v1/admin/users/{u['id']}/keys", headers=a).json()["key"]
    assert env.client.post(f"/v1/admin/users/{u['id']}/deactivate", headers=a).status_code == 200
    assert env.client.get("/v1/jobs", headers=env.h(k2)).status_code == 401


def test_admin_usage_json_csv_and_formula_injection(env):
    u, key, _ = env.user('=HYPERLINK("http://evil")')
    env.upload(key)
    env.worker().run_once()
    a = env.h(env.admin_key)
    month = jobs.month_of(__import__("time").time())
    data = env.client.get(f"/v1/admin/usage?month={month}", headers=a).json()
    row = next(r for r in data["users"] if r["user_id"] == u.id)
    assert row["jobs"] == 1 and row["minutes"] > 0
    csv_text = env.client.get(f"/v1/admin/usage?month={month}&format=csv", headers=a).text
    assert csv_text.splitlines()[0] == "month,user_id,name,jobs,minutes"
    assert "'=HYPERLINK" in csv_text and ",=HYPERLINK" not in csv_text  # لا حقن صيغ
    assert env.client.get("/v1/admin/usage?month=bad", headers=a).status_code == 422
    stats = env.client.get("/v1/admin/stats", headers=a).json()
    assert stats["by_status"]["done"] == 1 and stats["failed_last_24h"] == 0


def test_csv_safe_helper():
    assert [csv_safe(x) for x in ("=1", "+1", "-1", "@a", "ok", "")] == [
        "'=1",
        "'+1",
        "'-1",
        "'@a",
        "ok",
        "",
    ]
