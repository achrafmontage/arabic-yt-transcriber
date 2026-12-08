import json
import socket
import threading
import time

import httpx
import pytest
import yaml

from conftest import needs_ffmpeg
from svc import Env, make_settings
from transcriber.cli import main
from transcriber.service import auth, jobs
from transcriber.service.api import create_app
from transcriber.service.db import Database


def _settings_file(tmp_path):
    s = make_settings(tmp_path)
    f = tmp_path / "service.yaml"
    f.write_text(yaml.safe_dump(json.loads(s.model_dump_json())), encoding="utf-8")
    return f, s


def _run(f, *args):
    return main(["service", "--settings", str(f), *args])


def test_init_create_user_prints_key_once_and_stores_only_hash(tmp_path, capsys):
    f, s = _settings_file(tmp_path)
    assert _run(f, "init") == 0 and s.db_path.exists()
    code = _run(
        f, "create-user", "--name", "شركة", "--monthly-minutes", "100", "--max-concurrent-jobs", "7"
    )
    assert code == 0
    out = capsys.readouterr().out
    key = next(line for line in out.splitlines() if line.startswith("ytt_"))
    db = Database(s.db_path)
    user = auth.authenticate(db, key)
    assert user.name == "شركة" and user.monthly_minutes == 100 and user.max_concurrent_jobs == 7
    assert user.max_file_minutes == s.default_quotas.max_file_minutes  # الافتراضي حيث لم يُحدَّد
    assert key.encode() not in s.db_path.read_bytes()


def test_create_admin_unlimited_and_extra_key(tmp_path, capsys):
    f, s = _settings_file(tmp_path)
    _run(f, "create-user", "--name", "boss", "--admin", "--unlimited")
    key = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("ytt_"))
    u = auth.authenticate(Database(s.db_path), key)
    assert u.is_admin and u.monthly_minutes is None and u.max_file_minutes is None
    assert _run(f, "create-key", u.id) == 0
    assert any(x.startswith("ytt_") and x != key for x in capsys.readouterr().out.splitlines())
    assert _run(f, "create-key", "nope") == 1  # مستخدم غير موجود ← خطأ مقروء
    assert "غير موجود" in capsys.readouterr().err


def test_bad_settings_are_readable_errors(tmp_path, capsys):
    assert main(["service", "--settings", str(tmp_path / "nope.yaml"), "init"]) == 1
    assert "غير موجود" in capsys.readouterr().err


@needs_ffmpeg
def test_usage_cleanup_and_export_consented(tmp_path, capsys):
    e = Env(tmp_path)
    f = tmp_path / "service.yaml"
    f.write_text(yaml.safe_dump(json.loads(e.settings.model_dump_json())), encoding="utf-8")
    _, key, _ = e.user("عميل", max_concurrent_jobs=5)
    consented = e.upload(key, training_consent="true").json()["id"]
    plain = e.upload(key).json()["id"]
    while e.worker().run_once():
        pass

    assert _run(f, "usage") == 0
    rows = json.loads(capsys.readouterr().out)
    assert next(r for r in rows if r["name"] == "عميل")["jobs"] == 2

    assert _run(f, "export-consented") == 0
    dirs = json.loads(capsys.readouterr().out)
    assert dirs == [str(e.storage.work_dir(consented))]  # المتبرَّع به فقط، وصوته محفوظ
    assert not e.storage.work_dir(plain).exists()
    with e.db.tx() as c:  # قِدَم المهام يتجاوز مدة الاحتفاظ العادية لا الممتدة
        c.execute(
            "UPDATE jobs SET finished_at=? WHERE status='done'", (int(time.time()) - 10 * 86400,)
        )
    assert _run(f, "cleanup") == 0
    assert "حُذفت بيانات 1 مهمة" in capsys.readouterr().out
    assert (
        jobs.get_job(e.db, plain).purged_at is not None
        and jobs.get_job(e.db, consented).purged_at is None
    )


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@needs_ffmpeg
def test_real_uvicorn_server_serves_the_api_over_http(tmp_path):
    """TestClient يتجاوز الشبكة والخادم؛ هنا نشغّل uvicorn فعلياً ونرفع ملفاً عبر HTTP حقيقي."""
    uvicorn = pytest.importorskip("uvicorn")
    e = Env(tmp_path)
    port = _free_port()
    app = create_app(e.settings, db=e.db, storage=e.storage)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if httpx.get(f"{base}/healthz", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.1)
        else:
            pytest.fail("الخادم لم يبدأ")
        _, key, _ = e.user()
        r = httpx.post(
            f"{base}/v1/jobs",
            headers=e.h(key),
            data={"formats": "srt"},
            files={"file": ("درس.wav", e.audio, "audio/wav")},
            timeout=30,
        )
        assert r.status_code == 202 and r.json()["filename"] == "درس.wav"
        e.worker().run_once()
        job_id = r.json()["id"]
        srt = httpx.get(f"{base}/v1/jobs/{job_id}/result/srt", headers=e.h(key), timeout=10)
        assert srt.status_code == 200 and "السلام عليكم" in srt.text
        assert httpx.get(f"{base}/v1/jobs", timeout=5).status_code == 401
    finally:
        server.should_exit = True
        t.join(timeout=10)
