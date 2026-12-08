import subprocess
import sys
from pathlib import Path

import yaml

from transcriber.config import load_config
from transcriber.service.settings import ServiceSettings

ROOT = Path(__file__).parent.parent


def _yaml(p):
    return yaml.safe_load((ROOT / p).read_text(encoding="utf-8"))


def test_example_service_and_pipeline_configs_are_valid():
    s = ServiceSettings.model_validate(_yaml("configs/service/service.example.yaml"))
    assert s.data_dir == "/data" and s.allow_diarization is False and s.cors_origins == []
    cfg = load_config(ROOT / "configs/service/pipeline.example.yaml")
    assert cfg.asr.download_root == "/models" and cfg.routing.enabled is False


def test_compose_separates_light_api_from_worker_and_binds_locally():
    c = _yaml("docker-compose.yml")
    api, worker = c["services"]["api"], c["services"]["worker"]
    assert api["build"]["target"] == "api" and worker["build"]["target"] == "worker"
    assert all(p.startswith("127.0.0.1:") for p in api["ports"])  # لا تعريض مباشر للعالم
    assert "ports" not in worker
    for svc in (api, worker):
        assert svc["cap_drop"] == ["ALL"] and "no-new-privileges:true" in svc["security_opt"]
        assert svc["restart"] == "unless-stopped" and "data:/data" in svc["volumes"]
    assert "models:/models" in worker["volumes"] and "models:/models" not in api["volumes"]
    assert set(c["volumes"]) == {"data", "models"}


def test_gpu_override_reserves_a_gpu_for_the_worker_only():
    g = _yaml("docker-compose.gpu.yml")
    assert set(g["services"]) == {"worker"}
    dev = g["services"]["worker"]["deploy"]["resources"]["reservations"]["devices"][0]
    assert dev["driver"] == "nvidia" and "gpu" in dev["capabilities"]
    assert g["services"]["worker"]["build"]["dockerfile"] == "Dockerfile.gpu"


def test_dockerfiles_run_as_non_root_with_ffmpeg_and_healthcheck():
    d = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "AS api" in d and "AS worker" in d and "ffmpeg" in d
    assert d.count("USER app") == 2 and "HEALTHCHECK" in d and "/healthz" in d
    api_part = d.split("AS api")[1].split("AS worker")[0]
    assert '".[service]"' in api_part and "audio" not in api_part  # صورة API بلا torch
    assert 'pip install -e ".[service,ingest,audio,asr,export]"' in d.split("AS worker")[1]
    assert "COPY . ." not in d  # لا ننسخ المستودع كله (أسرار/بيانات)
    g = (ROOT / "Dockerfile.gpu").read_text(encoding="utf-8")
    assert "USER app" in g and "ffmpeg" in g and "cudnn9" in g and "لم يُبنَ" in g  # التحذير ظاهر


def test_dockerignore_keeps_secrets_data_and_models_out_of_images():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for must in (
        ".git",
        ".env",
        "service_data",
        "data",
        "models",
        "*.db",
        "*.wav",
        "*.safetensors",
    ):
        assert must in ignored, must


def test_caddyfile_limits_body_and_restricts_admin_routes():
    c = (ROOT / "deploy/Caddyfile").read_text(encoding="utf-8")
    assert "max_size" in c and "/v1/admin/*" in c and "respond @admin_blocked 403" in c
    assert "reverse_proxy 127.0.0.1:8000" in c


def test_api_image_needs_only_the_service_extra():
    """صورة API لا تثبّت torch/yt-dlp/silero/faster-whisper/numpy: يجب أن يعمل الاستيراد بدونها."""
    code = (
        "import sys\n"
        "for m in ('torch','yt_dlp','silero_vad','faster_whisper','docx','numpy','gradio',"
        "'transformers','peft','pyannote','rapidfuzz','jiwer','ctranslate2','whisperx'):\n"
        "    sys.modules[m] = None\n"
        "import transcriber.service.api, transcriber.service.jobs, transcriber.cli\n"
        "from transcriber.service.api import create_app\n"
        "print('light-ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "light-ok" in r.stdout, r.stderr
