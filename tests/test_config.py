import pytest
from pydantic import ValidationError

from transcriber.config import load_config


def test_defaults_load():
    cfg = load_config()
    assert cfg.audio.sample_rate == 16000
    assert cfg.asr.model == "large-v3"
    assert cfg.writing_policy.mode == "verbatim"
    assert cfg.vad.max_chunk_s <= 30


def test_user_file_and_overrides_merge(tmp_path):
    f = tmp_path / "custom.yaml"
    f.write_text("asr:\n  model: large-v3-turbo\n  beam_size: 1\n", encoding="utf-8")
    cfg = load_config(f, overrides={"asr": {"beam_size": 3}})
    assert cfg.asr.model == "large-v3-turbo"  # من ملف المستخدم
    assert cfg.asr.beam_size == 3  # overrides تفوز
    assert cfg.asr.compute_type == "float16"  # الافتراضي محفوظ


def test_unknown_key_is_rejected(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("asr:\n  modle: x\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(f)


def test_invalid_value_is_rejected():
    with pytest.raises(ValidationError):
        load_config(overrides={"writing_policy": {"mode": "nonsense"}})
