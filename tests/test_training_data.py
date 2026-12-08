import json
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from conftest import WORDS, make_review_workdir
from transcriber.config import ReviewConfig
from transcriber.review import ReviewSession, export_training_set
from transcriber.training.config import AugmentSettings, TrainConfig, load_train_config
from transcriber.training.data import (
    DataError,
    Example,
    augment,
    load_wav16k,
    mix_replay,
    read_split,
    validate_dataset,
)
from transcriber.training.dataset import (
    SpeechSeq2SeqCollator,
    WhisperDataset,
    corpus_metrics,
    make_compute_metrics,
)

GOOD = " ".join(WORDS)
FIXED = "ذهب احمد الى السوق صباحا"


def write_wav(path, samples, rate=16000, channels=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return path


def _exported(tmp_path, name="wd", key="yt_a", n=40, val_fraction=0.0, policy="verbatim"):
    wd = make_review_workdir(
        tmp_path, n=n, low=set(range(8)), name=name, source_key=key, policy=policy
    )
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=1.0))
    for p, idx in enumerate(s.queue):
        s.submit(p, FIXED if idx < 12 else GOOD)
    out = tmp_path / f"ds_{name}"
    export_training_set([wd], out, val_fraction=val_fraction)
    return out


# ---------- الإعدادات ----------


def test_train_config_defaults_and_validation(tmp_path):
    cfg = TrainConfig(data_dir="x")
    assert cfg.lora.target_modules == ["q_proj", "v_proj"] and cfg.max_label_tokens <= 448
    with pytest.raises(ValidationError):
        TrainConfig(data_dir="x", lora={"r": 0})
    with pytest.raises(ValidationError):
        TrainConfig(data_dir="x", typo_field=1)  # extra=forbid يكشف أخطاء الإملاء
    f = tmp_path / "t.yaml"
    f.write_text("data_dir: d\nlearning_rate: 1.0e-4\nlora: {r: 8}\n", encoding="utf-8")
    c = load_train_config(f, {"learning_rate": 5e-4, "output_dir": None})
    assert c.lora.r == 8 and c.learning_rate == 5e-4 and c.output_dir == "models/whisper-lora"
    from transcriber.errors import TranscriberError

    with pytest.raises(TranscriberError):
        load_train_config(tmp_path / "missing.yaml")
    with pytest.raises(TranscriberError, match="غير صالحة"):
        load_train_config(None, {})  # data_dir إلزامي


# ---------- الصوت والتضخيم ----------


def test_load_wav16k_scales_and_rejects_wrong_format(tmp_path):
    x = np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
    a = load_wav16k(write_wav(tmp_path / "a.wav", x))
    assert a.dtype == np.float32 and np.allclose(a, x, atol=1e-3)
    with pytest.raises(DataError, match="8000Hz"):
        load_wav16k(write_wav(tmp_path / "b.wav", x, rate=8000))
    with pytest.raises(DataError, match="2ch"):
        load_wav16k(write_wav(tmp_path / "c.wav", np.zeros(8, np.float32), channels=2))


def test_augment_is_reproducible_copy_and_bounded():
    audio = (np.sin(np.linspace(0, 400, 16000)) * 0.5).astype(np.float32)
    cfg = AugmentSettings(p_speed=1, p_noise=1, p_gain=1)
    a = augment(audio, np.random.default_rng(1), cfg)
    b = augment(audio, np.random.default_rng(1), cfg)
    c = augment(audio, np.random.default_rng(2), cfg)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.abs(a).max() <= 1.0 and a.dtype == np.float32
    assert audio.max() == pytest.approx(0.5, abs=1e-3)  # الأصل لم يُعدَّل
    off = augment(audio, np.random.default_rng(1), AugmentSettings(enabled=False))
    assert np.array_equal(off, audio) and off is not audio


def test_augment_speed_changes_length_but_never_exceeds_30s():
    cfg = AugmentSettings(p_speed=1, p_noise=0, p_gain=0, speed_range=(0.5, 0.5))
    short = np.zeros(16000, np.float32) + 0.1
    assert augment(short, np.random.default_rng(0), cfg).size == 32000  # أبطأ = أطول
    near_limit = np.zeros(int(29.5 * 16000), np.float32) + 0.1
    kept = augment(near_limit, np.random.default_rng(0), cfg)
    assert kept.size == near_limit.size  # كان سيصير 59ث فتُرك دون تغيير (لا قطع لنهاية الكلام)


def test_noise_snr_is_close_to_requested():
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(160000) * 0.1).astype(np.float32)
    cfg = AugmentSettings(p_speed=0, p_noise=1, p_gain=0, snr_db_range=(20, 20))
    noisy = augment(audio, np.random.default_rng(1), cfg)
    noise = noisy - audio
    snr = 10 * np.log10(np.mean(audio**2) / np.mean(noise**2))
    assert snr == pytest.approx(20, abs=0.5)


# ---------- الـ dataset والـ collator والمقاييس ----------


def _examples(tmp_path, n=3):
    exs = []
    for i in range(n):
        p = write_wav(tmp_path / f"{i}.wav", np.full(1600, 0.1 * (i + 1), np.float32))
        exs.append(Example(p, f"نص {i}", f"s{i}"))
    return exs


def test_whisper_dataset_lazy_loading_and_epoch_seeded_augmentation(tmp_path):
    exs = _examples(tmp_path)
    feat = lambda a: np.asarray([a.mean(), a.std(), a.size], dtype=np.float32)  # noqa: E731
    ds = WhisperDataset(
        exs,
        feat,
        lambda t: [3, 7, len(t)],
        augment_cfg=AugmentSettings(p_noise=1, p_speed=0),
        seed=5,
    )
    assert len(ds) == 3
    item = ds[1]
    assert item["labels"] == [3, 7, 4] and item["input_features"].shape == (3,)
    first = ds[0]["input_features"].copy()
    assert np.array_equal(first, ds[0]["input_features"])  # نفس epoch: نفس التضخيم
    ds.set_epoch(1)
    assert not np.array_equal(first, ds[0]["input_features"])  # epoch جديد: تضخيم جديد
    plain = WhisperDataset(exs, feat, lambda t: [1])
    assert plain[0]["input_features"][2] == 1600  # بلا تضخيم: الصوت كما هو


def test_collator_pads_with_minus_100_and_strips_shared_start_token():
    col = SpeechSeq2SeqCollator(decoder_start_token_id=50258, to_tensor=np.asarray)
    batch = [
        {"input_features": np.ones((4, 6)), "labels": [50258, 5, 6, 7]},
        {"input_features": np.zeros((4, 6)), "labels": [50258, 8]},
    ]
    out = col(batch)
    assert out["input_features"].shape == (2, 4, 6)
    assert out["labels"].tolist() == [[5, 6, 7], [8, -100, -100]]  # البداية أُزيلت، والبطانة -100
    # لا تُزال إن لم تبدأ كل الصفوف بها
    mixed = col([{"input_features": np.ones((1, 1)), "labels": [50258, 1]},
                 {"input_features": np.ones((1, 1)), "labels": [9, 1]}])  # fmt: skip
    assert mixed["labels"].tolist() == [[50258, 1], [9, 1]]
    assert SpeechSeq2SeqCollator(None, np.asarray)(batch)["labels"].shape == (2, 4)


def test_corpus_metrics_are_micro_and_normalized():
    m = corpus_metrics(
        ["ذهب محمد الى السوق", "ثلاث كلمات هنا"], ["ذهب احمد الى السوق", "ثلاث كلمات هنا"]
    )
    assert m["wer"] == pytest.approx(1 / 7)  # خطأ واحد من 7 كلمات، لا متوسط (0.25+0)/2
    assert corpus_metrics(["مدرسة"], ["مدرسه"]) == {"wer": 0.0, "cer": 0.0}  # تطبيع الخطوة 6
    assert corpus_metrics([], []) == {"wer": 0.0, "cer": 0.0}


def test_compute_metrics_replaces_ignore_index_before_decoding():
    class Tok:
        pad_token_id = 0
        seen = []

        def batch_decode(self, ids, skip_special_tokens=True):
            self.seen.append(np.asarray(ids).copy())
            return [" ".join(f"w{int(i)}" for i in row if i != 0) for row in ids]

    tok = Tok()
    pred = SimpleNamespace(predictions=np.array([[1, 2, 3]]), label_ids=np.array([[1, 2, -100]]))
    out = make_compute_metrics(tok)(pred)
    assert (tok.seen[1] >= 0).all()  # -100 لا يصل للمفكِّك أبداً
    assert out["wer"] == pytest.approx(0.5)  # المرجع «w1 w2»، المخرج «w1 w2 w3»: إضافة واحدة من 2
    tup = SimpleNamespace(predictions=(np.array([[1, 2]]), None), label_ids=np.array([[1, 2]]))
    assert make_compute_metrics(Tok())(tup)["wer"] == 0.0  # predictions كـ tuple (logits, ...)


def test_mix_replay_ratio_and_determinism():
    main = [Example(None, "m", f"m{i}") for i in range(10)]  # type: ignore[arg-type]
    rep = [Example(None, "r", f"r{i}") for i in range(50)]  # type: ignore[arg-type]
    mixed = mix_replay(main, rep, 0.2, seed=1)
    assert len(mixed) == 12 and mixed[:10] == main
    assert mixed == mix_replay(main, rep, 0.2, seed=1) and mixed != mix_replay(
        main, rep, 0.2, seed=2
    )
    assert len(mix_replay(main, rep[:1], 0.9)) == 11  # محدودة بما هو متاح
    assert mix_replay(main, [], 0.5) == main and mix_replay(main, rep, 0.0) == main


# ---------- فحص مجموعة حقيقية من ناتج الخطوة 8 ----------


def test_validate_real_export_ok_and_reports_stats(tmp_path):
    ds = _exported(tmp_path)
    rep = validate_dataset(ds)
    assert rep["ok"], rep["errors"]
    assert rep["stats"]["train"]["examples"] == 40 and rep["stats"]["corrected_fraction"] == 0.3
    joined = " ".join(rep["warnings"])
    assert "< 10" in joined and "التحقق" in joined  # ساعات قليلة + بلا تحقق
    assert read_split(ds, "validation") == []


def test_validate_catches_missing_audio_bad_format_empty_text_and_long_text(tmp_path):
    ds = _exported(tmp_path)
    rows = (ds / "train" / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    recs = [json.loads(r) for r in rows]
    (ds / "train" / recs[0]["file_name"]).unlink()  # صوت مفقود
    write_wav(
        ds / "train" / recs[1]["file_name"], np.zeros(8000, np.float32), rate=8000
    )  # معدل خاطئ
    recs[2]["transcription"] = "   "
    recs[3]["transcription"] = "كلمة " * 400
    (ds / "train" / "metadata.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
    )
    rep = validate_dataset(ds)
    text = " ".join(rep["errors"])
    assert (
        not rep["ok"] and "2 ملفات صوت" in text and "1 نصوص فارغة" in text and "1 نصوص أطول" in text
    )


def test_validate_counts_real_tokens_when_counter_given(tmp_path):
    ds = _exported(tmp_path)
    rep = validate_dataset(ds, token_counter=lambda t: 999, max_label_tokens=440)
    assert any("أطول من 440" in e for e in rep["errors"])


def test_validate_detects_train_val_source_leak_and_duplicate_texts(tmp_path):
    ds = _exported(tmp_path)
    (ds / "validation").mkdir()
    train_rows = (ds / "train" / "metadata.jsonl").read_text(encoding="utf-8").splitlines()[:5]
    for r in train_rows:
        rec = json.loads(r)
        (ds / "validation" / "audio").mkdir(exist_ok=True)
        src = ds / "train" / rec["file_name"]
        (ds / "validation" / rec["file_name"]).write_bytes(src.read_bytes())
    (ds / "validation" / "metadata.jsonl").write_text(
        "\n".join(train_rows) + "\n", encoding="utf-8"
    )
    rep = validate_dataset(ds)
    text = " ".join(rep["errors"])
    assert not rep["ok"] and "تسرّب" in text and "yt_a" in text
    assert any("مكرراً" in w for w in rep["warnings"])


def test_validate_golden_leak_and_mixed_policies(tmp_path):
    a = _exported(tmp_path, name="a", key="lecture_one_cafe0001")
    gold = tmp_path / "gold"
    (gold / "audio").mkdir(parents=True)
    (gold / "audio" / "lecture one.wav").write_bytes(b"x")
    (gold / "manifest.json").write_text(
        json.dumps(
            {"items": [{"id": "g1", "reference": "r.txt", "audio": "audio/lecture one.wav"}]}
        ),
        encoding="utf-8",
    )
    rep = validate_dataset(a, golden_dir=gold)
    assert not rep["ok"] and any("المجموعة الذهبية" in e for e in rep["errors"])
    assert validate_dataset(a)["ok"]  # بدون فحص ذهبي لا خطأ

    b = _exported(tmp_path, name="b", key="yt_b", policy="clean")
    rows = (a / "train" / "metadata.jsonl").read_text(encoding="utf-8") + (
        b / "train" / "metadata.jsonl"
    ).read_text(encoding="utf-8")
    for r in (b / "train" / "audio").glob("*.wav"):
        (a / "train" / "audio" / r.name).write_bytes(r.read_bytes())
    (a / "train" / "metadata.jsonl").write_text(rows, encoding="utf-8")
    assert any("سياسات كتابة مختلطة" in e for e in validate_dataset(a)["errors"])


def test_validate_warns_low_signal_and_dialect_imbalance(tmp_path):
    ds = _exported(tmp_path)
    recs = [
        json.loads(r)
        for r in (ds / "train" / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for r in recs:
        r["status"] = "accepted"
    (ds / "train" / "metadata.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
    )
    w = " ".join(validate_dataset(ds)["warnings"])
    assert "إشارة التعلّم ضعيفة" in w and "لهجة واحدة" not in w  # الاختلال يحتاج أكثر من لهجة
    assert validate_dataset(tmp_path / "empty")["ok"] is False


def test_read_split_reports_bad_line(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "metadata.jsonl").write_text('{"file_name": "a.wav"}\n', encoding="utf-8")
    with pytest.raises(DataError, match="metadata.jsonl:1"):
        read_split(tmp_path, "train")
