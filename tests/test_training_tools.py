import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from conftest import make_review_workdir
from transcriber.asr.routing import load_routes
from transcriber.cli import main
from transcriber.config import ReviewConfig
from transcriber.errors import MissingDependencyError, TranscriberError
from transcriber.evaluation import load_golden, load_variants, run_benchmark, summarize
from transcriber.review import ReviewSession, export_training_set
from transcriber.training import convert as conv
from transcriber.training.config import TrainConfig
from transcriber.training.finetune import BestTracker, _require_stack, build_training_args
from transcriber.training.gate import evaluate_gate
from transcriber.training.register import benchmark_variants, register_dialect_model

SAMPLE = Path(__file__).parent.parent / "eval" / "datasets" / "sample"
VARIANTS = Path(__file__).parent.parent / "eval" / "variants.yaml"


# ---------- مقارنات لكل لهجة في التقرير ----------


def test_report_has_paired_comparison_per_dialect():
    res = run_benchmark(load_golden(SAMPLE), load_variants(VARIANTS), from_raw=True)
    by_d = summarize(res)["comparisons"]["no_glossary"]["by_dialect"]
    assert set(by_d) == {"msa", "ma", "eg"}
    assert by_d["msa"]["delta_wer"] > 0 and by_d["msa"]["items"] == 2  # القاموس يصلح «النووبه»
    assert by_d["ma"]["delta_wer"] == 0 and by_d["eg"]["delta_wer"] == 0
    assert by_d["msa"]["ci"][0] <= by_d["msa"]["delta_wer"] <= by_d["msa"]["ci"][1]


def test_single_item_dialect_gets_no_confidence_interval():
    res = [r for r in run_benchmark(load_golden(SAMPLE), load_variants(VARIANTS), from_raw=True)
           if r.item_id != "msa_002"]  # fmt: skip
    by_d = summarize(res)["comparisons"]["no_glossary"]["by_dialect"]
    assert (
        by_d["msa"]["items"] == 1
        and by_d["msa"]["ci"] is None
        and by_d["msa"]["significant"] is False
    )


# ---------- البوابة ----------


def _report(
    ma=(-0.08, -0.12, -0.04, 8),
    eg=(0.002, -0.01, 0.01, 8),
    msa=(0.0, -0.01, 0.01, 8),
    vs="baseline",
):
    def entry(t):
        d, lo, hi, n = t
        return {"delta_wer": d, "ci": [lo, hi], "significant": not (lo <= 0 <= hi), "items": n}

    return {
        "comparisons": {
            "ma_ft": {"vs": vs, "by_dialect": {"ma": entry(ma), "eg": entry(eg), "msa": entry(msa)}}
        }
    }


def test_gate_promotes_clear_win_without_regression():
    g = evaluate_gate(_report(), variant="ma_ft", dialect="ma", baseline="baseline")
    assert g.verdict == "promote" and g.passed and "تحسّن مميَّز 8.00" in g.reasons[0]


def test_gate_rejects_catastrophic_forgetting_even_if_target_improves():
    g = evaluate_gate(_report(msa=(0.05, 0.02, 0.08, 8)), variant="ma_ft", dialect="ma")
    assert g.verdict == "reject" and any("msa" in r and "تراجع" in r for r in g.reasons)


def test_gate_rejects_small_but_significant_regression_and_point_estimate_over_limit():
    sig = evaluate_gate(_report(eg=(0.004, 0.001, 0.008, 8)), variant="ma_ft", dialect="ma")
    assert sig.verdict == "reject" and "مميَّز إحصائياً" in " ".join(sig.reasons)
    big = evaluate_gate(_report(eg=(0.02, -0.03, 0.07, 8)), variant="ma_ft", dialect="ma")
    assert big.verdict == "reject"  # غير مميَّز لكن النقطة تتجاوز max_regression


def test_gate_inconclusive_when_few_items_noise_or_small_gain():
    few = evaluate_gate(_report(ma=(-0.10, -0.2, -0.01, 3)), variant="ma_ft", dialect="ma")
    assert few.verdict == "inconclusive" and "3 ملفات" in few.reasons[0]
    noisy = evaluate_gate(_report(ma=(-0.05, -0.12, 0.02, 8)), variant="ma_ft", dialect="ma")
    assert noisy.verdict == "inconclusive" and "ضجيج" in noisy.reasons[0]
    small = evaluate_gate(_report(ma=(-0.01, -0.015, -0.005, 8)), variant="ma_ft", dialect="ma")
    assert small.verdict == "inconclusive" and "دون الحد" in small.reasons[0]


def test_gate_rejects_when_target_does_not_improve():
    g = evaluate_gate(_report(ma=(0.01, -0.02, 0.03, 8)), variant="ma_ft", dialect="ma")
    assert g.verdict == "reject" and "لا تحسّن" in g.reasons[0]


def test_gate_missing_target_dialect_and_bad_inputs():
    rep = _report()
    del rep["comparisons"]["ma_ft"]["by_dialect"]["ma"]
    assert evaluate_gate(rep, variant="ma_ft", dialect="ma").verdict == "inconclusive"
    with pytest.raises(TranscriberError, match="غير موجود في comparisons"):
        evaluate_gate(_report(), variant="nope", dialect="ma")
    with pytest.raises(TranscriberError, match="مقابل «baseline»"):
        evaluate_gate(_report(), variant="ma_ft", dialect="ma", baseline="other")
    old = {"comparisons": {"ma_ft": {"vs": "baseline"}}}
    with pytest.raises(TranscriberError, match="لكل لهجة"):
        evaluate_gate(old, variant="ma_ft", dialect="ma")


def test_gate_thresholds_are_configurable():
    rep = _report(ma=(-0.03, -0.05, -0.01, 8))
    assert evaluate_gate(rep, variant="ma_ft", dialect="ma").verdict == "promote"  # 3 نقاط ≥ 2
    strict = evaluate_gate(rep, variant="ma_ft", dialect="ma", min_improvement=0.05)
    assert strict.verdict == "inconclusive"


# ---------- التسجيل ----------


def _dialects(tmp_path):
    f = tmp_path / "dialects.yaml"
    f.write_text(
        "default: msa\ndialects:\n  msa: {backend: faster-whisper, model: large-v3}\n"
        "  ma: {backend: faster-whisper, model: large-v3, compute_type: int8}\n"
        "  eg: {backend: faster-whisper, model: large-v3}\n",
        encoding="utf-8",
    )
    return f


def test_register_writes_new_file_and_keeps_original_and_others(tmp_path):
    src = _dialects(tmp_path)
    before = src.read_text(encoding="utf-8")
    out = register_dialect_model(
        "ma", "/models/darija-ct2", tmp_path / "out.yaml", dialects_file=src, compute_type="float16"
    )
    t = load_routes(out)
    assert t.routes["ma"].model == "/models/darija-ct2" and t.routes["ma"].compute_type == "float16"
    assert t.routes["eg"].model == "large-v3" and t.default == "msa"
    assert src.read_text(encoding="utf-8") == before  # الأصل لم يُمَسّ
    assert out.read_text(encoding="utf-8").startswith("# مُولَّد بـ `ytt train register`")
    new = register_dialect_model("levant", "/m/l", tmp_path / "o2.yaml", dialects_file=src)
    assert "levant" in load_routes(new).routes


def test_register_from_repo_default_and_invalid_source(tmp_path):
    out = register_dialect_model(
        "ma", "/m", tmp_path / "o.yaml"
    )  # dialects.yaml الافتراضي في configs/
    assert load_routes(out).routes["ma"].model == "/m"
    with pytest.raises(TranscriberError):
        register_dialect_model(
            "ma", "/m", tmp_path / "o.yaml", dialects_file=tmp_path / "missing.yaml"
        )


def test_benchmark_variants_snippet_is_valid_and_covers_forgetting_and_product_behavior():
    doc = yaml.safe_load(benchmark_variants("ma_ft", "/m/ct2", "/c/dialects.ma_ft.yaml"))
    v = doc["variants"]
    assert set(v) == {"baseline", "ma_ft_all", "ma_ft_routed"}
    assert v["ma_ft_all"]["overrides"]["asr"]["model"] == "/m/ct2"
    assert v["ma_ft_routed"]["overrides"]["routing"] == {
        "enabled": True,
        "dialects_file": "/c/dialects.ma_ft.yaml",
    }


# ---------- التحويل ----------


def test_ct2_command_has_required_flags():
    cmd = conv.ct2_command("/m", "/o", "int8_float16")
    assert cmd[cmd.index("--model") + 1] == "/m" and cmd[cmd.index("--output_dir") + 1] == "/o"
    assert cmd[cmd.index("--quantization") + 1] == "int8_float16" and "--force" in cmd
    i = cmd.index("--copy_files")
    assert cmd[i + 1 : i + 3] == ["tokenizer.json", "preprocessor_config.json"]


def _fake_ct2_outputs(out, skip=()):
    out.mkdir(parents=True, exist_ok=True)
    for f in (*conv.REQUIRED_CT2_FILES, "vocabulary.json"):
        if f not in skip:
            (out / f).write_bytes(b"x")


def test_missing_ct2_files_detects_each_requirement(tmp_path):
    out = tmp_path / "ct2"
    assert len(conv.missing_ct2_files(out)) == 5
    _fake_ct2_outputs(out, skip=("tokenizer.json",))
    assert conv.missing_ct2_files(out) == ["tokenizer.json"]
    _fake_ct2_outputs(out)
    assert conv.missing_ct2_files(out) == []
    (out / "vocabulary.json").unlink()
    (out / "vocabulary.txt").write_text("a", encoding="utf-8")
    assert conv.missing_ct2_files(out) == []  # أيٌّ من الصيغتين تكفي


def test_convert_to_ct2_success_failure_and_incomplete(tmp_path, monkeypatch):
    out = tmp_path / "ct2"

    def ok(cmd, **kw):
        _fake_ct2_outputs(out)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(conv.subprocess, "run", ok)
    assert conv.convert_to_ct2(tmp_path / "m", out) == out

    def bad(cmd, **kw):
        raise subprocess.CalledProcessError(1, cmd, stderr="a\nb\nOutOfMemory")

    monkeypatch.setattr(conv.subprocess, "run", bad)
    with pytest.raises(TranscriberError, match="OutOfMemory"):
        conv.convert_to_ct2(tmp_path / "m", out)

    def nofile(cmd, **kw):
        raise FileNotFoundError

    monkeypatch.setattr(conv.subprocess, "run", nofile)
    with pytest.raises(MissingDependencyError, match="ctranslate2"):
        conv.convert_to_ct2(tmp_path / "m", out)

    def partial(cmd, **kw):
        _fake_ct2_outputs(tmp_path / "p", skip=("preprocessor_config.json",))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(conv.subprocess, "run", partial)
    with pytest.raises(TranscriberError, match="preprocessor_config.json"):
        conv.convert_to_ct2(tmp_path / "m", tmp_path / "p")


def test_merge_lora_requires_training_stack(tmp_path, monkeypatch):
    for m in ("torch", "peft"):
        monkeypatch.setitem(sys.modules, m, None)  # يحاكي غيابها
    with pytest.raises(MissingDependencyError, match="train"):
        conv.merge_lora(tmp_path, "openai/whisper-tiny", tmp_path / "o")


# ---------- منطق التدريب النقي ----------


def test_best_tracker_improvement_patience_and_reset():
    t = BestTracker(patience=2)
    assert t.update(0.30, 100) == (True, False)
    assert t.update(0.32, 200) == (False, False)  # لا تحسّن (1)
    assert t.update(0.25, 300) == (True, False)  # تحسّن يصفّر العدّاد
    assert t.update(0.26, 400) == (False, False)
    assert t.update(0.27, 500) == (False, True)  # صبر نفد
    assert t.best == 0.25 and t.best_step == 300
    assert BestTracker(1).update(0.5, 1) == (True, False)


def test_training_args_compat_and_precision_logic():
    cfg = TrainConfig(data_dir="d", max_steps=None)
    new = build_training_args(cfg, {"eval_strategy", "gradient_checkpointing_kwargs"}, True, "o")
    assert new["eval_strategy"] == "steps" and "evaluation_strategy" not in new
    assert new["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    old = build_training_args(cfg, {"evaluation_strategy"}, False, "o")
    assert old["evaluation_strategy"] == "steps" and "eval_strategy" not in old
    assert "gradient_checkpointing_kwargs" not in old
    assert new["max_steps"] == -1 and new["load_best_model_at_end"] is False
    assert new["remove_unused_columns"] is False and new["label_names"] == ["labels"]
    assert new["fp16"] is True and old["fp16"] is False  # تلقائي: fp16 على cuda فقط
    bf = build_training_args(TrainConfig(data_dir="d", bf16=True), set(), True, "o")
    assert bf["bf16"] is True and bf["fp16"] is False  # لا الاثنان معاً
    forced = build_training_args(TrainConfig(data_dir="d", fp16=False), set(), True, "o")
    assert forced["fp16"] is False
    assert (
        build_training_args(TrainConfig(data_dir="d", max_steps=500), set(), False, "o")[
            "max_steps"
        ]
        == 500
    )


def test_require_stack_lists_missing_libraries(monkeypatch):
    for m in ("torch", "transformers", "peft"):
        monkeypatch.setitem(sys.modules, m, None)
    with pytest.raises(MissingDependencyError) as e:
        _require_stack()
    assert "torch" in str(e.value) and "peft" in str(e.value) and "[train]" in str(e.value)


# ---------- CLI ----------


def _train_ds(tmp_path):
    wd = make_review_workdir(tmp_path, n=40, low=set(range(8)))
    s = ReviewSession.open(wd, ReviewConfig(audit_rate=1.0))
    for p, idx in enumerate(s.queue):
        s.submit(p, "ذهب احمد الى السوق صباحا" if idx < 12 else "ذهب محمد الى السوق صباحا")
    out = tmp_path / "ds"
    export_training_set([wd], out, val_fraction=0.0)
    return out


def test_cli_check_data_exit_codes(tmp_path, capsys):
    ds = _train_ds(tmp_path)
    assert main(["train", "check-data", "--data", str(ds)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    rows = (ds / "train" / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(rows[0])
    (ds / "train" / first["file_name"]).unlink()
    assert main(["train", "check-data", "--data", str(ds)]) == 3  # أخطاء ← رمز 3
    assert "ملفات صوت" in capsys.readouterr().out


def test_cli_gate_exit_codes(tmp_path, capsys):
    rep = tmp_path / "r.json"
    for data, code, word in [
        (_report(), 0, "promote"),
        (_report(msa=(0.05, 0.02, 0.08, 8)), 3, "reject"),
        (_report(ma=(-0.1, -0.2, -0.01, 3)), 4, "inconclusive"),
    ]:
        rep.write_text(json.dumps(data), encoding="utf-8")
        assert (
            main(["train", "gate", "--report", str(rep), "--variant", "ma_ft", "--dialect", "ma"])
            == code
        )
        assert word in capsys.readouterr().out


def test_cli_register_writes_map_and_variants(tmp_path, capsys):
    src = _dialects(tmp_path)
    vout = tmp_path / "v.yaml"
    code = main(["train", "register", "--dialect", "ma", "--model", "/m/ct2",
                 "--dialects-file", str(src), "--variants-out", str(vout)])  # fmt: skip
    assert code == 0 and (tmp_path / "dialects.ma_ft.yaml").exists()
    assert (
        "ma_ft_routed"
        in yaml.safe_load(vout.read_text(encoding="utf-8").split("\n", 1)[1])["variants"]
    )
    assert "كُتبت الخريطة" in capsys.readouterr().out


def test_cli_train_errors_are_readable_without_torch(tmp_path, capsys, monkeypatch):
    for m in ("torch", "peft", "transformers"):
        monkeypatch.setitem(sys.modules, m, None)  # يفرض غيابها حتى لو كانت مثبتة عندك
    assert main(["train", "smoke"]) == 1
    assert "[train]" in capsys.readouterr().err
    out = tmp_path / "o"
    assert main(["train", "convert", "--adapter", "a", "--base", "b", "--out", str(out)]) == 1
    assert "[train]" in capsys.readouterr().err


def test_cli_train_run_config_errors(tmp_path, capsys):
    assert main(["train", "run"]) == 1  # data_dir إلزامي
    assert "غير صالحة" in capsys.readouterr().err
    assert main(["train", "run", "--config", str(tmp_path / "nope.yaml")]) == 1
    assert "غير موجود" in capsys.readouterr().err


# ---------- فحص دخان حقيقي (يعمل فقط حيث torch/peft/transformers مثبتة، كـ CI الاختياري) ----------


def test_smoke_real_stack(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from transcriber.training.smoke import run_smoke

    res = run_smoke(tmp_path / "merged", steps=25)
    assert res["ok"] and res["loss_last"] < res["loss_first"] and res["merge_max_abs_diff"] < 1e-4


def test_example_train_config_and_docs_stay_valid():
    root = Path(__file__).parent.parent
    cfg = TrainConfig.model_validate(
        yaml.safe_load((root / "configs/train/darija_lora.yaml").read_text(encoding="utf-8"))
    )
    assert cfg.lora.target_modules and cfg.early_stopping_patience >= 1
    nb = (root / "notebooks/08_finetune.ipynb").read_text(encoding="utf-8")
    assert "--set" not in nb  # لا نوثّق خياراً غير موجود في CLI
    wf = yaml.safe_load((root / ".github/workflows/train-smoke.yml").read_text(encoding="utf-8"))
    assert "smoke" in wf["jobs"]
