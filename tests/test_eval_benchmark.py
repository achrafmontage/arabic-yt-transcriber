import json
import shutil
from pathlib import Path

import pytest

from conftest import make_wav, needs_ffmpeg
from transcriber.asr import register_backend
from transcriber.cli import main
from transcriber.errors import TranscriberError
from transcriber.evaluation import (
    DatasetError,
    baseline_from_summary,
    check_regression,
    load_golden,
    load_variants,
    render_markdown,
    run_benchmark,
    summarize,
)
from transcriber.evaluation.runner import Variant
from transcriber.types import Segment

SAMPLE = Path(__file__).parent.parent / "eval" / "datasets" / "sample"
VARIANTS = Path(__file__).parent.parent / "eval" / "variants.yaml"


@pytest.fixture(scope="module")
def sample_summary():
    ds = load_golden(SAMPLE)
    res = run_benchmark(ds, load_variants(VARIANTS), from_raw=True)
    return ds, res, summarize(res)


def test_load_sample_dataset():
    ds = load_golden(SAMPLE)
    assert len(ds.items) == 6 and {i.dialect for i in ds.items} == {"msa", "ma", "eg"}
    assert "امرئ" in ds.reference_text(ds.items[0])


def test_dataset_validation(tmp_path):
    with pytest.raises(DatasetError, match="manifest"):
        load_golden(tmp_path)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"items": [{"id": "a", "reference": "r/a.txt"}]}), encoding="utf-8"
    )
    with pytest.raises(DatasetError, match="missing reference"):
        load_golden(tmp_path)
    assert load_golden(tmp_path, require_references=False).items[0].id == "a"
    (tmp_path / "manifest.json").write_text(
        json.dumps({"items": [{"id": "a", "reference": "x"}, {"id": "a", "reference": "y"}]}),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="duplicate"):
        load_golden(tmp_path, require_references=False)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"items": [{"id": "a b", "reference": "x"}]}), encoding="utf-8"
    )
    with pytest.raises(DatasetError):  # id غير صالح كاسم ملف
        load_golden(tmp_path, require_references=False)


def test_variants_loading(tmp_path):
    assert [v.name for v in load_variants(None)] == ["baseline"]
    vs = load_variants(VARIANTS)
    assert [v.name for v in vs] == ["baseline", "no_glossary", "no_postprocess"]
    assert vs[1].raw_from == "baseline"
    bad = tmp_path / "v.yaml"
    bad.write_text("nothing: 1", encoding="utf-8")
    with pytest.raises(TranscriberError):
        load_variants(bad)


def test_glossary_improves_wer_on_sample(sample_summary):
    _, _, s = sample_summary
    base = s["variants"]["baseline"]["overall"]
    no_gl = s["variants"]["no_glossary"]["overall"]
    assert base["wer"] < no_gl["wer"]  # «النووبه» صُحِّحت إلى «النووية»
    assert base["raw_wer"] == pytest.approx(no_gl["raw_wer"])  # نفس مخرج ASR الخام
    assert base["ref_words"] == 85 and base["items"] == 6


def test_micro_average_is_weighted_by_length(sample_summary):
    _, res, s = sample_summary
    rs = [r for r in res if r.variant == "baseline"]
    expected = sum(r.words.errors for r in rs) / sum(r.words.ref_len for r in rs)
    assert s["variants"]["baseline"]["overall"]["wer"] == pytest.approx(expected)
    assert set(s["variants"]["baseline"]["by_dialect"]) == {"msa", "ma", "eg"}
    assert set(s["variants"]["baseline"]["by_quality"]) == {"clean", "noisy", "phone"}


def test_comparisons_present_with_ci(sample_summary):
    _, _, s = sample_summary
    c = s["comparisons"]["no_glossary"]
    assert c["vs"] == "baseline" and c["delta_wer"] > 0 and c["items"] == 6
    assert c["ci"][0] <= c["delta_wer"] <= c["ci"][1]


def test_markdown_report_sections(sample_summary):
    ds, _, s = sample_summary
    md = render_markdown(s, ds.name)
    for needle in [
        "## الملخص",
        "حسب اللهجة",
        "حسب جودة الصوت",
        "## مقارنة بـ",
        "كفاءة قائمة المراجعة",
        "النووبه"[:0] + "بن→ابن",
    ]:
        assert needle in md
    assert "10.6%" in md


def test_regression_gate(sample_summary):
    _, _, s = sample_summary
    base = baseline_from_summary(s)
    ok, msgs = check_regression(s, base, 0.01)
    assert ok and msgs == []
    stricter = json.loads(json.dumps(base))
    stricter["variants"]["baseline"]["overall"] -= 0.05  # كان أفضل بكثير
    ok, msgs = check_regression(s, stricter, 0.01)
    assert not ok and "baseline/overall" in msgs[0]
    stricter["variants"]["ghost"] = {"overall": 0.1, "by_dialect": {}}
    ok, msgs = check_regression(s, stricter, 0.01)
    assert any("ghost" in m for m in msgs)
    better = json.loads(json.dumps(base))
    better["variants"]["baseline"]["overall"] += 0.05  # الحالي أفضل من الأساس
    ok, msgs = check_regression(s, better, 0.01)
    assert ok and msgs and msgs[0].startswith("ℹ")


def test_committed_baseline_matches_sample(sample_summary):
    """يضمن أن eval/baseline.json المرفوع متزامن مع الكود الحالي (وإلا فCI سيفشل)."""
    _, _, s = sample_summary
    baseline = json.loads((SAMPLE.parent.parent / "baseline.json").read_text(encoding="utf-8"))
    ok, msgs = check_regression(s, baseline, 0.0005)
    assert ok, msgs


def test_from_raw_requires_saved_raw(tmp_path):
    shutil.copytree(SAMPLE, tmp_path / "d")
    shutil.rmtree(tmp_path / "d" / "raw")
    with pytest.raises(DatasetError, match="save-raw"):
        run_benchmark(load_golden(tmp_path / "d"), [Variant("baseline")], from_raw=True)


def test_cli_eval_run_and_check(tmp_path, capsys):
    out = tmp_path / "rep"
    base = tmp_path / "base.json"
    args = ["eval", "run", "--dataset", str(SAMPLE), "--variants", str(VARIANTS),
            "--from-raw", "--out", str(out)]  # fmt: skip
    assert main([*args, "--update-baseline", str(base)]) == 0
    assert (out / "report.json").exists() and (out / "report.md").exists()
    assert (
        main(["eval", "check", "--report", str(out / "report.json"), "--baseline", str(base)]) == 0
    )
    assert main([*args, "--check", str(base)]) == 0

    data = json.loads(base.read_text(encoding="utf-8"))
    data["variants"]["baseline"]["overall"] = 0.01
    base.write_text(json.dumps(data), encoding="utf-8")
    assert main([*args, "--check", str(base)]) == 3  # تراجع ← رمز خروج 3
    assert (
        main(["eval", "check", "--report", str(out / "report.json"), "--baseline", str(base)]) == 3
    )


# ---------- الوضع الكامل (صوت حقيقي + محرك وهمي) ----------

LOADS: list[str] = []


@register_backend("fake-eval")
class FakeEvalASR:
    name = "fake-eval"

    def __init__(self, **kw):
        LOADS.append(kw.get("model", ""))

    def transcribe(self, audio_path, language=None, initial_prompt=None):
        return [Segment(start=0, end=1, text="ذهب احمد الى السوق", confidence=0.9)]


def _audio_dataset(tmp_path, n=2):
    root = tmp_path / "gold"
    (root / "references").mkdir(parents=True)
    (root / "audio").mkdir()
    items = []
    for i in range(n):
        make_wav(root / "audio" / f"a{i}.wav", [(0.5, 0), (2.0, 8000), (0.5, 0)])
        (root / "references" / f"a{i}.txt").write_text("ذهب محمد الى السوق\n", encoding="utf-8")
        items.append(
            {"id": f"a{i}", "reference": f"references/a{i}.txt", "audio": f"audio/a{i}.wav"}
        )
    (root / "manifest.json").write_text(json.dumps({"name": "t", "items": items}), encoding="utf-8")
    return root


@needs_ffmpeg
def test_full_mode_with_fake_backend_loads_model_once_and_saves_raw(tmp_path):
    LOADS.clear()
    root = _audio_dataset(tmp_path)
    base = tmp_path / "cfg.yaml"
    base.write_text(
        "vad: {backend: energy}\nasr: {backend: fake-eval, language: ar}\n", encoding="utf-8"
    )
    variants = [
        Variant("baseline"),
        Variant("no_glossary", overrides={"postprocess": {"glossary": False}}),
    ]
    res = run_benchmark(
        load_golden(root), variants, base_config=base, workdir=tmp_path / "w", save_raw=True
    )
    assert len(res) == 4 and all(r.words.errors == 1 and r.words.ref_len == 4 for r in res)
    assert len(LOADS) == 1  # نموذج واحد مشترك بين الملفات والمتغيّرات
    assert (root / "raw" / "baseline" / "a0.json").exists()
    # ثم الوضع السريع من المحفوظ يعطي نفس النتيجة
    again = run_benchmark(load_golden(root), variants[:1], base_config=base, from_raw=True)
    assert again[0].words.errors == 1


@needs_ffmpeg
def test_draft_references_written_as_draft_not_final(tmp_path):
    root = _audio_dataset(tmp_path, n=1)
    (root / "references" / "a0.txt").unlink()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "vad: {backend: energy}\nasr: {backend: fake-eval, language: ar}\n", encoding="utf-8"
    )
    assert main(["eval", "draft", "--dataset", str(root), "--config", str(cfg),
                 "--workdir", str(tmp_path / "w")]) == 0  # fmt: skip
    assert (root / "references" / "a0.draft.txt").read_text("utf-8").strip() == "ذهب احمد الى السوق"
    assert not (root / "references" / "a0.txt").exists()  # لا يُقاس على مسودة ولّدها النموذج نفسه
