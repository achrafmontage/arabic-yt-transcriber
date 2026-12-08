import json
import logging
import shutil
from pathlib import Path

import pytest

from transcriber.asr.factory import build_asr
from transcriber.cli import _build_parser, _overrides, main
from transcriber.config import load_config
from transcriber.dialect import LexiconIdentifier, NgramIdentifier
from transcriber.dialect.base import DialectResult
from transcriber.evaluation import DatasetError, load_golden
from transcriber.evaluation.dialect_eval import evaluate_identifier, render_dialect_markdown
from transcriber.types import Segment, Transcript

SAMPLE = Path(__file__).parent.parent / "eval" / "datasets" / "sample"


# ---------- انحدار: كلمة واحدة شائعة في النصوص الدينية لا تقرّر اللهجة ----------


@pytest.mark.parametrize(
    "text",
    [
        "عن أمير المؤمنين أبي حفص عمر بن الخطاب رضي الله عنه",  # كان يُصنَّف خليجياً (0.84)!
        "قال أبي بكر وأبي هريرة رضي الله عنهما",
        "الحمد لله خالصا لوجهه دول كثيرة",
        "قال زين العابدين وهذه آية من كتاب الله",
    ],
)
def test_classical_religious_text_abstains_instead_of_guessing_a_dialect(text):
    r = LexiconIdentifier().identify(text)
    assert (r.dialect, r.confidence, r.reason) == ("msa", 0.0, "insufficient_evidence")


def test_real_gulf_speech_still_identified_and_min_hits_is_configurable():
    assert LexiconIdentifier().identify("ابي اروح الحين معك").dialect == "gulf"
    assert LexiconIdentifier().identify("ابي اروح").reason == "insufficient_evidence"  # دليل واحد
    loose = LexiconIdentifier(min_evidence=1.0, min_hits=1)
    assert loose.identify("ابي اروح").dialect == "gulf"  # السلوك القديم متاح صراحةً


# ---------- تقييم المحدِّد ----------


def test_evaluate_identifier_on_sample_reference_text():
    rep = evaluate_identifier(load_golden(SAMPLE), LexiconIdentifier())
    assert rep["n"] == 6 and rep["skipped"] == [] and rep["identifier"] == "LexiconIdentifier"
    rows = {r["id"]: r for r in rep["items"]}
    assert (
        rows["msa_001"]["routed"] == "msa" and rows["msa_001"]["uncertain"]
    )  # انحدار حديث «أبي حفص»
    assert (rows["ma_001"]["routed"], rows["eg_001"]["routed"]) == ("ma", "eg")
    assert rep["accuracy_routed"] == 1.0 and rep["coverage"] == pytest.approx(4 / 6)
    assert rep["accuracy_when_confident"] == 1.0
    assert rep["confusion"]["msa"] == {"msa": 2}


def test_evaluate_identifier_on_raw_asr_text_and_missing_raw(tmp_path):
    rep = evaluate_identifier(load_golden(SAMPLE), LexiconIdentifier(), text_from="raw")
    assert rep["text_from"] == "raw" and rep["n"] == 6
    shutil.copytree(SAMPLE, tmp_path / "d")
    shutil.rmtree(tmp_path / "d" / "raw")
    with pytest.raises(DatasetError, match="raw"):
        evaluate_identifier(load_golden(tmp_path / "d"), LexiconIdentifier(), text_from="raw")


class _Always:
    labels = ["ma", "eg"]

    def __init__(self, dialect, conf=0.9):
        self.r = DialectResult(dialect, conf, {}, 5.0)

    def identify(self, text):
        return self.r


def test_labels_outside_identifier_are_skipped_not_counted_wrong():
    rep = evaluate_identifier(load_golden(SAMPLE), _Always("ma"))
    assert sorted(rep["skipped"]) == ["msa_001", "msa_002"] and rep["n"] == 4


def test_low_confidence_falls_back_to_default_and_errors_are_listed():
    rep = evaluate_identifier(load_golden(SAMPLE), _Always("eg", conf=0.2), min_confidence=0.35)
    assert all(r["uncertain"] and r["routed"] == "msa" for r in rep["items"])
    assert rep["coverage"] == 0.0 and rep["accuracy_when_confident"] is None
    md = render_dialect_markdown(evaluate_identifier(load_golden(SAMPLE), _Always("eg")))
    assert "مصفوفة الالتباس" in md and "## أخطاء" in md and "ملفات قليلة" in md


# ---------- CLI ----------


def test_overrides_map_new_flags():
    a = _build_parser().parse_args(
        [
            "transcribe",
            "x.mp3",
            "--route",
            "--force-dialect",
            "ma",
            "--diarize",
            "--min-speakers",
            "2",
        ]
    )
    o = _overrides(a)
    assert o["routing"] == {"enabled": True, "force_dialect": "ma"}
    assert o["diarization"] == {"enabled": True, "min_speakers": 2}
    cfg = load_config(overrides=o)
    assert cfg.routing.force_dialect == "ma" and cfg.diarization.min_speakers == 2
    assert "routing" not in _overrides(_build_parser().parse_args(["transcribe", "x.mp3"]))


def test_cli_dialect_identify_text_file_and_transcript_json(tmp_path, capsys):
    assert main(["dialect", "identify", "واش بغيتي دابا ديال الدار"]) == 0
    assert "اللهجة: ma" in capsys.readouterr().out
    f = tmp_path / "t.txt"
    f.write_text("احنا رايحين دلوقتي ازاي كده", encoding="utf-8")
    assert main(["dialect", "identify", str(f)]) == 0
    assert "اللهجة: eg" in capsys.readouterr().out
    j = tmp_path / "t.json"
    j.write_text(
        Transcript(segments=[Segment(start=0, end=1, text="شلونك وايد الحين ابغي")]).to_json(),
        encoding="utf-8",
    )
    assert main(["dialect", "identify", str(j)]) == 0
    assert "اللهجة: gulf" in capsys.readouterr().out
    assert main(["dialect", "identify", "الحمد لله رب العالمين"]) == 0
    assert "insufficient_evidence" in capsys.readouterr().out


def test_cli_dialect_train_then_use_trained_model_with_leak_warning(tmp_path, capsys):
    model = tmp_path / "m.json"
    assert (
        main(["dialect", "train", "--dataset", str(SAMPLE), "--out", str(model), "--window", "4"])
        == 0
    )
    out = capsys.readouterr().out
    assert "leave-one-item-out" in out and "ملفات قليلة" in out
    assert "لا تقِس الـ Router الكامل" in out  # تحذير التسريب
    assert isinstance(NgramIdentifier.load(model), NgramIdentifier)

    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"routing: {{identifier: ngram, model_path: '{model}'}}\n", encoding="utf-8")
    assert main(["dialect", "identify", "واش بغيتي دابا نمشيو ديال", "--config", str(cfg)]) == 0
    assert "اللهجة: ma" in capsys.readouterr().out


def test_cli_eval_dialect_writes_reports(tmp_path, capsys):
    out = tmp_path / "rep"
    assert main(["eval", "dialect", "--dataset", str(SAMPLE), "--out", str(out)]) == 0
    data = json.loads((out / "dialect_eval.json").read_text(encoding="utf-8"))
    assert data["n"] == 6 and (out / "dialect_eval.md").exists()
    assert "دقة القرار الفعلي" in capsys.readouterr().out
    assert (
        main(["eval", "dialect", "--dataset", str(SAMPLE), "--text", "raw", "--out", str(out)]) == 0
    )


# ---------- تحذير الـ Router عديم الأثر ----------


def test_noop_router_warns_but_distinct_routes_do_not(tmp_path, caplog):
    cfg = load_config(
        overrides={"routing": {"enabled": True}}
    )  # dialects.yaml الافتراضي: نموذج واحد
    with caplog.at_level(logging.WARNING, logger="transcriber.asr.factory"):
        build_asr(cfg)
    assert any("نموذج واحد" in r.message for r in caplog.records)

    caplog.clear()
    routes = tmp_path / "d.yaml"
    routes.write_text(
        "default: msa\ndialects:\n  msa: {backend: faster-whisper, model: large-v3}\n"
        "  ma: {backend: faster-whisper, model: my-ma-ct2}\n",
        encoding="utf-8",
    )
    cfg2 = load_config(overrides={"routing": {"enabled": True, "dialects_file": str(routes)}})
    with caplog.at_level(logging.WARNING, logger="transcriber.asr.factory"):
        build_asr(cfg2)
    assert not caplog.records
