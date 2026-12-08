import json
from types import SimpleNamespace

from transcriber import licenses as lic
from transcriber.cli import main


class Meta(dict):
    def get_all(self, key, default=None):
        v = self.get(key)
        return (
            v if isinstance(v, list) else ([v] if v else (default if default is not None else []))
        )


def dist(name, version="1.0", license=None, expr=None, classifiers=None, requires=None):
    m = Meta(Name=name)
    if license is not None:
        m["License"] = license
    if expr:
        m["License-Expression"] = expr
    if classifiers:
        m["Classifier"] = classifiers
    return SimpleNamespace(metadata=m, version=version, requires=requires)


def test_license_text_prefers_spdx_then_short_field_then_classifiers():
    assert lic.license_text(dist("a", expr="MIT", license="junk").metadata) == "MIT"
    assert lic.license_text(dist("a", license="BSD-3-Clause").metadata) == "BSD-3-Clause"
    cl = ["License :: OSI Approved :: Apache Software License", "Topic :: Utilities"]
    assert (
        lic.license_text(dist("a", license="UNKNOWN", classifiers=cl).metadata)
        == "Apache Software License"
    )
    assert lic.license_text(dist("a").metadata) == ""
    full = "MIT License\n\nCopyright (c) 2020 Someone\n\nPermission is hereby granted..."
    assert (
        lic.license_text(dist("a", license=full).metadata) == "MIT License"
    )  # نص كامل: سطره الأول


def test_classification_rules():
    assert lic.classify("MIT") == ([], "none")
    assert lic.classify("Apache-2.0") == ([], "none")
    assert (
        lic.classify("GPL-3.0-only")[1] == "high" and "strong-copyleft" in lic.classify("GPLv3")[0]
    )
    assert lic.classify("AGPL-3.0")[0] == ["strong-copyleft"]
    assert lic.classify("LGPL-2.1") == (["weak-copyleft"], "medium")  # LGPL ليست GPL قوية
    assert lic.classify("MPL-2.0") == (["weak-copyleft"], "medium")
    assert lic.classify("CC-BY-NC-4.0") == (["non-commercial"], "high")
    assert lic.classify("Creative Commons Non-Commercial") == (["non-commercial"], "high")
    assert lic.classify("Business Source License 1.1")[1] == "high"
    assert lic.classify("") == (["unknown"], "medium")


def test_collect_sorts_by_severity_and_dedupes():
    pkgs = lic.collect([dist("zed", license="MIT"), dist("gpl-lib", license="GPL-3.0"),
                        dist("Zed", license="MIT"), dist("mystery")])  # fmt: skip
    assert [p.name for p in pkgs] == ["gpl-lib", "mystery", "zed"]  # الأشد أولاً، بلا تكرار
    assert pkgs[1].license == "(غير مذكور)" and pkgs[1].flags == ["unknown"]


def test_tree_follows_only_project_dependencies_and_requested_extras():
    pool = [
        dist(
            "arabic-yt-transcriber",
            requires=["pydantic>=2", 'fastapi>=0.1; extra == "service"',
                      'torch; extra == "train"', "PyYAML>=6"],
        ),
        dist(
            "pydantic",
            license="MIT",
            requires=["annotated-types", 'email-validator; extra == "email"'],
        ),
        dist("annotated-types", license="MIT"),
        dist("pyyaml", license="MIT"),
        dist("fastapi", license="MIT", requires=["starlette"]),
        dist("starlette", license="BSD-3-Clause"),
        dist("torch", license="BSD-3-Clause"),
        dist("unrelated-gpl", license="GPL-3.0"),  # في البيئة لكن ليس في شجرتنا
    ]  # fmt: skip
    pkgs, missing = lic.collect_tree(extras=["service"], distributions=pool)
    names = sorted(p.name for p in pkgs)
    assert names == ["annotated-types", "fastapi", "pydantic", "pyyaml", "starlette"]
    assert "torch" not in names and "unrelated-gpl" not in names  # extra غير مطلوب + حزمة غريبة
    assert "arabic-yt-transcriber" not in names  # الجذر ترخيصه قرارك
    assert missing == []
    with_train, _ = lic.collect_tree(extras=["train"], distributions=pool)
    assert "torch" in [p.name for p in with_train] and "fastapi" not in [p.name for p in with_train]


def test_tree_reports_missing_and_handles_absent_root_and_cycles():
    pool = [
        dist("arabic-yt-transcriber", requires=["ghost-pkg", "a"]),
        dist("a", license="MIT", requires=["b"]),
        dist("b", license="MIT", requires=["a"]),
    ]
    pkgs, missing = lic.collect_tree(distributions=pool)  # الدورة a↔b لا تعلّق
    assert sorted(p.name for p in pkgs) == ["a", "b"] and missing == ["ghost-pkg"]
    assert lic.collect_tree(root="nope", distributions=pool) == ([], ["nope"])


def test_name_normalization_in_requirements():
    pool = [dist("arabic-yt-transcriber", requires=["Typing_Extensions>=4"]),
            dist("typing-extensions", license="PSF-2.0")]  # fmt: skip
    pkgs, missing = lic.collect_tree(distributions=pool)
    assert [p.name for p in pkgs] == ["typing-extensions"] and missing == []


def test_markdown_report_and_only_flagged():
    pkgs = lic.collect(
        [
            dist("ok", license="MIT"),
            dist("bad", license="AGPL-3.0"),
            dist("weak", license="MPL-2.0"),
        ]
    )
    md = lic.render_markdown(pkgs)
    assert "| bad |" in md and "🔴" in md and "🟠" in md and "لا يغني عن مراجعة قانونية" in md
    only = lic.render_markdown(pkgs, only_flagged=True)
    assert "| ok |" not in only and "| bad |" in only
    assert (
        "|"
        not in lic.render_markdown(lic.collect([dist("p", license="A|B")]))
        .split("\n")[2]
        .split("|")[3]
        .strip()
    )


def test_cli_licenses_on_real_environment_and_json(capsys):
    # اعتماديات أساسية فقط: الـ extras تتبع بيانات التثبيت وتتقادم بعد تعديل pyproject
    assert main(["licenses", "--project", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    names = {p["name"].lower() for p in data}
    assert {"pydantic", "pyyaml"} <= names and "arabic-yt-transcriber" not in names
    assert all(p["severity"] in ("none", "medium", "high") for p in data)
    assert main(["licenses", "--only-flagged"]) == 0  # كل البيئة: لا ينهار أياً كانت الحزم


def test_cli_fail_on_high(monkeypatch, capsys):
    bad = lic.PackageLicense("x", "1", "AGPL-3.0", ["strong-copyleft"], "high")
    monkeypatch.setattr(lic, "collect", lambda *a, **k: [bad])
    assert main(["licenses", "--fail-on-high"]) == 3
    monkeypatch.setattr(lic, "collect", lambda *a, **k: [lic.PackageLicense("y", "1", "MIT")])
    assert main(["licenses", "--fail-on-high"]) == 0
