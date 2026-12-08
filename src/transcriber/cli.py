"""واجهة سطر الأوامر: prepare | transcribe | export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from transcriber.audio.prepare import prepare_audio
from transcriber.config import load_config
from transcriber.errors import TranscriberError
from transcriber.export import export_transcript
from transcriber.types import Transcript


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    o: dict[str, Any] = {}

    def put(section: str, key: str, value: Any) -> None:
        if value is not None:
            o.setdefault(section, {})[key] = value

    put("vad", "backend", getattr(args, "vad", None))
    put("asr", "backend", getattr(args, "backend", None))
    put("asr", "model", getattr(args, "model", None))
    put("asr", "language", getattr(args, "language", None))
    put("asr", "device", getattr(args, "device", None))
    put("writing_policy", "mode", getattr(args, "mode", None))
    put("postprocess", "glossary_file", getattr(args, "glossary", None))
    if getattr(args, "route", False) or getattr(args, "force_dialect", None):
        put("routing", "enabled", True)
    put("routing", "force_dialect", getattr(args, "force_dialect", None))
    if getattr(args, "diarize", False):
        put("diarization", "enabled", True)
    put("diarization", "min_speakers", getattr(args, "min_speakers", None))
    put("diarization", "max_speakers", getattr(args, "max_speakers", None))
    if getattr(args, "llm", False):
        put("postprocess", "llm_correction", True)
    if getattr(args, "formats", None):
        put("export", "formats", [f.strip() for f in args.formats.split(",") if f.strip()])
    put("export", "output_dir", getattr(args, "out_dir", None))
    return o


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ytt", description="Arabic YouTube transcriber")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="حمّل الصوت وقطّعه إلى مقاطع كلام")
    p.add_argument("source", help="رابط يوتيوب أو مسار ملف صوت/فيديو")
    p.add_argument("--config")
    p.add_argument("--workdir")
    p.add_argument("--vad", choices=["silero", "energy"])

    t = sub.add_parser("transcribe", help="من رابط/ملف إلى ملفات جاهزة (SRT/TXT/DOCX...)")
    t.add_argument("source", help="رابط يوتيوب أو مسار ملف صوت/فيديو")
    t.add_argument("--config", help="ملف YAML مخصص")
    t.add_argument("--workdir", help="مجلد العمل (الافتراضي: data/work/<معرّف المصدر>)")
    t.add_argument("--out-dir", help="مجلد المخرجات")
    t.add_argument("--formats", help="مثال: srt,txt,docx,vtt,json")
    t.add_argument("--model", help="مثال: large-v3 أو large-v3-turbo أو مسار نموذج CT2")
    t.add_argument("--language", help="مثال: ar (الافتراضي: اكتشاف تلقائي)")
    t.add_argument("--backend", help="faster-whisper | whisperx")
    t.add_argument("--device", choices=["auto", "cuda", "cpu"])
    t.add_argument("--vad", choices=["silero", "energy"])
    t.add_argument("--mode", choices=["verbatim", "clean"], help="سياسة الكتابة")
    t.add_argument("--glossary", help="ملف قاموس YAML")
    t.add_argument("--llm", action="store_true", help="فعّل تصحيح LLM (يتطلب postprocess.llm)")
    t.add_argument("--force", action="store_true", help="أعد تحضير الصوت من الصفر")
    t.add_argument("--route", action="store_true", help="وجِّه نموذج ASR حسب اللهجة")
    t.add_argument(
        "--force-dialect", help="اللهجة يدوياً (ma|eg|gulf|levant|msa)، يتجاوز التحديد الآلي"
    )
    t.add_argument("--diarize", action="store_true", help="ميّز المتحدثين (pyannote + HF_TOKEN)")
    t.add_argument("--min-speakers", type=int)
    t.add_argument("--max-speakers", type=int)

    e = sub.add_parser("export", help="أعد تصدير transcript.json بصيغ أخرى")
    e.add_argument("transcript", help="مسار transcript.json")
    e.add_argument("--config")
    e.add_argument("--out-dir")
    e.add_argument("--formats", help="مثال: srt,docx")
    e.add_argument("--name", help="اسم الملف الأساسي")

    dl = sub.add_parser("dialect", help="تحديد اللهجة وتدريب المحدِّد")
    dsub = dl.add_subparsers(dest="dialect_command", required=True)
    di = dsub.add_parser("identify", help="حدّد لهجة نص أو ملف (txt/transcript.json)")
    di.add_argument("text", help="نص مباشر أو مسار ملف")
    di.add_argument("--config")
    dt = dsub.add_parser("train", help="درِّب محدِّد n-gram من مراجع مجموعتك المصنَّفة")
    dt.add_argument("--dataset", required=True)
    dt.add_argument("--out", required=True, help="ملف النموذج (JSON)")
    dt.add_argument("--window", type=int, default=10, help="كلمات لكل عينة تدريب")

    ev = sub.add_parser("eval", help="تقييم الدقة على المجموعة الذهبية")
    esub = ev.add_subparsers(dest="eval_command", required=True)

    r = esub.add_parser("run", help="شغّل المتغيّرات واكتب report.json/report.md")
    r.add_argument("--dataset", required=True, help="مجلد المجموعة (فيه manifest.json)")
    r.add_argument("--variants", help="YAML للمتغيّرات (الافتراضي: baseline فقط)")
    r.add_argument("--config", help="ملف إعدادات أساسي")
    r.add_argument("--out", default="reports", help="مجلد التقارير")
    r.add_argument("--workdir", default="data/eval_work")
    r.add_argument("--from-raw", action="store_true", help="أعد المعالجة فقط على raw/ المحفوظ")
    r.add_argument("--save-raw", action="store_true", help="احفظ مخرج ASR الخام في raw/<variant>/")
    r.add_argument("--limit", type=int, help="أول N ملفات فقط (تجربة سريعة)")
    r.add_argument("--baseline-variant", help="المتغيّر المرجعي للمقارنة (الافتراضي: الأول)")
    r.add_argument("--update-baseline", help="اكتب خط أساس جديد في هذا الملف")
    r.add_argument("--check", help="خط أساس للمقارنة؛ يفشل (رمز 3) عند التراجع")
    r.add_argument("--tolerance", type=float, default=0.01, help="التراجع المسموح (0.01 = نقطة)")

    c = esub.add_parser("check", help="قارن report.json بخط أساس")
    c.add_argument("--report", required=True)
    c.add_argument("--baseline", required=True)
    c.add_argument("--tolerance", type=float, default=0.01)

    ed = esub.add_parser("dialect", help="قِس دقة محدِّد اللهجة على المجموعة الذهبية")
    ed.add_argument("--dataset", required=True)
    ed.add_argument("--config")
    ed.add_argument("--text", choices=["reference", "raw"], default="reference")
    ed.add_argument("--raw-variant", default="baseline")
    ed.add_argument("--out", default="reports")

    d = esub.add_parser("draft", help="ولّد مسودات مراجع للعناصر التي لا مرجع لها")
    d.add_argument("--dataset", required=True)
    d.add_argument("--config")
    d.add_argument("--workdir", default="data/eval_work")
    rv = sub.add_parser("review", help="محرر المراجعة وحلقة التغذية الراجعة")
    rsub = rv.add_subparsers(dest="review_command", required=True)
    rs = rsub.add_parser("start", help="افتح محرر المراجعة (Gradio) على مجلد عمل")
    rs.add_argument("workdir")
    rs.add_argument("--config")
    rs.add_argument("--port", type=int, default=7860)
    rs.add_argument("--share", action="store_true", help="رابط عام مؤقت (انتبه لخصوصية الصوت)")
    rs.add_argument("--reviewer", help="اسم المراجع (يُسجَّل مع كل تصحيح)")
    rs.add_argument("--audit-rate", type=float, help="نسبة غير المعلَّم التي تُدقَّق عشوائياً")
    rs.add_argument("--order", choices=["time", "risk"])
    rt = rsub.add_parser("stats", help="إحصاءات المراجعة وتقدير WER من عيّنة التدقيق")
    rt.add_argument("workdirs", nargs="+")
    rt.add_argument("--config")
    rc = rsub.add_parser("calibrate", help="عاير عتبات التعليم من تصحيحات حقيقية")
    rc.add_argument("workdirs", nargs="+")
    rc.add_argument("--config")
    rc.add_argument("--budget", type=float, default=0.3, help="أقصى نسبة نص تُراجَع (0.3 = 30%%)")
    rx = rsub.add_parser("export", help="حوّل المراجعات إلى مجموعة تدريب (audiofolder)")
    rx.add_argument("workdirs", nargs="+")
    rx.add_argument("--out", required=True)
    rx.add_argument("--exclude-golden", help="مجلد المجموعة الذهبية: تُستبعد فيديوهاتها من التدريب")
    rx.add_argument("--exclude-key", action="append", default=[], help="مفتاح مصدر إضافي للاستبعاد")
    rx.add_argument("--val-fraction", type=float, default=0.1)
    rx.add_argument("--min-s", type=float, default=1.0)
    rx.add_argument("--max-s", type=float, default=30.0)
    rx.add_argument("--no-accepted", action="store_true", help="المصحَّحة فقط (بلا المقبولة كما هي)")
    rf = rsub.add_parser("finalize", help="احفظ النسخة المراجَعة وصدِّرها (srt/docx/...)")
    rf.add_argument("workdir")
    rf.add_argument("--config")
    rf.add_argument("--formats")
    tr = sub.add_parser("train", help="ضبط LoRA لـ Whisper، تحويل، تسجيل، وبوابة اعتماد")
    tsub = tr.add_subparsers(dest="train_command", required=True)
    tc = tsub.add_parser("check-data", help="افحص بيانات التدريب قبل صرف ساعات GPU")
    tc.add_argument("--data", required=True, help="ناتج `ytt review export`")
    tc.add_argument("--golden", help="المجموعة الذهبية: يُرفض أي تسرّب منها")
    ts = tsub.add_parser("smoke", help="فحص دخان على Whisper عشوائي صغير (يتحقق من LoRA والدمج)")
    ts.add_argument("--out", help="مجلد لحفظ النموذج المدموج وإعادة تحميله")
    tr_run = tsub.add_parser("run", help="شغّل الضبط الدقيق (يحتاج GPU وtorch/transformers/peft)")
    tr_run.add_argument("--config", help="ملف YAML (انظر configs/train/darija_lora.yaml)")
    tr_run.add_argument("--data", dest="data_dir")
    tr_run.add_argument("--out", dest="output_dir")
    tr_run.add_argument("--base-model", dest="base_model")
    tr_run.add_argument("--epochs", dest="num_train_epochs", type=float)
    tr_run.add_argument("--max-steps", dest="max_steps", type=int)
    tr_run.add_argument("--lr", dest="learning_rate", type=float)
    tr_run.add_argument("--golden", dest="golden_dir")
    tr_run.add_argument("--replay", dest="replay_dir")
    tr_run.add_argument("--replay-ratio", dest="replay_ratio", type=float)
    tv = tsub.add_parser("convert", help="ادمج LoRA ثم حوّل إلى CTranslate2 (faster-whisper)")
    tv.add_argument("--adapter", required=True, help="best_adapter/ من التدريب")
    tv.add_argument("--base", required=True, help="النموذج الأساسي نفسه الذي دُرِّب عليه")
    tv.add_argument("--out", required=True, help="مجلد النموذج النهائي بصيغة CTranslate2")
    tv.add_argument("--quantization", default="float16", help="float16 | int8_float16 | int8 ...")
    tg = tsub.add_parser("register", help="سجّل النموذج للهجة وولّد متغيّرات القياس")
    tg.add_argument("--dialect", required=True)
    tg.add_argument("--model", required=True, help="مجلد CTranslate2")
    tg.add_argument("--name", help="اسم المتغيّر (الافتراضي: <dialect>_ft)")
    tg.add_argument("--dialects-file", default="dialects.yaml")
    tg.add_argument("--out", help="خريطة جديدة (الافتراضي: dialects.<name>.yaml بجانب المصدر)")
    tg.add_argument("--variants-out", help="اكتب متغيّرات القياس في هذا الملف")
    tb = tsub.add_parser("gate", help="هل يُعتمد النموذج؟ تحسّن مميَّز بلا تراجع على بقية اللهجات")
    tb.add_argument("--report", required=True, help="report.json من `ytt eval run`")
    tb.add_argument("--variant", required=True)
    tb.add_argument("--dialect", required=True)
    tb.add_argument("--baseline")
    tb.add_argument("--min-improvement", type=float, default=0.02)
    tb.add_argument("--max-regression", type=float, default=0.01)
    tb.add_argument("--min-items", type=int, default=5)
    sv = sub.add_parser("service", help="الخدمة التجارية: API وعامل ومستخدمون وحصص")
    sv.add_argument("--settings", help="ملف إعدادات الخدمة (أو YTT_SETTINGS)")
    vsub = sv.add_subparsers(dest="service_command", required=True)
    vsub.add_parser("init", help="أنشئ قاعدة البيانات ومجلدات التخزين")
    vu = vsub.add_parser("create-user", help="أنشئ مستخدماً وأعد مفتاح API (يُعرض مرة واحدة)")
    vu.add_argument("--name", required=True)
    vu.add_argument("--admin", action="store_true")
    vu.add_argument("--monthly-minutes", type=float)
    vu.add_argument("--max-file-minutes", type=float)
    vu.add_argument("--max-concurrent-jobs", type=int)
    vu.add_argument("--unlimited", action="store_true", help="بلا حصة شهرية ولا حد لطول الملف")
    vk = vsub.add_parser("create-key", help="مفتاح جديد لمستخدم موجود")
    vk.add_argument("user_id")
    vs = vsub.add_parser("serve", help="شغّل خادم API (uvicorn)")
    vs.add_argument("--host", default="127.0.0.1")
    vs.add_argument("--port", type=int, default=8000)
    vw = vsub.add_parser("worker", help="شغّل عامل المعالجة (واحد لكل GPU)")
    vw.add_argument("--poll", type=float, default=2.0)
    vsub.add_parser("cleanup", help="احذف بيانات المهام المنتهية بحسب سياسة الاحتفاظ")
    vr = vsub.add_parser("usage", help="استهلاك الشهر لكل مستخدم (مصدر الفوترة)")
    vr.add_argument("--month", help="YYYY-MM (الافتراضي: الحالي)")
    vsub.add_parser("export-consented", help="مجلدات عمل المهام المتبرَّع بها (لـ ytt review/export)")

    lc = sub.add_parser("licenses", help="تدقيق تراخيص الحزم المثبّتة (فحص آلي أولي)")
    lc.add_argument("--only-flagged", action="store_true", help="اعرض ما عليه علامات فقط")
    lc.add_argument(
        "--project", action="store_true", help="شجرة اعتماديات المشروع فقط (لا البيئة كلها)"
    )
    lc.add_argument(
        "--extras", default="service,ingest,audio,asr,export", help="extras مع --project"
    )
    lc.add_argument("--json", action="store_true")
    lc.add_argument("--fail-on-high", action="store_true", help="رمز خروج 3 إن وُجدت علامات خطيرة")
    return parser


def _run_service(args: argparse.Namespace) -> int:
    import time

    from transcriber.service import auth, jobs
    from transcriber.service.db import Database
    from transcriber.service.settings import Quotas, load_settings
    from transcriber.service.storage import Storage, purge_expired

    settings = load_settings(args.settings)
    db = Database(settings.db_path)
    storage = Storage(settings.data_dir)
    cmd = args.service_command

    if cmd == "init":
        print(f"جاهز: {settings.db_path}")
    elif cmd == "create-user":
        q = settings.default_quotas
        if args.unlimited:
            q = Quotas(
                monthly_minutes=None,
                max_file_minutes=None,
                max_concurrent_jobs=q.max_concurrent_jobs,
            )
        flags = {
            "monthly_minutes": args.monthly_minutes,
            "max_file_minutes": args.max_file_minutes,
            "max_concurrent_jobs": args.max_concurrent_jobs,
        }
        quotas = q.model_copy(update={k: v for k, v in flags.items() if v is not None})
        role = "admin" if args.admin else "user"
        user = auth.create_user(db, args.name, role=role, quotas=quotas)
        key, _ = auth.create_api_key(db, user.id)
        print(f"المستخدم: {user.id} ({user.role})\nالمفتاح (احفظه الآن، لن يُعرض ثانية):\n{key}")
    elif cmd == "create-key":
        key, kid = auth.create_api_key(db, args.user_id)
        print(f"المفتاح (يُعرض مرة واحدة) [{kid}]:\n{key}")
    elif cmd == "serve":
        try:
            import uvicorn
        except ImportError as e:
            from transcriber.errors import MissingDependencyError

            raise MissingDependencyError("ثبّت: `pip install -e .[service]`") from e
        from transcriber.service.api import create_app

        uvicorn.run(create_app(settings, db=db, storage=storage), host=args.host, port=args.port)
    elif cmd == "worker":
        from transcriber.service.worker import Worker

        Worker(db, storage, settings).run_forever(poll_s=args.poll)
    elif cmd == "cleanup":
        print(f"حُذفت بيانات {purge_expired(db, storage, settings, time.time())} مهمة")
    elif cmd == "usage":
        month = args.month or jobs.month_of(time.time())
        print(json.dumps(jobs.usage_report(db, month), ensure_ascii=False, indent=2))
    else:  # export-consented
        with db.connect() as c:
            rows = c.execute(
                "SELECT id FROM jobs WHERE training_consent=1 AND status=? AND purged_at IS NULL",
                (jobs.DONE,),
            ).fetchall()
        dirs = [
            str(storage.work_dir(r["id"]))
            for r in rows
            if (storage.work_dir(r["id"]) / "audio_16k.wav").is_file()
        ]
        print(json.dumps(dirs, ensure_ascii=False, indent=2))
    return 0


def _run_train(args: argparse.Namespace) -> int:
    import json

    cmd = args.train_command
    if cmd == "check-data":
        from transcriber.training.data import validate_dataset

        rep = validate_dataset(args.data, golden_dir=args.golden)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["ok"] else 3

    if cmd == "smoke":
        from transcriber.training.smoke import run_smoke

        print(json.dumps(run_smoke(args.out), ensure_ascii=False, indent=2))
        return 0

    if cmd == "run":
        from transcriber.training.config import load_train_config
        from transcriber.training.finetune import run_finetune

        keys = ("data_dir", "output_dir", "base_model", "num_train_epochs", "max_steps",
                "learning_rate", "golden_dir", "replay_dir", "replay_ratio")  # fmt: skip
        cfg = load_train_config(args.config, {k: getattr(args, k, None) for k in keys})
        rep = run_finetune(cfg)
        print(f"أفضل WER تحقق: {rep['best_val_wer']} عند الخطوة {rep['best_step']}")
        print(f"التالي: ytt train convert --adapter {cfg.output_dir}/best_adapter "
              f"--base {cfg.base_model} --out <مجلد CT2>")  # fmt: skip
        return 0

    if cmd == "convert":
        import shutil
        import tempfile

        from transcriber.training.convert import convert_to_ct2, merge_lora

        with tempfile.TemporaryDirectory() as tmp:
            merged = merge_lora(args.adapter, args.base, Path(tmp) / "merged")
            out = convert_to_ct2(merged, args.out, args.quantization)
            shutil.rmtree(merged, ignore_errors=True)
        print(f"نموذج CTranslate2 جاهز: {out}")
        print("التالي: ytt train register --dialect <لهجة> --model", out)
        return 0

    if cmd == "register":
        from transcriber.training.register import benchmark_variants, register_dialect_model

        name = args.name or f"{args.dialect}_ft"
        src = Path(args.dialects_file)
        out_file = Path(args.out) if args.out else src.with_name(f"dialects.{name}.yaml")
        written = register_dialect_model(
            args.dialect, args.model, out_file, dialects_file=args.dialects_file
        )
        snippet = benchmark_variants(name, args.model, written)
        if args.variants_out:
            Path(args.variants_out).write_text(snippet, encoding="utf-8")
        print(f"كُتبت الخريطة: {written}\n\n{snippet}")
        return 0

    from transcriber.training.gate import evaluate_gate

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    res = evaluate_gate(
        report, variant=args.variant, dialect=args.dialect, baseline=args.baseline,
        min_improvement=args.min_improvement, max_regression=args.max_regression,
        min_items=args.min_items,
    )  # fmt: skip
    print(f"القرار: {res.verdict}")
    for r in res.reasons:
        print(f"  - {r}")
    return {"promote": 0, "reject": 3}.get(res.verdict, 4)


def _run_review(args: argparse.Namespace) -> int:
    import json

    from transcriber.review import (
        ReviewController,
        ReviewSession,
        aggregate_stats,
        calibrate,
        export_training_set,
        golden_exclusions,
        session_stats,
    )

    ov: dict[str, Any] = {}
    if getattr(args, "audit_rate", None) is not None:
        ov.setdefault("review", {})["audit_rate"] = args.audit_rate
    if getattr(args, "order", None):
        ov.setdefault("review", {})["order"] = args.order
    if getattr(args, "formats", None):
        ov["export"] = {"formats": [f.strip() for f in args.formats.split(",") if f.strip()]}
    cfg = load_config(getattr(args, "config", None), ov)

    if args.review_command == "start":
        from transcriber.review.app import launch

        launch(args.workdir, cfg, port=args.port, share=args.share, reviewer=args.reviewer)
        return 0

    if args.review_command == "finalize":
        session = ReviewSession.open(args.workdir, cfg.review)
        print(ReviewController(session, cfg.export).finish())
        return 0

    if args.review_command == "export":
        keys: set[str] = set(args.exclude_key)
        stems: set[str] = set()
        if args.exclude_golden:
            gold_keys, gold_stems = golden_exclusions(args.exclude_golden)
            keys |= gold_keys
            stems |= gold_stems
        manifest = export_training_set(
            args.workdirs, args.out, exclude_keys=keys, exclude_stems=stems,
            val_fraction=args.val_fraction, min_s=args.min_s, max_s=args.max_s,
            include_accepted=not args.no_accepted,
        )  # fmt: skip
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    sessions = [ReviewSession.open(w, cfg.review) for w in args.workdirs]
    if args.review_command == "stats":
        agg = aggregate_stats(sessions)
        print(json.dumps(agg, ensure_ascii=False, indent=2))
        if not agg["reliable"]:
            print("⚠ عيّنة التدقيق أقل من 10 مقاطع: تقدير WER غير مستقر.")
        for s, w in zip(sessions, args.workdirs, strict=True):
            per = session_stats(s)
            print(f"\n{w}: {per['counts']} | WER مقدَّر: {per['estimated_wer']}")
        return 0

    result = calibrate(sessions, cfg.postprocess, args.budget)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _run_dialect(args: argparse.Namespace) -> int:
    from transcriber.dialect import NgramIdentifier, build_identifier, leave_one_item_out
    from transcriber.evaluation import load_golden

    if args.dialect_command == "identify":
        cfg = load_config(args.config)
        p = Path(args.text)
        if p.is_file():
            raw = p.read_text(encoding="utf-8")
            text = Transcript.from_json(raw).text if p.suffix == ".json" else raw
        else:
            text = args.text
        r = build_identifier(cfg.routing).identify(text)
        print(f"اللهجة: {r.dialect} | ثقة: {r.confidence:.2f} | أدلة: {r.evidence:.1f}"
              + (f" | {r.reason}" if r.reason else ""))  # fmt: skip
        for k, v in sorted(r.scores.items(), key=lambda kv: -kv[1]):
            print(f"  {k:8s} {v:.3f}")
        return 0

    ds = load_golden(args.dataset)
    items = {i.id: (ds.reference_text(i), i.dialect) for i in ds.items}
    windows = {}
    for iid, (text, _) in items.items():
        w = text.split()
        windows[iid] = [" ".join(w[k : k + args.window]) for k in range(0, len(w), args.window)]
    samples = [(chunk, lab) for iid, (_, lab) in items.items() for chunk in windows[iid]]
    model = NgramIdentifier().fit(samples)
    model.save(args.out)
    print(f"دُرِّب على {len(samples)} عينة من {len(items)} ملفاً → {args.out}")
    loo = leave_one_item_out(items, windows)
    if loo["accuracy"] is None:
        print("تعذّر LOO: يلزم ملفان على الأقل من لهجتين مختلفتين.")
    else:
        print(f"دقة leave-one-item-out: {loo['accuracy'] * 100:.0f}% على {loo['n']} ملفاً")
        if loo["n"] < 20:
            print("⚠️ ملفات قليلة: الرقم إرشادي. لا تقيس المحدِّد على ما دُرِّب عليه.")
    print(
        "⚠️ دُرِّب هذا المحدِّد على مراجع مجموعتك الذهبية: لا تقِس الـ Router الكامل (WER) على "
        "الملفات نفسها، فالتوجيه حينها «رأى» نصوصها. استخدم نصوصاً منفصلة للتدريب."
    )
    return 0


def _run_eval(args: argparse.Namespace) -> int:
    import json

    from transcriber.evaluation import (
        baseline_from_summary,
        check_regression,
        load_golden,
        load_variants,
        render_markdown,
        run_benchmark,
        summarize,
        write_reports,
    )
    from transcriber.evaluation.draft import draft_references

    if args.eval_command == "check":
        summary = json.loads(Path(args.report).read_text(encoding="utf-8"))
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        ok, messages = check_regression(summary, baseline, args.tolerance)
        print("\n".join(messages) or "لا تغييرات تُذكر عن خط الأساس")
        return 0 if ok else 3

    if args.eval_command == "dialect":
        import json as _json

        from transcriber.dialect import build_identifier
        from transcriber.evaluation.dialect_eval import (
            evaluate_identifier,
            render_dialect_markdown,
        )

        cfg = load_config(args.config)
        rep = evaluate_identifier(
            load_golden(args.dataset),
            build_identifier(cfg.routing),
            text_from=args.text,
            raw_variant=args.raw_variant,
            min_confidence=cfg.routing.min_confidence,
        )
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "dialect_eval.json").write_text(
            _json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        report_md = render_dialect_markdown(rep)
        (out / "dialect_eval.md").write_text(report_md, encoding="utf-8")
        print(report_md)
        return 0

    if args.eval_command == "draft":
        ds = load_golden(args.dataset, require_references=False)
        files = draft_references(ds, base_config=args.config, workdir=args.workdir)
        for f in files:
            print(f"  {f}")
        print(f"{len(files)} مسودة. صحّحها ثم أعد تسميتها (احذف .draft) قبل القياس.")
        return 0

    ds = load_golden(args.dataset)
    results = run_benchmark(
        ds,
        load_variants(args.variants),
        base_config=args.config,
        workdir=args.workdir,
        from_raw=args.from_raw,
        save_raw=args.save_raw,
        limit=args.limit,
    )
    summary = summarize(results, args.baseline_variant)
    js, md = write_reports(summary, args.out, ds.name)
    print(render_markdown(summary, ds.name))
    print(f"→ {js}\n→ {md}")
    if args.update_baseline:
        Path(args.update_baseline).write_text(
            json.dumps(baseline_from_summary(summary), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"خط الأساس حُدِّث: {args.update_baseline}")
    if args.check:
        baseline = json.loads(Path(args.check).read_text(encoding="utf-8"))
        ok, messages = check_regression(summary, baseline, args.tolerance)
        print("\n".join(messages))
        return 0 if ok else 3
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "eval":
            return _run_eval(args)
        if args.command == "dialect":
            return _run_dialect(args)
        if args.command == "review":
            return _run_review(args)
        if args.command == "train":
            return _run_train(args)
        if args.command == "service":
            return _run_service(args)
        if args.command == "licenses":
            from dataclasses import asdict

            from transcriber import licenses as lic

            if args.project:
                extras = [e.strip() for e in args.extras.split(",") if e.strip()]
                pkgs, missing = lic.collect_tree(extras=extras)
                if missing:
                    print(f"⚠ غير مثبّتة (لم تُفحص): {', '.join(missing)}", file=sys.stderr)
            else:
                pkgs = lic.collect()
            if args.json:
                print(json.dumps([asdict(p) for p in pkgs], ensure_ascii=False, indent=2))
            else:
                print(lic.render_markdown(pkgs, args.only_flagged))
            return 3 if args.fail_on_high and any(p.severity == "high" for p in pkgs) else 0
        cfg = load_config(getattr(args, "config", None), _overrides(args))

        if args.command == "prepare":
            prepared = prepare_audio(args.source, cfg, args.workdir)
            print(f"العنوان : {prepared.metadata.title}")
            print(f"المدة    : {prepared.duration:.1f}s | الكلام: {prepared.speech_duration:.1f}s")
            print(f"المقاطع : {len(prepared.chunks)}")

        elif args.command == "transcribe":
            from transcriber.pipeline import run_pipeline

            res = run_pipeline(
                args.source, cfg, workdir=args.workdir, out_dir=args.out_dir, force=args.force
            )
            pp = res.transcript.metadata.get("postprocess", {})
            print(f"العنوان   : {res.prepared.metadata.title}")
            n_review = pp.get("needs_review", 0)
            print(f"المقاطع   : {len(res.transcript.segments)} | للمراجعة: {n_review}")
            for fmt, path in res.files.items():
                print(f"  {fmt:5s} → {path}")

        elif args.command == "export":
            t = Transcript.from_json(Path(args.transcript).read_text(encoding="utf-8"))
            name = args.name or Path(args.transcript).stem
            files = export_transcript(t, cfg.export.output_dir, name, cfg.export)
            for fmt, path in files.items():
                print(f"  {fmt:5s} → {path}")
    except TranscriberError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
