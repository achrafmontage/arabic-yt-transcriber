"""واجهة Gradio لمحرر المراجعة (مراجع واحد محلياً). طبقة رقيقة فوق ReviewController.

مراجع واحد محلياً. واجهة مراجعة متعددة المستخدمين (حسابات، طوابير، صلاحيات) **لم تُبنَ**:
خدمة الخطوة 10 تُرجع نتائج جاهزة، والمراجعة تتم محلياً عبر `ytt review` على مجلد العمل.
منطق المراجعة كله في ReviewSession بلا اعتماد على Gradio، فيمكن بناء واجهة فوقه لاحقاً.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transcriber.config import AppConfig
from transcriber.errors import MissingDependencyError
from transcriber.review.controller import Frame, ReviewController
from transcriber.review.session import ReviewSession


def _outputs(f: Frame) -> tuple[str, str | None, str, str, str, str]:
    return f.progress, f.audio, f.words_html, f.raw_text, f.text, f.info


def build_app(session: ReviewSession, cfg: AppConfig | None = None) -> Any:
    try:
        import gradio as gr
    except ImportError as e:
        raise MissingDependencyError(
            "gradio غير مثبت: `pip install gradio` (أو `pip install -e .[app]`)"
        ) from e

    cfg = cfg or AppConfig()
    ctrl = ReviewController(
        session, cfg.export, word_low=cfg.postprocess.low_confidence_word_threshold
    )

    with gr.Blocks(title="مراجعة التفريغ") as demo:
        gr.Markdown("## مراجعة التفريغ\nاستمع، صحّح النص، ثم «حفظ». «صحيح» يقبل النص كما هو.")
        progress = gr.Markdown()
        audio = gr.Audio(label="الصوت", type="filepath", interactive=False, autoplay=True)
        words = gr.HTML(label="الكلمات (الأحمر = ثقة منخفضة)")
        raw = gr.Textbox(label="مخرج ASR الخام", interactive=False, rtl=True, lines=2)
        text = gr.Textbox(label="النص (عدّله ثم «حفظ»)", rtl=True, lines=4)
        info = gr.Markdown()
        with gr.Row():
            b_prev = gr.Button("⬅ السابق")
            b_ok = gr.Button("✔ صحيح", variant="primary")
            b_save = gr.Button("💾 حفظ التصحيح", variant="primary")
            b_skip = gr.Button("⏭ تخطٍّ")
            b_next = gr.Button("التالي ➡")
        b_finish = gr.Button("إنهاء وتصدير")
        finish_msg = gr.Markdown()

        outs = [progress, audio, words, raw, text, info]
        demo.load(lambda: _outputs(ctrl.current()), None, outs, api_name="current")
        b_ok.click(lambda: _outputs(ctrl.accept()), None, outs, api_name="accept")
        b_save.click(lambda t: _outputs(ctrl.save(t)), [text], outs, api_name="save")
        b_skip.click(lambda: _outputs(ctrl.skip()), None, outs, api_name="skip")
        b_prev.click(lambda: _outputs(ctrl.go(-1)), None, outs, api_name="prev")
        b_next.click(lambda: _outputs(ctrl.go(1)), None, outs, api_name="next")
        b_finish.click(ctrl.finish, None, finish_msg, api_name="finish")
    return demo


def launch(
    workdir: str | Path,
    cfg: AppConfig | None = None,
    *,
    port: int = 7860,
    share: bool = False,
    reviewer: str | None = None,
) -> None:
    cfg = cfg or AppConfig()
    session = ReviewSession.open(workdir, cfg.review, reviewer=reviewer)
    demo = build_app(session, cfg)
    # allowed_paths: Gradio لا يخدم ملفات خارج المجلد الحالي/المؤقت إلا بإذن صريح
    demo.launch(server_port=port, share=share, allowed_paths=[str(Path(workdir).resolve())])
