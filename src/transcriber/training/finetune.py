"""ضبط Whisper بـ LoRA (transformers + peft). الجزء الوحيد الذي يحتاج torch؛ كل ما يمكن اختباره
بدونه (بناء المعاملات، تتبّع الأفضل، البيانات، collator، المقاييس) نقي ومفصول وله اختبارات.

⚠ لم يُشغَّل هذا الملف على GPU/نموذج حقيقي في بيئة التطوير. شغّل `ytt train smoke` أولاً: يتحقق من
البيئة ومن دمج LoRA على Whisper عشوائي صغير في ثوانٍ، قبل أن تصرف ساعات GPU.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from transcriber.errors import MissingDependencyError
from transcriber.logging_utils import get_logger
from transcriber.training.config import TrainConfig
from transcriber.training.data import DataError, mix_replay, read_split, validate_dataset
from transcriber.training.dataset import SpeechSeq2SeqCollator, WhisperDataset, make_compute_metrics

log = get_logger("training")


def build_training_args(
    cfg: TrainConfig, accepted: set[str], cuda_available: bool, out_dir: str
) -> dict[str, Any]:
    """معاملات Seq2SeqTrainingArguments متوافقة مع إصدار transformers المثبَّت (accepted = أسماؤها).

    - eval_strategy كان evaluation_strategy قبل 4.41.
    - load_best_model_at_end معطّل عمداً: نحفظ أفضل adapter بأنفسنا (سلوكه مع PEFT تغيّر).
    """
    use_bf16 = cfg.bf16
    use_fp16 = cfg.fp16 if cfg.fp16 is not None else (cuda_available and not use_bf16)
    kwargs: dict[str, Any] = {
        "output_dir": out_dir,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "learning_rate": cfg.learning_rate,
        "warmup_steps": cfg.warmup_steps,
        "weight_decay": cfg.weight_decay,
        "num_train_epochs": cfg.num_train_epochs,
        "max_steps": cfg.max_steps if cfg.max_steps else -1,
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "fp16": bool(use_fp16),
        "bf16": use_bf16,
        "eval_strategy" if "eval_strategy" in accepted else "evaluation_strategy": "steps",
        "eval_steps": cfg.eval_steps,
        "predict_with_generate": True,
        "generation_max_length": cfg.generation_max_length,
        "save_strategy": "steps",
        "save_steps": cfg.save_steps,
        "save_total_limit": 2,
        "logging_steps": cfg.logging_steps,
        "report_to": cfg.report_to,
        "remove_unused_columns": False,  # بياناتنا تصل جاهزة؛ الحذف التلقائي يسقط الأعمدة
        "label_names": ["labels"],  # PEFT يخفي توقيع forward فلا يستنتجها Trainer
        "dataloader_num_workers": cfg.num_workers,
        "seed": cfg.seed,
        "load_best_model_at_end": False,
    }
    if cfg.gradient_checkpointing and "gradient_checkpointing_kwargs" in accepted:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return kwargs


class BestTracker:
    """أفضل WER تحقق + إيقاف مبكر: يعيد (تحسّن؟، أوقف؟) عند كل تقييم."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best = float("inf")
        self.best_step: int | None = None
        self.bad = 0

    def update(self, wer: float, step: int) -> tuple[bool, bool]:
        if wer < self.best:
            self.best, self.best_step, self.bad = wer, step, 0
            return True, False
        self.bad += 1
        return False, self.bad >= self.patience


def _require_stack() -> None:
    missing = []
    for mod in ("torch", "transformers", "peft"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise MissingDependencyError(
            f"مكتبات التدريب ناقصة: {', '.join(missing)}. ثبّتها: `pip install -e .[train]`"
        )


def run_finetune(cfg: TrainConfig) -> dict[str, Any]:
    _require_stack()
    import inspect

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        TrainerCallback,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        set_seed,
    )

    started = time.time()
    set_seed(cfg.seed)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    processor = WhisperProcessor.from_pretrained(
        cfg.base_model, language=cfg.language, task="transcribe"
    )
    tok = processor.tokenizer

    # 1) فحص البيانات بمفكِّك النموذج الفعلي (أطوال الوسوم الحقيقية، التسرّب، السياسات)
    validation = validate_dataset(
        cfg.data_dir,
        golden_dir=cfg.golden_dir,
        token_counter=lambda t: len(tok(t).input_ids),
        max_label_tokens=cfg.max_label_tokens,
    )
    for w in validation["warnings"]:
        log.warning(w)
    if not validation["ok"]:
        raise DataError("فحص البيانات فشل:\n- " + "\n- ".join(validation["errors"]))

    train_ex = read_split(cfg.data_dir, "train")
    val_ex = read_split(cfg.data_dir, "validation")
    if not val_ex:
        raise DataError(
            "لا بيانات تحقق (validation/): بدونها لا قياس WER ولا إيقاف مبكر ولا اختيار أفضل نقطة. "
            "اصدّر بـ `ytt review export --val-fraction 0.1` من فيديوهات كافية."
        )
    if cfg.replay_dir:
        train_ex = mix_replay(
            train_ex, read_split(cfg.replay_dir, "train"), cfg.replay_ratio, cfg.seed
        )

    feature_fn = lambda a: processor.feature_extractor(a, sampling_rate=16000).input_features[0]  # noqa: E731
    tokenize_fn = lambda t: tok(t).input_ids  # noqa: E731
    train_ds = WhisperDataset(
        train_ex, feature_fn, tokenize_fn, augment_cfg=cfg.augment, seed=cfg.seed
    )
    val_ds = WhisperDataset(val_ex, feature_fn, tokenize_fn)

    # 2) النموذج + LoRA
    kwargs: dict[str, Any] = {}
    if cfg.load_in_8bit:
        from transformers import BitsAndBytesConfig

        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="auto")
    else:
        kwargs["torch_dtype"] = getattr(torch, cfg.torch_dtype)
    model = WhisperForConditionalGeneration.from_pretrained(cfg.base_model, **kwargs)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.language = cfg.language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    if cfg.load_in_8bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model)
    elif cfg.gradient_checkpointing:
        # القاعدة مجمَّدة: بدون هذا لا تصل التدرجات عبر checkpointing (وصفة PEFT لـ Whisper)
        model.model.encoder.conv1.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            target_modules=cfg.lora.target_modules,
            lora_dropout=cfg.lora.dropout,
            bias=cfg.lora.bias,
        ),
    )
    trainable, total = model.get_nb_trainable_parameters()
    log.info("معاملات قابلة للتدريب: %d من %d (%.2f%%)", trainable, total, 100 * trainable / total)

    # 3) المدرِّب مع حفظ أفضل adapter والإيقاف المبكر
    tracker = BestTracker(cfg.early_stopping_patience)
    best_dir = out / "best_adapter"

    class BestAdapter(TrainerCallback):  # type: ignore[misc]
        def on_evaluate(self, args, state, control, metrics=None, model=None, **kw):  # noqa: ANN001
            wer = (metrics or {}).get("eval_wer")
            if wer is None or model is None:
                return
            improved, stop = tracker.update(float(wer), int(state.global_step))
            if improved:
                model.save_pretrained(str(best_dir))
            if stop:
                control.should_training_stop = True

    class SetEpoch(TrainerCallback):  # type: ignore[misc]
        def on_epoch_begin(self, args, state, control, **kw):  # noqa: ANN001
            train_ds.set_epoch(int(state.epoch or 0))

    accepted = set(inspect.signature(Seq2SeqTrainingArguments).parameters)
    args = Seq2SeqTrainingArguments(
        **build_training_args(cfg, accepted, torch.cuda.is_available(), str(out / "checkpoints"))
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=SpeechSeq2SeqCollator(model.config.decoder_start_token_id),
        compute_metrics=make_compute_metrics(tok),
        callbacks=[BestAdapter(), SetEpoch()],
    )
    ckpts = list((out / "checkpoints").glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if (cfg.resume and ckpts) else None)

    model.save_pretrained(str(out / "final_adapter"))
    if tracker.best_step is None:
        log.warning("لم يحدث تقييم؛ لا best_adapter. استخدم final_adapter.")
    processor.save_pretrained(str(out / "processor"))

    report: dict[str, Any] = {
        "base_model": cfg.base_model,
        "config": cfg.model_dump(),
        "validation": validation,
        "trainable_params": trainable,
        "total_params": total,
        "best_val_wer": None if tracker.best_step is None else tracker.best,
        "best_step": tracker.best_step,
        "stopped_early": tracker.bad >= cfg.early_stopping_patience,
        "log_history": trainer.state.log_history,
        "seconds": round(time.time() - started, 1),
        "versions": _versions(),
    }
    (out / "train_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return report


def _versions() -> dict[str, str]:
    out = {}
    for m in ("torch", "transformers", "peft"):
        try:
            out[m] = str(__import__(m).__version__)
        except Exception:
            out[m] = "?"
    return out
