"""فحص دخان: Whisper عشوائي صغير + LoRA، بلا تنزيلات وفي ثوانٍ على CPU.

يتحقق من أن بيئتك سليمة قبل صرف ساعات GPU: أسماء وحدات LoRA، الـ collator مع -100، انخفاض الخسارة،
والأهم: **أن الدمج (merge_and_unload) يعطي نفس مخرجات نموذج LoRA** — خطأ هنا يعني أن النموذج المحوَّل
لـ CTranslate2 يختلف عمّا دُرِّب وقيس.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transcriber.errors import MissingDependencyError, TranscriberError
from transcriber.training.config import LoraSettings
from transcriber.training.dataset import SpeechSeq2SeqCollator


def run_smoke(out_dir: str | Path | None = None, steps: int = 25) -> dict[str, Any]:
    try:
        import numpy as np
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import WhisperConfig, WhisperForConditionalGeneration
    except ImportError as e:
        raise MissingDependencyError("ثبّت: `pip install -e .[train]`") from e

    torch.manual_seed(0)
    cfg = WhisperConfig(
        vocab_size=100, num_mel_bins=8, d_model=32, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64,
        decoder_ffn_dim=64, max_source_positions=50, max_target_positions=32,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=3,
    )  # fmt: skip
    base = WhisperForConditionalGeneration(cfg).eval()

    lora = LoraSettings(r=4, alpha=8, dropout=0.0)
    model = get_peft_model(
        base,
        LoraConfig(
            r=lora.r, lora_alpha=lora.alpha, target_modules=lora.target_modules, lora_dropout=0.0
        ),
    )
    trainable, total = model.get_nb_trainable_parameters()
    checks: dict[str, Any] = {"trainable_params": trainable, "total_params": total}
    if not 0 < trainable < total * 0.5:
        raise TranscriberError(f"LoRA لم يطبَّق كما يجب: {trainable}/{total} قابلة للتدريب")

    rng = np.random.default_rng(0)
    batch = [
        {"input_features": rng.standard_normal((8, 100)).astype(np.float32),
         "labels": [3, *rng.integers(4, 100, size=n).tolist(), 2]}
        for n in (5, 8)
    ]  # fmt: skip
    data = SpeechSeq2SeqCollator(cfg.decoder_start_token_id)(batch)
    checks["collator_label_shape"] = list(data["labels"].shape)
    if int(data["labels"][0, 0]) == cfg.decoder_start_token_id:
        raise TranscriberError("الـ collator لم يُزل decoder_start_token_id")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    model.train()
    first = last = 0.0
    for i in range(steps):
        loss = model(input_features=data["input_features"], labels=data["labels"]).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        first, last = (float(loss) if i == 0 else first), float(loss)
    checks.update(loss_first=first, loss_last=last)
    if not last < first:
        raise TranscriberError(f"الخسارة لم تنخفض ({first:.3f} → {last:.3f}): تدريب معطوب")

    model.eval()
    with torch.no_grad():
        before = model(input_features=data["input_features"], labels=data["labels"]).logits.clone()
        merged = model.merge_and_unload().eval()
        after = merged(input_features=data["input_features"], labels=data["labels"]).logits
    diff = float((before - after).abs().max())
    checks["merge_max_abs_diff"] = diff
    if diff > 1e-4:
        raise TranscriberError(f"الدمج يغيّر المخرجات (فرق {diff:.2e}): لا تحوّل هذا النموذج")

    if out_dir is not None:
        merged.save_pretrained(str(out_dir))
        reloaded = WhisperForConditionalGeneration.from_pretrained(str(out_dir)).eval()
        with torch.no_grad():
            again = reloaded(input_features=data["input_features"], labels=data["labels"]).logits
        checks["reload_max_abs_diff"] = float((after - again).abs().max())
        if checks["reload_max_abs_diff"] > 1e-5:
            raise TranscriberError("النموذج المحفوظ يختلف عن الذي في الذاكرة")
    checks["ok"] = True
    return checks
