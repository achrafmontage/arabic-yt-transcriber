"""تصحيح لاحق بنموذج لغوي مفتوح، مقيَّد بصرامة كي لا يُغيّر كلام المتحدث.

الضمانات:
- لا يرى إلا المقاطع المشكوك فيها (ثقة منخفضة)، مع سياق مجاور للقراءة فقط.
- يُخرج تعديلات (قبل/بعد) وليس نصاً معاد كتابته؛ كل تعديل يُتحقق منه ويُطبَّق وحده.
- يُرفض أي تعديل: قبله غير موجود/متكرر، أو يحذف، أو يُدخل حروفاً لاتينية، أو يتجاوز نسبة التغيير.
- كل تعديل يُسجَّل (kind=llm) ويُعلَّم المقطع للمراجعة.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Protocol

from transcriber.config import LLMConfig, PostprocessConfig
from transcriber.errors import LLMError
from transcriber.logging_utils import get_logger
from transcriber.postprocess.textdist import levenshtein
from transcriber.postprocess.tokens import tokenize
from transcriber.types import Segment, Transcript

log = get_logger("postprocess.llm")

SYSTEM_PROMPT = (
    "You fix speech-recognition errors in Arabic transcripts (MSA and dialects). "
    "STRICT RULES: (1) Fix only words that are clearly misrecognized, using the context and the "
    "glossary. (2) Never rephrase, translate, summarize, or convert dialect to Modern Standard "
    "Arabic. (3) Never add or delete content. (4) Keep each fix as small as possible. "
    "(5) If unsure, return no edit. Reply with ONLY a JSON array: "
    '[{"id": <int>, "before": "<exact words from the segment text>", "after": "<fixed words>"}]. '
    "Return [] if nothing needs fixing."
)

_LATIN = re.compile(r"[A-Za-z]")


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class OpenAICompatClient:
    """عميل HTTP لأي خادم متوافق مع OpenAI (vLLM / Ollama / llama.cpp)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout_s: float = 120,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.timeout_s = timeout_s

    def complete(self, system: str, user: str) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": self.temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                data = json.load(r)
            return str(data["choices"][0]["message"]["content"])
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError, OSError) as e:
            raise LLMError(f"LLM request failed: {e}") from e


def build_llm_client(cfg: LLMConfig) -> LLMClient | None:
    if not cfg.base_url or not cfg.model:
        return None
    key = os.environ.get(cfg.api_key_env) if cfg.api_key_env else None
    return OpenAICompatClient(cfg.base_url, cfg.model, key, cfg.temperature, cfg.timeout_s)


def parse_edits(raw: str) -> list[dict[str, Any]]:
    """استخرج مصفوفة JSON من ردّ النموذج (يتسامح مع أسوار ``` ونص إضافي)."""
    text = re.sub(r"```(?:json)?", "", raw)
    a, b = text.find("["), text.rfind("]")
    if a == -1 or b <= a:
        return []
    try:
        data = json.loads(text[a : b + 1])
    except json.JSONDecodeError:
        return []
    return [
        d
        for d in data
        if isinstance(d, dict)
        and isinstance(d.get("id"), int)
        and isinstance(d.get("before"), str)
        and isinstance(d.get("after"), str)
    ]


def apply_edits(
    seg: Segment, edits: list[dict[str, Any]], max_edit_ratio: float
) -> tuple[Segment, list[dict[str, str]]]:
    """طبّق التعديلات المقبولة فقط؛ يعيد (المقطع الجديد، التعديلات المقبولة)."""
    original = seg.text
    text = original
    accepted: list[dict[str, str]] = []
    for e in edits:
        before, after = e["before"].strip(), e["after"].strip()
        if not before or not after or before == after or "\n" in after:
            continue
        if text.count(before) != 1:
            continue
        if _LATIN.search(after) and not _LATIN.search(before):
            continue
        candidate = text.replace(before, after, 1)
        if levenshtein(original, candidate) / max(len(original), 1) > max_edit_ratio:
            continue
        text = candidate
        accepted.append({"kind": "llm", "before": before, "after": after})
    if not accepted:
        return seg, []

    out = seg.model_copy(deep=True)
    toks, aligned = tokenize(seg)
    new_tokens = text.split()
    if aligned and len(new_tokens) == len(toks):
        out.words = [
            w.model_copy(update={"text": t}) for w, t in zip(seg.words, new_tokens, strict=True)
        ]
    elif seg.words:
        out.meta["words_aligned"] = False
    out.text = text
    out.needs_review = True
    out.meta.setdefault("corrections", []).extend(accepted)
    flags = out.meta.setdefault("flags", [])
    if "llm_corrected" not in flags:
        flags.append("llm_corrected")
    return out, accepted


def _needs_llm(seg: Segment) -> bool:
    flags = seg.meta.get("flags", [])
    return "low_confidence" in flags or "low_conf_words" in flags


def correct_with_llm(
    transcript: Transcript,
    client: LLMClient,
    glossary_terms: list[str],
    cfg: PostprocessConfig,
) -> Transcript:
    out = transcript.model_copy(deep=True)
    targets = [i for i, s in enumerate(out.segments) if _needs_llm(s)]
    applied = failed_batches = 0
    for k in range(0, len(targets), cfg.llm.batch_size):
        batch = targets[k : k + cfg.llm.batch_size]
        payload = {
            "glossary": glossary_terms,
            "segments": [
                {
                    "id": i,
                    "prev": out.segments[i - 1].text if i > 0 else "",
                    "text": out.segments[i].text,
                    "next": out.segments[i + 1].text if i + 1 < len(out.segments) else "",
                    "low_confidence_words": [
                        out.segments[i].words[j].text
                        for j in out.segments[i].meta.get("low_conf_words", [])
                        if j < len(out.segments[i].words)
                    ],
                }
                for i in batch
            ],
        }
        try:
            raw = client.complete(SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False))
        except LLMError as e:
            log.warning("LLM batch failed: %s", e)
            failed_batches += 1
            continue
        by_id: dict[int, list[dict[str, Any]]] = {}
        for edit in parse_edits(raw):
            if edit["id"] in batch:  # يتجاهل معرّفات خارج الدفعة
                by_id.setdefault(edit["id"], []).append(edit)
        for i, edits in by_id.items():
            new_seg, accepted = apply_edits(out.segments[i], edits, cfg.llm_max_edit_ratio)
            out.segments[i] = new_seg
            applied += len(accepted)
    out.metadata["llm"] = {
        "targets": len(targets),
        "applied": applied,
        "failed_batches": failed_batches,
    }
    return out
