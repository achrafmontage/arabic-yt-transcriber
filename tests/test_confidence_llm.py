import http.server
import json
import threading

import pytest

from transcriber.config import PostprocessConfig, load_config
from transcriber.errors import LLMError
from transcriber.postprocess.confidence import flag_low_confidence
from transcriber.postprocess.llm_correct import (
    OpenAICompatClient,
    apply_edits,
    build_llm_client,
    correct_with_llm,
    parse_edits,
)
from transcriber.types import Segment, Transcript, Word

PP = PostprocessConfig()


def test_flag_low_confidence_segment_and_words():
    words = [
        Word(start=i, end=i + 1, text=f"w{i}", confidence=c)
        for i, c in enumerate([0.9, 0.2, 0.3, 0.95])
    ]
    s = Segment(start=0, end=4, text="w0 w1 w2 w3", words=words, confidence=0.7)
    out = flag_low_confidence(s, PP)
    assert out.needs_review and out.meta["low_conf_words"] == [1, 2]
    assert out.meta["flags"] == ["low_conf_words"]
    ok = flag_low_confidence(Segment(start=0, end=1, text="x", confidence=0.95), PP)
    assert not ok.needs_review
    low = flag_low_confidence(Segment(start=0, end=1, text="x", confidence=0.3), PP)
    assert "low_confidence" in low.meta["flags"]


def test_single_low_word_in_long_segment_not_flagged():
    words = [
        Word(start=i, end=i + 1, text="w", confidence=0.3 if i == 0 else 0.95) for i in range(10)
    ]
    out = flag_low_confidence(
        Segment(start=0, end=10, text="w " * 10, words=words, confidence=0.9), PP
    )
    assert not out.needs_review


def test_parse_edits_tolerates_fences_and_garbage():
    raw = 'sure!\n```json\n[{"id": 1, "before": "أ", "after": "ب"}, {"id": "x"}, 5]\n```'
    assert parse_edits(raw) == [{"id": 1, "before": "أ", "after": "ب"}]
    assert parse_edits("no json here") == []
    assert parse_edits("[broken") == []


def _seg(text="ذهب محمد الى السوق صباحا"):
    return Segment(start=0, end=5, text=text, confidence=0.4)


def test_apply_edits_accepts_small_valid_fix():
    out, acc = apply_edits(_seg(), [{"id": 0, "before": "محمد", "after": "أحمد"}], 0.3)
    assert out.text == "ذهب أحمد الى السوق صباحا" and out.needs_review
    assert acc[0]["kind"] == "llm" and "llm_corrected" in out.meta["flags"]


@pytest.mark.parametrize(
    "edit",
    [
        {"id": 0, "before": "غير موجود", "after": "شيء"},  # قبل غير موجود
        {"id": 0, "before": "محمد", "after": ""},  # حذف
        {"id": 0, "before": "محمد", "after": "Mohamed"},  # ترجمة/لاتيني
        {"id": 0, "before": "محمد", "after": "محمد"},  # لا تغيير
        {"id": 0, "before": "ذهب محمد الى السوق", "after": "توجه الرجل نحو المتجر"},  # إعادة صياغة
    ],
)
def test_apply_edits_rejects_unsafe(edit):
    out, acc = apply_edits(_seg(), [edit], 0.15)
    assert acc == [] and out.text == _seg().text


def test_apply_edits_rejects_ambiguous_before():
    out, acc = apply_edits(_seg("قال قال الشيخ"), [{"id": 0, "before": "قال", "after": "قل"}], 0.5)
    assert acc == []


def test_apply_edits_cumulative_ratio_limit():
    s = _seg("اكتب الكلمة الاولى والكلمة الثانية")
    edits = [
        {"id": 0, "before": "الاولى", "after": "الأولى"},
        {"id": 0, "before": "الثانية", "after": "الثالثة الكبيرة جدا"},
    ]
    out, acc = apply_edits(s, edits, 0.15)
    assert len(acc) == 1 and "الأولى" in out.text


def test_apply_edits_keeps_word_alignment_when_token_count_same():
    words = [
        Word(start=i, end=i + 1, text=t)
        for i, t in enumerate(["ذهب", "محمد", "الى", "السوق", "صباحا"])
    ]
    s = Segment(start=0, end=5, text="ذهب محمد الى السوق صباحا", words=words)
    out, _ = apply_edits(s, [{"id": 0, "before": "محمد", "after": "أحمد"}], 0.3)
    assert out.words[1].text == "أحمد" and out.words[1].start == 1


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, user):
        self.calls.append(json.loads(user))
        return self.reply(json.loads(user)) if callable(self.reply) else self.reply


def _transcript():
    segs = [
        Segment(start=0, end=2, text="مرحبا بكم", confidence=0.95),
        Segment(
            start=2,
            end=4,
            text="ذهب محمد الى السوق",
            confidence=0.4,
            meta={"flags": ["low_confidence"]},
        ),
        Segment(start=4, end=6, text="وعاد سريعا", confidence=0.95),
    ]
    return Transcript(segments=segs)


def test_correct_with_llm_only_sends_flagged_segments_with_context():
    client = FakeLLM(
        '[{"id": 1, "before": "محمد", "after": "أحمد"},'
        ' {"id": 0, "before": "مرحبا", "after": "اهلا"}]'
    )
    out = correct_with_llm(_transcript(), client, ["أحمد"], load_config().postprocess)
    assert [s["id"] for s in client.calls[0]["segments"]] == [1]
    assert client.calls[0]["segments"][0]["prev"] == "مرحبا بكم"
    assert client.calls[0]["glossary"] == ["أحمد"]
    assert out.segments[1].text == "ذهب أحمد الى السوق"
    assert out.segments[0].text == "مرحبا بكم"  # id=0 خارج الدفعة فتجاهله
    assert out.metadata["llm"] == {"targets": 1, "applied": 1, "failed_batches": 0}


def test_correct_with_llm_survives_failures():
    class Boom:
        def complete(self, system, user):
            raise LLMError("down")

    t = _transcript()
    out = correct_with_llm(t, Boom(), [], load_config().postprocess)
    assert [s.text for s in out.segments] == [s.text for s in t.segments]
    assert out.metadata["llm"]["failed_batches"] == 1


def test_openai_compat_client_against_local_server():
    seen = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.update(body=body, auth=self.headers.get("Authorization"), path=self.path)
            payload = json.dumps({"choices": [{"message": {"content": "[]"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = OpenAICompatClient(f"http://127.0.0.1:{srv.server_port}/v1", "m", "k", 0.0, 5)
        assert c.complete("sys", "usr") == "[]"
    finally:
        srv.shutdown()
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer k"
    assert seen["body"]["messages"][1]["content"] == "usr" and seen["body"]["temperature"] == 0.0


def test_client_connection_error_becomes_llm_error():
    with pytest.raises(LLMError):
        OpenAICompatClient("http://127.0.0.1:1/v1", "m", timeout_s=1).complete("s", "u")


def test_build_llm_client_requires_config():
    assert build_llm_client(load_config().postprocess.llm) is None
    cfg = load_config(overrides={"postprocess": {"llm": {"base_url": "http://x/v1", "model": "m"}}})
    assert build_llm_client(cfg.postprocess.llm) is not None
