"""INKLING (scripts/codebench/inkling.py): s121's benchmarks on a third model, on the Dory fit.
No model and no card: the server is a stub."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts" / "codebench", REPO / "scripts" / "grader"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import inkling  # noqa: E402

S121 = cb.load_config()
CFG = inkling.load_config()
TH = CFG["thinking"]
M, TEXT, THINK, END = TH["message_model"], TH["content_text"], TH["content_thinking"], TH["end_message_id"]
TASK = {"task_id": "Toy/0", "prompt": "def add(a, b):\n    \"\"\"Return a + b.\"\"\"\n", "entry_point": "add",
        "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n"}


def tasks(n):
    return [{**TASK, "task_id": f"Toy/{i:02d}", "prompt": TASK["prompt"] + f"# {i}\n"} for i in range(n)]


def test_everything_but_the_model_the_engine_and_the_thinking_strings_is_s121s():
    for table in ("prompt", "sandbox", "benchmarks"):
        assert CFG[table] == S121[table], table
    strings = ("think_end", "think_open", "think_close")
    assert {k: v for k, v in CFG["decode"].items() if k not in strings} == \
        {k: v for k, v in S121["decode"].items() if k not in strings}
    assert {CFG["decode"][k] for k in strings} == {"<|end_message|>"}
    for key in dory.HELD_SERVER:
        want = S121["server"][key] if key != "flags" else [*S121["server"]["flags"], "-lv", "4"]
        assert CFG["server"][key] == want, key
    assert "--reasoning-budget" not in CFG["server"]["flags"] and "--special" not in CFG["server"]["flags"]
    assert CFG["s121"] == {"engine": S121["engine"], "config_sha256": cb.sha256_file(cb.CONFIG)}
    assert CFG["loops"]["asked"] == 3


def test_the_engine_label_is_its_own_and_another_is_refused(tmp_path):
    assert CFG["engine"] == "llama-cpp-inkling-gguf"
    assert CFG["engine"] not in (S121["engine"], dory.load_config()["engine"], "python-hf")
    own = tomllib.loads(inkling.CONFIG.read_text())
    text = inkling.CONFIG.read_text()
    for label in (S121["engine"], dory.load_config()["engine"], "python-hf"):
        bad = tmp_path / "bad.toml"
        bad.write_text(text.replace(f'engine = "{own["engine"]}"', f'engine = "{label}"'))
        with pytest.raises(cb.BenchError, match="INKLING-ENGINE"):
            inkling.load_config(bad)
    held = tmp_path / "held.toml"
    held.write_text(text.replace("[server]\n", "[server]\ncontext = 4096\n"))
    with pytest.raises(cb.BenchError, match="INKLING-HOLD"):
        inkling.load_config(held)


def test_the_model_manifest_pins_the_configs_file():
    m = json.loads((REPO / "manifests" / "models" / "inkling-2-mini-gguf.json").read_text())
    b = CFG["base"]
    assert m["tree_hash"] == b["tree"] and m["source"]["revision"] == b["revision"] and m["source"]["repo_id"] == b["repo_id"]
    assert [(f["path"], f["sha256"]) for f in m["files"]] == [(b["file"], b["gguf_sha256"])]


def test_the_render_is_the_effort_line_then_the_user_message():
    off, on = cb.with_thinking(CFG, False), cb.with_thinking(CFG, True)
    assert inkling.render(off, "hi") == ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                                         "<|message_user|><|content_text|>hi<|end_message|>")
    assert inkling.render(on, "hi") == ("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
                                        "<|message_user|><|content_text|>hi<|end_message|>")


def test_the_reply_is_split_into_its_messages_on_token_ids():
    split = lambda t: inkling.split_reply(CFG, t)  # noqa: E731
    assert split([M, THINK, 5, 6, END, M, TEXT, 7, 8, 9, END]) == (
        [{"kind": "thinking", "tokens": [5, 6], "closed": True}, {"kind": "text", "tokens": [7, 8, 9], "closed": True}], None)
    assert split([M, TEXT, 7, END]) == ([{"kind": "text", "tokens": [7], "closed": True}], None)
    assert split([M, THINK, 5, 6]) == ([{"kind": "thinking", "tokens": [5, 6], "closed": False}], None)  # cut in the thinking
    assert split([M, THINK, 5, END, M]) == ([{"kind": "thinking", "tokens": [5], "closed": True},
                                              {"kind": None, "tokens": [], "closed": False}], None)   # cut after a header
    assert split([]) == ([], None)
    EOS = TH["end_sampling"]  # a whole reply ends with it, and the server returns it among the ids
    assert split([M, THINK, 5, END, M, TEXT, 7, END, EOS]) == (
        [{"kind": "thinking", "tokens": [5], "closed": True}, {"kind": "text", "tokens": [7], "closed": True}], None)
    assert split([M, TEXT, 7, EOS])[1] == "ended_inside_a_message" and split([EOS])[1] == "ended_inside_a_message"
    assert split([M, TEXT, 7, END, EOS, M, TEXT, 8, END])[1] == "end_token_inside"
    assert split([7, 8])[1] == "not_a_message" and split([M, 200049, 7, END])[1] == "other_kind"
    assert split([M, THINK, 5, M, TEXT, 7, END])[1] == "nested" and split([M, TEXT, 5, THINK, 7, END])[1] == "nested"


class Stub:
    """A server that thinks, then answers. Its text for a token id is <id>."""

    def __init__(self, tmp: Path, tokens: list[int], stop_type: str = "eos"):
        self.log_path = tmp / "stub.log"
        self.log_path.write_text("")
        self.tokens, self.stop_type, self.calls, self.efforts = tokens, stop_type, 0, []
        self.start_facts = {"device_line": "stub", "build_info": "b", "cuda_index": 0, "loops": {"asked": 3, "loops": 3}}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, path, body):
        if path == "/apply-template":
            effort = body["chat_template_kwargs"]["reasoning_effort"]
            assert set(body["chat_template_kwargs"]) == {"reasoning_effort"} and len(body["messages"]) == 1
            self.efforts.append(effort)
            level = {"none": "0", "high": "0.9"}[effort]
            return {"prompt": f"<|message_system|><|content_text|>Thinking effort level: {level}<|end_message|>"
                              f"<|message_user|><|content_text|>{body['messages'][0]['content']}<|end_message|>"}
        if path == "/tokenize":
            return {"tokens": list(range(len(body["content"]) // 4))}
        if path == "/detokenize":
            return {"content": "".join(ANSWER.get(t, f"<{t}>") for t in body["tokens"])}
        assert path == "/completion" and body["temperature"] == 0 and body["cache_prompt"] is False and body["seed"] == 0
        assert set(body) == {"prompt", "n_predict", "temperature", "top_k", "samplers", "seed", "cache_prompt", "n_probs",
                             "stream", "return_tokens"}  # s121's request, and no reasoning budget
        self.calls += 1
        return {"content": "glued", "stop_type": self.stop_type, "truncated": False, "tokens": self.tokens,
                "timings": {"prompt_n": len(body["prompt"]) // 4, "predicted_n": len(self.tokens), "prompt_ms": 5.0,
                            "predicted_ms": 100.0}}

    def reply_parse_fault(self, *a):
        raise AssertionError("not expected")

    def card_state(self):
        return {"mib": 27000, "temp_c": 80.0, "clock_mhz": 1635, "watts": 249.5, "thermal_slow_us": 1_000_000 * self.calls}

    def host_memory(self):
        return {"rss_mib": 1300}


ANSWER = {7: "```python\ndef add(a, b):\n", 8: "    return a + b\n", 9: "```"}
WHOLE = [M, THINK, 5, 6, END, M, TEXT, 7, 8, 9, END, TH["end_sampling"]]


def test_the_answer_is_the_text_messages_and_holds_no_reasoning(tmp_path):
    srv = Stub(tmp_path, WHOLE)
    res = inkling.call(srv, cb.with_thinking(CFG, True), "do it")
    assert res["answer"] == "```python\ndef add(a, b):\n    return a + b\n```" and "<5>" not in res["answer"]
    assert (res["failed"], res["reason"], res["thinking_chars"], res["reasoning_effort"]) == (False, None, 6, "high")
    assert res["messages"] == [{"kind": "thinking", "n": 2, "closed": True}, {"kind": "text", "n": 3, "closed": True}]
    assert res["content"] == "glued" and res["tokens"] == WHOLE and srv.efforts == ["high"]
    assert "<200006>" not in res["answer"]
    off = inkling.call(srv, cb.with_thinking(CFG, False), "do it")
    assert srv.efforts == ["high", "none"] and off["answer"] == res["answer"] and off["reasoning_effort"] == "none"


@pytest.mark.parametrize("tokens,stop,on,reason,answer", [
    ([M, THINK, 5, 6], "limit", True, "think_unclosed", ""),              # the cap came in the thinking
    ([M, THINK, 5, 6], "limit", False, "stop_limit", ""),                 # the same with thinking off: cut, no answer
    ([M, THINK, 5, END, M, TEXT, 7, 8], "limit", True, "stop_limit", "```python\ndef add(a, b):\n    return a + b\n"),
    ([M, TEXT, END], "eos", False, "empty", ""),
    ([7, 8, 9], "eos", False, "form_not_a_message", ""),
])
def test_a_cut_or_misformed_reply_is_named(tmp_path, tokens, stop, on, reason, answer):
    res = inkling.call(Stub(tmp_path, tokens, stop), cb.with_thinking(CFG, on), "do it")
    assert (res["failed"], res["reason"], res["answer"]) == (True, reason, answer)


def test_a_render_that_is_not_the_templates_stops(tmp_path):
    srv = Stub(tmp_path, WHOLE)
    post = srv.post
    srv.post = lambda path, body: {"prompt": "<|message_user|>x"} if path == "/apply-template" else post(path, body)
    with pytest.raises(cb.BenchError, match="INKLING-THINK"):
        inkling.call(srv, cb.with_thinking(CFG, True), "do it")


def test_a_pass_runs_on_the_dory_fit_with_this_models_call(tmp_path):
    cfg = cb.with_thinking(CFG, True)
    meta = dory.generate(cfg, "humanevalplus", tmp_path / "pass-1", lambda bus, log: Stub(tmp_path, WHOLE), "bus-a",
                         {"gguf_sha256": "x"}, tasks(3), {"snapshot": "s"}, {"guest_index": 1, "uuid": "GPU-x"},
                         call=inkling.call)
    rows = [json.loads(line) for line in (tmp_path / "pass-1" / "replies.jsonl").read_text().splitlines()]
    assert [r["task_id"] for r in rows] == ["Toy/00", "Toy/01", "Toy/02"]
    assert {(r["engine"], r["loops"], r["reasoning_effort"], r["reason"]) for r in rows} == {("llama-cpp-inkling-gguf", 3, "high", None)}
    assert all(r["answer"].startswith("```python") and r["card_temp_c"] == 80.0 for r in rows)
    assert meta["engine"] == "llama-cpp-inkling-gguf" and meta["loops"]["loops"] == 3 and meta["hard_stops"] == 0
    with pytest.raises(cb.BenchError, match="DORY-RESUME"):
        dory.generate(cfg, "humanevalplus", tmp_path / "pass-1", lambda bus, log: Stub(tmp_path, WHOLE), "bus-a",
                      {"gguf_sha256": "x"}, tasks(3), {"snapshot": "s"}, call=inkling.call)
