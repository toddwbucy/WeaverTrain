"""BITWISE (scripts/codebench/dory_bitwise.py): the Dory bitwise check's records and comparison. No model, no card."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts" / "codebench", REPO / "scripts" / "grader"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import dory_bitwise as bw  # noqa: E402


def steps(tokens, salt=""):
    return [{"task": 4, "step": i, "token": t, "sha256": f"h{i}{salt if isinstance(salt, str) else salt.get(i, '')}",
             "max_bits": f"{i:08x}", "n_vocab": 8, "argmax": t, "nan": 0} for i, t in enumerate(tokens)]


def test_the_config_names_the_patch_in_the_tree_and_a_binary_that_is_not_the_rounds():
    check = bw.load_check()
    assert cb.sha256_file(bw.PATCH) == check["logits"]["patch_sha256"]
    assert check["logits"]["binary_sha256"] != dory.load_config()["server"]["binary_sha256"]
    assert check["logits"]["build_dir"] != dory.load_config()["server"]["build_dir"]
    patch = bw.PATCH.read_text()
    assert "getenv(\"DORY_LOGITS_OUT\")" in patch and "llama_get_logits_ith" in patch and "sha256_hash" in patch
    added = [ln for ln in patch.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    assert not [ln for ln in added if "llama_decode" in ln or "logits[i] =" in ln]   # it reads, and writes no logit
    assert set(check["problems"]) == {"humanevalplus", "bigcodebench-hard"}
    assert all(len(p["others"]) == 3 and p["p"] not in p["others"] for p in check["problems"].values())


def test_greedy_replaces_nothing_and_sampled_names_every_setting_and_the_seed():
    check = bw.load_check()
    assert bw.decode_body(check, "greedy") == {}
    assert bw.decode_body(check, "sampled") == {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0,
                                                "samplers": ["top_p", "temperature"], "seed": check["seed"]}
    with pytest.raises(cb.BenchError, match="BITWISE"):
        bw.decode_body(check, "beam")


def test_the_proxy_replaces_the_decode_of_a_completion_only_and_keeps_the_servers_account():
    class Srv:
        binary = "b"

        def post(self, path, body):
            self.last = (path, body)
            return {"generation_settings": {"temperature": body.get("temperature"), "seed": body.get("seed"), "n_predict": body.get("n_predict")}}
    srv = Srv()
    proxy = bw.Decoded(srv, {"temperature": 1.0, "seed": 9}, n_predict=5)
    proxy.post("/tokenize", {"content": "x"})
    assert srv.last == ("/tokenize", {"content": "x"}) and proxy.settings is None
    proxy.post("/completion", {"prompt": "p", "temperature": 0, "seed": 0, "n_predict": 100})
    assert srv.last[1] == {"prompt": "p", "temperature": 1.0, "seed": 9, "n_predict": 5}
    assert proxy.settings["temperature"] == 1.0 and proxy.settings["seed"] == 9 and proxy.binary == "b"


def test_the_step_records_must_be_the_replys_own():
    assert bw.check_steps(steps([5, 6, 7]), [5, 6, 7]) == 0
    assert bw.check_steps(steps([5, 6, 7]), [5, 6]) == 1          # the end token is sampled and not sent
    for bad_steps, tokens in ((steps([5, 6, 7]), [5, 9, 7]), (steps([5, 6, 7]), [5]), (steps([5, 6])[1:], [6]), ([], [])):
        with pytest.raises(cb.BenchError, match="BITWISE"):
            bw.check_steps(bad_steps, tokens)
    mixed = steps([5, 6])
    mixed[1]["task"] = 5
    with pytest.raises(cb.BenchError, match="BITWISE"):
        bw.check_steps(mixed, [5, 6])


def test_the_first_difference_of_logits_and_of_tokens():
    a = steps([1, 2, 3, 4])
    same = bw.first_difference(a, steps([1, 2, 3, 4]))
    assert same["identical"] and same["logits_identical_steps"] == 4 and same["first_logit_step"] is None and same["first_token_step"] is None
    # the logits differ at step 1 and the token still matches there; the token differs at step 2
    b = steps([1, 2, 9, 4], {1: "x", 2: "x", 3: "x"})
    d = bw.first_difference(a, b)
    assert not d["identical"] and d["first_logit_step"] == 1 and d["token_matches_at_first_logit_step"] is True
    assert d["first_token_step"] == 2 and d["compared"] == 3 and d["logits_identical_steps"] == 1
    # the same logits and another token (a sampled draw that differs): no logits past it are compared
    c = steps([1, 7, 3, 4], {2: "x"})
    d = bw.first_difference(a, c)
    assert d["first_token_step"] == 1 and d["first_logit_step"] is None and d["compared"] == 2 and not d["identical"]
    # one reply is longer
    d = bw.first_difference(a, steps([1, 2, 3]))
    assert not d["identical"] and d["first_token_step"] is None and d["steps"] == [4, 3]


def test_two_dumps_are_compared_by_bits():
    x = struct.pack("<4f", 1.0, 0.0, 2.5, float("nan"))
    y = struct.pack("<4f", 1.0, -0.0, 2.75, float("nan"))
    d = bw.logit_diff(x, y)
    assert d["values"] == 4 and d["differ"] == 2 and d["greatest_difference"] == 0.25 and d["first_differing_token"] == 1
    assert bw.logit_diff(x, x)["differ"] == 0
    with pytest.raises(cb.BenchError, match="BITWISE"):
        bw.logit_diff(x, y[:8])


BUS_A, BUS_B = "00000000:0A:00.0", "00000000:0B:00.0"   # as nvidia-smi writes them


def leg(folder, name, tokens, salt="", **over):
    rec = {"leg": name, "loops": 2, "cache_mode": "m", "build_info": "b", "binary_sha256": "s", "model_sha256": "g", "seed": 0,
           "decode": "greedy", "prompt_sha256": "p", "generation_settings": {"temperature": 0}, "task_id": "Toy/0", "thinking": "on",
           "bench": "toy", "bus": BUS_B if name == "card" else BUS_A, "steps": len(tokens), "stop_type": "eos", "tokens": tokens, **over}
    (folder / f"{name}.json").write_text(json.dumps(rec))
    if name != "rounds":
        (folder / f"{name}.steps.jsonl").write_text(bw.step_lines(steps(tokens, salt)))


def test_compare_gives_each_leg_against_a_and_the_rounds_own_reply(tmp_path):
    out = tmp_path / "dory-bitwise-x"
    folder = bw.cell_dir(out, 2, "toy", "on", "greedy")
    folder.mkdir(parents=True)
    leg(folder, "rounds", [1, 2, 3], binary_sha256="r")
    leg(folder, "A", [1, 2, 3])
    leg(folder, "clear", [1, 2, 3])
    leg(folder, "reload", [1, 2, 3], {2: "x"})
    leg(folder, "card", [1, 2, 8])
    was = tmp_path / "dory-k2-toy-on" / "pass-1"
    was.mkdir(parents=True)
    (was / "replies.jsonl").write_text(json.dumps({"task_id": "Toy/0", "tokens": [1, 2, 3]}) + "\n")
    cell = bw.compare(out)["cells"][0]
    assert cell["rounds_binary_same_tokens"] is True and cell["round_reply_same_tokens"] is True and cell["loops"] == 2
    assert cell["clear"]["identical"] and cell["clear"]["bus"] == BUS_A
    assert cell["reload"]["first_logit_step"] == 2 and cell["reload"]["first_token_step"] is None and not cell["reload"]["identical"]
    assert cell["card"]["first_token_step"] == 2 and cell["card"]["bus"] == BUS_B
    leg(folder, "reload", [1, 2, 3], seed=5)          # a leg of another setup is no comparison
    with pytest.raises(cb.BenchError, match="BITWISE"):
        bw.compare(out)


def test_the_card_leg_is_refused_on_the_card_that_ran_a(tmp_path):
    """The card leg asks whether the other card gives the same bits. On A's own card it would say "identical" of
    one card, so it is refused, however the bus is spelled: when it would run, and when the legs are compared."""
    out = tmp_path / "dory-bitwise-x"
    folder = bw.cell_dir(out, 2, "toy", "on", "greedy")
    folder.mkdir(parents=True)
    leg(folder, "A", [1, 2, 3])
    started = []

    def make(*a):
        started.append(a)
        raise AssertionError("no server starts")
    for spelled in (BUS_A, "0000:0a:00.0", "0a:00.0", " 00000000:0a:00.0"):
        with pytest.raises(cb.BenchError, match="BITWISE: .*the card that ran A"):
            bw.run_unit("card", folder, make, spelled, {}, {}, {}, [], "greedy", {}, {})
        with pytest.raises(cb.BenchError, match="BITWISE: .*the card that ran A"):
            bw.run_unit("card", folder, make, spelled, {}, {}, {}, [], "greedy", {}, {}, dump_step=3)
    with pytest.raises(cb.BenchError, match="CB-CARDS"):
        bw.run_unit("card", folder, make, "the other card", {}, {}, {}, [], "greedy", {}, {})
    assert started == [] and sorted(p.name for p in folder.iterdir()) == ["A.json", "A.steps.jsonl"]
    # the legs that stay on A's card are not held to another one
    for unit in ("A", "reload"):
        with pytest.raises(AssertionError, match="no server starts"):
            bw.run_unit(unit, folder, make, BUS_A, {}, {}, {}, [], "greedy", {}, {}, dump_step=3)
    assert len(started) == 2
    # a card leg that is there already: A is refused on its card, and a comparison of the two is refused
    leg(folder, "card", [1, 2, 3], bus="0000:0a:00.0")
    with pytest.raises(cb.BenchError, match="BITWISE: .*the card that ran A"):
        bw.compare(out)
    (folder / "A.json").unlink()
    with pytest.raises(cb.BenchError, match="BITWISE: .*the card that ran the card leg"):
        bw.run_unit("A", folder, make, BUS_A, {}, {}, {}, [], "greedy", {}, {})
    assert len(started) == 2
    leg(folder, "A", [1, 2, 3])
    leg(folder, "card", [1, 2, 3])
    assert bw.compare(out)["cells"][0]["card"]["identical"] is True
