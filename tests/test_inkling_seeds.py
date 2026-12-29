"""INKLING-SEEDS (scripts/codebench/inkling_seeds.py): effort low with a sampled decode, one pass a seed. No model, no card."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts" / "codebench", REPO / "scripts" / "grader", REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import inkling  # noqa: E402
import inkling_low  # noqa: E402
import inkling_seeds  # noqa: E402

import test_inkling as T  # noqa: E402
import test_inkling_low as TL  # noqa: E402

CFG = inkling.load_config()
S = inkling_seeds.SAMPLING


class Stub(TL.Stub):
    """The low stub, taking the sampled request and giving back what a server would."""

    def post(self, path, body):
        if path != "/completion":
            return super().post(path, body)
        self.bodies = [*getattr(self, "bodies", []), body]
        self.calls += 1
        return {"content": "glued", "stop_type": self.stop_type, "truncated": False, "tokens": self.tokens,
                "generation_settings": {**{k: body[k] for k in S}, "seed": body["seed"], "n_predict": body["n_predict"]},
                "timings": {"prompt_n": len(body["prompt"]) // 4, "predicted_n": len(self.tokens), "prompt_ms": 5.0,
                            "predicted_ms": 100.0}}


def test_the_sampler_is_the_pilots_and_the_config_changes_in_the_decode_and_the_seed_only():
    assert S == {"temperature": 0.7, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "repeat_penalty": 1.0, "repeat_last_n": 64,
                 "samplers": ["penalties", "top_k", "top_p", "temperature"]}
    low = inkling_low.low_config(CFG)
    got = inkling_seeds.seeded_config(low, 7)
    assert got["server"]["seed"] == 7 and low["server"]["seed"] == 0
    assert {k: got["decode"][k] for k in ("temperature", "top_k", "samplers")} == {k: S[k] for k in ("temperature", "top_k", "samplers")}
    a, b = json.loads(json.dumps(low)), json.loads(json.dumps(got))
    for cfg in (a, b):
        cfg["server"].pop("seed")
        for k in ("temperature", "top_k", "samplers"):
            cfg["decode"].pop(k)
    assert a == b
    on = cb.with_bench_budget(cb.with_thinking(got, True), cb.bench_spec(got, "bigcodebench-hard"))
    s = cb.think_settings(on)
    assert (s["on"], s["budget"], s["context"]) == (True, 32768, 40960) and "--seed" not in on["server"]["flags"]
    for bad in (0, -1, 1.5):
        with pytest.raises(cb.BenchError, match="INKLING-SEEDS"):
            inkling_seeds.seeded_config(low, bad)


def test_a_seeded_pass_sends_the_sampler_and_the_seed_and_every_line_holds_them(tmp_path):
    cfg = cb.with_bench_budget(cb.with_thinking(inkling_seeds.seeded_config(inkling_low.low_config(CFG), 3), True),
                               cb.bench_spec(CFG, "humanevalplus"))
    srv = Stub(tmp_path, T.WHOLE)
    meta = dory.generate(cfg, "humanevalplus", tmp_path / "pass-1", lambda bus, log: srv, "bus-a", {"gguf_sha256": "x"},
                         T.tasks(2), {"snapshot": "s"}, {"guest_index": 1, "uuid": "GPU-x"},
                         call=inkling_seeds.sampled_call(inkling.call))
    rows = [json.loads(line) for line in (tmp_path / "pass-1" / "replies.jsonl").read_text().splitlines()]
    assert srv.efforts == ["low", "low"] and len(srv.bodies) == 2
    for body in srv.bodies:
        assert {k: body[k] for k in S} == S and body["seed"] == 3 and body["n_predict"] == 32768 and body["cache_prompt"] is False
        assert set(body) == {"prompt", "n_predict", "temperature", "top_k", "samplers", "seed", "cache_prompt", "n_probs", "stream",
                             "return_tokens", "top_p", "min_p", "repeat_penalty", "repeat_last_n"}
    for r in rows:
        assert r["seed"] == 3 and r["sampling"] == S and r["reasoning_effort"] == "low" and r["reason"] is None
        assert r["generation_settings"] == {**S, "seed": 3}
    assert meta["decode"]["temperature"] == 0.7 and meta["server"]["seed"] == 3


def test_the_command_holds_one_seed_a_run_and_puts_everything_back(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WEAVER_TRAIN_CODEBENCH_STORE", str(tmp_path))
    main = inkling_seeds.main
    assert main(["generate", "inkling-x-low-seed03", "--bus", "b"]) == 1                      # no seed
    assert main(["generate", "inkling-x-low-seed04", "--seed", "3", "--bus", "b"]) == 1      # the name is another seed's
    assert main(["generate", "inkling-x-low-seed03", "--seed", "3", "--thinking", "on"]) == 1
    assert main(["report", "inkling-x-low-seed03"]) == 1                                      # not started
    seen = []

    def fake_main(argv):
        cfg = inkling.load_config()
        seen.append((argv, cfg["thinking"]["on"], cfg["decode"]["temperature"], cfg["server"]["seed"], inkling.call.__name__))
        out = tmp_path / argv[1]
        out.mkdir(exist_ok=True)
        if argv[0] == "generate":
            dory.update_run(out, bench="bigcodebench-hard")
            dory.update_run(out, thinking="on", engine=cfg["engine"])
        return 0
    monkeypatch.setattr(inkling, "main", fake_main)
    held = (inkling.load_config, dory.update_run, inkling.call)
    assert main(["generate", "inkling-x-low-seed03", "--seed", "3", "--bench", "bigcodebench-hard", "--bus", "b"]) == 0
    assert seen[-1] == (["generate", "inkling-x-low-seed03", "--bench", "bigcodebench-hard", "--bus", "b", "--thinking", "on"],
                        "low", 0.7, 3, "one")
    run = json.loads((tmp_path / "inkling-x-low-seed03" / "RUN.json").read_text())
    assert run["seed"] == 3 and run["sampling"] == S and run["effort"] == "low" and run["thinking"] == "on"
    assert main(["report", "inkling-x-low-seed03"]) == 0 and seen[-1][0] == ["report", "inkling-x-low-seed03"] and seen[-1][3] == 3
    assert main(["generate", "inkling-x-low-seed03", "--seed", "4", "--bus", "b"]) == 1      # the run is seed 3's
    (tmp_path / "inkling-greedy-low-seed05").mkdir()
    (tmp_path / "inkling-greedy-low-seed05" / "RUN.json").write_text(json.dumps({"bench": "x", "effort": "low"}))
    assert main(["generate", "inkling-greedy-low-seed05", "--seed", "5", "--bus", "b"]) == 1  # a greedy run
    assert "run of seed 0" in capsys.readouterr().err
    assert (inkling.load_config, dory.update_run, inkling.call) == held and inkling.load_config()["decode"]["temperature"] == 0
    assert "scripts/codebench/inkling_seeds.py" in dory.OWN_FILES
