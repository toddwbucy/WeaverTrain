"""INKLING-REPEAT (scripts/codebench/inkling_repeat.py): a drawn sample of the longest replies. No model, no card."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts" / "codebench", REPO / "scripts" / "grader"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import inkling  # noqa: E402
import inkling_repeat as rp  # noqa: E402


def rows(n=142, bus="bus-b"):
    lengths = random.Random(7).sample(range(300, 30000), n - 3) + [32768, 32768, 5000]
    return [{"task_id": f"Toy/{i}", "predicted_n": k, "bus": bus, "reason": "stop_limit" if k == 32768 else None}
            for i, k in enumerate(lengths)]


def test_the_draw_is_twelve_of_the_longest_thirty_six_and_comes_again_the_same():
    r = rows()
    d = rp.draw(r)
    longest = [x["task_id"] for x in d["longest"]]
    assert len(longest) == 36 and len(d["drawn"]) == len(set(d["drawn"])) == 12 and set(d["drawn"]) <= set(longest)
    assert [x["tokens"] for x in d["longest"]] == sorted((x["predicted_n"] for x in r), reverse=True)[:36]
    assert longest[:2] == ["Toy/139", "Toy/140"]                      # a tie keeps the pass's order
    assert d["drawn"] == random.Random(20261228).sample(longest, 12) and d["seed"] == 20261228
    assert rp.draw(list(r)) == d and rp.draw(r, seed=1)["drawn"] != d["drawn"]
    assert set(d["drawn_cut"]) == {t for t in d["drawn"] if t in ("Toy/139", "Toy/140")}
    assert d["drawn_tokens"] == {t: r[int(t.split("/")[1])]["predicted_n"] for t in d["drawn"]}
    with pytest.raises(cb.BenchError, match="INKLING-REPEAT"):
        rp.draw(r[:20])


def run_with_a_first_pass(tmp_path, whole=True):
    out = tmp_path / "inkling-toy-on"
    (out / "pass-1").mkdir(parents=True)
    r = rows()
    (out / "pass-1" / "replies.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))
    if whole:
        (out / "pass-1" / "pass.json").write_text(json.dumps({"replies_sha256": "abc"}))
    (out / "RUN.json").write_text(json.dumps({"bench": "bigcodebench-hard", "thinking": "on"}))
    return out


def test_the_record_is_written_once_before_the_repeat_and_must_be_the_passes_draw(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WEAVER_TRAIN_CODEBENCH_STORE", str(tmp_path))
    out = run_with_a_first_pass(tmp_path, whole=False)
    assert rp.main(["draw", out.name]) == 1 and "has not ended" in capsys.readouterr().err
    (out / "pass-1" / "pass.json").write_text(json.dumps({"replies_sha256": "abc"}))
    assert rp.main(["generate", out.name, "--bus", "bus-a"]) == 1 and "draw first" in capsys.readouterr().err
    assert rp.main(["draw", out.name]) == 0
    rec = json.loads((out / rp.RECORD).read_text())
    assert rec["first_pass_buses"] == ["bus-b"] and rec["replies_sha256"] == "abc" and rec["run"] == out.name and rec["drawn_at"]
    assert rp.main(["draw", out.name]) == 0 and json.loads((out / rp.RECORD).read_text()) == rec   # not drawn again
    (out / rp.RECORD).write_text(json.dumps({**rec, "drawn": rec["drawn"][::-1]}))
    assert rp.main(["draw", out.name]) == 1 and "not this pass's draw" in capsys.readouterr().err


def test_the_repeat_runs_the_drawn_on_the_other_card_as_a_later_pass(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WEAVER_TRAIN_CODEBENCH_STORE", str(tmp_path))
    out = run_with_a_first_pass(tmp_path)
    assert rp.main(["draw", out.name]) == 0
    rec = json.loads((out / rp.RECORD).read_text())
    seen = {}

    def fake_main(argv):
        seen["argv"] = argv
        seen["effort"] = inkling.load_config()["thinking"]["on"]
        tasks = [{"task_id": f"Toy/{i}"} for i in range(142)]
        seen["todo"] = [t["task_id"] for t in dory.sample(tasks, int(argv[argv.index("--sample") + 1]))]
        with pytest.raises(cb.BenchError, match="INKLING-REPEAT"):
            dory.sample(tasks[:5], 12)
        return 0
    monkeypatch.setattr(inkling, "main", fake_main)
    assert rp.main(["generate", out.name, "--bus", "bus-b"]) == 1 and "did not run the first pass" in capsys.readouterr().err
    assert rp.main(["generate", out.name, "--bus", "bus-a", "--pass", "1"]) == 1 and "later pass" in capsys.readouterr().err
    assert "argv" not in seen
    held = dory.sample
    assert rp.main(["generate", out.name, "--bus", "bus-a", "--stop-at", "2026-12-28T14:11:00Z"]) == 0
    assert seen["argv"] == ["generate", out.name, "--bench", "bigcodebench-hard", "--thinking", "on", "--bus", "bus-a",
                            "--pass", "2", "--sample", "12", "--stop-at", "2026-12-28T14:11:00Z"]
    assert set(seen["todo"]) == set(rec["drawn"]) and seen["todo"] == sorted(seen["todo"], key=lambda t: int(t.split("/")[1]))
    assert dory.sample is held and "scripts/codebench/inkling_repeat.py" in dory.OWN_FILES
    assert seen["effort"] == "high"
    # a run at effort low is repeated at effort low
    (out / "RUN.json").write_text(json.dumps({"bench": "bigcodebench-hard", "thinking": "on", "effort": "low"}))
    assert rp.main(["generate", out.name, "--bus", "bus-a"]) == 0 and seen["effort"] == "low"
    assert inkling.load_config()["thinking"]["on"] == "high"


def test_the_repeat_refuses_a_run_that_it_cannot_repeat_as_it_was(tmp_path, monkeypatch, capsys):
    """Only the run's effort is carried into the repeat. A seeded run would be repeated greedy at seed 0, and a
    run at the large cap at the small one, and the differences would read as the model's."""
    monkeypatch.setenv("WEAVER_TRAIN_CODEBENCH_STORE", str(tmp_path))
    out = run_with_a_first_pass(tmp_path)
    assert rp.main(["draw", out.name]) == 0
    started = []
    monkeypatch.setattr(inkling, "main", lambda argv: started.append(argv) or 0)
    plain = {"bench": "bigcodebench-hard", "thinking": "on"}
    for extra, word in (({"seed": 3, "sampling": {"temperature": 0.8}}, "seed"), ({"seed": 0, "sampling": {}}, "seed"),
                        ({"cap": "large"}, "cap")):
        (out / "RUN.json").write_text(json.dumps({**plain, **extra}))
        assert rp.main(["generate", out.name, "--bus", "bus-a"]) == 1, extra
        err = capsys.readouterr().err
        assert "INKLING-REPEAT" in err and word in err and started == []
    (out / "RUN.json").write_text(json.dumps({**plain, "effort": "low"}))
    assert rp.main(["generate", out.name, "--bus", "bus-a"]) == 0 and len(started) == 1
