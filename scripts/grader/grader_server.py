"""HG-SERVER: one llama-server per arm, one slot, called over HTTP with the standard library.

A server holds the base alone or the base with one adapter. Every call renders the chat with
thinking off, counts its tokens, and asks for one greedy completion. With the cache off, the
server's prompt_n must equal the prompt's token count (GRADER-CLEAR).
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


class ServerError(RuntimeError):
    pass


def require(cond, message: str) -> None:
    if not cond:
        raise ServerError(message)


def smi(args: list[str]) -> list[str]:
    out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True,
                         text=True, env={"PATH": "/usr/bin:/bin"}, timeout=60)
    require(out.returncode == 0, f"HG-SERVER: nvidia-smi failed: {out.stderr.strip()}")
    return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]


def norm_bus(bus: str) -> str:
    """00000000:01:00.0 and 0000:01:00.0 name one card."""
    dom, rest = bus.strip().lower().split(":", 1)
    return f"{int(dom, 16):04x}:{rest}"


def gpu_for_bus(bus: str, idle_mib: int) -> int:
    """The PCI-bus-ordered index of the card at BUS. The card must be idle."""
    want = norm_bus(bus)
    cards = [ln.split(", ") for ln in smi(["--query-gpu=index,pci.bus_id,memory.used"])]
    match = [c for c in cards if norm_bus(c[1]) == want]
    require(len(match) == 1, f"HG-SERVER: no single card at bus {bus}")
    ordered = sorted(norm_bus(c[1]) for c in cards)  # CUDA_DEVICE_ORDER=PCI_BUS_ID
    index = ordered.index(want)
    busy = [ln for ln in smi(["--query-compute-apps=gpu_bus_id,pid"]) if norm_bus(ln.split(", ")[0]) == want]
    require(not busy, f"HG-SERVER: the card at {bus} runs a compute process")
    require(int(match[0][2]) < idle_mib, f"HG-SERVER: the card at {bus} uses {match[0][2]} MiB")
    return index


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def file_stamp(path: Path) -> dict:
    st = Path(path).stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


# GRADER-REPLY-FAULT: at b8783-e21cdc11a, llama-server runs a chat parse over every final completion
# reply (server-queue.cpp:393-397, server-task.h:381-383). The default content parser fails at
# position 0 on malformed UTF-8 (peg-parser.cpp:792-795), so a model whose own tokens write a broken
# byte sequence gets HTTP 500 instead of its reply. The message carries the whole generated text, the
# malformed bytes as U+FFFD. Only this message, only on this build, is recovered; anything else stops.
PARSE_FAULT = "Failed to parse input at pos "
PARSE_FAULT_BUILD = "b8783-e21cdc11a"
LOG_SECONDS = 15
RE_PROMPT = re.compile(r"^prompt eval time = +[0-9.]+ ms / +(\d+) tokens", re.M)
RE_EVAL = re.compile(r"^ +eval time = +[0-9.]+ ms / +(\d+) tokens", re.M)
RE_RELEASE = re.compile(r"stop processing: n_tokens = (\d+), truncated = (\d+)")


class Server:
    """One llama-server process for one arm."""

    def __init__(self, cfg: dict, binary: Path, base: Path, lora: Path | None, bus: str, log: Path,
                 cache: bool):
        self.cfg, self.binary, self.base, self.lora = cfg, Path(binary), Path(base), lora
        self.bus, self.log_path, self.cache = bus, Path(log), cache
        self.proc = None
        self.port = None

    def command(self, port: int) -> list[str]:
        s = self.cfg["server"]
        cmd = [str(self.binary), "-m", str(self.base), "-c", str(s["context"]), *s["flags"],
               *(s["cache_on_flags"] if self.cache else s["cache_off_flags"]),
               "--seed", str(s["seed"]), "--host", "127.0.0.1", "--port", str(port)]
        if self.lora is not None:
            cmd += ["--lora", str(self.lora)]
        return cmd

    def start(self) -> dict:
        index = gpu_for_bus(self.bus, self.cfg["server"]["idle_mib"])
        self.port = free_port()
        env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/"),
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(index)}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_offset = self.log_path.stat().st_size if self.log_path.exists() else 0
        log = open(self.log_path, "ab")
        t0 = time.time()
        self.proc = subprocess.Popen(self.command(self.port), env=env, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL)
        log.close()
        deadline = t0 + self.cfg["server"]["ready_seconds"]
        while True:
            if self.proc.poll() is not None:
                raise ServerError(f"HG-SERVER: llama-server exited with {self.proc.returncode} before ready")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                pass
            if time.time() > deadline:
                self.stop()
                raise ServerError("HG-SERVER: llama-server not ready in time")
            time.sleep(1)
        try:
            facts = self.log_facts()
        except BaseException:
            # start() runs inside __enter__, so __exit__ does not run when it raises: a server that
            # is up and then refused (the card, the build, the adapter) would stay alive on the card.
            self.stop()
            raise
        self.build_info = facts["build_info"]
        return {"ready_seconds": round(time.time() - t0, 2), "cuda_index": index, **facts}

    def log_facts(self) -> dict:
        """This start's part of the log: the card, the build, and the adapter (or none)."""
        with open(self.log_path, "rb") as f:
            f.seek(getattr(self, "log_offset", 0))
            text = f.read().decode("utf-8", errors="replace")
        lines = text.splitlines()
        want = norm_bus(self.bus)
        on_bus = [ln for ln in lines if "using device CUDA0" in ln]
        require(len(on_bus) == 1 and want in on_bus[0].lower(),
                f"HG-SERVER: the server log does not show the model on the card at {self.bus}")
        build = [ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("build_info:")]
        require(build == [self.cfg["server"]["build_info"]], f"HG-SERVER: the server build is {build}")
        loras = [ln for ln in lines if "loading lora adapter" in ln]
        if self.lora is None:
            require(not loras, "HG-SERVER: a base server loaded an adapter")
        else:
            require(len(loras) == 1 and str(self.lora) in loras[0], "HG-SERVER: the log does not show this adapter")
        return {"device_line": on_bus[0].strip(), "build_info": build[0], "lora_line": loras[0].strip() if loras else None}

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(60)
        self.proc = None

    def __enter__(self):
        self.start_facts = self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    # -------------------------------------------------------------- calls
    def call_log(self, log_at: int) -> str:
        """This call's part of the server log, once its timing and release lines are written."""
        deadline = time.time() + LOG_SECONDS
        while True:
            with open(self.log_path, "rb") as f:
                f.seek(log_at)
                text = f.read().decode("utf-8", errors="replace")
            if RE_RELEASE.search(text) or time.time() > deadline:
                return text
            time.sleep(0.2)

    def reply_parse_fault(self, err: urllib.error.HTTPError, log_at: int, n_prompt: int, budget: int) -> dict:
        """GRADER-REPLY-FAULT: recover the model's reply from the server's 500, or stop."""
        raw = err.read()
        try:
            message = json.loads(raw)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            raise ServerError(f"HG-SERVER: HTTP {err.code} from /completion") from err
        require(err.code == 500 and message.startswith(PARSE_FAULT),
                f"HG-SERVER: HTTP {err.code} from /completion: {message[:120]}")
        require(getattr(self, "build_info", None) == PARSE_FAULT_BUILD,
                f"GRADER-REPLY-FAULT: a reply-parse fault on build {getattr(self, 'build_info', None)}, "
                f"recovered only on {PARSE_FAULT_BUILD}")
        pos, sep, text = message[len(PARSE_FAULT):].partition(": ")
        require(pos == "0" and sep, "GRADER-REPLY-FAULT: the parse did not fail at position 0; the text is partial")
        require("\ufffd" in text, "GRADER-REPLY-FAULT: the recovered text has no malformed bytes")
        log = self.call_log(log_at)
        prompts, evals, releases = RE_PROMPT.findall(log), RE_EVAL.findall(log), RE_RELEASE.findall(log)
        require(len(prompts) == len(evals) == len(releases) == 1,
                "GRADER-REPLY-FAULT: the server log lacks this call's timing or release lines")
        prompt_n, predicted_n = int(prompts[0]), int(evals[0])
        n_tokens, truncated = (int(x) for x in releases[0])
        require(truncated == 0, "GRADER-REPLY-FAULT: the log shows the call truncated")
        require(n_tokens == prompt_n + predicted_n - 1,
                "GRADER-REPLY-FAULT: the log's token counts do not belong to one call")
        # No stop strings are set: below the budget, the last generated token is the EOS.
        require(predicted_n < budget, "GRADER-REPLY-FAULT: the call reached its budget; no EOS")
        # Each malformed run comes back as one U+FFFD, which re-tokenizes apart from the bytes the model
        # wrote: allow one token of difference per U+FFFD against the generated text (the EOS excluded).
        retok = len(self.post("/tokenize", {"content": text, "add_special": False,
                                            "parse_special": False})["tokens"])
        require(abs(retok - (predicted_n - 1)) <= text.count("\ufffd"),
                f"GRADER-REPLY-FAULT: the recovered text is {retok} tokens; the log generated {predicted_n - 1}")
        return {"content": text, "timings": {"prompt_n": prompt_n, "predicted_n": predicted_n},
                "stop_type": "eos", "truncated": False, "reply_parse_fault": True, "retokenized_n": retok}


    def post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.cfg["server"]["request_seconds"]) as r:
            return json.loads(r.read())

    def call(self, system: str, user: str, budget: int) -> dict:
        """GRADER-CALL and GRADER-DECODE: one system message, one user message, greedy, first output."""
        d = self.cfg["decode"]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.post("/apply-template", {"messages": messages,
                                               "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        require(prompt.endswith(d["think_end"]), "GRADER-CALL: the render does not end with an empty think block")
        # /completion tokenizes with add_special and parse_special true (server-context.cpp at
        # e21cdc11); /tokenize defaults add_special to false. Count with the completion's rule.
        n_prompt = len(self.post("/tokenize", {"content": prompt, "add_special": True,
                                               "parse_special": True})["tokens"])
        limit = self.cfg["server"]["context"]
        if n_prompt + budget > limit:
            return {"failed": True, "reason": "too_long", "n_prompt": n_prompt, "budget": budget}
        t0 = time.time()
        log_at = self.log_path.stat().st_size if self.log_path.exists() else 0
        try:
            r = self.post("/completion", {"prompt": prompt, "n_predict": budget, "temperature": d["temperature"],
                                          "top_k": d["top_k"], "samplers": d["samplers"],
                                          "seed": self.cfg["server"]["seed"], "cache_prompt": self.cache,
                                          "n_probs": 0, "stream": False})
        except urllib.error.HTTPError as e:
            r = self.reply_parse_fault(e, log_at, n_prompt, budget)
        wall = time.time() - t0
        tm = r.get("timings") or {}
        content = r.get("content")
        rec = {"n_prompt": n_prompt, "budget": budget, "prompt_n": tm.get("prompt_n"),
               "predicted_n": tm.get("predicted_n"), "prompt_ms": tm.get("prompt_ms"),
               "predicted_ms": tm.get("predicted_ms"), "wall_seconds": round(wall, 3),
               "stop_type": r.get("stop_type"), "truncated": r.get("truncated"),
               "raw_chars": len(content) if isinstance(content, str) else None}
        if r.get("reply_parse_fault"):
            rec["reply_parse_fault"] = True
            rec["retokenized_n"] = r["retokenized_n"]
        if not self.cache:
            require(tm.get("prompt_n") == n_prompt,
                    f"GRADER-CLEAR: the server reused {n_prompt - (tm.get('prompt_n') or 0)} cached tokens")
        text = content.strip() if isinstance(content, str) else ""
        if not text:
            return {**rec, "failed": True, "reason": "empty", "text": ""}
        if r.get("stop_type") != "eos":
            return {**rec, "failed": True, "reason": f"stop_{r.get('stop_type')}", "text": text}
        return {**rec, "failed": False, "text": text}
