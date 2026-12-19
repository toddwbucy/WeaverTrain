"""CB-SANDBOX, outside: run one Python program in a throwaway folder, no network, under limits.

The program runs as

    unshare -r -n -m -p -f --mount-proc --kill-child  /usr/bin/python3 -I sandbox_init.py WORK --
        setpriv (every capability dropped, for good) --
        prlimit --as --cpu (soft:soft+5) --nproc --fsize --nofile --core=0 --  PYTHON -I -B program.py

with an empty environment but PATH, HOME (the folder), TMPDIR (the private /tmp), LANG, PYTHONHASHSEED=0,
one BLAS thread and no visible GPU. stdin is empty; stdout and stderr go to files in the folder
(capped by the file-size limit) and only their tails are kept. A program past the wall-clock
cap is killed with its whole process group. The folder is deleted afterwards.

The folder holds two files. solution.py is the program under test: the code, then the test.
program.py is the runner. It executes solution.py as a module named __cb_solution__, never as
__main__, so a solution's own `if __name__ == "__main__":` block does not run. Then it executes
the call in that module. Every exception from either step is caught, and the runner reports
through a sentinel line that carries a nonce the program cannot know in advance:
<nonce>:pass, <nonce>:fail (an AssertionError), <nonce>:error:<type>.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
INIT = HERE / "sandbox_init.py"
SYSTEM_PYTHON = "/usr/bin/python3"
SANDBOX_REFUSED = 9
TAIL = 2000
# The program is root of its user namespace, and with that namespace's capabilities it could undo
# the read-only mounts (found 2026-12-19: `mount -o remount,bind,rw` wrote on the host). So it runs
# with every capability gone and no way back: an empty bounding set, no inheritable or ambient
# capabilities, no_new_privs, and securebits that stop root regaining them on exec.
DROP_CAPS = ["/usr/bin/setpriv", "--no-new-privs",
             "--securebits=+noroot,+noroot_locked,+no_setuid_fixup,+no_setuid_fixup_locked,+keep_caps_locked",
             "--bounding-set=-all", "--inh-caps=-all", "--ambient-caps=-all", "--"]

RUNNER = """import sys as _cb_sys
import types as _cb_types

_cb_m = _cb_types.ModuleType("__cb_solution__")
_cb_m.__file__ = "solution.py"
_cb_sys.modules["__cb_solution__"] = _cb_m
try:
    with open("solution.py", encoding="utf-8") as _cb_f:
        _cb_src = _cb_f.read()
    exec(compile(_cb_src, "solution.py", "exec"), _cb_m.__dict__)
    exec(compile({call!r}, "<call>", "exec"), _cb_m.__dict__)
except AssertionError:
    print("\\n{nonce}:fail", flush=True)
    _cb_sys.exit(3)
except BaseException as _cb_e:
    print("\\n{nonce}:error:" + type(_cb_e).__name__, flush=True)
    _cb_sys.exit(4)
print("\\n{nonce}:pass", flush=True)
"""


class SandboxError(RuntimeError):
    pass


def command(limits: dict, python: str, work: Path) -> list[str]:
    mib = 2**20
    return ["unshare", "-r", "-n", "-m", "-p", "-f", "--mount-proc", "--kill-child",
            SYSTEM_PYTHON, "-I", str(INIT), str(work), "--",
            *DROP_CAPS,
            "/usr/bin/prlimit", f"--as={limits['address_space_mib'] * mib}", f"--cpu={limits['cpu_seconds']}:{limits['cpu_seconds'] + 5}",
            f"--nproc={limits['processes']}", f"--fsize={limits['file_size_mib'] * mib}",
            f"--nofile={limits['open_files']}", "--core=0",
            *([f"--stack={limits['stack_mib'] * mib}"] if limits.get("stack_mib") else []), "--",
            python, "-I", "-B", "program.py"]


def environment(work: Path, extra: dict | None = None) -> dict:
    """A benchmark's own variables first; the fixed ones below always win."""
    return {**(extra or {}), "PATH": "/usr/bin:/bin", "HOME": str(work), "TMPDIR": "/tmp", "LANG": "C.UTF-8",
            "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}


def tail(path: Path) -> str:
    if not path.exists():
        return ""
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - TAIL))
        return f.read().decode("utf-8", errors="replace")


def status_of(rc: int | None, out: str, nonce: str, timed_out: bool) -> str:
    """pass, fail, error:<type>, timeout, killed:<signal>, refused, or exit:<code>."""
    if timed_out:
        return "timeout"
    if rc == SANDBOX_REFUSED and nonce not in out:
        return "refused"
    lines = [ln for ln in out.splitlines() if ln.startswith(nonce + ":")]
    if lines:
        word = lines[-1][len(nonce) + 1:]
        if word == "pass":
            return "pass" if rc == 0 else f"exit:{rc}"
        return word
    if rc is not None and rc < 0:
        return f"killed:{signal.Signals(-rc).name}"
    if rc is not None and rc > 128 and rc - 128 in signal.Signals._value2member_map_:
        return f"killed:{signal.Signals(rc - 128).name}"
    return f"exit:{rc}"


def run(program: dict[str, str], limits: dict, python: str, root: Path, nonce: str, name: str = "task",
        extra_env: dict | None = None) -> dict:
    """Run PROGRAM (file name to text: program.py, the runner, and solution.py) in a fresh folder
    under ROOT, and delete the folder."""
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=root))
    try:
        for fname, text in program.items():
            (work / fname).write_text(text, encoding="utf-8")
        t0 = time.time()
        timed_out = False
        with open(work / "stdout", "wb") as so, open(work / "stderr", "wb") as se:
            proc = subprocess.Popen(command(limits, python, work), env=environment(work, extra_env), stdin=subprocess.DEVNULL,
                                    stdout=so, stderr=se, start_new_session=True)
            try:
                rc = proc.wait(timeout=limits["wall_seconds"])
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(proc.pid, signal.SIGKILL)
                rc = proc.wait()
        seconds = round(time.time() - t0, 3)
        out, err = tail(work / "stdout"), tail(work / "stderr")
        status = status_of(rc, out, nonce, timed_out)
        if status == "refused":
            raise SandboxError(f"CB-SANDBOX refused to run: {err.strip()[-300:]}")
        return {"status": status, "returncode": rc, "seconds": seconds,
                "stdout_tail": out.replace(nonce, "<nonce>"), "stderr_tail": err}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if work.exists():
            raise SandboxError(f"CB-SANDBOX: the folder {work} was not removed")


def program_text(body: str, test: str, call: str, nonce: str) -> dict[str, str]:
    """The folder's two files: solution.py (the code, then the test) and program.py (the runner)."""
    return {"solution.py": f"{body}\n\n{test}\n", "program.py": RUNNER.format(call=call, nonce=nonce)}
