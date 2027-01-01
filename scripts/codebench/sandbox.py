"""CB-SANDBOX, outside: run one Python program in a throwaway folder, no network, under limits.

The program runs as

    unshare -r -n -m -p -f -i -u --mount-proc --kill-child
        /usr/bin/python3 -I sandbox_init.py WORK --word FD --ro PREFIX --ro BASE_PREFIX [--link LINK]... --
        setpriv (every capability dropped, for good) --
        prlimit --as --cpu (soft:soft+5) --nproc --fsize --nofile --core=0 --  PYTHON -s -B program.py

It sees only its own folder. sandbox_init.py builds a new root that holds a list of things and
nothing else: the folder (the one place that can be written), the interpreter's two folders (its
prefix and its base prefix, read-only, with the links they are reached through), the system's
programs and libraries, and a private /tmp and /dev/shm. Nothing else of the host's file system is there. The environment is empty but PATH,
HOME (the folder), TMPDIR (the private /tmp), LANG, PYTHONHASHSEED=0, one BLAS thread and no
visible GPU. stdin is empty for the code under test; stdout and stderr go to files in the folder
(capped by the file-size limit) and only their tails are kept. A program past the wall-clock cap is
killed with its whole process group. The folder is deleted afterwards.

The program owns its folder, and what stands in it after the run is the program's choice: a link, a
pipe, a folder without rights, or another file under the name of a stream. So the host reads the two
streams from the files that it opened itself before the program started, and never opens their
names again. One function, left_file(), opens a name that the program could write: it follows no
link, does not wait, and takes a plain file alone. The folder is removed without a link followed.

The folder holds two files. solution.py is the program under test: the code, then the test.
program.py is the runner. It executes solution.py as a module named __cb_solution__, never as
__main__, so a solution's own `if __name__ == "__main__":` block does not run. Then it executes
the call in that module. Every exception from either step is caught, and the runner reports
through a sentinel line that carries a nonce: <nonce>:pass, <nonce>:fail (an AssertionError),
<nonce>:error:<type>.

Two things come from outside the program's reach. The nonce stands in no file, argument or
variable of the environment: the runner reads it from stdin before the code under test runs, and
then puts /dev/null in stdin's place. And how the run ended is the word of the sandbox's first
process, on a file of its own that the program never holds (sandbox_init.py): "refused", or the
exit status, or the signal that ended the program. A program that ends with status 9 by itself is
therefore exit:9, one that ends itself with status 130 is exit:130 and not an end by SIGINT, and no
word at all is a fault of the sandbox, which stops the scoring.

The interpreter runs with -s and not with -I. -I makes it ignore PYTHONHASHSEED, so every run had
its own hash seed, and a test whose result depends on the order of a set passed or failed by
chance. What -I gave besides is kept: the environment is built here and holds no other PYTHON
variable, -s leaves the user's packages out, and the runner takes its own folder off the import
path before it imports anything from a file.

One limit stays: the code under test and its
test run in the runner's process, so code that searches that process's memory can find the nonce
and print a pass. Nothing outside that process tells the two apart.
"""

from __future__ import annotations

import functools
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
INIT = HERE / "sandbox_init.py"
SYSTEM_PYTHON = "/usr/bin/python3"
TAIL = 2000
# The program is root of its user namespace, and with that namespace's capabilities it could undo
# the read-only mounts (found 2026-12-19: `mount -o remount,bind,rw` wrote on the host). So it runs
# with every capability gone and no way back: an empty bounding set, no inheritable or ambient
# capabilities, no_new_privs, and securebits that stop root regaining them on exec.
DROP_CAPS = ["/usr/bin/setpriv", "--no-new-privs",
             "--securebits=+noroot,+noroot_locked,+no_setuid_fixup,+no_setuid_fixup_locked,+keep_caps_locked",
             "--bounding-set=-all", "--inh-caps=-all", "--ambient-caps=-all", "--"]

RUNNER = """import os as _cb_os
import sys as _cb_sys

_cb_here = _cb_os.path.dirname(_cb_os.path.abspath(__file__))
_cb_sys.path[:] = [_cb_p for _cb_p in _cb_sys.path if _cb_os.path.abspath(_cb_p or ".") != _cb_here]
import types as _cb_types

_cb_nonce = _cb_sys.stdin.readline().strip()
_cb_fd = _cb_os.open("/dev/null", _cb_os.O_RDONLY)
_cb_os.dup2(_cb_fd, 0)
_cb_os.close(_cb_fd)
_cb_m = _cb_types.ModuleType("__cb_solution__")
_cb_m.__file__ = "solution.py"
_cb_sys.modules["__cb_solution__"] = _cb_m
try:
    with open("solution.py", encoding="utf-8") as _cb_f:
        _cb_src = _cb_f.read()
    exec(compile(_cb_src, "solution.py", "exec"), _cb_m.__dict__)
    exec(compile({call!r}, "<call>", "exec"), _cb_m.__dict__)
except AssertionError:
    print("\\n" + _cb_nonce + ":fail", flush=True)
    _cb_sys.exit(3)
except BaseException as _cb_e:
    print("\\n" + _cb_nonce + ":error:" + type(_cb_e).__name__, flush=True)
    _cb_sys.exit(4)
print("\\n" + _cb_nonce + ":pass", flush=True)
"""


class SandboxError(RuntimeError):
    pass


def links_met(path: str) -> list[str]:
    """Every link that is followed when PATH is resolved, in order."""
    met, todo, here = [], [c for c in os.path.abspath(path).split("/") if c], "/"
    while todo:
        step = os.path.join(here, todo.pop(0))
        if os.path.islink(step):
            if step in met or len(met) > 40:
                raise SandboxError(f"CB-SANDBOX: the links of {path} go in a circle")
            met.append(step)
            target = os.path.normpath(os.path.join(here, os.readlink(step)))
            todo, here = [c for c in target.split("/") if c] + todo, "/"
        else:
            here = step
    return met


@functools.lru_cache(maxsize=None)
def let_in(python: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """What of PYTHON the program may read: its prefix and its base prefix as real folders, and the links
    outside these folders through which they and the interpreter are reached."""
    out = subprocess.run([python, "-I", "-B", "-c", "import sys; print(sys.prefix); print(sys.base_prefix)"],
                         capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, timeout=120)
    stated = out.stdout.split("\n")
    if out.returncode != 0 or len(stated) != 3 or not all(os.path.isabs(p) for p in stated[:2]):
        raise SandboxError(f"CB-SANDBOX: {python} does not name its folders: {out.stderr.strip()[-200:]}")
    folders = tuple(dict.fromkeys(os.path.realpath(p) for p in stated[:2]))
    met = [link for p in (*stated[:2], python) for link in links_met(p)]
    outside = [link for link in met if not any(link.startswith(f.rstrip("/") + "/") for f in folders)]
    return folders, tuple(dict.fromkeys(outside))


def command(limits: dict, python: str, work: Path, word: int) -> list[str]:
    """WORD is the open file on which the sandbox's first process says what it did."""
    if not os.path.isabs(python):
        # The sandbox's first process changes folder before the interpreter starts. A path from the caller's
        # folder then names nothing there, and the run was answered as the program's own exit:127. A bare
        # name was looked up in the sandbox's PATH, and the system's interpreter ran in place of the one meant.
        raise SandboxError(f"CB-SANDBOX: the interpreter {python} is not named by its whole path")
    mib = 2**20
    return ["unshare", "-r", "-n", "-m", "-p", "-f", "-i", "-u", "--mount-proc", "--kill-child",
            SYSTEM_PYTHON, "-I", str(INIT), str(work), "--word", str(word), *(a for flag, paths in zip(("--ro", "--link"), let_in(python)) for p in paths for a in (flag, p)), "--",
            *DROP_CAPS,
            "/usr/bin/prlimit", f"--as={limits['address_space_mib'] * mib}", f"--cpu={limits['cpu_seconds']}:{limits['cpu_seconds'] + 5}",
            f"--nproc={limits['processes']}", f"--fsize={limits['file_size_mib'] * mib}",
            f"--nofile={limits['open_files']}", "--core=0",
            *([f"--stack={limits['stack_mib'] * mib}"] if limits.get("stack_mib") else []), "--",
            python, "-s", "-B", "program.py"]


def environment(work: Path, extra: dict | None = None) -> dict:
    """A benchmark's own variables first; the fixed ones below always win."""
    return {**(extra or {}), "PATH": "/usr/bin:/bin", "HOME": str(work), "TMPDIR": "/tmp", "LANG": "C.UTF-8",
            "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}


def tail(held) -> str:
    """The last TAIL bytes of a stream. HELD is the file as the host opened it before the program
    started. The program may have put something else under the stream's name since."""
    size = os.fstat(held.fileno()).st_size
    return os.pread(held.fileno(), TAIL, max(0, size - TAIL)).decode("utf-8", errors="replace")


def left_file(path: Path, most: int) -> tuple[bytes, int] | None:
    """A file that the program left in its folder: its first MOST bytes and its size. None when
    nothing is there, or what is there is no plain file.

    The program chose what stands under the name. So the name is opened once, with no link followed
    (a link leads to a file of the host) and with no waiting (the open of a pipe with no writer
    never returns), and every question after that goes to the open file."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None
        return os.pread(fd, most, 0), info.st_size
    finally:
        os.close(fd)


def own_again(folder: str) -> None:
    """The owner's rights back on FOLDER, and never on what a link names: where the system cannot
    change a mode without following a link, the mode stays."""
    try:
        os.chmod(folder, 0o700, follow_symlinks=False)
    except (OSError, NotImplementedError):
        pass


def remove(work: Path) -> None:
    """Delete the program's folder. rmtree follows no link. A folder from which the program took its
    owner's rights cannot be listed, so on a first failure each real folder gets them back, parents
    first, and the removal runs once more."""
    shutil.rmtree(work, ignore_errors=True)
    if not os.path.lexists(work):
        return
    own_again(str(work))
    for here, folders, _ in os.walk(work):          # top down, and into no link
        for name in folders:
            if not os.path.islink(os.path.join(here, name)):
                own_again(os.path.join(here, name))
    shutil.rmtree(work, ignore_errors=True)
    if os.path.lexists(work):
        raise SandboxError(f"CB-SANDBOX: the folder {work} was not removed")


def sandbox_said(said: bytes) -> tuple[str, str]:
    """The one line of the sandbox's first process: ("refused", why), ("ended", status), ("killed",
    signal number), or ("", the text)."""
    text = said.decode("utf-8", errors="replace")
    kind, _, rest = text.rstrip("\n").partition(" ")
    if text.endswith("\n") and text.count("\n") == 1 and (kind == "refused" or (kind in ("ended", "killed") and rest.isdigit())):
        return kind, rest
    return "", text


def status_of(rc: int | None, out: str, nonce: str, timed_out: bool) -> str:
    """pass, fail, error:<type>, timeout, killed:<signal>, or exit:<code>. RC is the program's own
    end: its exit status, or minus the number of the signal that ended it."""
    if timed_out:
        return "timeout"
    lines = [ln for ln in out.splitlines() if ln.startswith(nonce + ":")]
    if lines:
        word = lines[-1][len(nonce) + 1:]
        if word == "pass":
            return "pass" if rc == 0 else f"exit:{rc}"
        return word
    if rc is not None and rc < 0:
        return f"killed:{signal.Signals(-rc).name}" if -rc in signal.Signals._value2member_map_ else f"killed:{-rc}"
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
        heard, word = os.pipe()
        try:
            # Each stream is opened twice before the program starts: once for the program to write,
            # once for the host to read afterwards.
            with open(work / "stdout", "wb") as so, open(work / "stderr", "wb") as se, \
                    open(work / "stdout", "rb") as held_out, open(work / "stderr", "rb") as held_err:
                proc = subprocess.Popen(command(limits, python, work, word), env=environment(work, extra_env),
                                        stdin=subprocess.PIPE, stdout=so, stderr=se, start_new_session=True, pass_fds=(word,))
                os.close(word)
                word = None
                try:  # the nonce, for the runner alone; a sandbox that ended already is seen below
                    proc.stdin.write(nonce.encode() + b"\n")
                    proc.stdin.close()
                except OSError:
                    pass
                try:
                    rc = proc.wait(timeout=limits["wall_seconds"])
                except subprocess.TimeoutExpired:
                    timed_out = True
                    os.killpg(proc.pid, signal.SIGKILL)
                    rc = proc.wait()
                os.set_blocking(heard, False)
                try:
                    said = os.read(heard, 4096)
                except BlockingIOError:
                    said = b""
                seconds = round(time.time() - t0, 3)
                out, err = tail(held_out), tail(held_err)
        finally:
            for fd in (heard, word):
                if fd is not None:
                    os.close(fd)
        if not timed_out:
            kind, rest = sandbox_said(said)
            if kind == "refused":
                raise SandboxError(f"CB-SANDBOX refused to run: {rest[-300:]}")
            if kind not in ("ended", "killed"):
                raise SandboxError(f"CB-SANDBOX did not start the program, or did not say how it ended (status {rc}): "
                                   f"{(rest or err).strip()[-300:]}")
            rc = int(rest) if kind == "ended" else -int(rest)
        status = status_of(rc, out, nonce, timed_out)
        return {"status": status, "returncode": rc, "seconds": seconds,
                "stdout_tail": out.replace(nonce, "<nonce>"), "stderr_tail": err}
    finally:
        remove(work)


def program_text(body: str, test: str, call: str, nonce: str) -> dict[str, str]:
    """The folder's two files: solution.py (the code, then the test) and program.py (the runner).
    NONCE is written into neither: run() hands it to the runner."""
    return {"solution.py": f"{body}\n\n{test}\n", "program.py": RUNNER.format(call=call)}
