"""CB-SANDBOX, inside the namespaces: lock the file system, check it, then run the command.

    unshare -r -n -m -p -f --mount-proc --kill-child python3 -I sandbox_init.py WORKDIR -- CMD...

It runs as root of a new user namespace, with no network, its own mounts and its own PIDs. It
binds WORKDIR onto itself, then makes every other mount read-only. A mount that refuses the
remount is hidden under an empty read-only tmpfs. /tmp (256 MiB) and /dev/shm (64 MiB) then
get a fresh, empty, private tmpfs each, which only this namespace sees and which goes with it. Before it runs CMD it checks the result: every
visible mount but WORKDIR, /proc and /sys must be read-only, a write probe in each of PROBES must
fail (and in every visible mount point and WORKDIR's parent), and a write in WORKDIR must work. Any miss exits 9 (SANDBOX_REFUSED) and runs nothing.

Standard library only: it runs under the system python, before any program code.
"""

from __future__ import annotations

import os
import subprocess
import sys

SANDBOX_REFUSED = 9
PRIVATE = {"/tmp": "256m", "/dev/shm": "64m"}  # fresh tmpfs mounts inside the namespace, gone with it
EXEMPT = ("/proc", "/sys")  # a fresh proc; sysfs needs real root to write
PROBES = ("/var/tmp",)  # with every visible mount point and the folder's parent


def refuse(msg: str) -> None:
    sys.stderr.write(f"CB-SANDBOX refused: {msg}\n")
    sys.exit(SANDBOX_REFUSED)


def unescape(path: str) -> str:
    """mountinfo escapes space, tab, newline and backslash as octal."""
    out, i = [], 0
    while i < len(path):
        if path[i] == "\\" and i + 3 < len(path) and path[i + 1:i + 4].isdigit():
            out.append(chr(int(path[i + 1:i + 4], 8)))
            i += 4
        else:
            out.append(path[i])
            i += 1
    return "".join(out)


def mounts() -> list[dict]:
    """Every mount in this namespace, in mountinfo order (parents before the mounts they hold)."""
    rows = []
    with open("/proc/self/mountinfo", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            rows.append({"id": int(parts[0]), "point": unescape(parts[4]), "options": parts[5].split(",")})
    return rows


def under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def exempt(point: str, work: str) -> bool:
    return point == work or point in PRIVATE or any(under(point, e) for e in EXEMPT)


def visible(rows: list[dict]) -> list[dict]:
    """Mounts not covered by a later mount on the same point or on a parent of it."""
    out = []
    for i, r in enumerate(rows):
        if not any(under(r["point"], later["point"]) for later in rows[i + 1:]):
            out.append(r)
    return out


def run(*cmd: str) -> bool:
    return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def lock(work: str) -> list[str]:
    """Make the file system read-only but WORKDIR; returns the points hidden under a tmpfs."""
    if not run("mount", "--bind", work, work):
        refuse(f"cannot bind {work}")
    hidden = []
    for point in sorted({r["point"] for r in mounts()}):
        if exempt(point, work) or any(under(point, h) for h in hidden):
            continue
        if run("mount", "-o", "remount,bind,ro", point):
            continue
        if run("mount", "-t", "tmpfs", "-o", "ro,size=4k,mode=0555", "none", point):
            hidden.append(point)
            continue
        refuse(f"{point} is neither read-only nor hidden")
    # Programs that write to /tmp, or whose multiprocessing needs /dev/shm (BigCodeBench has both),
    # get their own: an empty tmpfs each, that only this namespace sees. The host's stay read-only
    # under them and are never visible.
    for point, size in PRIVATE.items():
        if under(work, point):
            refuse(f"{work} lies under {point}, which a private tmpfs would cover")
        if not run("mount", "-t", "tmpfs", "-o", f"rw,nosuid,nodev,size={size},mode=1777", "none", point):
            refuse(f"cannot mount a private {point}")
    return hidden


def check(work: str) -> None:
    rows = mounts()
    writable = [r["point"] for r in visible(rows) if not exempt(r["point"], work) and "ro" not in r["options"]]
    if writable:
        refuse(f"writable mounts left: {writable[:5]}")
    if not any(r["point"] == work and "rw" in r["options"] for r in visible(rows)):
        refuse(f"{work} is not a visible writable mount")
    for point in PRIVATE:
        if os.listdir(point):
            refuse(f"the private {point} is not empty")
    points = [r["point"] for r in visible(rows) if not exempt(r["point"], work)]
    for d in sorted(set(PROBES) | set(points) | {os.path.dirname(work)}):
        if not os.path.isdir(d) or d == work:
            continue
        probe = os.path.join(d, f".cb-sandbox-probe-{os.getpid()}")
        try:
            fd = os.open(probe, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
        except OSError:
            continue
        os.close(fd)
        os.unlink(probe)
        refuse(f"a write in {d} worked")
    probe = os.path.join(work, ".cb-sandbox-probe")
    try:
        with open(probe, "w") as f:
            f.write("ok")
        os.unlink(probe)
    except OSError as e:
        refuse(f"no write in {work}: {e}")


def main(argv: list[str]) -> None:
    if len(argv) < 3 or argv[1] != "--":
        refuse("usage: sandbox_init.py WORKDIR -- CMD...")
    work = os.path.realpath(argv[0])
    if not os.path.isdir(work):
        refuse(f"{work} is not a directory")
    lock(work)
    check(work)
    os.chdir(work)
    # This process is PID 1 of the namespace, and the kernel drops default-action signals sent to
    # a namespace's init (SIGXCPU from the CPU limit among them). So CMD runs as a child, and a
    # signal that ends it comes back as exit status 128 + its number.
    pid = os.fork()
    if pid == 0:
        try:
            os.execv(argv[2], argv[2:])
        finally:
            os._exit(127)
    while True:
        try:
            _, status = os.waitpid(pid, 0)
            break
        except InterruptedError:
            continue
    if os.WIFSIGNALED(status):
        sys.exit(128 + os.WTERMSIG(status))
    sys.exit(os.WEXITSTATUS(status))


if __name__ == "__main__":
    main(sys.argv[1:])
