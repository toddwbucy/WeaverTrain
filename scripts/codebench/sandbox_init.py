"""CB-SANDBOX, inside the namespaces: build a root that holds only what is let in, then run the command.

    unshare -r -n -m -p -f -i -u --mount-proc --kill-child python3 -I sandbox_init.py WORKDIR [--word FD] [--ro DIR]... [--link LINK]... -- CMD...

It runs as root of a new user namespace, with no network and with its own mounts, PIDs, IPC and
host name. It does not hide parts of the host's file system. It makes a new, empty root and puts
into it a list of things, and only these:

  WORKDIR                      the program's folder, at its own path: the one place it can write
  each --ro DIR                the interpreter's folders, at their own paths, read-only
  each --link LINK             a link of the host that leads into one of these folders, made again
  SYSTEM                       the system's programs and libraries under /usr, read-only
  /bin /sbin /lib /lib64       as the host has them: links into /usr
  /etc                         the loader's files and the time zone, copied; passwd, group,
                               nsswitch.conf and hosts written here, with nothing of the host
  /proc                        this PID namespace's own, read-only
  /dev                         null, zero, full, random, urandom, the fd links, and a private shm
  /tmp, /dev/shm               an empty tmpfs each (256 MiB, 64 MiB), gone with the namespace

Then it changes its root to that folder and lets go of the old root. Before it runs CMD it checks
the result: the mounts are the expected ones and no other; every one but WORKDIR, /tmp, /dev/shm
and the device files is read-only; the root holds the expected names and no other; a write probe
fails in every other mount point, in /, /usr, /etc and WORKDIR's parent; a write in WORKDIR works.
Any miss exits 9 (SANDBOX_REFUSED) and runs nothing.

What this process did, it says on the open file --word FD, in one line: "refused WHY", "ended N"
with CMD's exit status, or "killed N" with the number of the signal that ended CMD. CMD never holds
that file: it is closed before CMD starts, and CMD runs without the capabilities that it would need
to reach into this process. So the starter knows a refusal from an exit status 9 that a program chose
itself, and an end by a signal from an exit status of 128 + that signal's number. This process's own
exit status cannot say it: it is 128 + the number for an end by a signal.

Standard library only: it runs under the system python, before any program code.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys

SANDBOX_REFUSED = 9
STAGE = "/tmp"  # the new root is built on a tmpfs mounted here, in this namespace alone
SYSTEM = ("/usr/bin", "/usr/sbin", "/usr/lib", "/usr/lib64", "/usr/libexec", "/usr/share", "/usr/include")
LINKS = ("/bin", "/sbin", "/lib", "/lib64")
PROGRAM_FOLDERS = ("/usr/bin", "/usr/sbin")  # where a system program that PATH may not name is looked for, in this order
ETC_COPIED = ("ld.so.cache", "ld.so.conf", "ld.so.conf.d")
ETC_WRITTEN = {"passwd": "root:x:0:0:root:/:/usr/sbin/nologin\nnobody:x:65534:65534:nobody:/:/usr/sbin/nologin\n",
               "group": "root:x:0:\nnobody:x:65534:\n",
               "nsswitch.conf": "passwd: files\ngroup: files\nhosts: files\n",
               "hosts": "127.0.0.1 localhost\n::1 localhost\n"}
DEVICES = ("null", "zero", "full", "random", "urandom")
DEV_LINKS = {"fd": "/proc/self/fd", "stdin": "/proc/self/fd/0", "stdout": "/proc/self/fd/1",
             "stderr": "/proc/self/fd/2"}
PRIVATE = {"/tmp": "256m", "/dev/shm": "64m"}  # fresh tmpfs mounts inside the namespace, gone with it
HOSTNAME = "sandbox"
OLD = ".cb-old-root"


WORD: int | None = None  # the open file on which this process says what it did


def say(word: str) -> None:
    if WORD is not None:
        os.write(WORD, (word.replace("\n", " ")[:400] + "\n").encode("utf-8", errors="replace"))


def refuse(msg: str) -> None:
    sys.stderr.write(f"CB-SANDBOX refused: {msg}\n")
    say(f"refused {msg}")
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


def run(*cmd: str) -> bool:
    return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def must(what: str, *cmd: str) -> None:
    if not run(*cmd):
        refuse(f"cannot {what}")


def system_program(name: str) -> str:
    """NAME by its whole path. The sandbox's PATH is /usr/bin:/bin, and a system keeps pivot_root in
    /usr/sbin where that folder is not a link to /usr/bin."""
    for folder in PROGRAM_FOLDERS:
        path = f"{folder}/{name}"
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    refuse(f"no program {name} in {' or '.join(PROGRAM_FOLDERS)}")


def bind(source: str, target: str, writable: bool = False) -> None:
    """SOURCE at TARGET, and nothing mounted below it; read-only unless WRITABLE."""
    must(f"bind {source}", "mount", "--bind", source, target)
    must(f"set the mount of {source}", "mount", "-o", "remount,bind,nosuid,nodev" + ("" if writable else ",ro"), target)


def read_only(paths: list[str], work: str) -> list[str]:
    """The --ro folders: real, absolute, apart from WORKDIR and from the new root's own folders."""
    out = []
    for p in paths:
        if not os.path.isabs(p) or os.path.realpath(p) != p or not os.path.isdir(p) or p == "/":
            refuse(f"{p} is not a real folder with an absolute path")
        if under(p, work) or under(work, p):
            refuse(f"{p} and {work} lie in each other")
        if any(under(p, own) for own in (STAGE, "/proc", "/dev", "/etc")):
            refuse(f"{p} lies where the new root has its own folder")
        if any(under(p, s) or under(s, p) for s in SYSTEM) or any(under(p, q) for q in out):
            continue  # in the system folders, or their parent (a system interpreter): SYSTEM is what is let in
        out.append(p)
    return out


def links(paths: list[str], work: str, ro: list[str]) -> list[str]:
    """The --link paths: links of the host, in a real folder, that end in a folder that is let in."""
    out = []
    for p in paths:
        if not os.path.isabs(p) or os.path.normpath(p) != p or not os.path.islink(p):
            refuse(f"{p} is not a link with an absolute path")
        if os.path.realpath(os.path.dirname(p)) != os.path.dirname(p):
            refuse(f"{p} does not lie in a real folder")
        if not any(under(os.path.realpath(p), d) for d in (*ro, *SYSTEM)):
            refuse(f"{p} does not lead into a folder that is let in")
        if under(p, work) or any(under(p, own) for own in (STAGE, "/proc", "/dev", "/etc", "/usr", *LINKS)):
            refuse(f"{p} lies where the new root has its own folder")
        if not any(under(p, d) for d in ro) and p not in out:  # a link inside a folder comes with the folder
            out.append(p)
    return out


def build(work: str, ro: list[str], linked: list[str]) -> dict:
    """The new root on a tmpfs at STAGE. Returns what check() must find after the change of root."""
    if under(work, STAGE) or any(under(work, s) or under(s, work) for s in SYSTEM):
        refuse(f"{work} lies under {STAGE}, which the new root covers, or in a system folder")
    must("make the new root", "mount", "-t", "tmpfs", "-o", "rw,nosuid,nodev,size=16m,mode=0755", "none", STAGE)

    def at(path: str) -> str:
        return STAGE + path

    points, names = {"/"}, {"usr", "etc", "proc", "dev", "tmp"}
    for d in ("/usr", "/etc", "/proc", "/dev", "/tmp", "/" + OLD):
        os.mkdir(at(d), 0o755)
    for d in SYSTEM:
        if os.path.islink(d):  # as the host has it: a link to a neighbour under /usr
            os.symlink(os.readlink(d), at(d))
        elif os.path.isdir(d):
            os.mkdir(at(d), 0o755)
            bind(d, at(d))
            points.add(d)
    for d in LINKS:
        if os.path.islink(d):
            os.symlink(os.readlink(d), at(d))
        elif os.path.isdir(d):
            os.mkdir(at(d), 0o755)
            bind(d, at(d))
            points.add(d)
        else:
            continue
        names.add(d[1:])
    for name in ETC_COPIED:
        src = "/etc/" + name
        for path in ([src] if os.path.isfile(src) else
                     [os.path.join(src, n) for n in sorted(os.listdir(src))] if os.path.isdir(src) else []):
            if os.path.isfile(path):
                os.makedirs(os.path.dirname(at(path)), 0o755, exist_ok=True)
                with open(path, "rb") as f, open(at(path), "wb") as g:
                    g.write(f.read())
    zone = os.path.realpath("/etc/localtime")
    if os.path.islink("/etc/localtime") and any(under(zone, s) for s in SYSTEM):
        os.symlink(zone, at("/etc/localtime"))
    for name, text in ETC_WRITTEN.items():
        with open(at("/etc/" + name), "w", encoding="utf-8") as f:
            f.write(text)
    for d in ro:
        os.makedirs(at(d), 0o755, exist_ok=True)
        bind(d, at(d))
        points.add(d)
        names.add(d.split("/")[1])
    for p in linked:
        os.makedirs(at(os.path.dirname(p)), 0o755, exist_ok=True)
        os.symlink(os.readlink(p), at(p))
        names.add(p.split("/")[1])
    os.makedirs(at(work), 0o755, exist_ok=True)
    bind(work, at(work), writable=True)
    points.add(work)
    names.add(work.split("/")[1])
    must("mount a proc", "mount", "-t", "proc", "-o", "ro,nosuid,nodev,noexec", "proc", at("/proc"))
    points.add("/proc")
    must("mount a /dev", "mount", "-t", "tmpfs", "-o", "rw,nosuid,size=64k,mode=0755", "none", at("/dev"))
    points.add("/dev")
    for name in DEVICES:
        if os.path.exists("/dev/" + name):
            open(at("/dev/" + name), "w").close()
            must(f"bind /dev/{name}", "mount", "--bind", "/dev/" + name, at("/dev/" + name))
            points.add("/dev/" + name)
    for name, target in DEV_LINKS.items():
        os.symlink(target, at("/dev/" + name))
    os.mkdir(at("/dev/shm"), 0o755)
    for point, size in PRIVATE.items():
        must(f"mount a private {point}", "mount", "-t", "tmpfs", "-o", f"rw,nosuid,nodev,size={size},mode=1777",
             "none", at(point))
        points.add(point)
    must("make /dev read-only", "mount", "-o", "remount,bind,nosuid,ro", at("/dev"))
    return {"points": points, "names": names}


def change_root() -> None:
    """The new root becomes /, and the old root goes: nothing of it stays mounted."""
    must("change the root", system_program("pivot_root"), STAGE, f"{STAGE}/{OLD}")
    os.chdir("/")
    must("let go of the old root", "umount", "-l", "/" + OLD)
    os.rmdir("/" + OLD)
    must("make the root read-only", "mount", "-o", "remount,bind,nosuid,nodev,ro", "/")


def check(work: str, want: dict) -> None:
    rows = mounts()
    writable_ok = {work, *PRIVATE} | {"/dev/" + n for n in DEVICES}
    got = {r["point"] for r in rows}
    if got != want["points"] or len(rows) != len(got):
        refuse(f"the mounts are not the expected ones: {sorted(got ^ want['points'])[:5]}")
    writable = [r["point"] for r in rows if r["point"] not in writable_ok and "ro" not in r["options"]]
    if writable:
        refuse(f"writable mounts left: {writable[:5]}")
    if set(os.listdir("/")) != want["names"]:
        refuse(f"the root does not hold the expected names: {sorted(set(os.listdir('/')) ^ want['names'])[:5]}")
    if not any(r["point"] == work and "rw" in r["options"] for r in rows):
        refuse(f"{work} is not a writable mount")
    for point in PRIVATE:
        if os.listdir(point):
            refuse(f"the private {point} is not empty")
    for d in sorted((got - writable_ok) | {"/", "/usr", "/etc", os.path.dirname(work)}):
        if not os.path.isdir(d):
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


def arguments(argv: list[str]) -> tuple[str, list[str], list[str], list[str], int | None]:
    usage = "usage: sandbox_init.py WORKDIR [--word FD] [--ro DIR]... [--link LINK]... -- CMD..."
    if "--" not in argv or argv[0] == "--":
        refuse(usage)
    cut = argv.index("--")
    head, cmd = argv[1:cut], argv[cut + 1:]
    if not cmd or len(head) % 2 or any(flag not in ("--ro", "--link", "--word") for flag in head[::2]):
        refuse(usage)
    pairs = list(zip(head[::2], head[1::2]))
    word = [p for f, p in pairs if f == "--word"]
    if len(word) > 1 or not all(p.isdigit() for p in word):
        refuse(usage)
    return (argv[0], [p for f, p in pairs if f == "--ro"], [p for f, p in pairs if f == "--link"], cmd,
            int(word[0]) if word else None)


def main(argv: list[str]) -> None:
    global WORD
    work, ro, linked, cmd, word = arguments(argv)
    if word is not None:
        try:
            os.set_inheritable(word, False)
        except OSError as e:
            refuse(f"the file for the sandbox's word is not open: {e}")
        WORD = word
    # Python's own handler for SIGINT would let the program end this process with a signal. With the
    # default action, the kernel drops every signal that a process of the namespace sends to its init.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    work = os.path.realpath(work)
    if not os.path.isdir(work):
        refuse(f"{work} is not a directory")
    try:
        socket.sethostname(HOSTNAME)
    except OSError as e:
        refuse(f"cannot set the host name: {e}")
    try:
        ro = read_only(ro, work)
        want = build(work, ro, links(linked, work, ro))
        change_root()
        check(work, want)
    except OSError as e:  # a fault of the sandbox is a refusal, never the program's result
        refuse(f"cannot build the new root: {type(e).__name__}: {e}")
    gone = [a for a in cmd if a.startswith("/") and not os.path.exists(a)]
    if gone:
        refuse(f"the command names a path that is not let in: {gone[0]}")
    os.chdir(work)
    # This process is PID 1 of the namespace, and the kernel drops default-action signals sent to
    # a namespace's init (SIGXCPU from the CPU limit among them). So CMD runs as a child, and a
    # signal that ends it is said by its number on the word's file.
    pid = os.fork()
    if pid == 0:
        try:
            if WORD is not None:
                os.close(WORD)
            os.execv(cmd[0], cmd)
        finally:
            os._exit(127)
    while True:
        try:
            _, status = os.waitpid(pid, 0)
            break
        except InterruptedError:
            continue
    if os.WIFSIGNALED(status):
        say(f"killed {os.WTERMSIG(status)}")
        sys.exit(128 + os.WTERMSIG(status))
    say(f"ended {os.WEXITSTATUS(status)}")
    sys.exit(os.WEXITSTATUS(status))


if __name__ == "__main__":
    main(sys.argv[1:])
