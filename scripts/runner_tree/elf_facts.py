"""The ELF facts of a tree, read from the files alone (no loader is run):

    python3 -I elf_facts.py TREE [OUT.json]

- the count of ELF files, by class, machine and type;
- every DT_NEEDED name, split into those a file of the tree provides (by DT_SONAME,
  by file name, or by the name of a link to it) and those nothing in the tree
  provides, each with the count of files that need it;
- every DT_NEEDED name that holds a slash or a `$`, with the files that carry it;
- every (file, DT_NEEDED name) where a file of that name stands in the tree but in
  none of the folders the needing file's own search path names: its DT_RUNPATH, also
  an empty one, or with none its DT_RPATH and then bin/python3.10's DT_RPATH. A name
  stands in a folder as an ELF file or as a link to an ELF file of the tree. The
  loader still finds such a library when the module that imports the needing file
  has loaded it already; a walk that takes the needing file alone does not;
- the highest GLIBC_x.y symbol version any file needs (.gnu.version_r), which is the
  lowest glibc the tree runs on, with the files that need it, and the same for
  GLIBCXX and CXXABI where libstdc++ is outside the tree.
"""
import collections
import json
import os
import struct
import sys


def read_elf(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"\x7fELF":
        return None
    # A file cut short after the magic has no class or data byte: it is counted, and nothing more is read.
    out = {"class": data[4] if len(data) > 4 else None, "data": data[5] if len(data) > 5 else None,
           "needed": [], "soname": None, "runpath": None, "rpath": None, "versions": {}}
    if len(data) < 64 or data[4] != 2 or data[5] != 1:
        out["machine"] = out["type"] = None
        return out
    out["type"], out["machine"] = struct.unpack_from("<HH", data, 16)
    shoff, = struct.unpack_from("<Q", data, 40)
    shentsize, shnum = struct.unpack_from("<HH", data, 58)
    sections = []
    for i in range(shnum):
        _, sh_type, _, _, sh_offset, sh_size, sh_link, sh_info, _, sh_entsize = struct.unpack_from(
            "<IIQQQQIIQQ", data, shoff + i * shentsize)
        sections.append((sh_type, sh_offset, sh_size, sh_link, sh_info))

    def text(table, offset):
        start = sections[table][1] + offset
        return data[start:data.index(b"\0", start)].decode("ascii", "replace")

    for sh_type, offset, size, link, info in sections:
        if sh_type == 6:  # SHT_DYNAMIC
            for at in range(offset, offset + size, 16):
                tag, value = struct.unpack_from("<qQ", data, at)
                if tag == 0:
                    break
                if tag == 1:
                    out["needed"].append(text(link, value))
                elif tag == 14:
                    out["soname"] = text(link, value)
                elif tag == 29:
                    out["runpath"] = text(link, value)
                elif tag == 15:
                    out["rpath"] = text(link, value)
        elif sh_type == 0x6FFFFFFE:  # SHT_GNU_verneed
            at = offset
            for _ in range(info):
                _, count, file_name, aux, nxt = struct.unpack_from("<HHIII", data, at)
                names, aux_at = [], at + aux
                for _ in range(count):
                    _, _, _, name, aux_next = struct.unpack_from("<IHHII", data, aux_at)
                    names.append(text(link, name))
                    aux_at += aux_next
                out["versions"].setdefault(text(link, file_name), []).extend(names)
                at += nxt
    return out


def version_key(name):
    return tuple(int(p) for p in name.split("_", 1)[1].split(".") if p.isdigit())


def not_read(error):
    raise SystemExit(f"cannot list {error.filename}: {error.strerror}; no inventory")


def main(argv):
    tree = argv[0]
    facts = {}
    for here, dirs, files in os.walk(tree, onerror=not_read):
        dirs.sort()
        for n in sorted(files):
            full = os.path.join(here, n)
            if os.path.islink(full):
                continue
            with open(full, "rb") as f:
                if f.read(4) != b"\x7fELF":
                    continue
            facts[os.path.relpath(full, tree)] = read_elf(full)
    kinds = collections.Counter(f"class {e['class']} machine {e['machine']} type {e['type']}" for e in facts.values())
    # A name is also provided where it stands as a link to an ELF file of the tree. A link that
    # names nothing, or a file that is no ELF file, provides nothing.
    root = os.path.realpath(tree)
    links = collections.defaultdict(set)
    for here, dirs, files in os.walk(tree, onerror=not_read):
        for n in files:
            full = os.path.join(here, n)
            if os.path.islink(full) and os.path.relpath(os.path.realpath(full), root) in facts:
                links[n].add(os.path.relpath(here, tree))
    provided = set(links)
    for rel, e in facts.items():
        provided.add(os.path.basename(rel))
        if e["soname"]:
            provided.add(e["soname"])
    needed = collections.Counter(n for e in facts.values() for n in e["needed"])
    odd = {n: sorted(rel for rel, e in facts.items() if n in e["needed"]) for n in needed if "/" in n or "$" in n}
    stands = collections.defaultdict(set)
    for rel in facts:
        # "." for a file at the root, as the links above and the search paths below name that folder
        stands[os.path.basename(rel)].add(os.path.dirname(rel) or ".")
    for n, where in links.items():
        stands[n] |= where

    def folders(rel, paths):
        out = []
        for p in (paths or "").split(":"):
            if p.startswith(("$ORIGIN", "${ORIGIN}")):
                out.append(os.path.normpath(p.replace("${ORIGIN}", "$ORIGIN").replace("$ORIGIN", os.path.dirname(rel) or ".")))
        return out

    main_rpath = folders("bin/python3.10", (facts.get("bin/python3.10") or {}).get("rpath"))
    unreached = []
    for rel, e in facts.items():
        # The loader takes DT_RPATH only where DT_RUNPATH is absent. An empty DT_RUNPATH is not absent.
        search = folders(rel, e["runpath"]) if e["runpath"] is not None else folders(rel, e["rpath"]) + main_rpath
        for n in e["needed"]:
            if n in stands and not any(d in stands[n] for d in search):
                unreached.append([rel, n])
    highest = {}
    for family in ("GLIBC_", "GLIBCXX_", "CXXABI_"):
        found = collections.defaultdict(list)
        for rel, e in facts.items():
            for names in e["versions"].values():
                for name in names:
                    if name.startswith(family) and version_key(name):
                        found[name].append(rel)
        if found:
            top = max(found, key=version_key)
            highest[family] = {"highest": top, "files": len(found[top]), "examples": sorted(found[top])[:5],
                               "top five": sorted(found, key=version_key)[-5:]}
    summary = {
        "elf_files": len(facts), "kinds": dict(kinds),
        "needed_provided_in_tree": {n: c for n, c in sorted(needed.items()) if n in provided},
        "needed_not_in_tree": {n: c for n, c in sorted(needed.items()) if n not in provided and n not in odd},
        "needed_with_slash_or_dollar": odd,
        "needed_in_tree_but_not_on_own_search_path": unreached,
        "highest_versions": highest,
        "no_runpath_or_rpath": sum(1 for e in facts.values() if not e["runpath"] and not e["rpath"]),
    }
    print(json.dumps(summary, indent=1))
    if len(argv) > 1:
        with open(argv[1], "w", encoding="ascii") as f:
            json.dump({"summary": summary, "files": facts}, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
