"""Tracker for PETS2 data reduction (port of _PETStools/track.py): versions selected files of a PETS2 job folder
with git, so the steps of a data reduction can be compared later.

Each snapshot is a git commit whose message holds the `cell` and `cellsu` lines of the *.pts2 file(s) and the
estimated Laue class plus the column header and total line of the statistics block of each *.logfi file. The
repository lives in <folder>/_track.git (never tracked itself). `compare` lists the "Statistics for Laue class"
block of every snapshot, `stats_text` the whole block of one snapshot. `PtsWatcher` notices changes of the *.pts2 files (for automatic snapshots).

Nothing here prints or exits; errors are TrackerError (a ValueError) with a message for the user.
"""
from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ------------------------------------------------------------------------------------------ settings
# Patterns are case-insensitive and matched against the file name only.
IGNORE = ["*.tif"]                      # never tracked, anywhere
MAIN_FILES = ["*.pts2"]                 # files directly in the job folder
SUBFOLDER = "*petsdata"                 # only subfolders like 220503-01-crot-030_petsdata are entered
SUB_FILES = ["*.celllist", "*.cml"]     # files directly in such a subfolder
LOGS_DIR = "logs"                       # subfolder of SUBFOLDER where (almost) everything is tracked
LOGS_FILES = ["*"]
LOGS_IGNORE = ["*.html"]
CELL_FILES = ["*.pts2", "*.celllist"]   # sources of the cell / cellsu lines (older PETS2: cell list in petsdata)
STATS_FILE = "*.logfi"                  # finalize-integration log
GIT_SUBDIR = "_track.git"               # subfolder of the job folder that holds the repository
CIF_PETS = ["*.cif_pets"]               # large (1-5 MB), change on every update, can be regenerated: optional


class TrackerError(ValueError):
    pass


def match(name: str, patterns) -> bool:
    n = name.lower()
    return any(fnmatch.fnmatch(n, p.lower()) for p in patterns)


def selected_files(root: Path, git_dir: Path, track_cif_pets: bool = False) -> List[str]:
    """Relative POSIX paths of all files that are tracked (never inside git_dir)."""
    found: List[str] = []
    git_dir = git_dir.resolve()

    def take(d: Path, include, extra_ignore=()):
        for e in os.scandir(d):
            if not e.is_file():
                continue
            if Path(e.path).resolve().is_relative_to(git_dir):
                continue
            if match(e.name, IGNORE + list(extra_ignore)):
                continue
            if match(e.name, include):
                found.append(Path(e.path).relative_to(root).as_posix())

    take(root, MAIN_FILES + (CIF_PETS if track_cif_pets else []))
    for e in sorted(os.scandir(root), key=lambda x: x.name):
        if not e.is_dir() or not match(e.name, [SUBFOLDER]) or Path(e.path).resolve() == git_dir:
            continue
        sub = Path(e.path)
        take(sub, SUB_FILES)
        if (sub / LOGS_DIR).is_dir():
            take(sub / LOGS_DIR, LOGS_FILES, LOGS_IGNORE)
    return sorted(found)


# ------------------------------------------------------------------------------------------ parsers
def pts2_cell_lines(text: str) -> List[str]:
    """`cell` and `cellsu` lines of the primary cellItem (all items if none is primary)."""
    items, cur = [], None
    for line in text.splitlines():
        s = line.strip()
        w = s.split()
        if not w:
            continue
        if w[0] == "cellItem":
            cur = {"flags": w[1:], "name": "", "cell": None, "cellsu": None}
        elif w[0] == "endCellItem" and cur is not None:
            items.append(cur)
            cur = None
        elif cur is not None:
            if w[0] == "name":
                cur["name"] = s[4:].strip()
            elif w[0] in ("cell", "cellsu"):
                cur[w[0]] = s
    chosen = [i for i in items if "primary" in i["flags"]] or items
    out = []
    for i in chosen:
        if len(chosen) > 1:
            out.append(f"# {i['name']}")
        out += [i[k] for k in ("cell", "cellsu") if i[k]]
    return out


def logfi_upper(text: str) -> str:
    """Everything before the `Details:` section."""
    lines = text.splitlines()
    for k, line in enumerate(lines):
        if line.strip() == "Details:":
            lines = lines[:k]
            break
    while lines and (not lines[-1].strip() or set(lines[-1].strip()) == {"-"}):
        lines.pop()
    return "\n".join(l.rstrip() for l in lines)


def logfi_stats(text: str) -> dict:
    """Estimated Laue class and the `Statistics for Laue class ...` block."""
    m = re.search(r"Estimated Laue class:\s*(\S+)", text)
    res = {"estimated": m.group(1) if m else "?", "laue": "?", "block": [], "total": "", "columns": ""}
    lines = text.splitlines()
    for k, line in enumerate(lines):
        if line.strip().startswith("Statistics for Laue class"):
            res["laue"] = line.split("Statistics for Laue class", 1)[1].strip() or "?"
            block = [line.rstrip()]
            for l in lines[k + 1:]:
                if not l.strip() or l.strip() == "Details:":
                    break
                block.append(l.rstrip())
            res["block"] = block
            data = [l for l in block[1:] if l.strip() and set(l.strip()) != {"-"}]
            res["total"] = data[-1].strip() if len(data) > 1 else ""
            res["columns"] = data[0].strip() if data and not data[0].strip()[:1].isdigit() else ""
            break
    return res


def describe(paths: List[str], read: Callable[[str], str]) -> str:
    """Info block for a commit message, built from the given files."""
    out = []
    for p in paths:
        if match(p.rsplit("/", 1)[-1], CELL_FILES):
            cells = pts2_cell_lines(read(p))
            if cells:
                out += [f"[{p}]"] + cells
    for p in stats_paths(paths):
        st = logfi_stats(read(p))
        out += [f"[{p}]", f"Estimated Laue class: {st['estimated']} | statistics for: {st['laue']}"]
        if st["total"]:
            out += ([st["columns"]] if st["columns"] else []) + [st["total"]]
    return "\n".join(out)


def stats_paths(paths: List[str]) -> List[str]:
    return [p for p in paths if match(p.rsplit("/", 1)[-1], [STATS_FILE])]


# ------------------------------------------------------------------------------------------ git
def git_available() -> bool:
    return shutil.which("git") is not None


def _run(cmd: List[str], stdin: Optional[bytes] = None, check: bool = True) -> str:
    if not git_available():
        raise TrackerError("git is not installed (or not on PATH); the tracker needs it: https://git-scm.com")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0      # no console flash
    r = subprocess.run(cmd, input=stdin, capture_output=True, check=False, creationflags=flags)
    if check and r.returncode:
        words = [a for a in cmd[1:] if not a.startswith("-") and "=" not in a][:2]
        raise TrackerError(f"git {' '.join(words)} failed:\n{r.stderr.decode(errors='replace').strip()}")
    return r.stdout.decode("utf-8", errors="replace")


class Repo:
    """A git repository in `git_dir` whose work tree is the job folder `root`."""

    def __init__(self, root, git_dir=None):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise TrackerError(f"not a folder: {self.root}")
        self.git_dir = Path(git_dir).resolve() if git_dir else self.root / GIT_SUBDIR

    @property
    def exists(self) -> bool:
        return (self.git_dir / "HEAD").is_file()

    def git(self, *args: str, stdin: Optional[bytes] = None, check: bool = True) -> str:
        return _run(["git", "--literal-pathspecs", f"--git-dir={self.git_dir}", f"--work-tree={self.root}",
                     "-c", "core.autocrlf=false", "-c", "core.quotepath=off",
                     "-c", "user.name=folder-tracker", "-c", "user.email=tracker@localhost", *args], stdin, check)

    def init(self) -> None:
        if not self.exists:
            self.git_dir.parent.mkdir(parents=True, exist_ok=True)
            _run(["git", "init", "--quiet", "--bare", str(self.git_dir)])
            self.git("config", "core.bare", "false")
        if self.git_dir.is_relative_to(self.root):           # exclude the repository folder itself
            rel = self.git_dir.relative_to(self.root).as_posix()
            ex = self.git_dir / "info" / "exclude"
            ex.parent.mkdir(exist_ok=True)
            line = f"/{rel}/"
            old = ex.read_text(encoding="utf-8") if ex.exists() else ""
            if line not in old.splitlines():
                ex.write_text(old.rstrip("\n") + ("\n" if old else "") + line + "\n", encoding="utf-8")

    def sync_index(self, files: List[str]) -> None:
        """Make the index contain exactly `files` (adds, updates, removals)."""
        wanted = set(files)
        tracked = [f for f in self.git("ls-files", "-z").split("\0") if f]
        stale = [f for f in tracked if f not in wanted]
        if stale:
            self.git("rm", "--cached", "-q", "--pathspec-from-file=-", "--pathspec-file-nul",
                     stdin="\0".join(stale).encode())
        if files:
            self.git("add", "--pathspec-from-file=-", "--pathspec-file-nul", stdin="\0".join(files).encode())

    def staged_changes(self) -> str:
        return self.git("diff", "--cached", "--name-status", "-M").strip()

    def commits(self) -> List[str]:
        """Commit hashes, oldest first (snapshot 1 = first)."""
        if not self.exists or not self.git("rev-parse", "--verify", "-q", "HEAD", check=False).strip():
            return []
        return self.git("rev-list", "--reverse", "HEAD").split()

    def resolve(self, rev: str) -> str:
        commits = self.commits()
        if rev.isdigit() and len(rev) <= 4:
            n = int(rev)
            if not 1 <= n <= len(commits):
                raise TrackerError(f"snapshot {n} does not exist (1..{len(commits)})")
            return commits[n - 1]
        h = self.git("rev-parse", "--verify", "-q", f"{rev}^{{commit}}", check=False).strip()
        if not h:
            raise TrackerError(f"unknown revision: {rev}")
        return h

    def files_at(self, rev: str) -> List[str]:
        return [f for f in self.git("ls-tree", "-r", "-z", "--name-only", rev).split("\0") if f]

    def read_at(self, rev: str, path: str) -> str:
        return self.git("show", f"{rev}:{path}")

    def header(self, rev: str) -> Tuple[str, str]:
        date, subject = self.git("show", "-s", "--date=format:%Y-%m-%d %H:%M", "--format=%ad%x00%s",
                                 rev).strip().split("\0", 1)
        return date, subject


def read_work(root: Path) -> Callable[[str], str]:
    return lambda p: (root / p).read_text(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------------------------------ commands
@dataclass
class SnapshotResult:
    changes: str                        # git name-status lines ('' = nothing changed)
    info: str                           # cell lines and statistics written into the message
    files: int                          # number of tracked files
    committed: bool = False
    number: Optional[int] = None        # snapshot number (1 = first)
    subject: str = ""

    def text(self) -> str:
        if not self.changes:
            return f"No changes ({self.files} files tracked)."
        out = self.changes + (f"\n\n{self.info}" if self.info else "")
        if self.committed:
            out += f"\n\nCommitted snapshot {self.number}: {self.subject}"
        return out


def snapshot(repo: Repo, message: str = "", dry: bool = False, track_cif_pets: bool = False) -> SnapshotResult:
    """Commit all changes of the tracked files (dry: only report them; the repository is created if needed)."""
    repo.init()
    files = selected_files(repo.root, repo.git_dir, track_cif_pets)
    repo.sync_index(files)
    changes = repo.staged_changes()
    res = SnapshotResult(changes, describe(files, read_work(repo.root)), len(files))
    if not changes or dry:
        return res
    n = len(changes.splitlines())
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    head = f"Snapshot {now}: {n} change(s)" + (f" - {message}" if message else "")
    repo.git("commit", "-q", "-m", head, *(["-m", res.info] if res.info else []), "-m", changes)
    res.committed, res.number, res.subject = True, len(repo.commits()), head
    return res


@dataclass
class Snapshot:
    number: int
    hash: str
    date: str
    subject: str
    body: str                           # full commit message
    estimated: str = ""                 # estimated Laue class of the (first) logfi
    laue: str = ""                      # Laue class of its statistics block
    total: str = ""                     # total line of the statistics block
    columns: str = ""                   # its column header ('' in snapshots taken before it was stored)

    def values(self) -> Dict[str, Optional[float]]:
        return total_values(self.total, self.columns)


_EST = re.compile(r"Estimated Laue class:\s*(\S+)\s*\|\s*statistics for:\s*(\S+)")


def history(repo: Repo) -> List[Snapshot]:
    """All snapshots, oldest first, with the statistics summary parsed from the commit message."""
    out = []
    for n, h in enumerate(repo.commits(), 1):
        date, subject = repo.header(h)
        body = repo.git("show", "-s", "--format=%B", h).strip()
        snap = Snapshot(n, h, date, subject, body)
        lines = body.splitlines()
        for k, line in enumerate(lines):
            m = _EST.search(line)
            if m:
                snap.estimated, snap.laue = m.group(1), m.group(2)
                rest = [l.strip() for l in lines[k + 1:k + 3]]
                if rest and rest[0].startswith("d*-range"):
                    snap.columns, rest = rest[0], rest[1:]
                if rest and rest[0][:1].isdigit():
                    snap.total = rest[0]
                break
        out.append(snap)
    return out


def log_text(repo: Repo) -> str:
    """History, newest first (like `track.py --log`)."""
    snaps = history(repo)
    if not snaps:
        raise TrackerError("no snapshots yet")
    return "\n\n".join(f"=== #{s.number}  {s.hash[:8]}  {s.date}\n{s.body}" for s in reversed(snaps))


def show_log(repo: Repo, rev: str = "") -> str:
    """Upper part (before 'Details:') of the *.logfi file(s) of the working copy or of snapshot `rev`."""
    if rev:
        h = repo.resolve(rev)
        paths, read = repo.files_at(h), (lambda p: repo.read_at(h, p))
        date, subject = repo.header(h)
        where = f"snapshot {rev} ({h[:8]}, {date}): {subject}"
    else:
        paths, read = selected_files(repo.root, repo.git_dir), read_work(repo.root)
        where = "working copy"
    logs = stats_paths(paths)
    if not logs:
        raise TrackerError(f"no {STATS_FILE} file in {where}")
    return "\n\n".join(f"##### {p}  [{where}]\n\n{logfi_upper(read(p))}" for p in logs)


def stats_text(repo: Repo, rev: str) -> str:
    """The whole 'Statistics for Laue class' block of every *.logfi file of snapshot `rev` (number or hash)."""
    h = repo.resolve(rev)
    logs = stats_paths(repo.files_at(h))
    if not logs:
        return f"(no {STATS_FILE} file in this snapshot)"
    out = []
    for p in logs:
        st = logfi_stats(repo.read_at(h, p))
        out += [f"[{p}]", f"Estimated Laue class: {st['estimated']}",
                "\n".join(st["block"]) or "(no statistics block)", ""]
    return "\n".join(out).rstrip()


@dataclass
class CompareRow:
    label: str                          # '#3' or 'work'
    path: str
    estimated: str
    laue: str
    total: str


@dataclass
class Comparison:
    text: str
    rows: List[CompareRow] = field(default_factory=list)
    header: str = ""                    # column header of the statistics block


def compare(repo: Repo) -> Comparison:
    """The 'Statistics for Laue class' block of every snapshot (and of the working copy if its logfi differs)."""
    commits = repo.commits()
    if not commits:
        raise TrackerError("no snapshots yet")
    last: Dict[str, Tuple[int, List[str]]] = {}
    rows: List[CompareRow] = []
    blocks: List[List[str]] = []
    out: List[str] = []

    def show(label: str, paths: List[str], read: Callable[[str], str], n: Optional[int]):
        out.append(f"=== {label}")
        logs = stats_paths(paths)
        if not logs:
            out.append(f"  (no {STATS_FILE} file)\n")
        for p in logs:
            st = logfi_stats(read(p))
            if len(logs) > 1:
                out.append(f"[{p}]")
            prev = last.get(p)
            out.append(f"Estimated Laue class: {st['estimated']}")
            if prev and prev[1] == st["block"]:
                out.append(f"(statistics unchanged since #{prev[0]})")
            else:
                out.append("\n".join(st["block"]) or "(no statistics block)")
            out.append("")
            if n is not None:
                last[p] = (n, st["block"])
            rows.append(CompareRow(label.split()[0], p, st["estimated"], st["laue"], st["total"]))
            blocks.append(st["block"])

    for n, h in enumerate(commits, 1):
        date, subject = repo.header(h)
        show(f"#{n}  {h[:8]}  {date}  {subject}", repo.files_at(h), lambda p, h=h: repo.read_at(h, p), n)
    work = selected_files(repo.root, repo.git_dir)
    head_files = set(repo.files_at("HEAD"))
    reader = read_work(repo.root)
    if any(p not in head_files or reader(p).splitlines() != repo.read_at("HEAD", p).splitlines()
           for p in stats_paths(work)):
        show("work  (working copy, not committed)", work, reader, None)

    col = next((b[1] for b in blocks if len(b) > 1), "")
    multi = len({r.path for r in rows}) > 1
    out.append("=== Overview (total line of the statistics block)")
    out.append(f"{'snap':<6}{'est.':<7}{'stats':<7}{col.strip()}")
    for r in rows:
        tag = r.label + (f" {r.path.split('/')[0]}" if multi else "")
        out.append(f"{tag:<6}{r.estimated:<7}{r.laue:<7}{r.total}")
    return Comparison("\n".join(out), rows, col.strip())


# ------------------------------------------------------------------------------------------ watching
def pts_mtimes(root) -> Dict[str, float]:
    """Modification times of the *.pts2 files directly in the job folder."""
    root = Path(root)
    return {p.name: p.stat().st_mtime for p in root.iterdir() if p.is_file() and match(p.name, MAIN_FILES)}


class PtsWatcher:
    """Notices when a *.pts2 file of the folder was saved. `check()` returns the names of the files that changed
    since the last check that reported them, once they have been unchanged for `settle` seconds (PETS2 may still
    be writing)."""

    def __init__(self, root, settle: float = 5.0):
        self.root = Path(root)
        self.settle = settle
        self.seen = pts_mtimes(self.root)

    def check(self, now: Optional[float] = None) -> List[str]:
        now = time.time() if now is None else now
        current = pts_mtimes(self.root)
        changed = [n for n, t in current.items() if self.seen.get(n) != t and now - t >= self.settle]
        for n in changed:
            self.seen[n] = current[n]
        return sorted(changed)


def total_values(total: str, columns: str = "") -> Dict[str, Optional[float]]:
    """Numbers of the total line of a statistics block: Nobs, Nall, Nthr, completeness, redundancy, Rint(obs),
    Rint(all) and CC1/2 (None where the block has no such column).

    The Rint columns are the last two, or the two before CC1/2 when the block has a CC1/2 column. That is read
    from the column header if it is given (PETS2 glues some header names together, so only 'CC1/2' is looked
    for); without the header the usual layouts are recognised: 10 values (one I/sigma, no CC1/2) and 12 values
    (I/s(cnt), I/s(erm), CC1/2)."""
    tokens = total.split()
    out: Dict[str, Optional[float]] = {k: None for k in ("Nobs", "Nall", "Nthr", "completeness", "redundancy",
                                                          "Rint_obs", "Rint_all", "CC12")}
    try:
        for i, key in enumerate(("Nobs", "Nall", "Nthr", "completeness", "redundancy"), 2):
            out[key] = float(tokens[i])
    except (IndexError, ValueError):
        return out
    has_cc = "CC1/2" in columns if columns else {10: False, 12: True}.get(len(tokens))
    if has_cc is None or len(tokens) < 9 + has_cc:
        return out
    tail = tokens[-3:] if has_cc else tokens[-2:]
    try:
        out["Rint_obs"], out["Rint_all"] = float(tail[0]), float(tail[1])
        if has_cc:
            out["CC12"] = float(tail[2])
    except ValueError:
        pass
    return out


def note_of(subject: str) -> str:
    """The note of a snapshot subject 'Snapshot <date>: <n> change(s) - <note>'."""
    return subject.split(" - ", 1)[1] if " - " in subject else ""
