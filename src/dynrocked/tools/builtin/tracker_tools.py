"""`dynrocked pets track`: version the data reduction of a PETS2 job folder with git (port of _PETStools/track.py).
The GUI has its own tab for it (PETS2 ▸ Track data reduction), which can also watch the *.pts2 file."""
from __future__ import annotations

from pathlib import Path

from ...ops import tracker as tr
from .. import ToolError, ToolResult, param, params, tool


@params
class TrackParams:
    folder: Path = param(Path("."), label="Job folder", positional=True, help="folder with the *.pts2 file")
    message: str = param("", label="Note", short="m", help="note added to the snapshot")
    status: bool = param(False, label="Only show pending changes", help="show changes, commit nothing")
    log: bool = param(False, label="History", help="all snapshots with cell and statistics, newest first")
    compare: bool = param(False, label="Compare statistics", help="'Statistics for Laue class' block of every snapshot")
    show_log: bool = param(False, label="Show logfi", help="upper part of the *.logfi file (working copy or --rev)")
    rev: str = param("", label="Snapshot", help="with --show-log: snapshot number (1 = first) or git revision")
    git_dir: Path | None = param(None, label="Repository", help=f"default: <folder>/{tr.GIT_SUBDIR}")
    cif_pets: bool = param(False, label="Track *.cif_pets too", help="large files that change on every update")


@tool("track", params=TrackParams, group="pets", category="PETS", inputs=False, gui=False,
      title="Track data reduction")
def track(session, p: TrackParams) -> ToolResult:
    """Snapshot (git commit) of the *.pts2, cell list, cml and log files of a PETS2 job folder; or the history,
    a comparison of the statistics of all snapshots, the pending changes, or the upper part of the *.logfi file."""
    if sum((p.status, p.log, p.compare, p.show_log)) > 1:
        raise ToolError("choose one of --status, --log, --compare, --show-log")
    try:
        repo = tr.Repo(p.folder, p.git_dir)
        if p.show_log:
            return ToolResult(text=tr.show_log(repo, p.rev), data={"folder": str(repo.root)})
        if p.log or p.compare:
            if not repo.exists:
                raise tr.TrackerError("no snapshots yet")
            if p.log:
                snaps = tr.history(repo)
                return ToolResult(text=tr.log_text(repo), data={"snapshots": [
                    {"number": s.number, "hash": s.hash, "date": s.date, "subject": s.subject,
                     "estimated": s.estimated, "laue": s.laue, "total": s.total, "columns": s.columns,
                     **s.values()} for s in snaps]})
            cmp = tr.compare(repo)
            return ToolResult(text=cmp.text, data={"header": cmp.header, "rows": [r.__dict__ for r in cmp.rows]})
        res = tr.snapshot(repo, p.message, dry=p.status, track_cif_pets=p.cif_pets)
    except tr.TrackerError as exc:
        raise ToolError(str(exc)) from exc
    text = res.text() + (f"\nRepository: {repo.git_dir}" if res.committed else "")
    return ToolResult(text=text, data={"changes": res.changes.splitlines(), "committed": res.committed,
                                       "number": res.number, "files": res.files})
