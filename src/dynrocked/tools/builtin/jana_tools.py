"""JANA tools. They work on the loaded JANA job: every file they need is found from the job's name by changing
the extension (Job.m42, Job.m50, Job.m83, Job.cif ...). On the command line the job is given as FILE."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from ...io.jana import read_m42, read_m83
from ...io.m50 import read_m50
from ...io.pets import read_cif_pets
from ...io.ref import read_ref
from ...ops import absstructure
from ...ops.cifupdate import DEFAULT_REMOVE, PRESETS, update_cif
from ...ops.frame_check import check_frames, frame_label, report
from ...ops.jana_jobs import (assign_thickness_batches, create_job_from_pets, new_job_folder, set_frame_flags,
                              set_thickness_batches, write_with_backup)
from ...ops.merged_stats import m83_table, merged_r_factors, shell_statistics
from .. import (Preview, ToolError, ToolResult, job_base, job_blocks, job_dataset, job_file, param, params, tool,
                try_job)

log = logging.getLogger("dynrocked")
NOTHING_WRITTEN = "Nothing was written. Run again with --apply (GUI: Apply) to write the m42."


# ------------------------------------------------------------------------------------------ frame check
@params
class FrameCheckParams:
    block: int | None = param(None, label="Job", kind="block", help="all blocks of this block's job are checked")
    metric: Literal["Rall", "wRall", "Robs"] = param("Rall", label="R factor")
    k: float = param(3.0, label="Outlier limit", unit="x MAD", min=0.5, max=20,
                     help="outlier: R above median + k x 1.4826 x MAD of the active frames of the block")
    min_obs: int = param(1, label="Minimum Nobs", min=0, max=1000,
                         help="frames with fewer observed reflections are suggested (1: frames with Nobs = 0)")
    also: list[str] = param([], label="Also deactivate", help="frames to add by hand: 12 15, or block:frame like 2:12")
    keep: list[str] = param([], label="Keep active", help="suggested frames to keep: 12 15, or 2:12")
    apply: bool = param(False, label="Write m42", kind="apply",
                        help="switch the suggested frames off in the job's m42 (the old file is kept as .m42.bak)")


def _frame_check(session, p: FrameCheckParams):
    ds = job_dataset(session, p.block)
    blocks = job_blocks(session, ds)
    try:
        return ds, blocks, check_frames(blocks, p.metric, p.k, p.min_obs, p.also, p.keep)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


def _frame_check_preview(session, p: FrameCheckParams) -> Preview:
    ds, _, check = _frame_check(session, p)
    from ...plotting.misc import frame_check_figure
    n = len(check.suggested)
    m42 = job_base(ds).with_suffix(".m42").name
    return Preview(report(check), lambda fig, theme: frame_check_figure(check, theme=theme, figure=fig),
                   can_apply=n > 0, confirm=f"Deactivate {n} frame{'s' if n != 1 else ''} in {m42}?\n"
                                            f"The current file is kept as {m42}.bak.")


@tool("frame-check", params=FrameCheckParams, group="jana", formats=("jana",), category="JANA jobs", title="Check frames",
      preview=_frame_check_preview)
def frame_check(session, p: FrameCheckParams) -> ToolResult:
    """R factor of every frame; suggest frames without observed reflections and outliers for deactivation."""
    ds, blocks, check = _frame_check(session, p)
    text = report(check)
    suggested = check.suggested
    data = {"suggested": suggested[["block", "zone_id", "reason"]].to_dict("records"),
            "limits": {str(b): v for b, v in check.limits.items()}}
    if not p.apply or suggested.empty:
        return ToolResult(text=text + ("\n" + NOTHING_WRITTEN if not suggested.empty else ""), data=data)

    m42_path = job_file(ds, ".m42")
    parsed = read_m42(m42_path)
    nzones = parsed["config"]["nzones"]
    flags = np.zeros(sum(nzones), dtype=bool)
    for d in blocks:
        b = d.meta.source_block_id or 1
        offset = sum(nzones[:b - 1])
        position = {int(z): i for i, z in enumerate(d.frames["zone_id"])}
        for zid in suggested.loc[suggested["block"] == b, "zone_id"]:
            flags[offset + position[int(zid)]] = True
    try:
        backup = write_with_backup(m42_path, set_frame_flags(m42_path.read_text(), flags))
    except ValueError as exc:
        raise ToolError(f"{m42_path.name}: {exc}") from exc
    for d in blocks:                                    # show the new flags without reloading the job
        b = d.meta.source_block_id or 1
        off = set(suggested.loc[suggested["block"] == b, "zone_id"].astype(int))
        if off and d.block_id in session.datasets:
            new = d.copy()
            new.frames.loc[new.frames["zone_id"].isin(off), "in_refinement"] = 0
            session.replace(d.block_id, new)
    data["written"] = str(m42_path)
    return ToolResult(text=f"{text}\n{int(flags.sum())} frames deactivated in {m42_path.name} (backup {backup.name})",
                      data=data, blocks=[d.block_id for d in blocks])


# ------------------------------------------------------------------------------------------ thickness batches
@params
class ThicknessParams:
    block: int | None = param(None, label="Job", kind="block")
    batches: int | None = param(None, label="Number of batches", short="n", min=1,
                                help="number of refined thickness parameters N")
    fraction: float = param(0.1, label="Fraction of frames", min=0.001, max=1,
                            help="used if no number is given: N = ceil(frames x fraction)")
    apply: bool = param(False, label="Write m42", kind="apply",
                        help="write the batches into the job's m42 (the old file is kept as .m42.bak)")


def _thickness(session, p: ThicknessParams):
    ds = job_dataset(session, p.block)
    m42 = job_file(ds, ".m42")
    parsed = read_m42(m42)
    if len(parsed["config"]["nzones"]) != 1:
        raise ToolError("thickness batches: only single-block refinements are supported")
    alpha = parsed["frames"]["alpha"]
    n = p.batches or int(np.ceil(len(alpha) * p.fraction))
    try:
        return ds, m42, assign_thickness_batches(alpha, n)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


def _batches_table(batches) -> str:
    table = batches.table.rename(columns={"alpha_low": "alpha from", "alpha_high": "alpha to"}).round(2)
    return f"{len(batches.batch_id)} frames in {len(table)} thickness batches\n{table.to_string(index=False)}"


def _thickness_preview(session, p: ThicknessParams) -> Preview:
    ds, m42, batches = _thickness(session, p)
    from ...plotting.misc import thickness_batches_figure
    label = frame_label(ds.meta.geometry)
    return Preview(_batches_table(batches),
                   lambda fig, theme: thickness_batches_figure(batches, theme=theme, figure=fig, xlabel=label),
                   can_apply=True, confirm=f"Write {len(batches.table)} thickness batches into {m42.name}?\n"
                                           f"The current file is kept as {m42.name}.bak.")


@tool("thickness-batches", params=ThicknessParams, group="jana", formats=("jana",), category="JANA jobs", title="Thickness batches",
      preview=_thickness_preview)
def thickness_batches(session, p: ThicknessParams) -> ToolResult:
    """Assign the frames of the job to N thickness batches (path length 1/cos(alpha)) and write them into the m42."""
    _, m42, batches = _thickness(session, p)
    text = _batches_table(batches)
    data = {"batches": len(batches.table), "batch_id": batches.batch_id.tolist()}
    if not p.apply:
        return ToolResult(text=text + "\n" + NOTHING_WRITTEN, data=data)
    try:
        backup = write_with_backup(m42, set_thickness_batches(m42.read_text(), batches.batch_id))
    except ValueError as exc:
        raise ToolError(f"{m42.name}: {exc}") from exc
    data["written"] = str(m42)
    return ToolResult(text=f"{text}\nWritten to {m42.name} (backup {backup.name})", data=data)


# ------------------------------------------------------------------------------------------ from-pets
@params
class FromPetsParams:
    block: int | None = param(None, label="Template job", kind="block", help="the loaded job is the template")
    cif_pets: Path = param(label="New dyn.cif_pets", short="c", help="cif_pets file written by PETS2")
    geometry: bool = param(True, label="m42: new geometry",
                           help="replace orientation matrix and frame angles; scales, thicknesses and all settings "
                                "are kept (off: m42 copied)")
    cell: bool = param(True, label="m50: new cell", help="replace cell parameters and their s.u.s (off: m50 copied)")


@tool("from-pets", params=FromPetsParams, group="jana", formats=("jana",), category="JANA jobs", title="New JANA job from cif_pets")
def from_pets(session, p: FromPetsParams) -> ToolResult:
    """New job with the data of a dyn.cif_pets file, made from the loaded job (in a subfolder next to the cif_pets)."""
    template = job_dataset(session, p.block)
    if not p.cif_pets.is_file():
        raise ToolError(f"cif_pets file not found: {p.cif_pets}")
    base = job_base(template)
    try:
        pets = read_cif_pets(p.cif_pets)
        out_base = new_job_folder(p.cif_pets, base.name) / base.name
        files = create_job_from_pets(pets, base, out_base, p.cif_pets.name, p.geometry, p.cell)
    except (ValueError, OSError) as exc:
        raise ToolError(str(exc)) from exc
    notes = []
    if p.geometry and template.frames is not None and len(template.frames) != len(pets.frames):
        notes.append(f"the template has {len(template.frames)} frames, the cif_pets {len(pets.frames)}: "
                     "frames without a template frame got default scale and thickness")
    return ToolResult(
        text=f"New job {out_base}: {', '.join(f.name for f in files)}\n"
             f"m40 copied; m42 {'new geometry' if p.geometry else 'copied'}; m50 {'new cell' if p.cell else 'copied'}; "
             "m90 written from the cif_pets (systematic absences are not removed); m95 header only "
             "('create refinement reflection file' will not work)." + "".join(f"\nNote: {n}" for n in notes),
        data={"job": str(out_base), "files": [str(f) for f in files]})


# ------------------------------------------------------------------------------------------ update-cif
@params
class UpdateCifParams:
    block: int | None = param(None, label="Job", kind="block")
    output: Path | None = param(None, label="Updated CIF", kind="file_out", short="o",
                                help="default: <job>_updated.cif")
    preset: Literal["none", "generic-ed", "eldico-ed1"] = param(
        "none", label="Instrument preset", help="fills the diffraction fields that JANA leaves as '?'")


def _update_cif_prefill(session, block):
    ds = try_job(session, block)
    return {"output": job_base(ds).with_name(job_base(ds).name + "_updated.cif")} if ds else {}


@tool("update-cif", params=UpdateCifParams, group="jana", formats=("jana",), category="JANA jobs",
      title="Update JANA CIF after dynamical refinement", prefill=_update_cif_prefill)
def update_cif_tool(session, p: UpdateCifParams) -> ToolResult:
    """Add dynamical-refinement details, per-block and merged R factors and instrument fields to <job>.cif."""
    ds = job_dataset(session, p.block)
    base = job_base(ds)
    cif = base.with_suffix(".cif")
    if not cif.is_file():
        raise ToolError(f"{cif.name} not found. Create it in JANA ('CIF make' after the refinement) and then run "
                        "this tool again.")
    files = {ext: job_file(ds, "." + ext) for ext in ("m42", "m50", "m83")}
    try:
        result = update_cif(cif.read_text(errors="replace"), read_m83(files["m83"]), read_m42(files["m42"]),
                            read_m50(files["m50"]), dict(PRESETS.get(p.preset, {})), DEFAULT_REMOVE)
    except (ValueError, KeyError, OSError) as exc:
        raise ToolError(f"{type(exc).__name__}: {exc}") from exc
    out = p.output or base.with_name(base.name + "_updated.cif")
    out.write_text(result.text)
    return ToolResult(text=f"CIF file written: {out}\n" + "\n".join(result.log),
                      data={"output": str(out), "voltage": result.voltage, "notes": result.log})


# ------------------------------------------------------------------------------------------ abs-structure
@params
class AbsParams:
    block: int | None = param(None, label="Job", kind="block", help="refinement 1 is the job's m83")
    second: Path | None = param(None, label="m83 of refinement 2", help="default: <job>_INV.m83")
    weighted: bool = param(False, label="Weighted variant", help="uses sigma(Io); work in progress, use with care")


def _inv(ds):
    return job_base(ds).with_name(job_base(ds).name + "_INV.m83")


def _abs_direct(session, block) -> bool:
    ds = try_job(session, block)
    return bool(ds) and _inv(ds).is_file() and job_base(ds).with_suffix(".m83").is_file()


@tool("abs-structure", params=AbsParams, group="jana", formats=("jana",), category="JANA statistics", title="Absolute structure (Z score)",
      direct=_abs_direct)
def abs_structure(session, p: AbsParams) -> ToolResult:
    """Z score and probability that the job (not <job>_INV) has the correct enantiomorph (Klar et al., Nat. Chem. 2023)."""
    ds = job_dataset(session, p.block)
    first = job_file(ds, ".m83")
    second = p.second or _inv(ds)
    if not second.is_file():
        raise ToolError(f"{second.name} not found: refine the inverted structure as <job>_INV or choose its m83")
    try:
        results = absstructure.compare(read_m83(first), read_m83(second), p.weighted)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    lines = [f"#1 {first.name}   #2 {second.name}",
             "Block       N       k     N-k       z    p(#1)   Rall(#1)  Rall(#2)"]
    for r in results:
        label = f"{r.block:5d}" if isinstance(r.block, int) else f"{r.block:>5}"
        lines.append(f"{label}{r.n:8d}{r.k:8d}{r.n - r.k:8d}{r.z:7.1f}σ{r.p * 100:8.1f}% {r.r_all_1:10.4f}{r.r_all_2:10.4f}")
    lines.append("Hint: JANA2020 can now calculate this Z score itself.")
    return ToolResult(text="\n".join(lines),
                      data={"results": [{"block": r.block, "N": r.n, "k": r.k, "z": r.z, "p": r.p,
                                         "Rall1": r.r_all_1, "Rall2": r.r_all_2} for r in results]})


# ------------------------------------------------------------------------------------------ merged-r / shell-stats
def _m50_m83(session, block):
    ds = job_dataset(session, block)
    m50, m83 = job_file(ds, ".m50"), job_file(ds, ".m83")
    try:
        return read_m50(m50), read_m83(m83)
    except (ValueError, OSError) as exc:
        raise ToolError(str(exc)) from exc


@params
class MergedParams:
    block: int | None = param(None, label="Job", kind="block", help="uses the job's m50 and m83")
    instability: float = param(0.01, label="Instability factor", min=0, help="for the weights of the merged data")
    unit_weight: bool = param(False, label="Unit weights")
    friedel: bool = param(False, label="Merge Friedel pairs", help="treat h and -h as equivalent")


@tool("merged-r", params=MergedParams, group="jana", formats=("jana",), category="JANA statistics", title="Merged R factors")
def merged_r(session, p: MergedParams) -> ToolResult:
    """R factors before and after merging symmetry-equivalent reflections (MRobs, MRall, MwRall); needs m50 and m83."""
    m50, m83 = _m50_m83(session, p.block)
    s = merged_r_factors(m83, m50, p.instability, p.unit_weight, p.friedel)
    lines = [f"Number of duplicates: {s.n_duplicates}", f"All reflections without duplicates: {s.n_unique_p1}",
             f"'P1':   {s.p1.n_obs} / {s.p1.n_all}  observed/all reflections.",
             f"Merge:  {s.merged.n_obs} / {s.merged.n_all}  observed/all reflections ({m50.space_group}).",
             f"MRobs  {100 * s.mrobs:6.2f}  Robs  {100 * s.p1.robs:6.2f}",
             f"MRall  {100 * s.mrall:6.2f}  Rall  {100 * s.p1.rall:6.2f}",
             f"MwRall {100 * s.mwrall:6.2f}  wRall {100 * s.p1.wrall:6.2f}"]
    if len(s.blocks) > 1:
        lines.append("Block   Nobs   Nall    Robs    Rall   wRall")
        lines += [f"{b:5d}{r.n_obs:7d}{r.n_all:7d}{100 * r.robs:8.2f}{100 * r.rall:8.2f}{100 * r.wrall:8.2f}"
                  for b, r in s.blocks.items()]
    return ToolResult(text="\n".join(lines),
                      data={"duplicates": s.n_duplicates, "unique_p1": s.n_unique_p1, "MRobs": s.mrobs,
                            "MRall": s.mrall, "MwRall": s.mwrall, "Robs": s.p1.robs, "Rall": s.p1.rall,
                            "wRall": s.p1.wrall, "Nobs": s.p1.n_obs, "Nall": s.p1.n_all,
                            "Nobs_merged": s.merged.n_obs, "Nall_merged": s.merged.n_all})


@params
class ShellParams:
    block: int | None = param(None, label="Job", kind="block", help="uses the job's m50 and m83")
    shells: int = param(10, label="Shells", short="n", min=1, max=100, help="resolution shells of equal width in d*")
    resolution: float | None = param(None, label="Resolution limit", unit="A", min=0.05,
                                     help="outer limit (default: highest resolution in the data)")
    friedel: bool = param(False, label="Merge Friedel pairs")
    spacing: Literal["width", "volume"] = param("width", label="Shells of equal",
                                                help="width in d*, or volume of reciprocal space (as PETS2)")
    output: Path | None = param(None, label="CSV file", kind="file_out", short="o")


@tool("shell-stats", params=ShellParams, group="jana", formats=("jana",), category="JANA statistics",
      title="Statistics by resolution shell")
def shell_stats(session, p: ShellParams) -> ToolResult:
    """Completeness, redundancy, <I/sigma> and Rmerge in resolution shells (symmetry and absences from the m50)."""
    m50, m83 = _m50_m83(session, p.block)
    try:
        table = shell_statistics(m83_table(m83), m50, p.shells, p.resolution, p.friedel, p.spacing)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    show = table.drop(columns=["dstar_low", "dstar_high"])
    show["completeness"] = (100 * show["completeness"]).round(1)
    show["rmerge"] = (100 * show["rmerge"]).round(1)
    text = (f"{m50.space_group}, cell {' '.join(f'{c:g}' for c in m50.cell)}; unique = point-group unique, "
            "possible = all non-absent unique reflections up to the limit\n"
            + show.rename(columns={"completeness": "compl.%", "rmerge": "Rmerge%", "mean_i_over_sigma": "<I/s>"})
            .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    if p.output:
        table.to_csv(p.output, index=False)
    return ToolResult(text=text, data={"shells": table.to_dict("records")})


# ------------------------------------------------------------------------------------------ ref-summary
@params
class RefSummaryParams:
    paths: list[Path] = param([], label="Folders or .ref files", positional=True,
                              help="default: the folder of the loaded job (command line: the current folder)")
    recursive: bool = param(False, label="Include subfolders")
    write_csv: bool = param(True, label="Write CSV", help="write the table as R-factors.csv")
    output: Path | None = param(None, label="CSV file", kind="file_out", short="o",
                                help="default: R-factors.csv in the (first) folder")


def _default_folder(session) -> Path:
    ds = try_job(session, None)
    return job_base(ds).parent if ds else Path.cwd()


def _ref_prefill(session, block):
    ds = try_job(session, block)
    if not ds:
        return {}
    folder = job_base(ds).parent
    return {"paths": [folder], "output": folder / "R-factors.csv"}


@tool("ref-summary", params=RefSummaryParams, group="jana", formats=("jana",), category="JANA statistics", inputs=False,
      title="R factors of refinements", prefill=_ref_prefill)
def ref_summary(session, p: RefSummaryParams) -> ToolResult:
    """List parameters, reflections, GOF and R factors of JANA .ref files (e.g. to compare refinement steps)."""
    paths = list(p.paths) or [_default_folder(session)]
    files = []
    for path in paths:
        if path.is_dir():
            files += sorted(path.glob("**/*.ref" if p.recursive else "*.ref"))
        elif path.is_file():
            files.append(path)
        else:
            raise ToolError(f"not found: {path}")
    if not files:
        raise ToolError(f"no .ref files found in {', '.join(str(x) for x in paths)}")
    rows, incomplete = [], []
    for f in files:
        s = read_ref(f)
        if not s.complete:
            incomplete.append(f)
        rows.append({"file": f.stem[-40:], "folder": str(f.parent), "parameters": s.n_parameters, "Nobs": s.n_obs,
                     "Nall": s.n_all, "GOFobs": s.gof_obs, "GOFall": s.gof_all, "Robs": s.r_obs, "Rall": s.r_all,
                     "wRall": s.wr_all})
        for b in s.blocks:
            rows.append({"file": "  " + b.label[-38:], "folder": str(f.parent), "Nobs": b.n_obs, "Nall": b.n_all,
                         "Robs": b.r_obs, "Rall": b.r_all, "wRall": b.wr_all})
    df = pd.DataFrame(rows)
    text = []
    for folder, group in df.groupby("folder", sort=False):
        text.append(f"> > {folder} < <")
        text.append(group.drop(columns="folder").to_string(index=False, na_rep="", float_format=lambda v: f"{v:.2f}"))
        text.append("")
    if incomplete:
        text.append("Incomplete refinement output: " + ", ".join(f.name for f in incomplete))
    data = {"files": len(files), "rows": df.drop(columns="folder").to_dict("records")}
    if p.write_csv:
        first = paths[0] if paths[0].is_dir() else paths[0].parent
        out = p.output or first / "R-factors.csv"
        try:
            df.to_csv(out, index=False)
        except OSError as exc:
            raise ToolError(f"could not write {out}: {exc}") from exc
        text.append(f"Written: {out}")
        data["output"] = str(out)
    return ToolResult(text="\n".join(text), data=data)
