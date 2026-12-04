"""Rocking-curve simulator (successor of M42_RockingCurve_simulator.py).

  rocking simulate JOB -f FRAME          write a JANA job that calculates the rocking curves of one frame
  (run that job in Jana2006: refinement, the m50 sets 0 cycles; it writes <job>_RCbBfF_NNN.allint)
  rocking simulate JOB -f FRAME --load   read the .allint files as a block (Icalc only)

The profiles of that block are plotted with Plot > reflection profile, or in Plot > Rocking curves of a JANA job.
"""
from pathlib import Path

from ...io.rocking import JANA_NOTE, RockingJob, prepare_rocking_job, simulated_job_path
from ...ops.pipeline import prepare as prepare_block
from ...ops.rocking import rocking_dataset
from .. import ToolError, ToolResult, job_base, param, params, tool, try_job


@params
class SimulatorParams:
    job: Path = param(label="JANA job (m42)", positional=True,
                      help="any file of the job, e.g. Job.m42 (or the job the simulator wrote)")
    frame: int = param(label="Frame", short="f", min=1, help="frame (zone id) whose rocking curves are calculated")
    block: int = param(1, label="Refinement block", short="b", min=1, help="refinement block of the JANA job")
    steps: int | None = param(None, label="Points", short="n", min=2,
                              help="rocking-curve points (default: intsteps of the block)")
    wavelength: float | None = param(None, label="Wavelength", unit="A", min=0.001, max=5,
                                     help="reading only: needed when m90/m95 do not contain it")
    load: bool = param(False, label="Read .allint files as block", kind="action",
                       help="read the .allint files Jana2006 wrote for the simulated job and add them as a block")


def _prefill(session, block):
    ds = try_job(session, block)
    return {"job": job_base(ds).with_suffix(".m42"), "block": ds.meta.source_block_id or 1} if ds else {}


@tool("simulate", params=SimulatorParams, group="rocking", category="Rocking curves", inputs=False,
      title="Rocking-curve simulator", formats=("jana",), prefill=_prefill, run_label="Write JANA job",
      summary="Writes a copy of the JANA job that calculates the rocking curves of one frame (needs Jana2006: "
              "Jana2020 no longer writes the .allint files), and reads the results as a block.")
def simulate(session, p: SimulatorParams) -> ToolResult:
    """Copy a JANA job so that it calculates the rocking curves of one frame; or read the results as a block."""
    return _load(session, p) if p.load else _write(p)


def _write(p: SimulatorParams) -> ToolResult:
    try:
        job = prepare_rocking_job(p.job, p.block, p.frame, p.steps)
    except (FileNotFoundError, ValueError) as exc:
        raise ToolError(str(exc)) from exc
    name = Path(job.job).name
    again = f"dynrocked rocking simulate {Path(p.job).name} -f {p.frame}" + ("" if p.block == 1 else f" -b {p.block}")
    text = (f"Job {name} written ({job.steps} sub-frames of block {job.block}, frame {job.frame}, {job.geometry}; "
            f"the m50 sets 0 refinement cycles).\n"
            f"IMPORTANT: {JANA_NOTE}\n"
            f"Jana2006 writes {job.allint_file(1).name} ... {job.allint_file(job.steps).name}; then read them with "
            f"'Read .allint files as block' ({again} --load).\n"
            f"Files: {', '.join(Path(f).name for f in job.files)}")
    return ToolResult(text=text, data={"job": job.job, "steps": job.steps, "files": job.files,
                                       "allint": [job.allint_file(1).name, job.allint_file(job.steps).name]})


def _load(session, p: SimulatorParams) -> ToolResult:
    path = simulated_job_path(p.job, p.block, p.frame)
    try:
        job = RockingJob.load(path)
        ds = rocking_dataset(job, p.wavelength)
    except (FileNotFoundError, ValueError) as exc:
        raise ToolError(str(exc)) from exc
    bid = session.add(prepare_block(ds))
    per_hkl = ds.reflections.drop_duplicates(["h", "k", "l"])
    usable = int(per_hkl["use"].sum())
    return ToolResult(
        text=f"Block {bid}: {len(per_hkl)} rocking curves of block {job.block}, frame {job.frame} ({job.steps} points, "
             f"Icalc only); {usable} fulfil RSg <= {job.rsg_max:g} and DSg >= {job.dsg_min:g} on the original "
             f"frame. Plot them with 'Plot reflection profile'.",
        data={"block": bid, "reflections": len(per_hkl), "usable": usable, "points": job.steps},
        blocks=[bid])
