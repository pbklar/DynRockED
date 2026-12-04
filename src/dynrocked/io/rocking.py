"""Files of the rocking-curve simulator (successor of M42_RockingCurve_simulator.py).

Idea: JANA's dynamical refinement is asked to calculate the intensities of all reflections of ONE frame
at `steps` orientations spread over the rotation (or precession) range of that frame. For this a copy of the
job is written whose m42 holds these sub-frames and whose m50 sets 'cycles 0'. Jana2006 runs it and, because of
`saveallint`, writes one `<new job>_NNN.allint` file per sub-frame (1TET-0.m42 -> 1TET-0_RCb1f10.m42 ->
1TET-0_RCb1f10_001.allint ... _100.allint), which `read_allint` reads. Jana2020 no longer writes these files:
the simulated job has to be run in Jana2006.

The new m42 is made from the ORIGINAL m42: the header lines and the per-frame lines are copied and only the
values that matter are changed (nzones/intsteps, the Sg/RSg/DSg limits, alpha/beta/phi of the frames,
`saveallint` in the commands). Keywords this code does not know are therefore kept, so newer m42 versions
(usestdver, thickmodel, mosaicity ...) do not break it. The old script wrote the whole header from scratch.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .jana import find_wavelength, job_files, read_m42
from .jana_format import jana9

log = logging.getLogger("dynrocked")

# limits written to the header: every reflection that is in Bragg condition on the original frame is
# calculated at every sub-frame (RSg < 1.001, DSg > -0.0001), as in the old script
HEADER_LIMITS = {"sgmax": 0.01, "sgmaxr": 0.1, "csgmaxr": 1.001, "dsgmin": -0.0001}
JOB_SUFFIXES = (".m40", ".m50", ".m90", ".m95")        # copied next to the new m42
REQUIRED = (".m40", ".m50")
SIDECAR = ".rc.json"
JANA_NOTE = ("Run it in Jana2006 (refinement; the m50 sets 0 cycles): Jana2020 no longer writes the .allint files "
             "this tool needs.")


@dataclass
class RockingJob:
    """Everything needed to evaluate the .allint files later (saved next to the new job as JSON)."""
    source: str                     # original m42
    job: str                        # new m42
    block: int
    frame: int
    steps: int
    geometry: str                   # 'continuous' | 'precession'
    wavelength: Optional[float]
    om: List[List[float]]
    alpha: float
    beta: float
    phi: float
    ed_phi: float
    ed_theta: float
    rsg_max: float
    dsg_min: float
    files: List[str] = field(default_factory=list)

    def allint_file(self, step: int) -> Path:
        job = Path(self.job)
        return job.parent / f"{job.stem}_{step:03d}.allint"

    def save(self) -> Path:
        path = sidecar_path(self.job)
        path.write_text(json.dumps(asdict(self), indent=1))
        return path

    @classmethod
    def load(cls, job) -> "RockingJob":
        path = sidecar_path(job)
        if not path.is_file():
            raise FileNotFoundError(f"{path.name} not found: write the job with the rocking-curve simulator "
                                    f"(dynrocked rocking simulate) first")
        return cls(**json.loads(path.read_text()))


def sidecar_path(job) -> Path:
    job = Path(job)
    return job.with_name(job.stem + SIDECAR)


# ------------------------------------------------------------------------------------ m42 parts
def _split_m42(lines: List[str]) -> Tuple[List[str], List[str], List[List[str]]]:
    """(header up to and including 'end', preamble between header and first frame, frames as 4-line lists)."""
    end = next((i for i, ln in enumerate(lines) if ln.strip() == "end"), None)
    first = next((i for i, ln in enumerate(lines) if ln.startswith("# Zone")), None)
    if end is None or first is None:
        raise ValueError("not an m42 file with frames (no 'end' line or no '# Zone' lines)")
    frames = []
    i = first
    while i < len(lines) and lines[i].startswith("# Zone"):
        frames.append(lines[i:i + 4])
        i += 4
    return lines[:end + 1], lines[end + 1:first], frames


def _set_option(line: str, key: str, value) -> str:
    tokens = line.split()
    text = f"{value:g}" if isinstance(value, float) else str(value)
    if key in tokens and tokens.index(key) + 1 < len(tokens):
        tokens[tokens.index(key) + 1] = text
    else:
        tokens += [key, text]
    return " ".join(tokens)


def _block_header(header: List[str], block: int, nblocks: int) -> List[str]:
    """Header lines for one refinement block: global lines + the lines of that block."""
    starts = [i for i, ln in enumerate(header) if ln.startswith("threads")]
    if nblocks == 1 or len(starts) != nblocks:
        return list(header)
    first = starts[0]
    stop = starts[block] if block < nblocks else len(header) - 1
    return header[:first] + header[starts[block - 1]:stop] + header[-1:]


def _edit_header(header: List[str], steps: int) -> List[str]:
    out = []
    for line in header:
        if line.startswith("commands"):
            if "saveallint" not in line.split():
                line = line.rstrip() + " saveallint"
        elif line.startswith("calcdyn"):
            line = _set_option(line, "calcdyn", 1)
        elif line.startswith("nzones"):
            line = _set_option(_set_option(line, "nzones", steps), "intsteps", 1)
        elif line.startswith("omega"):
            for key, value in HEADER_LIMITS.items():
                line = _set_option(line, key, value)
        out.append(line)
    return out


def _subframe_lines(frame: List[str], alpha: float, beta: float, number: int) -> List[str]:
    """Frame lines of the original frame with new alpha/beta, phi = 0 and the frame switched on."""
    first = frame[1]
    new_first = first[:27] + jana9(alpha) + jana9(beta) + jana9(0) + first[54:60] + "T" + first[61:]
    return [f"# Zone {number}", new_first, frame[2], frame[3]]


def rocking_angles(alpha: float, beta: float, phi: float, steps: int, geometry: str):
    """(alphas, betas) of the sub-frames. Continuous rotation: alpha +- phi. Precession: a circle of radius phi."""
    if geometry == "continuous":
        return np.linspace(alpha - phi, alpha + phi, steps), np.full(steps, beta)
    phase = np.linspace(0, 2 * np.pi, steps + 1)[:-1]            # the last point equals the first
    return alpha + np.cos(phase) * phi, beta + np.sin(phase) * phi


def prepare_rocking_job(m42_path, block: int = 1, frame: int = 1, steps: Optional[int] = None,
                        tag: str = "RC") -> RockingJob:
    """Write the copy of the JANA job (m40, m42, m50 with 0 cycles, m90, m95) for one frame."""
    m42_path = Path(m42_path).with_suffix(".m42")
    if not m42_path.is_file():
        raise FileNotFoundError(f"{m42_path} not found")
    files = job_files(m42_path)
    missing = [ext for ext in REQUIRED if ext[1:] not in files]
    if missing:
        raise FileNotFoundError(f"JANA job files missing next to {m42_path.name}: {', '.join(missing)}")

    parsed = read_m42(m42_path)
    cfg, fr = parsed["config"], parsed["frames"]
    nblocks = len(cfg["nzones"])
    if not 1 <= block <= nblocks:
        raise ValueError(f"block {block} does not exist (the file has {nblocks} block(s))")
    first_frame = sum(cfg["nzones"][:block - 1])
    nframes = cfg["nzones"][block - 1]
    if not 1 <= frame <= nframes:
        raise ValueError(f"frame {frame} does not exist (block {block} has {nframes} frames)")
    index = first_frame + frame - 1
    steps = int(steps) if steps else int(cfg["intsteps"][block - 1])
    if steps < 2:
        raise ValueError("at least 2 rocking-curve points are needed")

    lines = m42_path.read_text().splitlines()
    header, preamble, frames = _split_m42(lines)
    if len(frames) != len(fr["zone_id"]):
        raise ValueError("frame lines of the m42 file could not be matched")
    geometry = "continuous" if cfg["iedt"][block - 1] else "precession"
    alpha, beta, phi = fr["alpha"][index], fr["beta"][index], fr["phi"][index]
    alphas, betas = rocking_angles(alpha, beta, phi, steps, geometry)
    if nblocks > 1:
        log.warning("multi-block job: only block %d is written; check m40, m50, m90 and m95 for that block", block)

    new_header = _edit_header(_block_header(header, block, nblocks), steps)
    if nblocks > 1 and preamble and len(preamble) % nblocks == 0:
        n = len(preamble) // nblocks
        preamble = preamble[(block - 1) * n:block * n]
    body = []
    for i, (a, b) in enumerate(zip(alphas, betas), start=1):
        body += _subframe_lines(frames[index], a, b, i)

    stem = m42_path.stem
    new_stem = f"{stem}_{tag}b{block}f{frame}"
    new_m42 = m42_path.with_name(new_stem + ".m42")
    new_m42.write_text("\n".join(new_header + preamble + body) + "\n")
    written = [new_m42]
    for ext in JOB_SUFFIXES:
        src = m42_path.with_suffix(ext)
        dst = m42_path.with_name(new_stem + ext)
        if not src.is_file():
            log.warning("%s not found: JANA needs it in the new job", src.name)
            continue
        if ext == ".m50":
            dst.write_text(set_refinement_cycles(src.read_text(), 0))
        else:
            shutil.copyfile(src, dst)
        written.append(dst)

    job = RockingJob(
        source=str(m42_path), job=str(new_m42), block=block, frame=frame, steps=steps, geometry=geometry,
        wavelength=find_wavelength(files, block), om=np.asarray(cfg["OM"][block - 1]).tolist(),
        alpha=alpha, beta=beta, phi=phi, ed_phi=fr["EDphi"][index], ed_theta=fr["EDtheta"][index],
        rsg_max=cfg["RSgmax"][block - 1], dsg_min=cfg["DSgmin"][block - 1])
    job.files = [str(p) for p in written] + [str(sidecar_path(new_m42))]
    job.save()
    return job


def set_refinement_cycles(m50_text: str, cycles: int = 0) -> str:
    """m50 text whose refine block says 'cycles N' (the simulated job must not refine). The value is replaced
    where it is; a refine block without 'cycles' gets it as its first line, and an m50 without a refine block
    gets one ('refine' / '  cycles 0' / 'end refine')."""
    lines = m50_text.splitlines(keepends=True)
    newline = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    start = next((i for i, ln in enumerate(lines) if ln.split()[:1] == ["refine"]), None)
    if start is None:
        text = m50_text if not m50_text or m50_text.endswith(("\n", "\r")) else m50_text + newline
        return text + f"refine{newline}  cycles {cycles}{newline}end refine{newline}"
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip().startswith("end refine")), len(lines))
    for i in range(start, end):
        if re.search(r"\bcycles\s+\d+", lines[i]):
            lines[i] = re.sub(r"\bcycles\s+\d+", f"cycles {cycles}", lines[i], count=1)
            return "".join(lines)
    lines.insert(start + 1, f"  cycles {cycles}{newline}")
    return "".join(lines)


def refinement_cycles(m50_text: str) -> Optional[int]:
    """'cycles N' of the refine block (None if there is none)."""
    inside = False
    for line in m50_text.splitlines():
        words = line.split()
        if words[:1] == ["refine"]:
            inside = True
        elif line.strip().startswith("end refine"):
            return None
        elif inside and "cycles" in words[:-1]:
            return int(words[words.index("cycles") + 1])
    return None


def simulated_job_path(job, block: int, frame: int, tag: str = "RC") -> Path:
    """m42 of the job the simulator writes for `job` (any file of the original job, or the simulated job itself):
    1TET-0.m42 -> 1TET-0_RCb1f10.m42."""
    job = Path(job).with_suffix(".m42")
    if re.search(rf"_{tag}b\d+f\d+$", job.stem):
        return job
    return job.with_name(f"{job.stem}_{tag}b{block}f{frame}.m42")


# ------------------------------------------------------------------------------------ .allint
def read_allint(path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hkl (n,3), intensity (n,), Sg (n,)) of one .allint file; the 0 0 0 line is skipped."""
    hkl, intensity, sg = [], [], []
    for line in Path(path).read_text().splitlines():
        if len(line.strip()) < 13:
            continue
        h, k, l = int(line[0:4]), int(line[4:8]), int(line[8:12])
        if (h, k, l) == (0, 0, 0):
            continue
        rest = line[12:].split()
        hkl.append((h, k, l))
        intensity.append(float(rest[0]))
        sg.append(float(rest[1]))              # the excitation error at this sub-frame
    return (np.array(hkl, dtype=int).reshape(-1, 3), np.array(intensity), np.array(sg))
