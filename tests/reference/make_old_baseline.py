"""Run the OLD DynRock code headlessly on the test data and dump reference numbers (JSON).
Run:  set DYNROCK_DIR=<folder of the old DynRock code>
      python -B make_old_baseline.py <out.json>
Does not write anything into the DynRock folder (-B, no bytecode)."""
import sys, json, io, contextlib, math, tempfile, os
from pathlib import Path
sys.dont_write_bytecode = True
if "DYNROCK_DIR" not in os.environ:
    sys.exit("set DYNROCK_DIR to the folder of the old DynRock code")
sys.path.insert(0, os.environ["DYNROCK_DIR"])
import dynrockcomponents as drc
import zones, reflections

TD = str(Path(__file__).resolve().parents[2] / "test_data")


class Stub:
    def __init__(self):
        drc.init_variables(self)
        self.messages = []
        self.answers = []

    def log(self, event=None, entry="", end="\n"):
        self.messages.append(str(entry))

    def status(self, event=None):
        pass

    def status_zones(self):
        pass

    def status_reflections(self):
        pass

    def get_jana_file_path(self, ext):
        return drc.get_jana_file_path(self, ext=ext)

    def input_dialog(self, event=None, request="", default="", title="", parameters=None):
        return self.answers.pop(0) if self.answers else default

    def file_dialog(self, **kw):
        return None


def clean(x):
    if isinstance(x, float) and math.isnan(x):
        return "NaN"
    if isinstance(x, (list, tuple)):
        return [clean(e) for e in x]
    return x


def head(lst, n=5):
    return clean(list(lst[:n]))


def zone_summary(b):
    return {a: head(getattr(b, a)) for a in
            ("ZoneID", "Alpha", "Beta", "Omega", "Phi", "scale", "thickness", "EDphi", "EDtheta",
             "AlphaStep", "BetaStep", "Overlap", "Robs", "Rall")} | {
        "n": len(b.ZoneID), "Geometry": b.Geometry, "Wavelength": b.Wavelength,
        "OM": clean(b.OM), "InRefinement_sum": sum(b.InRefinement) if b.InRefinement else None,
        "Alpha_sum": sum(b.Alpha)}


def refl_summary(b):
    out = {"n": len(b.HKL), "Nobs": b.Nobs, "Nall": b.Nall, "Robs": clean(b.Robs),
           "Rall": clean(b.Rall), "wRall": clean(b.wRall), "Wavelength": b.Wavelength}
    for a in ("HKL", "ZoneID", "Io", "Ic", "Isigma", "Fo", "Fc", "Fsigma", "wDF", "g", "d2x",
              "azimuth", "Sg", "RSg", "DSg", "Io_over_sigma"):
        v = getattr(b, a)
        out[a] = head(v)
        out[a + "_len"] = len(v)
        if v and not isinstance(v[0], tuple):
            fin = [e for e in v if e is not None and not math.isnan(e)]
            out[a + "_sum"] = sum(fin)
    return out


def merge_extra(S, bid):
    """Complete frame list and per-frame reflection counts of a merged block (order independent)."""
    zb, rb = S.ZoneBlock[bid], S.ReflectionBlock[bid]
    per_zone = {}
    for zid, io, sg in zip(rb.ZoneID, rb.Io, rb.Isigma):
        n, s, q = per_zone.get(zid, (0, 0.0, 0.0))
        per_zone[zid] = (n + 1, s + io, q + sg)
    return {"ZoneID": list(zb.ZoneID), "Alpha": list(zb.Alpha), "Beta": list(zb.Beta), "Phi": list(zb.Phi),
            "Omega": list(zb.Omega), "scale": list(zb.scale), "UVW": [list(t) for t in zb.UVW],
            "MergedFrames": list(zb.MergedFrames),
            "per_zone": {str(z): list(v) for z, v in sorted(per_zone.items())},
            "hkl_sorted_head": [list(t) for t in sorted(rb.HKL)[:5]]}


result = {}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    # ---- Jana job -------------------------------------------------------------------
    S = Stub()
    S.JanaFiles = drc.get_jana_job_files(TD + "\\6-Lens.m40")
    S.JanaPath = S.JanaFiles["path"]
    S.JanaJob = S.JanaFiles["job"]
    ZB = zones.m42_import(S)
    RB = reflections.ref_import(S)
    src = "ref"
    if not RB:
        RB = reflections.m83_import(S)
        src = "m83"
    result["jana_source"] = src
    result["jana_blocks"] = {}
    for bid in ZB:
        nb = drc.implement_block(S, ZB[bid], RB.get(bid))
        result["jana_blocks"][str(nb)] = {"zones": zone_summary(S.ZoneBlock[nb]),
                                          "refl": refl_summary(S.ReflectionBlock[nb]) if nb in S.ReflectionBlock else None}
    result["jana_status_zones"] = drc.status_zones(S)
    result["jana_status_refl"] = drc.status_reflections(S)
    M83 = reflections.m83_import(S)
    result["m83"] = {str(k): refl_summary(v) for k, v in M83.items()}
    # ---- merge frames ---------------------------------------------------------------
    S.answers = ["s 5 m 10"]
    bid = list(S.ZoneBlock)[0]
    outputs = []
    orig = drc.export_cif_pets
    def fake_export(zb, rb, comment=None, outputfile=""):
        outputs.append(outputfile)
        import tempfile, os
        orig(zb, rb, comment=comment, outputfile=os.path.join(tempfile.gettempdir(), "old_merge_export.cif_pets"))
    drc.export_cif_pets = fake_export
    try:
        drc.merge_frames(S)
    finally:
        drc.export_cif_pets = orig
    nb = max(S.ZoneBlock)
    result["merge_s5_m10"] = {"block": nb, "zones": zone_summary(S.ZoneBlock[nb]),
                              "refl": refl_summary(S.ReflectionBlock[nb])}
    result["merge_s5_m10"]["extra"] = merge_extra(S, nb)

    def merge_with(answers):
        S.answers = list(answers)
        drc.export_cif_pets = fake_export
        try:
            drc.merge_frames(S)
        finally:
            drc.export_cif_pets = orig
        new = max(S.ZoneBlock)
        return {"block": new, "zones": zone_summary(S.ZoneBlock[new]), "refl": refl_summary(S.ReflectionBlock[new]),
                "extra": merge_extra(S, new)}

    result["merge_s3_m7_skip1"] = merge_with(["1", "s 3 m 7 skip 1"])
    # ---- completeness export (all blocks, files redirected into a temp folder) ------------
    import os
    tmp = tempfile.mkdtemp()
    written = {}

    def capture_export(zb, rb, comment=None, outputfile=""):
        name = os.path.basename(outputfile)
        orig(zb, rb, comment=comment, outputfile=os.path.join(tmp, name))
        written[name] = os.path.join(tmp, name)

    drc.export_cif_pets = capture_export
    S.messages.clear()
    try:
        drc.export_for_completeness(S)
    finally:
        drc.export_cif_pets = orig
    files = {}
    for name, path in written.items():
        rows = []
        zone_rows = 0
        mode = None
        for line in open(path):
            if line.startswith("_refln_zone_axis_id"):
                mode = "r"
            elif line.startswith("_diffrn_zone_axis_scale"):
                mode = "z"
            elif mode == "r" and line.strip() and not line.startswith(("_", "loop_")):
                rows.append(line.split())
            elif mode == "z" and line.strip() and not line.startswith(("_", "loop_")):
                zone_rows += 1
            if line.startswith("loop_") and mode == "z":
                mode = None
        files[name] = {"n_refl": len(rows), "n_zones": zone_rows, "head": rows[:3],
                       "Io_sum": sum(float(r[3]) for r in rows), "Isigma_sum": sum(float(r[4]) for r in rows)}
    result["completeness"] = {"files": files, "log": [m for m in S.messages if "unique/all" in m][-1]}
    # ---- apply scales to block 1 ----------------------------------------------------
    S.answers = ["1"]
    drc.apply_scales(S)
    rb1 = S.ReflectionBlock[1]
    result["apply_scales_block1"] = {"Io": head(rb1.Io), "Isigma": head(rb1.Isigma), "Io_sum": sum(rb1.Io),
                                     "Isigma_sum": sum(rb1.Isigma), "Fo_sum": sum(rb1.Fo),
                                     "Ic_sum": sum(rb1.Ic), "Rall": clean(rb1.Rall)}
    # ---- cif_pets -------------------------------------------------------------------
    P = Stub()
    cif = TD + "\\e21-crot-030_dead_dyn.cif_pets"
    z = zones.cif_pets_import_zones(P, cif)
    r = reflections.cif_pets_import_reflections(P, cif)
    if z[1].Geometry:
        r[1].Geometry = z[1].Geometry
    drc.implement_block(P, z[1], r[1])
    result["cif_pets"] = {"zones": zone_summary(P.ZoneBlock[1]), "refl": refl_summary(P.ReflectionBlock[1]),
                          "details": P.ZoneBlock[1].Diffrn_measurement_details}

json.dump(result, open(sys.argv[1], "w"), indent=1, default=str)
print("ok", sys.argv[1], len(buf.getvalue()), "chars of captured stdout")
