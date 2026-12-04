import json
from typing import Literal

import pytest

from dynrocked import Session
from dynrocked.cli.generate import command_args, command_line, params_from_args
from dynrocked.cli.main import build_parser, main
from dynrocked.ops.filtering import filter_reflections, to_query
from dynrocked.tools import (ParamError, Preview, Registry, ToolError, ToolResult, describe_params, discover,
                         job_base, job_blocks, job_dataset, job_file, param, params, tool, try_job, validate_params)
from dynrocked.tools.builtin.jana_tools import FrameCheckParams, FromPetsParams, ShellParams

from conftest import TEST_DATA

JANA = str(TEST_DATA / "6-Lens.m40")
CIF = str(TEST_DATA / "e21-crot-030_dead_dyn.cif_pets")


# ---------------------------------------------------------------- parameter layer
def test_describe_params_of_jana_tools():
    info = {f.name: f for f in describe_params(FrameCheckParams)}
    assert not info["block"].required and info["block"].kind == "block" and info["block"].type is int
    assert info["metric"].choices == ("Rall", "wRall", "Robs")
    assert (info["k"].min, info["k"].max, info["k"].unit) == (0.5, 20, "x MAD")
    assert info["also"].is_list and info["also"].type is str
    assert info["apply"].kind == "apply" and info["apply"].type is bool and info["apply"].default is False
    shells = {f.name: f for f in describe_params(ShellParams)}
    assert shells["shells"].short == "n" and shells["output"].kind == "file_out"
    assert {f.name: f for f in describe_params(FromPetsParams)}["cif_pets"].required


def test_validation():
    validate_params(FrameCheckParams(k=2.0))
    with pytest.raises(ParamError, match="below the minimum"):
        validate_params(FrameCheckParams(k=0.1))
    with pytest.raises(ParamError, match="not one of"):
        validate_params(FrameCheckParams(metric="Rfree"))
    with pytest.raises(TypeError):
        FromPetsParams()                      # 'cif_pets' is required


def test_unsupported_type_is_reported():
    @params
    class Bad:
        x: dict = param({})
    with pytest.raises(TypeError, match="unsupported"):
        describe_params(Bad)


# ---------------------------------------------------------------- registry and plug-ins
@params
class DemoParams:
    names: list[str] = param(label="Names", positional=True)
    mode: Literal["fast", "slow"] = param("fast")
    count: int = param(3, min=1, max=10, short="n")
    verbose: bool = param(True)
    scale: float | None = param(None, unit="x")


def make_demo(registry):
    @tool("demo", params=DemoParams, group="plug", inputs=False, registry=registry, category="Demo")
    def demo(session, p):
        """Demo tool from a plug-in."""
        return ToolResult(text=f"{p.names} {p.mode} {p.count} {p.verbose} {p.scale}", data={"n": len(p.names)})
    return demo.spec


def test_registry_rejects_duplicates_and_clashes():
    reg = Registry()
    spec = make_demo(reg)
    with pytest.raises(ValueError, match="already registered"):
        reg.register(spec)

    @params
    class P:
        pass
    with pytest.raises(ValueError, match="clashes"):
        tool("plug", params=P, inputs=False, registry=reg)(lambda s, p: None)


def test_positional_params_cannot_combine_with_file_inputs():
    with pytest.raises(ValueError, match="positional"):
        tool("x", params=DemoParams, registry=Registry())(lambda s, p: None)


def test_preview_needs_an_apply_parameter():
    with pytest.raises(ValueError, match="kind 'apply'"):
        tool("x", params=DemoParams, inputs=False, registry=Registry(),
             preview=lambda s, p: Preview("x"))(lambda s, p: None)
    assert discover().get("jana/frame-check").apply_field == "apply"
    assert discover().get("jana/merged-r").apply_field is None


def test_entry_point_plugin_becomes_cli_command(monkeypatch, capsys):
    reg = Registry()

    class FakeEP:
        name = "demo"

        def load(self):
            return lambda: [make_demo(Registry())]       # callable returning specs

    class BrokenEP:
        name = "broken"

        def load(self):
            raise ImportError("boom")

    monkeypatch.setattr("dynrocked.tools.registry._entry_points", lambda: [FakeEP(), BrokenEP()])
    discover(reg)
    assert "plug/demo" in reg and len(reg) == 1             # broken plug-in is skipped, not fatal
    parser = build_parser(reg)
    args = parser.parse_args(["plug", "demo", "a", "b", "--mode", "slow", "-n", "5", "--no-verbose"])
    assert args._spec.qualname == "plug/demo"
    assert args.func(args) == 0
    assert capsys.readouterr().out.strip() == "['a', 'b'] slow 5 False None"


def test_cli_rejects_out_of_range_and_bad_choice():
    reg = Registry()
    make_demo(reg)
    parser = build_parser(reg)
    for bad in (["plug", "demo", "a", "-n", "11"], ["plug", "demo", "a", "--mode", "x"], ["plug", "demo"]):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad)
        assert exc.value.code == 2


def test_command_line_roundtrip():
    reg = Registry()
    spec = make_demo(reg)
    p = DemoParams(names=["a b", "c"], mode="slow", count=7, verbose=False, scale=0.5)
    args = build_parser(reg).parse_args(command_args(spec, p))
    assert params_from_args(spec, args) == p
    assert command_args(spec, DemoParams(names=["x"])) == ["plug", "demo", "x"]       # defaults omitted
    assert command_line(spec, p).startswith("dynrocked plug demo")


def test_command_line_roundtrip_for_builtin_tool():
    spec = discover().get("jana/frame-check")
    p = FrameCheckParams(block=2, metric="wRall", k=2.5, also=["12", "2:13"], apply=True)
    line = command_args(spec, p, files=[JANA])
    assert "--apply" in line and line[:3] == ["jana", "frame-check", JANA]
    args = build_parser().parse_args(line)
    assert params_from_args(spec, args) == p and args.files == [JANA]


def test_builtin_tools_are_registered():
    names = {s.qualname for s in discover().all()}
    assert {"jana/frame-check", "jana/from-pets", "jana/thickness-batches", "jana/update-cif", "jana/abs-structure",
            "jana/merged-r", "jana/ref-summary", "plot/reflections", "plot/frames", "plot/profile"} <= names
    removed = {"status", "convert", "dynrock/filter", "dynrock/geometry", "dynrock/merge-frames",
               "dynrock/apply-scales", "dynrock/completeness", "jana/edout"}
    assert not removed & names


# ---------------------------------------------------------------- the loaded JANA job
def test_job_helpers():
    s = Session()
    with pytest.raises(ToolError, match="no JANA job loaded"):
        job_dataset(s, None)
    assert try_job(s, None) is None
    s.load(CIF)
    with pytest.raises(ToolError, match="no JANA job loaded"):
        job_dataset(s, None)
    with pytest.raises(ToolError, match="not a JANA job"):
        job_dataset(s, 1)
    s.load(JANA)
    ds = job_dataset(s, None)                               # the first JANA block, not block 1
    assert ds.block_id == 2 and job_base(ds) == TEST_DATA / "6-Lens"
    assert job_file(ds, ".m50").name == "6-Lens.m50" and job_blocks(s, ds) == [ds]
    with pytest.raises(ToolError, match="6-Lens.xyz not found"):
        job_file(ds, ".xyz")


# ---------------------------------------------------------------- filter op (used by the plots)
def test_to_query_converts_dynrock_triplets_only():
    assert to_query("DSg 0.0025 1") == "0.0025 <= DSg <= 1"
    assert to_query("g 0 1.3   Fo 0 100") == "0 <= g <= 1.3 and 0 <= Fo <= 100"
    assert to_query("h 3 -3") == "-3 <= h <= 3"                    # swapped limits are tolerated
    assert to_query("g > 1.3") == "g > 1.3"
    assert to_query("h 1 2 3 4") == "h 1 2 3 4"


def test_filter_matches_numpy_and_updates_statistics(jana_ds):
    out = filter_reflections(jana_ds, "DSg 0.0025 1")
    r = jana_ds.reflections
    expected = ((r["DSg"] >= 0.0025) & (r["DSg"] <= 1)).sum()
    assert len(out.reflections) == expected == 5841
    assert out.meta.stats["Nall"] == expected and len(jana_ds.reflections) == 5932      # original untouched
    assert out.frames["Nall"].sum() == expected
    with pytest.raises(ValueError, match="invalid filter"):
        filter_reflections(jana_ds, "NoSuchColumn > 3")


# ---------------------------------------------------------------- end to end through main()
def test_frame_check_json(capsys):
    assert main(["jana", "frame-check", JANA, "--k", "2.5", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [s["zone_id"] for s in data["suggested"]] == [5, 6, 7] and "written" not in data


def test_error_exit_codes(capsys):
    assert main(["jana", "merged-r", str(TEST_DATA / "nothing.txt")]) == 1
    assert main(["jana", "merged-r", JANA, "--block", "9"]) == 1
    assert "block 9 not found" in capsys.readouterr().err
    assert main(["jana", "merged-r", CIF]) == 1
    assert "no JANA job loaded" in capsys.readouterr().err
    assert main(["jana", "merged-r", CIF, "--block", "1"]) == 1
    assert "not a JANA job" in capsys.readouterr().err


def test_tools_listing(capsys):
    assert main(["tools"]) == 0
    out = capsys.readouterr().out
    assert "jana frame-check" in out and "plot reflections" in out and "dynrock" not in out
