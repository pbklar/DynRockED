import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from dynrocked import Session
from dynrocked.io.pets import read_cif_pets, split_value_su, write_cif_pets

SRC = Path(__file__).resolve().parent.parent / "src" / "dynrocked"


def test_split_value_su():
    assert split_value_su("5.84168(30)") == pytest.approx((5.84168, 3e-5 * 10))
    assert split_value_su("12.5") == (12.5, 0.0)


def test_cif_pets_roundtrip(cif_ds, tmp_path):
    out = write_cif_pets(cif_ds, tmp_path / "rt.cif_pets", comment="round trip")
    back = read_cif_pets(out)
    assert len(back.frames) == len(cif_ds.frames) and len(back.reflections) == len(cif_ds.reflections)
    np.testing.assert_allclose(back.meta.om, cif_ds.meta.om, atol=1e-5)
    assert back.meta.wavelength == pytest.approx(cif_ds.meta.wavelength)
    np.testing.assert_allclose(back.frames["alpha"], cif_ds.frames["alpha"], atol=1e-3)
    np.testing.assert_allclose(back.reflections["Io"], cif_ds.reflections["Io"], atol=5e-3)
    assert (back.reflections[["h", "k", "l", "zone_id"]].to_numpy()
            == cif_ds.reflections[["h", "k", "l", "zone_id"]].to_numpy()).all()


def test_session_events_and_copy(jana_ds):
    s = Session()
    seen = []
    s.subscribe(lambda ev, bid: seen.append((ev, bid)))
    a = s.add(jana_ds.copy())
    b = s.copy(a)
    s.datasets[b].reflections.drop(index=range(100), inplace=True)       # copy is independent
    assert len(s.datasets[a].reflections) == 5932
    s.remove(b)
    assert seen == [("added", 1), ("added", 2), ("removed", 2)]


def test_unknown_file_type_is_rejected(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("hi")
    with pytest.raises(ValueError):
        Session().load(f)


def test_headless_modules_do_not_import_gui_toolkits():
    code = ("import sys, dynrocked.cli.main, dynrocked.tools, dynrocked.ops.pipeline, dynrocked.io.registry;"
            "dynrocked.tools.discover();"
            "bad = [m for m in ('tkinter', 'wx', 'matplotlib') if m in sys.modules];"
            "print(bad); sys.exit(1 if bad else 0)")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(SRC.parent)})
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.parametrize("layer", ["core", "io", "ops", "plotting", "tools", "gui"])
def test_no_print_or_input_in_logic_layers(layer):
    for py in (SRC / layer).glob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(print|input)\(", text, re.M), f"{py.name} uses print/input"
