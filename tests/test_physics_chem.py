"""Chemistry helpers, electron physics, form factors (values checked against the notebooks 2_wavelength and
4_Interaction_Volume of the original work and against ITC tables)."""
import json

import numpy as np
import pytest

from dynrocked.cli.main import main
from dynrocked.core import chemistry as chem
from dynrocked.core import formfactors as ff
from dynrocked.core import particles as pt
from dynrocked.core import physics as phys
from dynrocked.ops import calculators as calc


# ------------------------------------------------------------------ chemistry
def test_parse_formula_variants():
    assert chem.parse_formula("H2O") == {"H": 2, "O": 1}
    assert chem.parse_formula("Ca(OH)2") == {"Ca": 1, "O": 2, "H": 2}
    assert chem.parse_formula("K Al3 Si3 O12 H2") == {"K": 1, "Al": 3, "Si": 3, "O": 12, "H": 2}
    assert chem.parse_formula("Al2.5Si") == {"Al": 2.5, "Si": 1}
    assert chem.parse_formula("Mg3(Si2(OH)5)2") == {"Mg": 3, "Si": 4, "O": 10, "H": 10}
    assert chem.parse_formula("2H") == {"H": 2}                                         # a leading multiplier
    assert chem.parse_formula("CuSO4·5H2O") == {"Cu": 1, "S": 1, "O": 9, "H": 10}       # adducts
    assert chem.parse_formula("2 H2O + NaCl") == {"H": 4, "O": 2, "Na": 1, "Cl": 1}
    assert chem.parse_formula("[Co(NH3)6]Cl3") == {"Co": 1, "N": 6, "H": 18, "Cl": 3}
    assert chem.parse_formula("{Fe}2") == {"Fe": 2} and chem.parse_formula("D2O") == {"D": 2, "O": 1}
    for bad in ("", "Fe2(O3", "(X)", "Xx", "Fe)", "H2O!", "Fe2(O3]"):
        with pytest.raises(ValueError):
            chem.parse_formula(bad)


def test_composition_as_on_the_web_page():
    res = chem.composition("CuSO4·5H2O", 10)
    assert res.molar_mass == pytest.approx(249.677, abs=1e-3) and res.atoms == 21
    rows = {r.symbol: r for r in res.rows}
    assert rows["O"].atom_percent == pytest.approx(900 / 21) and rows["Cu"].weight_percent == pytest.approx(25.451, abs=1e-3)
    assert sum(r.mass for r in res.rows) == pytest.approx(10) and res.moles == pytest.approx(10 / 249.677)
    assert chem.composition("Tc2O7").notes == ["Tc: mass number of the longest-lived isotope (98)"]
    header, table, footer, summary, _ = calc.composition_table("H2O", 1, "mg")
    assert header[-1] == "Mass (mg)" and footer[0] == "Total" and "Molar mass M = 18.015 g/mol" in summary
    assert calc.density_rows(249.677, 100, 2)[1][1] == "8.292"
    with pytest.raises(ValueError):
        calc.density_rows(18, 0, 1)


def test_molar_mass_and_density():
    assert chem.molar_mass("H2O") == pytest.approx(18.015)
    assert chem.mass_kg("H2O") == pytest.approx(18.015 * 1.66053906660e-27)
    assert chem.average_atomic_number("Fe3O4") == pytest.approx((3 * 26 + 4 * 8) / 7)     # the magnetite example
    assert chem.average_atomic_weight("Fe3O4") == pytest.approx(chem.molar_mass("Fe3O4") / 7)
    # muscovite from the notebook: K Al3 Si3 O12 H2, Z = 4, cell 5.2 x 9.1 x 20.1 A, beta 95.8 deg -> about 2.8 g/cm3
    volume = 5.2 * 9.1 * 20.1 * np.sin(np.radians(95.8))
    assert chem.density_from_cell("K Al3 Si3 O12 H2", 4, volume) == pytest.approx(2.8, abs=0.1)
    with pytest.raises(ValueError, match="no standard atomic weight"):
        chem.molar_mass("Tc")
    with pytest.raises(ValueError):
        chem.density_from_cell("H2O", 0, 10)


def test_element_table_and_labels():
    assert chem.atomic_number("Si") == 14 and chem.symbol_of(8) == "O"
    assert len(chem.ELEMENTS) >= 100
    assert [chem.label_to_element(x) for x in ("C12", "Co1", "Si2a", "H11A", "O1W", "123")] == ["C", "Co", "Si", "H", "O", "Q"]
    with pytest.raises(ValueError):
        chem.atomic_number("Xx")


# ------------------------------------------------------------------ physics (numbers from the notebooks)
def test_wavelength_values_of_the_notebook():
    assert phys.wavelength(300e3) * 1e12 == pytest.approx(1.9687489, abs=1e-6)
    assert phys.wavelength(200e3) * 1e12 == pytest.approx(2.5079340, abs=1e-6)
    assert phys.wavelength(3.5e6) * 1e12 == pytest.approx(0.31165, abs=1e-4)
    assert phys.wavelength_classic(200e3) * 1e12 == pytest.approx(2.742, abs=1e-3)
    assert phys.voltage_from_wavelength(phys.wavelength(123456.0)) == pytest.approx(123456.0, rel=1e-9)


def test_velocity_mass_and_interaction_constant():
    assert phys.beta(200e3) == pytest.approx(0.6953, abs=1e-4)
    assert phys.mass(200e3) / 9.1093837015e-31 == pytest.approx(1.39139, abs=1e-5)
    assert phys.gamma(200e3) == pytest.approx(1.39139, abs=1e-5)
    assert phys.interaction_constant(200e3) == pytest.approx(0.72884, abs=1e-5)
    assert phys.interaction_constant(300e3) == pytest.approx(0.65262, abs=1e-5)
    assert phys.interaction_constant(3.5e6) == pytest.approx(0.51094, abs=1e-5)
    assert phys.velocity(255.5e3) / 299792458 == pytest.approx(0.745, abs=1e-3)
    assert np.allclose(phys.wavelength(np.array([1e5, 2e5])), [phys.wavelength(1e5), phys.wavelength(2e5)])


def test_kanaya_okayama_matches_notebook():
    pb = phys.kanaya_okayama(30e3, 82, 207.2, 11.3)
    assert pb * 1e6 == pytest.approx(2.83672, abs=1e-5)                                  # printed in the notebook
    al_classic = phys.kanaya_okayama(300e3, 13, 26.981, 2.6989, relativistic=False)
    al_rel = phys.kanaya_okayama(300e3, 13, 26.981, 2.6989)
    assert al_classic * 1e6 == pytest.approx(379.5766, abs=1e-3) and al_rel * 1e6 == pytest.approx(314.6972, abs=1e-3)


def test_dstar_calibration_regae_example():
    wl = float(phys.wavelength(3300e3)) * 1e10
    assert phys.dstar_per_pixel(wl, 0.075, 5425) == pytest.approx(0.004211, abs=1e-6)     # REGAE cell of the notebook
    assert phys.ewald_radius(0.025) == pytest.approx(40.0)


# ------------------------------------------------------------------ form factors
def test_form_factors_known_values():
    assert len(ff.PENG2) == 98 and ff.available_elements()[:3] == ["H", "He", "Li"]
    assert ff.scattering_factor("H", 0) == pytest.approx(0.5288, abs=1e-4)               # ITC 4.3.2.2: f(H, 0)
    assert ff.scattering_factor(14, 0) == pytest.approx(5.8268, abs=1e-4)                # same by atomic number
    s = np.linspace(0, 2, 11)
    f = ff.scattering_factor("O", s)
    assert np.all(np.diff(f) < 0)                                                         # monotonically falling
    assert ff.scattering_factor("O", 0.5, u=0.02) < ff.scattering_factor("O", 0.5)        # displacement lowers f
    with pytest.raises(ValueError, match="no scattering-factor"):
        ff.scattering_factor("Xx", 0.1)


def test_mott_bethe_and_parameter_files(tmp_path):
    assert ff.mott_bethe(14, 10.0, 0.5) == pytest.approx(0.0239934 * 4 / 0.25)
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"Si": [[1, 1, 1, 1, 1], [0, 0, 0, 0, 0]]}))
    params = ff.load_parameter_file(path)
    assert ff.scattering_factor("Si", 0.3, parameters=params) == pytest.approx(5.0)


# ------------------------------------------------------------------ particles, Bragg, detector, X-rays
def test_particle_kinematics_round_trip():
    state = pt.State(200, pt.particle("electron").rest_energy)
    assert state.wavelength == pytest.approx(0.02507934, rel=1e-6) and state.beta == pytest.approx(0.6953145, rel=1e-6)
    for given, value, unit in (("wavelength", 2.507934, "pm"), ("beta", 0.6953145, None), ("speed", 2.0845e8, None)):
        assert pt.kinetic_energy("electron", given, value, unit) == pytest.approx(200, rel=1e-5)
    assert pt.kinetic_energy("neutron", "wavelength", 1.8) == pytest.approx(25.248e-6, rel=1e-3)   # thermal neutrons
    rows, _ = calc.particle_rows("electron", "energy", 200)
    assert rows[1] == ("Wavelength λ (relativistic)", "2.507934", "pm") and rows[6][0] == "Interaction constant σ"
    photon, _ = calc.particle_rows("photon", "wavelength", 1.5406)
    assert photon[0] == ("Energy", "8.047786", "keV")
    with pytest.raises(ValueError):
        calc.particle_rows("electron", "beta", 1.5)


def test_bragg_and_detector():
    assert [r[1] for r in calc.bragg_rows(0.025, "d", 2)][3] == "2"
    assert np.degrees(pt.bragg_theta(0.025, "d", 2)) == pytest.approx(0.358101, rel=1e-5)
    with pytest.raises(ValueError):
        pt.bragg_theta(0.025, "d", 0.01)                                  # lambda / 2d > 1
    assert pt.sampling_per_pixel(75, 600, 0.02507934) == pytest.approx(0.004984182, rel=1e-6)
    rows = calc.detector_rows(75, 600, 0.025079, 100)
    assert rows[2] == ("d* (exact)", "0.4983958", "Å⁻¹")


def test_xray_factors_and_element_lists():
    assert ff.xray_factor("Si", 0) == pytest.approx(14, abs=0.01) and ff.xray_factor(8, 0.5) == pytest.approx(2.3372, abs=1e-4)
    assert ff.parse_element_list("1-3, O") == [1, 2, 3, 8] and ff.parse_element_list("H-Li") == [1, 2, 3]
    with pytest.raises(ValueError, match="deuterium"):
        ff.parse_element_list("D")
    header, rows, (mean_x, mean_e) = calc.contrast_table(14, 8, 0.5)
    assert header[2] == "f_X(Si)" and len(rows) == 6 and rows[0][1] == "∞" and mean_x > mean_e > 1


# ------------------------------------------------------------------ command line
def test_cli_particle_bragg_detector(capsys):
    assert main(["physics", "particle", "200", "300", "--pixel-size", "75", "--camera-length", "600"]) == 0
    out = capsys.readouterr().out
    assert "2.507934" in out and "1.968749" in out and "aperpixel" in out
    assert main(["physics", "particle", "2.507934", "-g", "wavelength", "-u", "pm", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["results"][0]["kinetic_energy_keV"] == pytest.approx(200, rel=1e-5)
    assert main(["physics", "particle", "1", "-g", "beta"]) == 1
    assert main(["physics", "bragg", "2", "-w", "0.025"]) == 0 and "34.90659" in capsys.readouterr().out
    assert main(["physics", "detector", "-p", "75", "-L", "600", "-w", "0.025079", "-n", "100"]) == 0
    assert "0.4983958" in capsys.readouterr().out


def test_cli_interaction_range(capsys):
    assert main(["physics", "interaction-range", "30", "--formula", "Pb", "--density", "11.3", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["range_um"][0] == pytest.approx(2.83672, abs=1e-4) and data["Z"] == 82
    assert main(["physics", "interaction-range", "100", "--formula", "K Al3 Si3 O12 H2", "--cell-volume", "950",
                 "--z-units", "4"]) == 0
    assert main(["physics", "interaction-range", "100", "--formula", "Pb"]) == 1                # density missing
    assert "density is needed" in capsys.readouterr().err
    assert main(["physics", "interaction-range", "100", "--formula", "Zz", "--density", "1"]) == 1
    assert main(["physics", "interaction-range", "100"]) == 1                                    # nothing about the material


def test_cli_formfactor_contrast_composition(tmp_path, capsys):
    assert main(["physics", "formfactor", "Si", "O", "--s", "0", "0.5", "--plot", str(tmp_path / "f.png")]) == 0
    out = capsys.readouterr().out
    assert "5.8268" in out and (tmp_path / "f.png").stat().st_size > 1000
    assert main(["physics", "formfactor", "Si", "O", "-r", "both", "--s", "0.5"]) == 0
    out = capsys.readouterr().out
    assert "X-rays" in out and "6.2401" in out and "0.7425" in out
    assert main(["physics", "formfactor", "Xx"]) == 1
    assert main(["physics", "contrast", "Si", "O", "--smax", "0.5", "--plot", str(tmp_path / "c.png")]) == 0
    assert "ratio X" in capsys.readouterr().out and (tmp_path / "c.png").exists()
    assert main(["physics", "composition", "Ca(OH)2", "-Z", "1", "-V", "55", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["molar_mass"] == pytest.approx(74.092, abs=1e-3) and data["density"] == pytest.approx(2.237, abs=1e-3)
    assert main(["physics", "composition", "CuSO4·5H2O", "-m", "10"]) == 0
    assert "249.677" in capsys.readouterr().out
    assert main(["physics", "composition", "H2O("]) == 1
    with pytest.raises(SystemExit):
        main(["physics", "wavelength", "200"])                           # replaced by 'physics particle'
