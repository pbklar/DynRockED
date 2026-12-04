"""The Physics tab: calculators that need no loaded data, modelled on the tools of the author's web page.

Pages: particle properties (wavelength, energy, speed of electrons, neutrons, ions, photons ...), Bragg's law,
detector calibration, chemical composition and density, atomic form factors (X-rays and electrons, contrast of two
elements), and the electron interaction range. Every page recalculates while you type; the numbers come from
dynrocked.ops.calculators (the same functions as `dynrocked physics ...`).
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..core import chemistry, particles as pt, physics
from ..core.formfactors import parse_element_list
from ..ops import calculators as calc
from ..plotting.misc import contrast_figure, formfactor_figure, range_figure, speed_figure
from . import theme

if TYPE_CHECKING:
    from .app import App

GIVEN_LABELS = {"energy": "Kinetic energy", "wavelength": "Wavelength", "beta": "Velocity β = v/c",
                "speed": "Speed (m/s)"}
RADIATION = {"Electrons": "e", "X-rays": "x", "Both": "both"}
BRAGG_DEFAULTS = {"theta": 0.5, "twotheta": 1, "twothetamrad": 17, "d": 2.0, "dstar": 0.5}
DEFAULT_WAVELENGTH = 0.0250793          # 200 keV electrons


def _number(text: str, name: str, required: bool = True) -> Optional[float]:
    text = text.strip().replace(",", ".")
    if not text:
        if required:
            raise ValueError(f"Please enter {name}.")
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{name[0].upper() + name[1:]}: {text!r} is not a number.") from None


def _compact(value: float) -> str:
    return f"{float(f'{value:.6g}'):g}"


# ------------------------------------------------------------------------------------------ building blocks
class Table(ttk.Treeview):
    """Read-only result table (rows of strings)."""

    def __init__(self, parent, columns: Sequence[str] = ("Quantity", "Value", "Unit"), widths=(300, 150, 140)):
        super().__init__(parent, show="headings", height=1, selectmode="none")
        self.set_columns(columns, widths)

    def set_columns(self, columns: Sequence[str], widths=None) -> None:
        ids = [f"c{i}" for i in range(len(columns))]
        self.configure(columns=ids)
        for i, (cid, text) in enumerate(zip(ids, columns)):
            self.heading(cid, text=text, anchor="w" if i == 0 else "e")
            width = widths[i] if widths and i < len(widths) else 110
            self.column(cid, width=width, anchor="w" if i == 0 else "e", stretch=i == 0)

    def show_rows(self, rows: Sequence[Sequence[str]]) -> None:
        self.delete(*self.get_children())
        for row in rows:
            self.insert("", "end", values=list(row))
        self.configure(height=max(1, len(rows)))

    def rows(self) -> List[tuple]:
        return [tuple(self.item(i, "values")) for i in self.get_children()]


class Plot(ttk.Frame):
    """A matplotlib figure with a small toolbar (zoom, save)."""

    def __init__(self, parent, size=(7.0, 3.4)):
        super().__init__(parent)
        self.figure = Figure(figsize=size, dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def draw(self, builder: Callable[..., Figure], *args, **kwargs) -> None:
        builder(*args, theme=theme.current(), figure=self.figure, **kwargs)
        self.canvas.draw_idle()

    def clear(self) -> None:
        self.figure.clear()
        self.figure.set_facecolor("none")
        self.canvas.draw_idle()


class Page(ttk.Frame):
    """A scrollable page; subclasses build widgets in self.body and compute in update_results()."""
    title = "Page"
    intro = ""

    def __init__(self, parent, tab: "PhysicsTab"):
        super().__init__(parent)
        self.tab = tab
        self._job = None
        self._quiet = False                       # True while the page itself changes its variables
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = ttk.Frame(self.canvas, padding=(16, 12))
        window = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(window, width=e.width))
        self.bind("<Enter>", lambda e: self.bind_all("<MouseWheel>", self._wheel))
        self.bind("<Leave>", lambda e: self.unbind_all("<MouseWheel>"))
        ttk.Label(self.body, text=self.title, font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
        if self.intro:
            ttk.Label(self.body, text=self.intro, foreground=theme.color("muted"), wraplength=760,
                      justify="left").pack(anchor="w", pady=(2, 8))
        self.build()
        self.apply_colors()

    def _wheel(self, event) -> None:
        if self.canvas.winfo_exists() and self.body.winfo_height() > self.canvas.winfo_height():
            self.canvas.yview_scroll(int(-event.delta / 120), "units")

    # helpers for subclasses
    def row(self) -> ttk.Frame:
        frame = ttk.Frame(self.body)
        frame.pack(fill="x", pady=(4, 0))
        return frame

    def field(self, parent, label: str, var: tk.Variable, width: int = 12, values: Optional[Sequence[str]] = None):
        box = ttk.Frame(parent)
        box.pack(side="left", padx=(0, 14))
        ttk.Label(box, text=label).pack(anchor="w")
        if values is None:
            widget = ttk.Entry(box, textvariable=var, width=width)
        else:
            widget = ttk.Combobox(box, textvariable=var, values=list(values), state="readonly", width=width)
        widget.pack(anchor="w")
        var.trace_add("write", lambda *_: None if self._quiet else self.schedule())
        return widget

    def message(self) -> ttk.Label:
        label = ttk.Label(self.body, text="", wraplength=760, justify="left")
        label.pack(anchor="w", pady=(6, 2))
        return label

    def say(self, label: ttk.Label, text: str, error: bool = True) -> None:
        label.configure(text=text, foreground=theme.color("error" if error else "muted"))

    def schedule(self) -> None:
        """Recalculate shortly after the last keystroke."""
        if self._job is not None:
            self.after_cancel(self._job)
        self._job = self.after(150, self.refresh)

    def refresh(self) -> None:
        self._job = None
        if self.winfo_exists():
            self.update_results()

    def apply_colors(self) -> None:
        style = ttk.Style(self)
        self.canvas.configure(background=style.lookup("TFrame", "background") or "white")

    # subclasses
    def build(self) -> None:
        raise NotImplementedError

    def update_results(self) -> None:
        raise NotImplementedError


# ------------------------------------------------------------------------------------------ pages
class ParticlePage(Page):
    title = "Particle properties"
    intro = ("Relativistic wavelength, kinetic energy and velocity. Choose the particle, then enter any one quantity; "
             "the others are calculated.")

    def build(self) -> None:
        self.particle_var = tk.StringVar(value=pt.PARTICLES["electron"].label)
        self.given_var = tk.StringVar(value=GIVEN_LABELS["energy"])
        self.value_var = tk.StringVar(value="200")
        self.unit_var = tk.StringVar(value="keV")
        r = self.row()
        self.field(r, "Particle", self.particle_var, 24, [p.label for p in pt.PARTICLES.values()])
        self.given_box = self.field(r, "Given quantity", self.given_var, 18, list(GIVEN_LABELS.values()))
        self.field(r, "Value", self.value_var, 14)
        self.unit_box = self.field(r, "Unit", self.unit_var, 6, list(pt.ENERGY_UNITS))
        self.particle_var.trace_add("write", lambda *_: None if self._quiet else self._particle_changed())
        self.given_var.trace_add("write", lambda *_: None if self._quiet else self._given_changed())
        self.unit_var.trace_add("write", lambda *_: None if self._quiet else self._convert())
        self.msg = self.message()
        self.table = Table(self.body)
        self.table.pack(fill="x")
        self.plot = Plot(self.body)
        self.plot.pack(fill="both", expand=True, pady=(10, 0))
        ttk.Label(self.body, foreground=theme.color("muted"), wraplength=760, justify="left", text=(
            "v/c against the kinetic energy: relativistic (solid) and classical (dashed); the dot marks the input. "
            "The classical formula reaches c at E = m₀c²/2 (about 256 keV for electrons). λ = hc/pc with "
            "pc = √(E(E + 2m₀c²)); constants CODATA 2018; ions singly charged with the mean atomic mass.")).pack(anchor="w")
        self.state: Optional[pt.State] = None

    @property
    def key(self) -> str:
        return next(k for k, p in pt.PARTICLES.items() if p.label == self.particle_var.get())

    @property
    def given(self) -> str:
        return next(k for k, v in GIVEN_LABELS.items() if v == self.given_var.get())

    def _set(self, **values) -> None:
        self._quiet = True
        try:
            for name, value in values.items():
                getattr(self, f"{name}_var").set(value)
        finally:
            self._quiet = False

    def _units_for(self, given: str) -> List[str]:
        return list(pt.ENERGY_UNITS) if given == "energy" else list(pt.LENGTH_UNITS) if given == "wavelength" else []

    def _particle_changed(self) -> None:
        if self.key == "photon" and self.given in ("beta", "speed"):    # photons: only energy or wavelength
            value, unit = pt.PARTICLES["photon"].default
            self._set(given=GIVEN_LABELS["energy"], value=_compact(value), unit=unit)
            self.unit_box.configure(values=list(pt.ENERGY_UNITS))
        self.refresh()

    def _given_changed(self) -> None:
        if self.key == "photon" and self.given in ("beta", "speed"):
            self._set(given=GIVEN_LABELS["energy"])
            self.say(self.msg, "Photons always move at the speed of light: give the energy or the wavelength.")
        units = self._units_for(self.given)
        self.unit_box.configure(values=units, state="readonly" if units else "disabled")
        if self.given == "wavelength":
            unit = "pm" if self.key == "electron" else "Å"
        elif self.given == "energy":
            unit = pt.best_energy(self.state.T if self.state else 1.0)[1]
        else:
            unit = ""
        self._set(unit=unit)
        self._convert()

    def _convert(self) -> None:
        """Keep the physical state when the given quantity or the unit changes."""
        if self.state is not None:
            self._set(value=_compact(pt.value_of(self.given, self.unit_var.get() or None, self.state)))
        self.refresh()

    def update_results(self) -> None:
        try:
            value = _number(self.value_var.get(), "a value")
            rows, state = calc.particle_rows(self.key, self.given, value, self.unit_var.get() or None)
        except ValueError as exc:
            self.say(self.msg, str(exc))
            self.table.show_rows([])
            return
        self.say(self.msg, "")
        self.state = state
        self.table.show_rows(rows)
        if state.M:
            self.plot.draw(speed_figure, state.M, state.T)
        else:
            self.plot.clear()
        self.tab.wavelength_changed(state.wavelength, self.key)

    def set_input(self, particle: str, given: str, value: float, unit: str = "") -> None:
        """Set the inputs (scripting and tests) and recalculate."""
        self._set(particle=pt.PARTICLES[particle].label, given=GIVEN_LABELS[given], value=_compact(value), unit=unit)
        units = self._units_for(given)
        self.unit_box.configure(values=units, state="readonly" if units else "disabled")
        self.refresh()


class WavelengthPage(Page):
    """A page with a wavelength field that follows the particle calculator until the user edits it."""

    def wavelength_field(self, parent) -> None:
        self.lam_var = tk.StringVar(value=str(DEFAULT_WAVELENGTH))
        self.follow = True
        self.field(parent, "Wavelength λ (Å)", self.lam_var, 14)
        self.lam_var.trace_add("write", lambda *_: None if self._quiet else setattr(self, "follow", False))
        ttk.Button(parent, text="Use λ from particle calculator", command=self.use_particle_wavelength).pack(
            side="left", anchor="s")

    def use_particle_wavelength(self) -> None:
        self.follow = True
        if self.tab.wavelength is not None:
            self.set_wavelength(self.tab.wavelength)

    def set_wavelength(self, value: float) -> None:
        self._quiet = True
        try:
            self.lam_var.set(_compact(value))
        finally:
            self._quiet = False
        self.refresh()


class BraggPage(WavelengthPage):
    title = "Bragg’s law"
    intro = "λ = 2 d sin θ (first order). Enter the wavelength and one further quantity."

    def build(self) -> None:
        self.wavelength_field(self.row())
        r = self.row()
        self.given_var = tk.StringVar(value=pt.BRAGG_GIVEN["twotheta"])
        self.value_var = tk.StringVar(value="1")
        self.field(r, "Given quantity", self.given_var, 16, list(pt.BRAGG_GIVEN.values()))
        self.field(r, "Value", self.value_var, 14)
        self.given_var.trace_add("write", lambda *_: self._given_changed())
        self.msg = self.message()
        self.table = Table(self.body)
        self.table.pack(fill="x")

    @property
    def given(self) -> str:
        return next(k for k, v in pt.BRAGG_GIVEN.items() if v == self.given_var.get())

    def _given_changed(self) -> None:
        self._quiet = True
        try:
            self.value_var.set(_compact(BRAGG_DEFAULTS[self.given]))
        finally:
            self._quiet = False

    def update_results(self) -> None:
        try:
            rows = calc.bragg_rows(_number(self.lam_var.get(), "the wavelength"), self.given,
                                   _number(self.value_var.get(), "a value"))
        except ValueError as exc:
            self.say(self.msg, str(exc))
            self.table.show_rows([])
            return
        self.say(self.msg, "")
        self.table.show_rows(rows)


class DetectorPage(WavelengthPage):
    title = "Detector calibration (PETS2 Aperpixel)"
    intro = ("Reciprocal-space sampling per pixel from pixel size, camera length and wavelength, i.e. what PETS2 calls "
             "Aperpixel (small-angle approximation: 1/Å per pixel = p / (λ L)). Choose the camera for its pixel size; "
             "the binning of the stored images multiplies it. Optionally: the effective camera length of the "
             "Aperpixel of a PETS2 job, its correction from a cell parameter of a reference structure "
             "(cell parameters scale with 1/Aperpixel), and d*, d at a distance from the direct beam.")
    CUSTOM = "(enter pixel size)"

    def build(self) -> None:
        r = self.row()
        self.camera_var = tk.StringVar(value=self.CUSTOM)
        labels = [self.CUSTOM] + [f"{label} ({um:g} µm)" for label, um in pt.CAMERAS.values()]
        box = self.field(r, "Camera", self.camera_var, 34, labels)
        box.bind("<<ComboboxSelected>>", lambda e: self._camera_chosen())
        self.pixel_var, self.length_var = tk.StringVar(value="14"), tk.StringVar(value="500")
        self.binning_var = tk.StringVar(value="1")
        self.field(r, "Pixel size p (µm)", self.pixel_var)
        self.field(r, "Binning", self.binning_var, 5)
        r = self.row()
        self.field(r, "Camera length L (mm)", self.length_var)
        self.wavelength_field(r)
        r = self.row()
        self.current_var, self.apets_var, self.aref_var = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.field(r, "Aperpixel of a PETS2 job (optional)", self.current_var, 14)
        self.field(r, "a (PETS2, Å)", self.apets_var, 10)
        self.field(r, "a (reference, Å)", self.aref_var, 10)
        self.npix_var = tk.StringVar(value="500")
        self.field(self.row(), "Distance from the direct beam (pixels, optional)", self.npix_var)
        self.msg = self.message()
        self.table = Table(self.body)
        self.table.pack(fill="x")
        ttk.Label(self.body, foreground=theme.color("muted"), wraplength=760, justify="left", text=(
            "Use the effective (calibrated) camera length of the instrument setting. Distortions of the diffraction "
            "pattern are not considered.")).pack(anchor="w", pady=(6, 0))

    def wavelength_follows(self, particle: str) -> bool:
        return self.follow and particle == "electron"

    def _camera_chosen(self) -> None:
        label = self.camera_var.get()
        for name, um in pt.CAMERAS.values():
            if label.startswith(name + " ("):
                self.pixel_var.set(f"{um:g}")

    def update_results(self) -> None:
        try:
            binning = _number(self.binning_var.get(), "the binning")
            if binning != int(binning):
                raise ValueError("The binning must be a whole number.")
            pixel = _number(self.pixel_var.get(), "the pixel size")
            length = _number(self.length_var.get(), "the camera length")
            lam = _number(self.lam_var.get(), "the wavelength")
            rows = calc.aperpixel_rows(pixel, length, lam, int(binning),
                                       _number(self.current_var.get(), "the Aperpixel", required=False),
                                       _number(self.apets_var.get(), "a (PETS2)", required=False),
                                       _number(self.aref_var.get(), "a (reference)", required=False))
            rows += calc.detector_rows(pixel * binning, length, lam,
                                       _number(self.npix_var.get(), "the distance", required=False))[1:]
        except ValueError as exc:
            self.say(self.msg, str(exc))
            self.table.show_rows([])
            return
        self.say(self.msg, "")
        self.table.show_rows(rows)


class CompositionPage(Page):
    title = "Chemical composition from a formula"
    intro = ("Atom % and weight % of each element. Brackets, decimal numbers and adducts are allowed, e.g. Ca3(PO4)2, "
             "Al4.5Si1.5O9.75, CuSO4·5H2O (also CuSO4*5H2O). With a total mass, the mass of each element in it is "
             "calculated too.")

    def build(self) -> None:
        r = self.row()
        self.formula_var, self.mass_var, self.unit_var = (tk.StringVar(value="Al4.5Si1.5O9.75"), tk.StringVar(),
                                                          tk.StringVar(value="g"))
        self.field(r, "Chemical formula", self.formula_var, 30)
        self.field(r, "Total mass (optional)", self.mass_var, 12)
        self.field(r, "Unit", self.unit_var, 5, list(chemistry.MASS_UNITS))
        self.msg = self.message()
        self.table = Table(self.body, ("Element",), (120,))
        self.table.pack(fill="x")
        self.summary = ttk.Label(self.body, text="", justify="left")
        self.summary.pack(anchor="w", pady=(6, 0))
        ttk.Label(self.body, text="Density from the unit cell", font=("TkDefaultFont", 11, "bold")).pack(anchor="w", pady=(14, 0))
        ttk.Label(self.body, text="ρ = Z·M / (N_A·V), with Z formula units (as entered above) per unit cell of volume V.",
                  foreground=theme.color("muted")).pack(anchor="w")
        r = self.row()
        self.volume_var, self.z_var = tk.StringVar(), tk.StringVar()
        self.field(r, "Unit cell volume V (Å³)", self.volume_var)
        self.field(r, "Formula units per cell Z", self.z_var)
        self.dmsg = self.message()
        self.density = Table(self.body)
        self.density.pack(fill="x")
        ttk.Label(self.body, foreground=theme.color("muted"), wraplength=760, justify="left", text=(
            "Standard atomic weights; for elements without stable isotopes the mass number of the longest-lived "
            "isotope. D = deuterium. N_A = 6.02214076 × 10²³ 1/mol.")).pack(anchor="w", pady=(6, 0))
        self.molar_mass: Optional[float] = None

    def update_results(self) -> None:
        self.molar_mass = None
        self.say(self.msg, "")
        try:
            if not self.formula_var.get().strip():
                raise ValueError("Please enter a formula.")
            mass = _number(self.mass_var.get(), "the total mass", required=False)
            header, rows, footer, summary, res = calc.composition_table(self.formula_var.get(), mass,
                                                                         self.unit_var.get())
        except ValueError as exc:
            self.say(self.msg, str(exc))
            self.table.show_rows([])
            self.summary.configure(text="")
        else:
            self.table.set_columns(header, [120, 190, 100, 100, 120])
            self.table.show_rows(rows + [footer])
            self.summary.configure(text="\n".join(summary))
            self.molar_mass = res.molar_mass
        self._density()

    def _density(self) -> None:
        self.density.show_rows([])
        self.say(self.dmsg, "")
        if not self.volume_var.get().strip() and not self.z_var.get().strip():
            return
        try:
            volume = _number(self.volume_var.get(), "the unit cell volume and Z")
            z = _number(self.z_var.get(), "the unit cell volume and Z")
            if self.molar_mass is None:
                raise ValueError("Please enter a valid chemical formula above.")
            self.density.show_rows(calc.density_rows(self.molar_mass, volume, z))
        except ValueError as exc:
            self.say(self.dmsg, str(exc))


class FormFactorPage(Page):
    title = "Atomic scattering factors (form factors)"
    intro = ("Scattering factors of neutral atoms for X-rays and electrons against sin θ/λ. Enter elements by symbol "
             "or atomic number, separated by commas or spaces; ranges are allowed, e.g. Si, Al, O or 1-42 (H to Mo) "
             "or Fe 8-10.")

    def build(self) -> None:
        r = self.row()
        self.elements_var = tk.StringVar(value="Si, Al, Ti, O")
        self.radiation_var = tk.StringVar(value="Electrons")
        self.smax_var = tk.StringVar(value="0.75")
        self.field(r, "Elements", self.elements_var, 30)
        self.field(r, "Radiation", self.radiation_var, 10, list(RADIATION))
        self.field(r, "Upper limit of sin θ/λ (Å⁻¹)", self.smax_var, 8)
        self.msg = self.message()
        self.plot = Plot(self.body, size=(8.0, 3.6))
        self.plot.pack(fill="both", expand=True)
        ttk.Label(self.body, text="Contrast between two elements", font=("TkDefaultFont", 11, "bold")).pack(anchor="w", pady=(14, 0))
        ttk.Label(self.body, text="Ratio f(A)/f(B) for X-rays (solid) and electrons (dashed).",
                  foreground=theme.color("muted")).pack(anchor="w")
        r = self.row()
        self.a_var, self.b_var = tk.StringVar(value="Si"), tk.StringVar(value="Al")
        self.field(r, "Element A", self.a_var, 6)
        self.field(r, "Element B", self.b_var, 6)
        self.cmsg = self.message()
        self.cplot = Plot(self.body, size=(8.0, 3.2))
        self.cplot.pack(fill="both", expand=True)
        self.ctable = Table(self.body, ("sin θ/λ",), (90,))
        self.ctable.pack(fill="x", pady=(6, 0))
        self.mean = ttk.Label(self.body, text="")
        self.mean.pack(anchor="w", pady=(4, 0))
        ttk.Label(self.body, foreground=theme.color("muted"), wraplength=760, justify="left", text=(
            "X-rays: f(s) = Σ aᵢ exp(−bᵢs²) + c (4 Gaussians, electrons), ITC Vol. C Table 6.1.1.4, without anomalous "
            "dispersion. Electrons: f(s) = Σ aᵢ exp(−bᵢs²) (5 Gaussians, Å), ITC Vol. C Table 4.3.2.2 (Peng et al., "
            "1996). Both valid for 0 ≤ s ≤ 2 Å⁻¹ and Z = 1–98.")).pack(anchor="w", pady=(6, 0))

    def _smax(self, label: ttk.Label) -> Optional[float]:
        value = _number(self.smax_var.get(), "the upper limit of sin θ/λ")
        if not value > 0:
            raise ValueError("The upper limit of sin θ/λ must be a positive number.")
        if value > 2:
            self.say(label, "The parameterisations are valid up to sin θ/λ = 2 Å⁻¹; the plot is limited to this value.",
                     error=False)
            return 2.0
        return value

    def update_results(self) -> None:
        self.say(self.msg, "")
        try:
            zs = parse_element_list(self.elements_var.get())
            smax = self._smax(self.msg)
            self.plot.draw(formfactor_figure, zs, smax, radiation=RADIATION[self.radiation_var.get()])
        except ValueError as exc:
            self.say(self.msg, str(exc))
            self.plot.clear()
        self._contrast()

    def _contrast(self) -> None:
        self.say(self.cmsg, "")
        try:
            if not (self.a_var.get().strip() and self.b_var.get().strip()):
                raise ValueError("Please enter two elements.")
            a, b = parse_element_list(self.a_var.get())[0], parse_element_list(self.b_var.get())[0]
            smax = self._smax(self.cmsg)
            header, rows, (mean_x, mean_e) = calc.contrast_table(a, b, smax)
        except ValueError as exc:
            self.say(self.cmsg, str(exc))
            self.cplot.clear()
            self.ctable.show_rows([])
            self.mean.configure(text="")
            return
        self.cplot.draw(contrast_figure, a, b, smax)
        self.ctable.set_columns(header, [100, 70, 80, 80, 70, 100, 100, 70])
        self.ctable.show_rows(rows)
        self.mean.configure(text=f"Mean ratio for 0 ≤ sin θ/λ ≤ {smax:g} Å⁻¹:  X-rays {mean_x:.4g},  electrons {mean_e:.4g}")


class RangePage(Page):
    title = "Electron interaction range"
    intro = ("Kanaya–Okayama range of electrons in a material: approximate depth and diameter of the interaction "
             "volume (empirical, about 10–1000 kV). For compounds the average Z and A per atom are used.")

    def build(self) -> None:
        r = self.row()
        self.voltages_var, self.formula_var = tk.StringVar(value="100 200 300"), tk.StringVar(value="Si")
        self.density_var = tk.StringVar(value="2.33")
        self.field(r, "Acceleration voltages (kV)", self.voltages_var, 18)
        self.field(r, "Formula", self.formula_var, 18)
        self.field(r, "Density (g/cm³)", self.density_var, 8)
        r = self.row()
        self.volume_var, self.z_var = tk.StringVar(), tk.StringVar()
        self.field(r, "or cell volume V (Å³)", self.volume_var, 10)
        self.field(r, "with Z formula units", self.z_var, 8)
        self.classical_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="Without relativistic correction", variable=self.classical_var,
                        command=self.schedule).pack(side="left", anchor="s")
        self.msg = self.message()
        self.table = Table(self.body)
        self.table.pack(fill="x")
        self.plot = Plot(self.body)
        self.plot.pack(fill="both", expand=True, pady=(10, 0))

    def update_results(self) -> None:
        self.say(self.msg, "")
        try:
            voltages = [_number(v, "the voltages") for v in self.voltages_var.get().replace(",", " ").split()]
            if not voltages or min(voltages) <= 0:
                raise ValueError("Please enter positive acceleration voltages.")
            comp = chemistry.parse_formula(self.formula_var.get())
            z, a = chemistry.average_atomic_number(comp), chemistry.average_atomic_weight(comp)
            rho = _number(self.density_var.get(), "the density", required=False)
            volume = _number(self.volume_var.get(), "the cell volume", required=False)
            units = _number(self.z_var.get(), "Z", required=False)
            if volume and units:
                rho = chemistry.density_from_cell(comp, units, volume)
            if not rho or rho <= 0:
                raise ValueError("The density is needed: give it, or the cell volume with Z.")
        except ValueError as exc:
            self.say(self.msg, str(exc))
            self.table.show_rows([])
            self.plot.clear()
            return
        relativistic = not self.classical_var.get()
        rows = [("average Z", f"{z:.3f}", ""), ("average atomic weight A", f"{a:.3f}", "g/mol"),
                ("density ρ", f"{rho:.4f}", "g/cm³")]
        for v in voltages:
            r = float(physics.kanaya_okayama(v * 1000, z, a, rho, relativistic=relativistic)) * 1e6
            rows.append((f"range at {v:g} kV", calc.fmt(r), "µm"))
        self.table.show_rows(rows)
        self.plot.draw(range_figure, z, a, rho, voltages, relativistic=relativistic)


# ------------------------------------------------------------------------------------------ the tab
PAGES = (("particle", ParticlePage), ("bragg", BraggPage), ("detector", DetectorPage),
         ("composition", CompositionPage), ("formfactors", FormFactorPage), ("range", RangePage))
TAB_TEXT = {"particle": "Particles", "bragg": "Bragg", "detector": "Detector / Aperpixel", "composition": "Composition",
            "formfactors": "Form factors", "range": "Interaction range"}


class PhysicsTab(ttk.Frame):
    kind = "physics"
    title = "Physics"

    def __init__(self, parent, app: "App"):
        super().__init__(parent)
        self.app = app
        self.wavelength: Optional[float] = None        # Angstrom, from the particle page
        self.book = ttk.Notebook(self)
        self.book.pack(fill="both", expand=True, padx=4, pady=4)
        self.pages: Dict[str, Page] = {}
        for key, cls in PAGES:
            page = cls(self.book, self)
            self.book.add(page, text=TAB_TEXT[key])
            self.pages[key] = page
        for page in self.pages.values():
            page.refresh()

    def show(self, key: str) -> Page:
        self.book.select(self.pages[key])
        return self.pages[key]

    def wavelength_changed(self, wavelength: float, particle: str) -> None:
        """The particle page has a new wavelength: pages that follow it take it over (the detector page only
        for electrons)."""
        self.wavelength = wavelength
        for key in ("bragg", "detector"):
            page = self.pages.get(key)
            if page is None:
                continue
            follows = page.wavelength_follows(particle) if key == "detector" else page.follow
            if follows:
                page.set_wavelength(wavelength)

    def on_theme_changed(self) -> None:
        for page in self.pages.values():
            page.apply_colors()
            page.refresh()

    def on_session_changed(self) -> None:
        pass
