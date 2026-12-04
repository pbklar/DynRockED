# DynRockED
Tools related to dynamical refinement using the pipeline PETS2 + JANA2020.

<img src="docs/logo/dynrocked.png" alt="DynRockED logo" width="128" align="right">

Electron-diffraction toolkit; successor of DynRock. Reusable core, command line tools and a tkinter GUI built around
the loaded JANA job (and PETS2 jobs, reflection profiles and simulated rocking curves). Works with files of
[PETS2](http://pets.fzu.cz) and [JANA2020](http://jana.fzu.cz); it is not part of either program.

## Install
```
pip install "dynrocked[gui] @ git+https://github.com/<user>/DynRockED.git"
dynrocked-gui                  # the GUI
dynrocked tools                # the command line tools
```
For development: `git clone`, then `pip install -e .[gui,dev]` in the folder and `pytest`.

## Layout
```
src/dynrocked/
  core/   datasets, session, diffraction maths, lattice, statistics, constants, chemistry (formulae, composition),
          physics (electrons), particles (kinematics, Bragg, detector), formfactors (+ _xray.py: X-ray
          coefficients)   (no GUI, no printing)
  io/     readers/writers: jana.py (m42, m83, m90/m95), m50.py, m40.py, ref.py, jana_format.py, rocking.py (rocking-curve
          job + .allint), pets.py (cif_pets, also modulated), pts.py (PETS2 jobs: settings, cell list, Laue class,
          distortions, image list, related files), rprof.py (*.rprofall/*.rprofstr profiles), xplor.py, vesta.py, registry.py
  ops/    pure operations: derive, rfactors, geometry, filtering, rocking, pipeline, status,
          plotdata (what gets plotted), symmetry, merged_stats, absstructure, jana_jobs, cifupdate, xplor_ops,
          orientation, distortions, pts_smooth, virtual_frames, calculators (Physics tab), pointgroups (Laue
          classes, centrings), completeness (combined PETS2 data sets), tracker (git snapshots of a PETS2 folder)
  plotting/  figure builders (matplotlib Figure in, PNG/SVG/PDF or Tk canvas out); imported lazily
  tools/  tool framework: params.py (parameter dataclasses), spec.py (@tool), registry.py (+ plug-ins)
          builtin/ the shipped tools
  cli/    generate.py builds argparse commands from tool specs; main.py
  gui/    tkinter app: app.py (window, menus), form.py (form from parameter dataclass), session_tree.py,
          logpane.py, tool_dialog.py, physics_view.py (Physics tab), completeness_view.py, tracker_view.py,
          plot/rocking/orientation/distortion views, tasks.py (worker thread), uiqueue.py (thread -> UI), theme.py, settings.py
tests/    pytest; test_old_vs_new.py compares against numbers produced by the OLD DynRock code
test_data/ 6-Lens JANA job, e21 PETS2 job, L-alanine PETS2 workshop job (reference for the completeness)
docs/     adding_a_tool.md
```
Rule: `core`, `io`, `ops`, `tools`, `cli` never import tkinter/wx/matplotlib at start-up (enforced by a test);
only `gui` knows tkinter, and `dynrocked gui` imports it lazily. matplotlib is only imported by `plotting`
(which the plot tools and the GUI plot tabs load on demand).

## Use
```
pip install -e .[dev]          # or just run from this folder: set PYTHONPATH=src
dynrocked tools                                         # list tools
dynrocked jana frame-check Job.m40                    # R per frame; suggests frames to switch off (--apply writes the m42)
dynrocked jana thickness-batches Job.m40 -n 9          # thickness batches by 1/cos(alpha) (--apply writes the m42)
dynrocked jana from-pets Job.m40 -c Pos1_dyn.cif_pets  # new job from the loaded job + PETS data, in Pos1's folder/Job/
dynrocked jana update-cif Job.m40 --preset eldico-ed1  # Job.cif (from JANA's CIF make) -> Job_updated.cif
dynrocked jana abs-structure Job.m40                   # Z score of Job.m83 against Job_INV.m83 (Klar et al. 2023)
dynrocked jana merged-r Job.m40                        # R factors after merging symmetry equivalents (Job.m50, Job.m83)
dynrocked jana shell-stats Job.m40 -n 10               # completeness, redundancy, <I/s> by resolution shell (--spacing volume)
dynrocked jana ref-summary [FOLDER] --recursive        # R factors of all .ref files -> FOLDER/R-factors.csv
dynrocked rocking simulate Job.m42 -f 10 -n 41         # rocking-curve simulator: Job_RCb1f10.m42/.m50 (cycles 0); run it in
                                                   # Jana2006 (Jana2020 writes no .allint files) -> Job_RCb1f10_001..041.allint
dynrocked rocking simulate Job.m42 -f 10 --load       # reads the .allint files as a block (Icalc only, no Iobs)
dynrocked xplor stats map.xplor --plot hist.png                     # sigma, RMSD, e/A (also: xplor vesta, xplor cut)
dynrocked pets cell *.cif_pets                                      # unit cells and a*, b*, c* angles
dynrocked pets orientations A_dyn.cif_pets B_dyn.cif_pets -o orient.png   # 3D overlay + pole figure (preferred orientation)
dynrocked pets distortions Job.pts2 -o dist.png                     # PETS2 distortion model (--interactive: sliders)
dynrocked pets smooth-centers Job.pts2 -c xcenter ycenter -n 2 --plot fit.png
dynrocked pets virtual-frames -m 10 -s 5 --real 12                  # virtual <-> real frame numbers
dynrocked pets aperpixel -c cheetah -L 830 -U 200                   # Aperpixel = pixel size / (λ L); camera models, -b binning
dynrocked pets aperpixel -c cheetah -w 0.0251 --aperpixel 0.005284 --a-pets 4.8674 --a-ref 5.65   # camera length, correction
dynrocked pets completeness A/A.pts2 B/B.pts2 --plot c.png          # combined completeness (Laue class, centring as PETS2)
dynrocked pets track JOBFOLDER -m "new omega"                       # snapshot of the data reduction (git, JOBFOLDER/_track.git)
dynrocked pets track JOBFOLDER --log                                # history with cell and statistics; also --compare,
                                                                # --status, --show-log [--rev N]
dynrocked physics particle 120 200 300 --pixel-size 14 --camera-length 500   # λ, v, γ, σ (+ aperpixel)
dynrocked physics particle 1.8 -p neutron -g wavelength                         # also proton, alpha, ions, photon
dynrocked physics bragg 2 -g d -w 0.0251 ; dynrocked physics detector -p 14 -L 500 -w 0.0251 -n 300
dynrocked physics composition "CuSO4·5H2O" -m 10 -V 1000 -Z 4                   # atom/weight %, masses, density
dynrocked physics formfactor Si O -r both --plot f.png ; dynrocked physics contrast Si Al --plot c.png
dynrocked physics interaction-range 30 100 --formula "K Al3 Si3 O12 H2" --cell-volume 950 --z-units 4
dynrocked plot reflections test_data/6-Lens.m40 -x Fo -y Fc -o fo_fc.png          # needs matplotlib
dynrocked plot reflections test_data/6-Lens.m40 -x g -y R-factor --bin 100 -w "g 0 1.3" -o r_g.png --theme dark
dynrocked plot frames test_data/6-Lens.m40 test_data/e21-crot-030_dead_dyn.cif_pets --all-blocks -x alpha -y scale -o scale.svg
dynrocked plot profile test_data/6-Lens.m40 --hkl "-4 3 -16" -x Sg -y Io -o profile.png
python -m pytest
```
`dynrocked plot ...` and `Session.load` also read PETS2 jobs (`*.pts2`) and reflection profiles (`*.rprofall`, all
reflections, `*.rprofstr`, strong ones), e.g. `dynrocked plot profile Job.rprofstr --hkl "-7 -14 9" -x Sg -y Io`.
The JANA tools take the job as FILE (any of its files) and find the other files by changing the extension; `--json` prints machine-readable results.
```python
from dynrocked import Session
s = Session(); s.load("test_data/6-Lens.m40")
ds = s.datasets[1]; ds.reflections[["h", "k", "l", "Fo", "Fc", "Sg", "RSg"]].head()
```

## GUI
```
pip install -e .[gui]          # adds matplotlib (plots) and sv-ttk (modern light/dark theme)
dynrocked gui [FILE ...]           # or: python -m dynrocked.gui, or the dynrocked-gui launcher after installation
```
The GUI centres on the loaded JANA job: opening a job (any of its files) shows a frame plot and a reflection plot
(View ▸ "Open plots when a JANA job is loaded"); frames are labelled "Virtual Frame ID" (continuous rotation) or
"Frame ID" (precession). The JANA tools use the selected job and find its other files themselves; forms come
prefilled (e.g. `Job_updated.cif`, the job folder for the R-factor summary); the Z score runs at once when
`Job_INV.m83` exists. "Check frames" and "Thickness batches" show a live plot while the parameters change and write
the job's m42 only after Apply and a confirmation (the old file stays as `Job.m42.bak`).
The Overview shows the full path of the selected block; for JANA jobs also which of m40, m42, m50, m80, m83, m90, m95
and ref exist (green ✓) or are missing (red ✗), re-checked when the block or the tab is selected.
PETS2 menu (also in File): "Open PETS2 job(s)…" (one or several *.pts2 files) and "Open PETS2 jobs in folder (with
subfolders)…" (every *.pts2 found). A PETS2 job shows its cell, centring and Laue class (from the cell list in the
*.pts2 or <job>_petsdata/<job>.celllist); its orientation matrix goes into Plot ▸ Orientations and `pets cell`.
PETS2 ▸ "Completeness of the loaded PETS2 jobs…": one row per job (click to switch it on/off), "Recalculate" gives
the combined completeness by resolution shell (equal-volume shells as in PETS2 or equal width), each job alone and the
unique reflections only that job contributes, with a plot; Laue class and centring default to those PETS2 used
(override: e.g. a lower Laue class). It reads <job>.cif_pets (main reflections; else <job>_dyn.cif_pets) and checks
that the cells agree; the jobs must be indexed in the same setting.
PETS2 ▸ "Track data reduction…" (or right-click a PETS2 job): snapshots of the job folder (*.pts2, cell list, cml,
logs; git in <job folder>/_track.git) with a note; the table lists completeness, Nobs/Nall/Nthr, Rint(obs),
Rint(all) and CC1/2 (if PETS2 wrote it) of every snapshot, the plot completeness and Rint(obs); select a snapshot for
its whole "Statistics for Laue class" block and message; "Compare statistics" as `track --compare`. "Monitor" checks
the *.pts2 time stamp every N seconds (default 60) and takes a snapshot whenever PETS2 saved the job.
"Plot images" of a PETS2 job plots the image list (angles, dalpha = alpha - alphaorig, dbeta = beta - betaorig, scale, distortion parameters, ...) and leaves out images
with useforcalc 0; older *.pts2 files without `imagelistheader` are read too. The session tree groups the blocks
(JANA jobs, PETS2 jobs, cif_pets, reflection profiles, rocking curves); right-click a block for the tools made for it
(PETS2 jobs: distortion viewer, smoothing of the image list, virtual frames prefilled from the job, and the
cif_pets/rprof files next to the job; JANA jobs: the JANA tools and the rocking-curve simulator), its plots,
duplicate and remove. Overview, log, Tools menu built from the registry.
Physics tab (always there): particle properties (λ, v, γ, σ for electrons, neutrons, protons, ions, photons), Bragg
angle and detector calibration / PETS2 Aperpixel with camera models and binning (both follow the particle λ until
edited), composition and density from a formula
(adducts `·`, brackets), electron/X-ray form factors and the contrast of two elements, interaction range.
Plot menu / right-click ▸ Plot …: reflection, frame and profile plots (profiles only for *.rprof files and simulated
rocking curves; "With Icalc" overlays the calculated profile) open as notebook tabs (several blocks, "Add series"
to overlay, filter and bin like the CLI, log axes, zoom/save toolbar, light/dark follows the theme; middle-click or
"Close tab" closes). The tabs use the same figure builders as `dynrocked plot ...`.
Plot ▸ "Orientations of crystals": a*, b*, c* of all loaded crystals as rotatable 3D overlay plus equal-area pole figure
(load many cif_pets files; clusters show preferred orientation). Plot ▸ "PETS2 distortions…": the plots in the tab, the
parameter sliders in their own window (ties of the elliptical/parabolic terms, reset, shapes).
Tools ▸ Rocking curves ▸ "Rocking-curve simulator": "Write JANA job" copies the job (m50 with `cycles 0`); after
Jana2006 has run it, "Read .allint files as block" adds the calculated rocking curves as a block with a profile plot.
Plot ▸ "Rocking curves of a JANA job…": choose the job written by the simulator (after Jana2006 has run it); the tab
lists the reflections by |Sg| (optionally only the usable ones), shows an overview grid or the detail plot of the
selected reflection (list, hkl entry), and saves the profiles as CSV.
Every tool opens a form generated from its parameter dataclass, with live validation and the equivalent
command line (Copy). Tools and file loading run in a worker thread; the theme (light/dark) and recent files are
remembered in `%APPDATA%\dynrocked\settings.json`. Without sv-ttk the built-in ttk theme is used.

## Adding tools
One parameter dataclass + one function with `@tool`; it appears as CLI command (and later GUI form).
Other packages plug in through the `dynrocked.tools` entry point. See `docs/adding_a_tool.md`.

## Status
Done: datasets/session, vectorised maths, m42/m83/m90/m95 + cif_pets reading, cif_pets writing, derived columns,
R factors, reflection geometry, tool framework with generated CLI and GUI hooks (prefill, direct run, live preview);
tools `jana ...`, `plot ...`, `rocking ...`, `pets ...`, `xplor ...`, `physics ...`; PETS2 jobs (*.pts2) and
reflection profiles (*.rprofall/*.rprofstr) as blocks; GUI (grouped session tree, overview, log, generated tool forms,
preview dialogs, plot tabs, rocking-curve, orientation and distortion tabs, Physics tab, PETS2 completeness and tracker
tabs). 199 tests (GUI tests need a display and skip without one; tracker tests need git).
Checked against PETS2: the completeness of the L-alanine workshop job (Nobs 1036, Nall 1145, redundancy 3.01 as in
its logfi; Nthr 2060 vs 2055 because PETS2 counts with its own cell) and of a quartz job (Nthr 735 as in PETS2).
Removed as obsolete (December 2026): the tools status, export cif_pets, export for completeness (JANA does it now),
merge frames, apply scales, filter, geometry update, and the edout m42 update (replaced by `jana frame-check`), together
with the library code for merging frames, applying scales and the completeness export. `dynrocked.ops.filtering` and
`dynrocked.ops.geometry` stay (the plots and the loading pipeline use them); loading, R factors and geometry are compared
with numbers from the old code (`tests/reference/old_dynrock_baseline.json`, which still holds the old merge, scale
and completeness results as records).

Ported from the later scripts (`jana ...`, `xplor ...`, `pets ...`, `physics ...`): see `dynrocked tools`.
From `_PETStools`: `track.py` is `dynrocked pets track` (same repository layout `_track.git`, so existing histories
carry on; the snapshot summary also reads the cell from `*.celllist`), the Aperpixel notebook is `pets aperpixel`. Checked against
real data: R factors, GOF and cell of the 6-Lens job against its .ref file; electron physics and interaction ranges
against the numbers in the notebooks; form factors against ITC values. `M83_completeness.py` was an earlier copy of
`M83_RRR.py` (both are `jana merged-r`); `M83_stats.py` was an unfinished fragment, `jana shell-stats` implements its
description. `XPLOR_histogram.py` is `xplor stats --csv`.

Removed in December 2026 as well: `rocking process` (profiles of the simulated job are now a block: Plot ▸ profile or
the rocking-curve tab), `physics wavelength` (now `physics particle`), `physics formula` (now `physics composition`).

Not yet ported from DynRock: m80/dyntmp/ptsopt readers, orientation smoothing of frames.
Limits: the JANA jobs written by `rocking simulate` / `jana from-pets` have not been run in JANA (no JANA here); the
.allint reader is tested with simulated files. Built-in form factors: Peng et al. up to s = 2 1/A for electrons, ITC Table 6.1.1.4 for X-rays; `physics interaction-range` needs a density
(the element table `PSE.csv` of the notebook was not read). Plots have no click-on-point info (hkl, frame) yet.
`tests/reference/make_old_baseline.py` regenerates the old-code reference numbers (needs the DynRock folder).
