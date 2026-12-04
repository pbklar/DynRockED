"""Draw the DynRockED logo: the green square and black italic lettering of JANA2020 ('Dyn R ED' set like
'20 J 20') over the fan of green vanes of PETS2.

    python docs/logo/make_logo.py        # writes docs/logo/dynrocked.svg, .png (512 px), .ico
                                         # and src/dynrocked/gui/assets/logo.png (window icon)
Needs matplotlib and Pillow.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
JANA_GREEN = "#1ca000"
PETS_GREENS = ["#019934", "#00b334", "#00ce3b", "#09ef57", "#5cf88c", "#a8fcc0"]   # outer -> inner
OUTLINE = "#0b4d00"
SERIF = ["Times New Roman", "DejaVu Serif", "serif"]


def vane(side: int, k: int) -> MPath:
    """One vane of the fan; k = 0 is the outermost. Coordinates: square from 0 to 100."""
    x = 50 + side * (43 - 6.6 * k)                     # outer edge of the vane
    w = 5.6                                            # width; the inner edge is the higher, pointed one
    top = 56 + 6.5 * k                                 # outer vanes are shorter ...
    bottom = 32 - 4.2 * k                              # ... and end higher: the fan closes at the bottom middle
    foot = (50 + side * 2.5, 8)
    verts = [(x, top), (x - side * w, top + 8), (x - side * w, bottom + 3), foot, (x, bottom), (x, top)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.CLOSEPOLY]
    return MPath(verts, codes)


def draw(size_in: float = 5.12):
    fig = plt.figure(figsize=(size_in, size_in), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_alpha(0)
    ax.add_patch(FancyBboxPatch((3, 3), 94, 94, boxstyle="round,pad=0,rounding_size=12",
                                facecolor=JANA_GREEN, edgecolor=OUTLINE, linewidth=2.5))
    for k in range(6):                                   # PETS2: fan of vanes, brighter toward the middle
        for side in (-1, 1):
            ax.add_patch(PathPatch(vane(side, k), facecolor=PETS_GREENS[k], edgecolor=OUTLINE,
                                   linewidth=1.0, alpha=0.95, joinstyle="miter"))
    style = dict(color="black", family=SERIF, style="italic", weight="bold")
    ax.text(50, 47, "R", fontsize=215 * size_in / 5.12, ha="center", va="center", **style)       # JANA: the J
    ax.text(8, 89, "Dyn", fontsize=40 * size_in / 5.12, ha="left", va="top", **style)            # JANA: 20
    ax.text(93, 9, "ED", fontsize=44 * size_in / 5.12, ha="right", va="bottom", **style)         # JANA: 20
    return fig


def main():
    from PIL import Image
    plt.rcParams["svg.fonttype"] = "path"                # letters as outlines: same look without the fonts
    fig = draw()
    fig.savefig(HERE / "dynrocked.svg", transparent=True)
    fig.savefig(HERE / "dynrocked.png", dpi=100, transparent=True)
    fig.savefig(HERE / "dynrocked_1024.png", dpi=200, transparent=True)
    plt.close(fig)
    big = Image.open(HERE / "dynrocked_1024.png").convert("RGBA")
    big.save(HERE / "dynrocked.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    assets = ROOT / "src" / "dynrocked" / "gui" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    big.resize((128, 128), Image.LANCZOS).save(assets / "logo.png")
    (HERE / "dynrocked_1024.png").unlink()
    print("written:", *sorted(p.name for p in HERE.glob("dynrocked.*")), assets / "logo.png")


if __name__ == "__main__":
    main()
