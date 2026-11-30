"""Draw the proposed source model; schematic tiles are illustrative."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(16.8, 8.3))
fig.subplots_adjust(left=0.015, right=0.985, top=0.98, bottom=0.02)
ax.set(xlim=(0, 17), ylim=(0, 8.5), aspect="equal")
ax.axis("off")
ink = "#182e40"
teal = "#267f78"
blue = "#266895"
orange = "#b74b16"
gray = "#526472"


def txt(x, y, s, size=11, **kw):
    ax.text(x, y, s, fontsize=size, color=kw.pop("color", ink), va="center", **kw)


def box(x, y, w, h, title, detail, accent=blue, new=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=.11",
            lw=1.6,
            ec=accent,
            fc=("#fff3e7" if new else "#f1f6f8"),
            zorder=3,
        )
    )
    txt(x + 0.15, y + h * 0.67, title, 13, weight="bold", color=accent, zorder=4)
    txt(x + 0.15, y + h * 0.27, detail, 9.4, zorder=4)


def path(points, color=gray, dashed=False):
    for (x, y), (xx, yy) in zip(points[:-2], points[1:-1]):
        ax.plot([x, xx], [y, yy], c=color, lw=1.8, ls="--" if dashed else "-", zorder=1)
    ax.add_patch(
        FancyArrowPatch(
            points[-2],
            points[-1],
            arrowstyle="-|>",
            mutation_scale=12,
            lw=1.8,
            color=color,
            ls="--" if dashed else "-",
            zorder=2,
        )
    )


def tile(x, y, kind):
    n = 25
    yy, xx = np.mgrid[-1 : 1 : complex(n), -1 : 1 : complex(n)]
    radius = np.hypot(xx + 0.12, yy - 0.09) + 0.13 * np.sin(4 * xx + 5 * yy)
    if kind == "vi":
        a = 0.4 * np.sin(6 * xx + 3 * yy) + np.exp(-(((radius - 0.55) / 0.16) ** 2))
        cmap = "cividis"
    elif kind == "hist":
        a = np.clip(radius - 0.56, 0, 0.65)
        cmap = "PuBuGn"
    else:
        a = np.exp(-(((radius - 0.62) / 0.11) ** 2)) * (
            0.52 + 0.45 * np.cos(2 * xx - 3 * yy)
        )
        cmap = "Oranges"
    for i in (2, 1):
        ax.add_patch(
            Rectangle(
                (x + 0.09 * i, y + 0.09 * i),
                0.82,
                0.82,
                fc="#edf2f2",
                ec="#91a3af",
                lw=0.8,
            )
        )
    ax.imshow(
        a,
        extent=(x, x + 0.82, y, y + 0.82),
        origin="lower",
        cmap=cmap,
        interpolation="nearest",
        zorder=2,
    )


txt(0.22, 8.05, "Where will the fire spread tomorrow?", 26, weight="bold")
txt(
    0.25,
    7.55,
    "TS-SatFire  /  Four observed days  /  One next-day growth map",
    13,
    color=gray,
)
ax.plot([0.2, 16.8], [7.2, 7.2], c="#ccd6d9", lw=1)
tile(0.25, 5.66, "vi")
box(1.52, 5.63, 2.35, 0.95, "Day + night inputs", "256 × 256 · four dates")
box(4.46, 5.63, 2.27, 0.95, "Frozen ViT", "4 × 4 pixel patches")
box(7.50, 6.16, 2.83, 0.85, "AF and BA heads", "Two maps on the input grid")
box(
    7.50,
    4.78,
    2.83,
    0.94,
    "Pre-head features",
    "64 × 64 grid → 256 × 256",
    orange,
    True,
)
box(11.25, 5.52, 2.15, 1.00, "Visual features V", "Local CNN projection")
path([(3.93, 6.12), (4.4, 6.12)])
path([(6.79, 6.14), (7.05, 6.14), (7.05, 6.59), (7.43, 6.59)])
path([(6.79, 5.95), (7.05, 5.95), (7.05, 5.23), (7.43, 5.23)], orange)
path([(10.4, 6.59), (10.78, 6.59), (10.78, 6.26), (11.18, 6.26)])
path([(10.4, 5.24), (10.78, 5.24), (10.78, 5.79), (11.18, 5.79)], orange)
tile(0.25, 3.43, "hist")
box(1.52, 3.33, 2.93, 1.10, "Boundary history", "Distances + recorded advance", teal)
box(5.3, 2.82, 3.34, 0.90, "Local kriging", "Advance estimate + variance", orange, True)
box(9.48, 3.75, 2.75, 0.92, "Boundary features H", "Local CNN projection", teal)
path([(4.51, 4.11), (9.42, 4.11)], teal)
path([(4.51, 3.70), (4.83, 3.70), (4.83, 3.28), (5.24, 3.28)], orange, True)
path([(8.7, 3.28), (9.03, 3.28), (9.03, 3.94), (9.42, 3.94)], orange, True)
box(1.52, 1.66, 2.93, 0.95, "Environment E", "Hotspots, wind, terrain, …", teal)
box(13.72, 3.41, 2.86, 1.30, "Boundary gate", "V × (1 + tanh H) + H + E", orange, True)
path([(13.46, 6.03), (15.15, 6.03), (15.15, 4.77)])
path([(12.29, 4.21), (13.66, 4.21)], teal)
path([(4.51, 2.12), (12.9, 2.12), (12.9, 3.69), (13.66, 3.69)], teal)
path([(15.15, 3.35), (15.15, 2.78)])
tile(14.68, 1.64, "out")
txt(15.17, 1.28, "Next-day growth score", 12, ha="center", weight="bold")
ax.plot([0.2, 16.8], [0.99, 0.99], c="#ccd6d9", lw=1)
txt(0.25, 0.65, "Orange = proposed addition", 11.4, weight="bold", color=orange)
txt(4, 0.65, "Dashed = kriging on/off", 11, color=gray)
txt(8.1, 0.65, "Additive control: V + H + E", 11, color=ink)
txt(
    0.25,
    0.26,
    "Schematic maps. Only observations through the issue day enter the network.",
    9.7,
    color=gray,
)
for ext in ("png", "pdf"):
    fig.savefig(
        Path(__file__).with_name("architecture." + ext), dpi=160, facecolor="white"
    )
