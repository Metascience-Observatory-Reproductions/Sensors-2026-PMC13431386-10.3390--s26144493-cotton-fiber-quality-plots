"""Overlay the generated values on Figures 7 and 9 of the article PDF.

For each figure: one image of the figure as published (left in Figure 7, above in the wide Figure 9),
one of the same crop with
  - a red ring around every published dot that replay.py reproduces,
  - a black + at each generated value, at the position given by the axis calibration of axes.csv
    (both axes in Figure 7, score and row position in Figure 9),
  - a grey ring around every extracted dot that is not reproduced (none in these two figures),
  - a label on each reproduced group (seed, draws, constants).
Also writes two close-ups. Needs PyMuPDF, NumPy and matplotlib; run replay.py first (it writes compare.csv).

Run:  python make_overlays.py     ->  overlays/figure_7_overlay.png, figure_9_overlay.png and two zoom_ images
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from replay import SIGMA, TOL7, TOL9, TOL9Y  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26144493.pdf"
DOTS = HERE / "Sensors-2026-PMC13431386-10.3390--s26144493-cotton-fiber-quality-plots.csv"
OUT = HERE / "overlays"
ZOOM = 6          # render scale, pixels per pt
RED = "#d62728"
PANELS7 = ["Random Forest", "XGBoost", "ResNet50", "Swin Transformer", "GRU", "Temporal Transformer",
           "Early Fusion", "Cross-Attention Fusion", "Proposed Method"]


def render(page, clip, zoom=ZOOM):
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def load():
    axes = {(r["figure"], r["panel"], r["axis"]): (float(r["a"]), float(r["b"])) for r in csv.DictReader(open(HERE / "axes.csv"))}
    cmp = {(r["figure"], r["panel"], r["series"], int(r["dot"])): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    pts = []
    for r in csv.DictReader(open(DOTS)):
        c = cmp.get((r["figure"], r["panel"], r["series"], int(r["dot"])))
        p = {"figure": r["figure"], "panel": r["panel"], "series": r["series"], "x": float(r["x_pt"]),
             "y": float(r["y_pt"]), "ok": False, "xg": None, "yg": None, "diff": None}
        if c:
            ax, ay = axes[(r["figure"], r["panel"], "x")], axes[(r["figure"], r["panel"], "y" if r["figure"] == "Figure 7" else "y (row index)")]
            tx, ty = (TOL7, TOL7) if r["figure"] == "Figure 7" else (TOL9, TOL9Y)
            dx, dy = float(c["x_diff"]), float(c["y_diff"])
            p["ok"] = abs(dx) <= tx and abs(dy) <= ty
            p["xg"] = (float(c["x_generated"]) - ax[0]) / ax[1]
            p["yg"] = (float(c["y_generated"]) - ay[0]) / ay[1]
            p["diff"] = max(abs(dx) / tx, abs(dy) / ty) * 0 + max(abs(dx), abs(dy))
            p["dx"], p["dy"] = abs(dx), abs(dy)
        pts.append(p)
    return pts


def legend(fig_):
    handles = [Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
               Line2D([], [], ls="", marker="+", color="black", label="generated value"),
               Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced")]
    fig_.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)


def mark(ax, rows, ring=60, plus=22, lw=0.7):
    ok = [r for r in rows if r["ok"]]
    other = [r for r in rows if not r["ok"]]
    if other:
        ax.scatter([r["x"] for r in other], [r["y"] for r in other], s=ring, facecolors="none", edgecolors="0.55", linewidths=lw)
    ax.scatter([r["x"] for r in ok], [r["y"] for r in ok], s=ring, facecolors="none", edgecolors=RED, linewidths=lw)
    ax.scatter([r["xg"] for r in ok], [r["yg"] for r in ok], s=plus, marker="+", color="black", linewidths=lw)


def label(ax, x, y, text, size=5.5, ha="left", va="bottom"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=RED,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.4, alpha=0.92))


def two_panels(img, clip, stacked):
    n = (2, 1) if stacked else (1, 2)
    w = 14 if not stacked else 11
    h = w * clip.height * (2 if stacked else 1) / (clip.width * (1 if stacked else 2)) + 1.0
    fig_, axes = plt.subplots(*n, figsize=(w, h), dpi=130)
    for ax in axes:
        ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    return fig_, axes


def figure7(doc, pts):
    rows = [p for p in pts if p["figure"] == "Figure 7"]
    page = doc[17]
    xs = [p["x"] for p in rows]
    ys = [p["y"] for p in rows]
    clip = fitz.Rect(166.4 - 4, 334.3 - 4, 559.3 + 4, 727.3 + 4)
    fig_, axes = two_panels(render(page, clip), clip, stacked=False)
    n_ok = sum(p["ok"] for p in rows)
    axes[0].set_title("Figure 7 as published", fontsize=11)
    axes[1].set_title(f"Figure 7: {n_ok} of {len(rows)} dots reproduced by NumPy RandomState(42 to 50).normal()", fontsize=10)
    mark(axes[1], rows, ring=26, plus=9, lw=0.5)
    for k, name in enumerate(PANELS7):
        pr = [p for p in rows if p["panel"] == name]
        # lower right corner of the panel: panel boxes are 110.1 x 108.0 pt on a 131 / 131 pt grid
        col, row = k % 3, k // 3
        x0, y1 = 182.2 + 131.05 * col, 450.6 + 131.05 * row
        label(axes[1], x0 + 109, y1 - 3, f"seed {42 + k}\ny = 25 + 5 z (draws 0-199)\nx = y + {SIGMA[k]:.4f} z' (200-399)",
              size=4.6, ha="right")
    legend(fig_)
    mx = max(max(p["dx"], p["dy"]) for p in rows if p["ok"])
    fig_.text(0.5, 0.045, f"largest |published - generated| in this figure: {mx:.5f} axis units "
              f"(tolerance {TOL7}); 4 of 1800 generated points lie outside the figure canvas and have no dot",
              ha="center", fontsize=8, color="0.3")
    fig_.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.09, wspace=0.02)
    fig_.savefig(OUT / "figure_7_overlay.png")
    plt.close(fig_)

    # close-up: the Proposed Method panel
    pr = [p for p in rows if p["panel"] == "Proposed Method"]
    zc = fitz.Rect(444.3 - 14, 604.7 - 6, 554.3 + 8, 712.7 + 18)
    zimg = render(page, zc, 9)
    fz, az = plt.subplots(figsize=(7, 7 * zc.height / zc.width + 0.5), dpi=140)
    az.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    mark(az, pr, ring=70, plus=30, lw=0.6)
    az.set_xlim(zc.x0, zc.x1)
    az.set_ylim(zc.y1, zc.y0)
    az.axis("off")
    az.set_title("Figure 7, Proposed Method (close-up): red ring = published dot, black + = generated value\n"
                 "seed 50, y = 25 + 5 z, x = y + 1.8380 z'", fontsize=7)
    fz.tight_layout()
    fz.savefig(OUT / "figure_7_zoom_proposed-method.png")
    plt.close(fz)


def figure9(doc, pts):
    rows = [p for p in pts if p["figure"] == "Figure 9"]
    page = doc[20]
    clip = fitz.Rect(40, 575, 556, 730)
    fig_, axes = two_panels(render(page, clip), clip, stacked=True)
    n_ok = sum(p["ok"] for p in rows)
    axes[0].set_title("Figure 9 as published", fontsize=11)
    axes[1].set_title(f"Figure 9: {n_ok} of {len(rows)} dots reproduced by NumPy RandomState(42): "
                      f"normals for the score, then uniforms for the row jitter", fontsize=10)
    mark(axes[1], rows, ring=22, plus=10, lw=0.5)
    for k, (name, x0) in enumerate((("Maturity Macro-F1", 166.7), ("Harvest Acc.", 299.8), ("Fiber R2", 432.9))):
        label(axes[1], x0 + 59, 591.5 - 3, f"{name}: draws {140 * k}-{140 * k + 139}\nscore = Table 5 mean + sd z",
              size=5.5, ha="center")
    legend(fig_)
    mx = max(max(p["dx"], p["dy"]) for p in rows if p["ok"])
    fig_.text(0.5, 0.045, f"largest |published - generated|: {max(p['dx'] for p in rows):.1e} score units, "
              f"{max(p['dy'] for p in rows):.1e} row units", ha="center", fontsize=8, color="0.3")
    fig_.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.07, hspace=0.12)
    fig_.savefig(OUT / "figure_9_overlay.png")
    plt.close(fig_)

    # close-up: Maturity Macro-F1, "w/o multimodal fusion" (includes the outlying dots)
    pr = [p for p in rows if p["panel"] == "Maturity Macro-F1" and p["series"] == "w/o multimodal fusion"]
    xs, ys = [p["x"] for p in pr], [p["y"] for p in pr]
    zc = fitz.Rect(min(xs) - 10, min(ys) - 8, max(xs) + 10, max(ys) + 8)
    zimg = render(page, zc, 24)
    fz, az = plt.subplots(figsize=(8, 8 * zc.height / zc.width + 0.6), dpi=130)
    az.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    mark(az, pr, ring=120, plus=50, lw=0.8)
    az.set_xlim(zc.x0, zc.x1)
    az.set_ylim(zc.y1, zc.y0)
    az.axis("off")
    az.set_title("Figure 9, Maturity Macro-F1, w/o multimodal fusion (close-up): red ring = published dot, "
                 "black + = generated value\nscore = 0.873 + 0.010 z (draws 60-79), row = 3 + uniform(-0.1, 0.1)",
                 fontsize=7)
    fz.tight_layout()
    fz.savefig(OUT / "figure_9_zoom_maturity-wo-multimodal-fusion.png")
    plt.close(fz)


def main():
    OUT.mkdir(exist_ok=True)
    pts = load()
    doc = fitz.open(PDF)
    figure7(doc, pts)
    figure9(doc, pts)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
