"""Read the plotted dots of Figures 7 and 9 out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as sources/10.3390--s26144493.pdf
(open access, not redistributed with this repository). Writes two CSV files that the other
scripts read:

  axes.csv   per figure panel and axis: value = a + b * pt (fitted to the tick marks and their
             labels), the number of ticks, the largest tick residual; for the nine panels of
             Figure 7 also the edges of the figure canvas (pt)
  fig9_boxes.csv  the 21 boxes of Figure 9: box edges and whisker ends in score units
  <name>.csv one row per plotted dot, in the order in which the PDF draws them:
             figure, page, panel, series, dot, x_pt, y_pt, x_value, y_value

How it works. Both figures are matplotlib graphics. Every dot is a filled circle of eight Bezier
segments; its centre is the centre of its bounding box.
  Figure 7 (page 18): nine scatter panels, "Predicted Value" (x) against "True Value" (y), 10 to 40.
    Dots are light blue (alpha 0.6); the last dot drawn in each panel is its legend key and is
    dropped. matplotlib's PDF backend leaves out markers whose centre is outside the canvas, so a
    panel can have fewer than 200 dots.
  Figure 9 (page 21): three horizontal box plots (Maturity Macro-F1, Harvest Acc., Fiber R2), seven
    variants each, 20 dots per variant. Dots of one variant share a fill colour; the x position is
    the score. The vertical position is the row (0 = top) plus a small jitter; y_value is the row
    index read off the categorical y axis (one tick per variant), e.g. 3.07.
Axes are calibrated from the tick marks (a short line next to a numeric label): value = a + b * pt.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from collections import OrderedDict
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26144493.pdf"
OUT = HERE / "Sensors-2026-PMC13431386-10.3390--s26144493-cotton-fiber-quality-plots.csv"
AXES = HERE / "axes.csv"
BOXES = HERE / "fig9_boxes.csv"

FIG7_PAGE, FIG9_PAGE = 18, 21
FIG7_PANELS = ["Random Forest", "XGBoost", "ResNet50", "Swin Transformer", "GRU", "Temporal Transformer",
               "Early Fusion", "Cross-Attention Fusion", "Proposed Method"]          # row by row
FIG9_PANELS = ["Maturity Macro-F1", "Harvest Acc.", "Fiber R2"]                      # left to right
FIG9_VARIANTS = ["w/o visual masked modeling", "w/o sensor temporal masking",
                 "w/o cross-modal contrastive learning", "w/o multimodal fusion",
                 "w/o growth-stage embedding", "w/o multitask learning", "Full model"]   # top to bottom


def ops(d):
    return "".join(i[0] for i in d["items"])


def drawings(page):
    return [d for d in page.get_drawings(extended=True) if "rect" in d]


def centre(d):
    r = d["rect"]
    return (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2


def tick_marks(ds):
    """Short tick lines of the page: (x0, y0, x1, y1) of each."""
    return [tuple(d["rect"]) for d in ds if d.get("type") == "fs" and ops(d) == "l"]


def label_values(words):
    out = []
    for w in words:
        if re.fullmatch(r"\d+(\.\d+)?", w[4]):
            out.append((((w[0] + w[2]) / 2, (w[1] + w[3]) / 2), float(w[4])))
    return out


def calibrate(pts, vals):
    b, a = np.polyfit(pts, vals, 1)
    return a, b, float(np.abs(a + b * np.asarray(pts) - np.asarray(vals)).max())


def x_axis(ticks, labels, rect):
    """Vertical-line ticks just below the panel, labelled by the number under each."""
    pts, vals = [], []
    for x0, y0, x1, y1 in ticks:
        if x0 == x1 and abs(y0 - rect.y1) < 1.5 and rect.x0 - 1 < x0 < rect.x1 + 1:
            lab = [v for (cx, cy), v in labels if abs(cx - x0) < 3 and rect.y1 < cy < rect.y1 + 14]
            if lab:
                pts.append(x0)
                vals.append(lab[0])
    return pts, vals


def y_axis(ticks, labels, rect):
    pts, vals = [], []
    for x0, y0, x1, y1 in ticks:
        if y0 == y1 and abs(x1 - rect.x0) < 1.5 and rect.y0 - 1 < y0 < rect.y1 + 1:
            lab = [v for (cx, cy), v in labels if abs(cy - y0) < 3 and rect.x0 - 30 < cx < rect.x0]
            if lab:
                pts.append(y0)
                vals.append(lab[0])
    return pts, vals


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    doc = fitz.open(str(PDF))
    dots_out, axes_out = [], []

    # ---------------------------------------------------------------- Figure 7 -----------
    page = doc[FIG7_PAGE - 1]
    ds = drawings(page)
    labels = label_values(page.get_text("words"))
    ticks = tick_marks(ds)
    canvas = next(d["rect"] for d in ds if d.get("type") == "f" and abs(d["rect"].width - d["rect"].height) < 0.5
                  and d["rect"].width > 300)
    bgi = [i for i, d in enumerate(ds) if d.get("type") == "f" and abs(d["rect"].width - 110.1) < 0.2]
    assert len(bgi) == 9
    blue = (0.12156862765550613, 0.46666666865348816, 0.7058823704719543)
    bounds = bgi + [10 ** 9]
    for k, name in enumerate(FIG7_PANELS):
        rect = ds[bgi[k]]["rect"]
        run = [i for i in range(len(ds)) if bounds[k] < i < bounds[k + 1] and ds[i].get("type") == "fs"
               and ops(ds[i]) == "cccccccc" and ds[i].get("fill") and np.allclose(ds[i]["fill"], blue)]
        run = run[:-1]                                   # the last dot drawn is the legend key
        cal = {}
        for axis, fn in (("x", x_axis), ("y", y_axis)):
            pts, vals = fn(ticks, labels, rect)
            cal[axis] = calibrate(pts, vals)
            axes_out.append({"figure": "Figure 7", "page": FIG7_PAGE, "panel": name, "axis": axis,
                             "a": repr(float(cal[axis][0])), "b": repr(float(cal[axis][1])), "n_ticks": len(pts),
                             "max_tick_residual": f"{cal[axis][2]:.2e}",
                             "canvas_x0": f"{canvas.x0:.3f}", "canvas_y0": f"{canvas.y0:.3f}",
                             "canvas_x1": f"{canvas.x1:.3f}", "canvas_y1": f"{canvas.y1:.3f}"})
        for n, i in enumerate(run, 1):
            cx, cy = centre(ds[i])
            dots_out.append({"figure": "Figure 7", "page": FIG7_PAGE, "panel": name, "series": "", "dot": n,
                             "x_pt": f"{cx:.4f}", "y_pt": f"{cy:.4f}",
                             "x_value": f"{cal['x'][0] + cal['x'][1] * cx:.6f}",
                             "y_value": f"{cal['y'][0] + cal['y'][1] * cy:.6f}"})
        print(f"Figure 7 {name}: {len(run)} dots, largest tick residual "
              f"x {cal['x'][2]:.1e}, y {cal['y'][2]:.1e}")

    # ---------------------------------------------------------------- Figure 9 -----------
    page = doc[FIG9_PAGE - 1]
    ds = drawings(page)
    labels = label_values(page.get_text("words"))
    ticks = tick_marks(ds)
    rects = [d["rect"] for d in ds if d.get("type") == "f" and abs(d["rect"].width - 118.5) < 0.2]
    rects.sort(key=lambda r: r.x0)
    assert len(rects) == 3
    dots = [d for d in ds if d.get("type") == "f" and ops(d) == "cccccccc" and d["rect"].width < 2]
    colours = OrderedDict()
    for d in dots:
        colours.setdefault(tuple(round(v, 3) for v in d["fill"]), []).append(d)
    assert len(colours) == 7
    cal, ycal = [], []
    for k, (name, rect) in enumerate(zip(FIG9_PANELS, rects)):
        pts, vals = x_axis(ticks, labels, rect)
        a, b, res = calibrate(pts, vals)
        cal.append((a, b))
        # y axis: categorical, one tick per variant; row index 0 (top) to 6 (bottom)
        ypts = sorted(t[1] for t in ticks if t[1] == t[3] and abs(t[2] - rect.x0) < 1.5 and rect.y0 - 1 < t[1] < rect.y1 + 1)
        assert len(ypts) == 7
        ya, yb, yres = calibrate(ypts, list(range(7)))
        ycal.append((ya, yb))
        axes_out.append({"figure": "Figure 9", "page": FIG9_PAGE, "panel": name, "axis": "y (row index)",
                         "a": repr(float(ya)), "b": repr(float(yb)), "n_ticks": 7,
                         "max_tick_residual": f"{yres:.2e}", "canvas_x0": "", "canvas_y0": "",
                         "canvas_x1": "", "canvas_y1": ""})
        axes_out.append({"figure": "Figure 9", "page": FIG9_PAGE, "panel": name, "axis": "x", "a": repr(float(a)),
                         "b": repr(float(b)), "n_ticks": len(pts), "max_tick_residual": f"{res:.2e}",
                         "canvas_x0": "", "canvas_y0": "", "canvas_x1": "", "canvas_y1": ""})
        print(f"Figure 9 {name}: {len(pts)} ticks, largest tick residual {res:.1e}")
    row_y = []
    for v, (fill, ds_v) in enumerate(colours.items()):
        for k, (name, rect) in enumerate(zip(FIG9_PANELS, rects)):
            sub = [d for d in ds_v if rect.x0 - 3 <= centre(d)[0] <= rect.x1 + 3]
            assert len(sub) == 20, (v, k, len(sub))
            row_y.append((k, v, float(np.mean([centre(d)[1] for d in sub]))))
            for n, d in enumerate(sub, 1):
                cx, cy = centre(d)
                dots_out.append({"figure": "Figure 9", "page": FIG9_PAGE, "panel": name,
                                 "series": FIG9_VARIANTS[v], "dot": n, "x_pt": f"{cx:.4f}", "y_pt": f"{cy:.4f}",
                                 "x_value": f"{cal[k][0] + cal[k][1] * cx:.8f}",
                                 "y_value": f"{ycal[k][0] + ycal[k][1] * cy:.6f}"})
    for k in range(3):    # variant v is drawn in row v from the top: check the colour order
        ys = [y for kk, v, y in sorted(row_y, key=lambda t: t[1]) if kk == k]
        assert ys == sorted(ys), "variant colours are not in top-to-bottom order"
    print("Figure 9: 7 variants x 3 panels x 20 dots; colour order is the row order top to bottom")

    # boxes: a filled four-corner polygon (alpha 0.4) per variant and panel; whiskers are the horizontal
    # lines on the row's centre line
    boxes = [d for d in ds if d.get("type") == "f" and ops(d) == "llll" and abs(d.get("fill_opacity", 1) - 0.4) < 1e-3]
    hlines = [d["rect"] for d in ds if d.get("type") == "s" and ops(d) == "l" and d["rect"].height == 0
              and d["rect"].width < 80]
    boxes_out = []
    for d in boxes:
        r = d["rect"]
        cy = (r.y0 + r.y1) / 2
        k = next(j for j, rc in enumerate(rects) if rc.x0 <= r.x0 <= rc.x1)
        row = int(round((cy - 599.79) / 16.55))
        on_row = [l for l in hlines if abs((l.y0 + l.y1) / 2 - cy) < 0.5 and rects[k].x0 <= l.x0 <= rects[k].x1]
        a, b = cal[k]
        boxes_out.append({"figure": "Figure 9", "panel": FIG9_PANELS[k], "series": FIG9_VARIANTS[row],
                          "box_lo": f"{a + b * r.x0:.6f}", "box_hi": f"{a + b * r.x1:.6f}",
                          "whisker_lo": f"{a + b * min(l.x0 for l in on_row):.6f}",
                          "whisker_hi": f"{a + b * max(l.x1 for l in on_row):.6f}"})
    assert len(boxes_out) == 21
    with open(BOXES, "w", newline="") as f:
        w = csv.DictWriter(f, list(boxes_out[0]))
        w.writeheader()
        w.writerows(boxes_out)

    fields = ["figure", "page", "panel", "series", "dot", "x_pt", "y_pt", "x_value", "y_value"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(dots_out)
    with open(AXES, "w", newline="") as f:
        w = csv.DictWriter(f, list(axes_out[0]))
        w.writeheader()
        w.writerows(axes_out)
    print(f"wrote {OUT.name} ({len(dots_out)} dots) and {AXES.name} ({len(axes_out)} axes)")


if __name__ == "__main__":
    main()
