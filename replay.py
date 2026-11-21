"""Regenerate the plotted values of Figures 7 and 9 from NumPy's legacy RandomState normals.

Paper: "Deep Multimodal Phenotyping and Sensor Fusion for Preharvest Cotton Quality Assessment and
Agricultural Economic Decision Support", Sensors 26(14), 4493, 2026. https://doi.org/10.3390/s26144493

The published values are dot positions in two vector figures, read from the article PDF by
extract_figure_points.py (written to the CSV next to this script, with axes.csv).

Figure 7, nine scatter panels (Random Forest ... Proposed Method), 200 dots each, panel k = 0..8:

    rng    = np.random.RandomState(42 + k)
    true   = rng.normal(25, 5, 200)                  # y axis, "True Value"      (no fitted constant)
    pred   = true + rng.normal(0, SIGMA[k], 200)     # x axis, "Predicted Value" (SIGMA[k] fitted)

Figure 9, three box plots with 20 dots per variant, scores in the order panel, variant, dot:

    rng    = np.random.RandomState(42)
    score  = rng.normal(mean, sd, 20)   # x axis; mean and sd = the "mean ± sd" printed for that variant in Table 5
    # (all 21 groups are drawn first, 420 normals; then, in the same order, the jitter)
    row    = i + rng.uniform(-0.1, 0.1, 20)   # y axis: row i (0 = top) plus jitter, 420 uniforms

A dot position in a PDF has no printed digits, so the comparison uses a tolerance in axis units:
TOL7 = 0.001 for Figure 7 (about 0.007 pt) and TOL9 = 1e-6 for Figure 9 scores (about 0.001 pt) and 1e-4 row units for its jitter (about 0.002 pt). matplotlib's PDF
backend leaves out a marker whose centre is outside the figure canvas; the generated points that fall
outside the canvas (using the axis calibration in axes.csv) are the ones with no dot (4 of 1800).

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DOTS = HERE / "Sensors-2026-PMC13431386-10.3390--s26144493-cotton-fiber-quality-plots.csv"
AXES = HERE / "axes.csv"
TABLE5 = HERE / "table5_ablation.csv"
TOL7 = 0.001
TOL9 = 1e-6
TOL9Y = 1e-4

PANELS7 = ["Random Forest", "XGBoost", "ResNet50", "Swin Transformer", "GRU", "Temporal Transformer",
           "Early Fusion", "Cross-Attention Fusion", "Proposed Method"]
# noise scale of the predicted values, one per panel: least-squares fit to the plotted x positions
SIGMA = [3.1780, 3.1782, 3.1251, 2.7255, 2.8337, 2.6895, 2.4641, 2.1477, 1.8380]
PANELS9 = [("Maturity Macro-F1", "Mat. Macro-F1"), ("Harvest Acc.", "Harv. Acc."), ("Fiber R2", "Fiber R2")]


def fmt(d):
    return "0" if d == 0 else f"{d:.2e}"


def main():
    pub = {}
    for r in csv.DictReader(open(DOTS)):
        pub.setdefault((r["figure"], r["panel"], r["series"]), []).append(r)
    axes = {(r["figure"], r["panel"], r["axis"]): r for r in csv.DictReader(open(AXES))}
    rows, bad = [], []
    counts = {"y7": [0, 0], "x7": [0, 0], "x9": [0, 0], "y9": [0, 0]}      # [reproduced, compared]

    # ------------------------------------------------------------------ Figure 7
    for k, panel in enumerate(PANELS7):
        rng = np.random.RandomState(42 + k)
        true = rng.normal(25, 5, 200)
        pred = true + rng.normal(0, SIGMA[k], 200)
        ax, ay = axes[("Figure 7", panel, "x")], axes[("Figure 7", panel, "y")]
        x_pt = (pred - float(ax["a"])) / float(ax["b"])
        y_pt = (true - float(ay["a"])) / float(ay["b"])
        x0, y0, x1, y1 = (float(ax["canvas_" + c]) for c in ("x0", "y0", "x1", "y1"))
        drawn = np.flatnonzero((x_pt >= x0) & (x_pt <= x1) & (y_pt >= y0) & (y_pt <= y1))
        dots = pub[("Figure 7", panel, "")]
        if len(drawn) != len(dots):
            bad.append(f"Figure 7 {panel}: {len(drawn)} generated points inside the canvas, {len(dots)} dots")
            continue
        for n, (i, r) in enumerate(zip(drawn, dots), 1):
            px, py = float(r["x_value"]), float(r["y_value"])
            dx, dy = px - pred[i], py - true[i]
            counts["y7"][1] += 1
            counts["x7"][1] += 1
            counts["y7"][0] += abs(dy) <= TOL7
            counts["x7"][0] += abs(dx) <= TOL7
            rows.append([r["figure"], panel, "", n, int(i), repr(px), repr(float(pred[i])), fmt(dx),
                         repr(py), repr(float(true[i])), fmt(dy)])

    # ------------------------------------------------------------------ Figure 9
    table = list(csv.reader(open(TABLE5, encoding="utf-8")))[1:8]          # the 7 variant rows
    rng = np.random.RandomState(42)
    groups = []                                                             # (panel, row index, variant, dots)
    for panel, col in PANELS9:
        c = {"Mat. Macro-F1": 4, "Harv. Acc.": 5, "Fiber R2": 6}[col]
        for i, row in enumerate(table):
            mean, sd = (float(v) for v in re.fullmatch(r"([\d.]+)±([\d.]+)", row[c]).groups())
            groups.append((panel, i, row[0], rng.normal(mean, sd, 20)))
    pos = 0
    for panel, i, variant, score in groups:                                 # then the jitter, same order
        jitter = rng.uniform(-0.1, 0.1, 20)
        for n, (r, g, j) in enumerate(zip(pub[("Figure 9", panel, variant)], score, jitter), 1):
            p, py = float(r["x_value"]), float(r["y_value"])
            counts["x9"][1] += 1
            counts["y9"][1] += 1
            counts["x9"][0] += abs(p - g) <= TOL9
            counts["y9"][0] += abs(py - (i + j)) <= TOL9Y
            rows.append([r["figure"], panel, variant, n, pos, repr(p), repr(float(g)), fmt(p - g),
                         repr(py), repr(float(i + j)), fmt(py - (i + j))])
            pos += 1

    with open(HERE / "compare.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "panel", "series", "dot", "stream_index", "x_published", "x_generated", "x_diff",
                    "y_published", "y_generated", "y_diff"])
        w.writerows(rows)

    for name, label, tol in (("y7", "Figure 7 True Value (y), 25 + 5 z", TOL7),
                             ("x7", "Figure 7 Predicted Value (x), true + SIGMA z (SIGMA fitted per panel)", TOL7),
                             ("x9", "Figure 9 scores (x), Table 5 mean + sd z", TOL9),
                             ("y9", "Figure 9 row positions (y), row + uniform(-0.1, 0.1)", TOL9Y)):
        ok, n = counts[name]
        print(f"{label}: {ok} of {n} within {tol:g}")
        if ok != n:
            bad.append(f"{label}: {n - ok} outside the tolerance")
    total = sum(v[0] for v in counts.values())
    n_all = sum(v[1] for v in counts.values())
    for b in bad:
        print("MISMATCH:", b)
    print(f"{total} of {n_all} plotted values (Figure 7 y {counts['y7'][1]}, Figure 7 x {counts['x7'][1]}, "
          f"Figure 9 x {counts['x9'][1]}, Figure 9 y {counts['y9'][1]}) within tolerance of NumPy RandomState normals")
    sys.exit(1 if bad or total != n_all else 0)


if __name__ == "__main__":
    main()
