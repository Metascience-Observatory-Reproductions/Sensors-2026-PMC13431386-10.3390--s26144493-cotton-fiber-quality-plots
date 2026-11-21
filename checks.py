"""Consistency checks for the reproduction of Figures 7 and 9 of the cotton fiber quality paper.

Reads the files written by extract_figure_points.py and replay.py (the figure values, axes.csv,
fig9_boxes.csv, compare.csv) and the transcribed tables; nothing is read from the PDF here.
Run:  python checks.py   (needs numpy)
"""

import csv
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DOTS = list(csv.DictReader(open(HERE / "Sensors-2026-PMC13431386-10.3390--s26144493-cotton-fiber-quality-plots.csv")))
AXES = list(csv.DictReader(open(HERE / "axes.csv")))
BOXES = list(csv.DictReader(open(HERE / "fig9_boxes.csv")))
CMP = list(csv.DictReader(open(HERE / "compare.csv")))
T3 = list(csv.reader(open(HERE / "table3_baselines.csv", encoding="utf-8")))[1:10]
T5 = list(csv.reader(open(HERE / "table5_ablation.csv", encoding="utf-8")))[1:8]

PANELS7 = ["Random Forest", "XGBoost", "ResNet50", "Swin Transformer", "GRU", "Temporal Transformer",
           "Early Fusion", "Cross-Attention Fusion", "Proposed Method"]
TOL7, TOL9 = 0.001, 1e-6


def pm(cell):
    return tuple(float(v) for v in re.fullmatch(r"([\d.]+)±([\d.]+)", cell).groups())


def seven(panel):
    rows = [r for r in CMP if r["figure"] == "Figure 7" and r["panel"] == panel]
    idx = np.array([int(r["stream_index"]) for r in rows])
    return idx, np.array([float(r["y_published"]) for r in rows]), np.array([float(r["x_published"]) for r in rows])


def main():
    print("1. Reading the PDF")
    n7 = {p: sum(1 for r in DOTS if r["figure"] == "Figure 7" and r["panel"] == p) for p in PANELS7}
    print(f"   Figure 7: {sum(n7.values())} dots in 9 panels ({', '.join(str(v) for v in n7.values())}); "
          f"a full panel has 200, the 4 missing are generated points outside the figure canvas (replay.py)")
    print(f"   Figure 9: {sum(1 for r in DOTS if r['figure'] == 'Figure 9')} dots (3 panels x 7 variants x 20)")
    print(f"   largest tick residual of any axis calibration: {max(float(r['max_tick_residual']) for r in AXES):.1e} axis units")

    print("2. Controls: dots within tolerance at the recipe's stream position, and at other seeds / offsets")
    for panel in ("Random Forest", "Proposed Method"):
        idx, y, _ = seven(panel)
        k = PANELS7.index(panel)
        hits = {}
        for seed in range(0, 101):
            g = np.random.RandomState(seed).normal(25, 5, 200)[idx]
            hits[seed] = int(np.sum(np.abs(g - y) <= TOL7))
        other = max(v for s, v in hits.items() if s != 42 + k)
        g = np.random.RandomState(42 + k).normal(25, 5, 1200)
        shifted = max(int(np.sum(np.abs(g[o + idx] - y) <= TOL7)) for o in range(1, 1000))
        print(f"   Figure 7 {panel}: {hits[42 + k]} of {len(y)} dots at seed {42 + k}; most at any other seed 0-100: "
              f"{other}; most at seed {42 + k} shifted by 1-999 draws: {shifted}")
    g9 = [r for r in CMP if r["figure"] == "Figure 9"]
    pub9 = np.array([float(r["x_published"]) for r in g9])
    gen9 = np.array([float(r["x_generated"]) for r in g9])
    means = np.array([pm(T5[i][c])[0] for c in (4, 5, 6) for i in range(7) for _ in range(20)])
    sds = np.array([pm(T5[i][c])[1] for c in (4, 5, 6) for i in range(7) for _ in range(20)])
    hits = {}
    for seed in range(0, 101):
        z = np.random.RandomState(seed).standard_normal(420)
        hits[seed] = int(np.sum(np.abs(means + sds * z - pub9) <= TOL9))
    print(f"   Figure 9: {hits[42]} of 420 scores at seed 42; most at any other seed 0-100: "
          f"{max(v for s, v in hits.items() if s != 42)}")

    print("3. Unconstrained fit of Figure 7: published x = true + SIGMA z (z = the 200 draws after the true values)")
    for k, panel in enumerate(PANELS7):
        idx, y, x = seven(panel)
        z = np.random.RandomState(42 + k).standard_normal(400)
        A = np.c_[np.ones(len(idx)), z[idx], z[200 + idx]]
        c = np.linalg.lstsq(A, np.c_[y, x], rcond=None)[0]
        res = np.abs(A @ c - np.c_[y, x]).max()
        print(f"   {panel:<22} true = {c[0, 0]:.4f} + {c[1, 0]:.4f} z1;  x - true = {c[0, 1] - c[0, 0]:+.5f} "
              f"+ {c[2, 1]:.5f} z2 (z1 coefficient {c[1, 1] - c[1, 0]:+.5f}); largest residual {res:.1e}")

    print("4. Figure 7 against Table 3 (recomputed from the plotted dots, 'y' true, 'x' predicted)")
    print(f"   {'panel':<22} {'RMSE plotted':>12} {'RMSE Table 3':>12} {'R2 plotted':>10} {'R2 Table 3':>10}"
          f" {'SD true':>8} {'SD true implied by Table 3':>27}")
    for k, panel in enumerate(PANELS7):
        _, y, x = seven(panel)
        rmse = float(np.sqrt(np.mean((y - x) ** 2)))
        r2 = 1 - float(np.sum((y - x) ** 2) / np.sum((y - y.mean()) ** 2))
        t_rmse, t_r2 = pm(T3[k][5])[0], pm(T3[k][6])[0]
        implied = t_rmse / np.sqrt(1 - t_r2)
        print(f"   {panel:<22} {rmse:12.3f} {t_rmse:12.3f} {r2:10.3f} {t_r2:10.3f} {y.std():8.3f} {implied:27.3f}")

    print("5. Figure 7 panels share no 'True Value' set (a common test set would give identical values in every panel)")
    sets = {p: dict(zip(*seven(p)[:2])) for p in PANELS7}
    cors = []
    for i, a in enumerate(PANELS7):
        for b in PANELS7[i + 1:]:
            common = sorted(set(sets[a]) & set(sets[b]))
            cors.append(abs(np.corrcoef([sets[a][j] for j in common], [sets[b][j] for j in common])[0, 1]))
    print(f"   36 panel pairs: largest |correlation| of the true values at the same stream index {max(cors):.2f} "
          f"(a common test set would give 1.00)")
    print("   mean and SD of the true values per panel: "
          + "; ".join(f"{seven(p)[1].mean():.2f}/{seven(p)[1].std():.2f}" for p in PANELS7))

    print("6. Figure 9 against Table 5")
    d_mean, d_sd = [], []
    for c, panel in ((4, "Maturity Macro-F1"), (5, "Harvest Acc."), (6, "Fiber R2")):
        for i in range(7):
            x = np.array([float(r["x_value"]) for r in DOTS if r["figure"] == "Figure 9" and r["panel"] == panel
                          and r["series"] == T5[i][0]])
            m, s = pm(T5[i][c])
            d_mean.append(x.mean() - m)
            d_sd.append(x.std(ddof=1) - s)
    print("   20 dots per variant, but Table 5 says 'mean ± standard deviation over five runs'.")
    print(f"   sample mean of the 20 dots minus the printed mean: {min(d_mean):+.4f} to {max(d_mean):+.4f}; "
          f"sample SD minus the printed SD: {min(d_sd):+.4f} to {max(d_sd):+.4f} (the printed values are the "
          f"generator's parameters, not the sample's statistics)")

    print("7. Figure 9 box plots are drawn from the dots")
    dq, dw = 0.0, 0.0
    for b in BOXES:
        x = np.array([float(r["x_value"]) for r in DOTS if r["figure"] == "Figure 9" and r["panel"] == b["panel"]
                      and r["series"] == b["series"]])
        q1, q3 = np.percentile(x, [25, 75])
        lo, hi = x[x >= q1 - 1.5 * (q3 - q1)].min(), x[x <= q3 + 1.5 * (q3 - q1)].max()
        dq = max(dq, abs(q1 - float(b["box_lo"])), abs(q3 - float(b["box_hi"])))
        dw = max(dw, abs(lo - float(b["whisker_lo"])), abs(hi - float(b["whisker_hi"])))
    print(f"   21 boxes: largest difference between the drawn box edges and the 25th/75th percentiles of the 20 dots "
          f"{dq:.1e}; whisker ends vs the most extreme dot within 1.5 IQR {dw:.1e} (score units)")

    print("8. Figure 9 vertical jitter")
    y = np.array([float(r["y_published"]) for r in g9])
    gen = np.array([float(r["y_generated"]) for r in g9])
    print(f"   420 dot rows = row index + uniform(-0.1, 0.1) from the same stream, largest difference "
          f"{np.abs(y - gen).max():.1e} row units; the 420 uniforms are draws 552-971 of RandomState(42).random_sample() "
          f"(draws 0-551 are the 420 normals)")
    u = np.random.RandomState(42)
    u.standard_normal(420)
    print(f"   check: random_sample after 420 normals equals random_sample() draw 552: "
          f"{u.random_sample() == np.random.RandomState(42).random_sample(553)[552]}")


if __name__ == "__main__":
    main()
