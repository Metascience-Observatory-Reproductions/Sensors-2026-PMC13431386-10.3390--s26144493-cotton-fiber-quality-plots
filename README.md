# Reproducing data in "Deep Multimodal Phenotyping and Sensor Fusion for Preharvest Cotton Quality Assessment and Agricultural Economic Decision Support" with a random number generator

**Summary**

- All 1,796 dots of the nine regression panels of Figure 7 ("Predicted Value" against "True Value") equal the output of NumPy's legacy seeded generator, panel k from `np.random.RandomState(42 + k)`: true value `25 + 5 z` (draws 0-199, no fitted constant), predicted value the true value plus a per-panel noise scale times the next 200 draws. `python replay.py` reproduces all, within 0.00018 axis units.
- All 420 dots of the box plots of Figure 9 (3 panels x 7 variants x 20) are `mean + sd * z` of one seed-42 stream, with each variant's mean and SD as printed in Table 5; their vertical jitter is the next 420 uniform draws.
- The captions present the dots as "predicted and true fiber quality values" and an "ablation analysis"; Table 5 says "five runs", yet each variant has 20 dots. The paper does not say anything was simulated; its Methods describe field data collection.
- Recomputed from the dots, Random Forest's RMSE is 3.14 (Table 3: 1.284), and the nine panels share no set of true values.
- Dot positions in a PDF have no printed digits: the match is to the figure's resolution, not a printed rounding step.

## Paper

Luo J, Wang X, Zhang S, Zhang J, Feng R, Shu X, Yan S. "Deep Multimodal Phenotyping and Sensor Fusion for Preharvest Cotton Quality Assessment and Agricultural Economic Decision Support". *Sensors* 2026; 26(14): 4493.
DOI: [10.3390/s26144493](https://doi.org/10.3390/s26144493) · Europe PMC: [PMC13431386](https://europepmc.org/article/PMC/PMC13431386)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figures 7 and 9 are vector graphics in the open-access article PDF. `extract_figure_points.py` reads every dot and converts it to axis units with the tick marks.

- Figure 7: nine scatter panels (the nine methods of Table 3), axes 10 to 40. Caption: "Regression fitting comparison between predicted and true fiber quality values for different baseline methods and the proposed method, where the proposed method shows the closest agreement with the ideal prediction line." Methods: "All baseline models used the same training, validation, and test partitions as the proposed method."
- Figure 9: three box plots with dots (Maturity Macro-F1, Harvest Acc., Fiber R2), seven ablation variants each. Caption: "Ablation analysis of the proposed framework across maturity classification, harvest window recognition, and fiber quality prediction, showing that the full model achieves the most stable and superior performance." Table 5 caption: "Results are reported as mean ± standard deviation over five runs."
- Data (Methods, Data Collection): "Data were collected from cotton experimental fields and production demonstration fields in Wuyuan County, Bayannur City, Inner Mongolia Autonomous Region, China." Data availability: "The data presented in this study are available on request from the corresponding author."
- Simulation and randomness are mentioned only for training augmentation and masking.

## Finding

```python
import numpy as np

# Figure 7: nine scatter panels, 200 dots each, in the order of Table 3
sigma = [3.1780, 3.1782, 3.1251, 2.7255, 2.8337, 2.6895, 2.4641, 2.1477, 1.8380]
fig7 = []
for k in range(9):
    rng = np.random.RandomState(42 + k)
    true_value = rng.normal(25, 5, 200)                     # y axis, "True Value"
    predicted = true_value + rng.normal(0, sigma[k], 200)   # x axis, "Predicted Value"
    fig7.append((predicted, true_value))

# Figure 9: three box plots, seven variants (rows 0-6) with 20 dots each;
# (mean, sd) are the "mean ± sd" printed in Table 5 for each variant
table5 = [
    [(0.887, 0.009), (0.895, 0.009), (0.902, 0.008), (0.873, 0.010), (0.908, 0.008), (0.913, 0.008), (0.921, 0.007)],  # Mat. Macro-F1
    [(0.856, 0.011), (0.862, 0.010), (0.871, 0.010), (0.843, 0.012), (0.879, 0.009), (0.884, 0.010), (0.897, 0.008)],  # Harv. Acc.
    [(0.842, 0.016), (0.851, 0.015), (0.862, 0.014), (0.821, 0.017), (0.871, 0.014), (0.876, 0.014), (0.891, 0.012)],  # Fiber R2
]
rng = np.random.RandomState(42)
score = [[rng.normal(m, s, 20) for m, s in panel] for panel in table5]            # x axis: 420 normals
row = [[i + rng.uniform(-0.1, 0.1, 20) for i in range(7)] for _ in table5]        # y axis: 420 uniforms

print(sum(len(p) for p, t in fig7), sum(len(v) for panel in score for v in panel))
```

- **Figure 7.** One seed per panel (42 to 50). The true values have mean 25 and SD 5 exactly (unconstrained fit 25.0000 ± 0.0001 and 5.0000, item 3). The noise scales `sigma` are **fitted** to the plotted x positions (five significant digits, not round): the only fitted constants. Four generated points lie outside the figure canvas and have no dot (matplotlib's PDF backend omits them): Temporal Transformer draw 167, Early Fusion draw 171, Proposed Method draws 16 and 83.
- **Figure 9.** One seed-42 stream: 420 normals, then 420 uniforms, panel by panel and variant by variant; (mean, sd) are the printed Table 5 values (`table5_ablation.csv`).
- The values are unrounded.

**Tolerance.** `replay.py` compares in axis units: 0.001 for Figure 7 (about 0.0036 pt), 1e-6 for the Figure 9 scores (0.001 pt), 1e-4 row units for the jitter; the largest differences are 1.8e-4, 1.7e-7 and 1.3e-5.

`python replay.py` ends with:

```
4432 of 4432 plotted values (Figure 7 y 1796, Figure 7 x 1796, Figure 9 x 420, Figure 9 y 420) within tolerance of NumPy RandomState normals
```

The screen found the Figure 7 y values and the Figure 9 scores; the Figure 7 x values (fitted `sigma`) and the Figure 9 jitter were added here.

## Published vs generated values

`compare.csv` has all 4,432 values; "draw" is the stream index.

<table>
<tr><th rowspan="2">Figure 7 panel</th><th rowspan="2">dot</th><th rowspan="2">draw</th><th colspan="3">True Value (y)</th><th colspan="3">Predicted Value (x)</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>Random Forest</td><td>1</td><td>0</td><td>27.4836</td><td>27.4836</td><td>6.2e-06</td><td>28.6206</td><td>28.6206</td><td>1.0e-06</td></tr>
<tr><td>Random Forest</td><td>200</td><td>199</td><td>19.2852</td><td>19.2851</td><td>7.5e-06</td><td>23.2190</td><td>23.2189</td><td>3.6e-05</td></tr>
<tr><td>Temporal Transformer</td><td>168</td><td>168</td><td>23.4735</td><td>23.4735</td><td>-4.7e-05</td><td>27.1512</td><td>27.1512</td><td>7.0e-07</td></tr>
<tr><td>Proposed Method</td><td>198</td><td>199</td><td>19.6542</td><td>19.6542</td><td>-2.3e-05</td><td>17.9762</td><td>17.9763</td><td>-3.1e-05</td></tr>
</table>

<table>
<tr><th rowspan="2">Figure 9 panel, variant</th><th rowspan="2">dot</th><th rowspan="2">draw</th><th colspan="3">score (x)</th><th colspan="3">row position (y)</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>Maturity Macro-F1, w/o visual masked modeling</td><td>1</td><td>0</td><td>0.89147</td><td>0.89147</td><td>2.6e-09</td><td>0.0104</td><td>0.0104</td><td>2.6e-06</td></tr>
<tr><td>Maturity Macro-F1, w/o visual masked modeling</td><td>20</td><td>19</td><td>0.87429</td><td>0.87429</td><td>1.3e-08</td><td>0.0567</td><td>0.0567</td><td>3.4e-06</td></tr>
<tr><td>Fiber R2, Full model</td><td>20</td><td>419</td><td>0.89181</td><td>0.89181</td><td>-1.5e-07</td><td>6.0874</td><td>6.0874</td><td>4.1e-06</td></tr>
</table>

## Figure overlays

Red ring: a published dot the generator reproduces. Black `+`: the generated value. Grey ring: a dot that is not reproduced (none here). A ring with no visible dot, as at the right edge of the Figure 7 close-up, marks a dot beyond the axis limit that the PDF clips (`python make_overlays.py`).

![Figure 7: 1796 of 1796 dots reproduced](overlays/figure_7_overlay.png)
Figure 7 of Luo et al. 2026 (CC BY 4.0), with markers added.

![Figure 7, Proposed Method, close-up](overlays/figure_7_zoom_proposed-method.png)
Close-up of Figure 7 of Luo et al. 2026 (CC BY 4.0), with markers added.

![Figure 9: 420 of 420 dots reproduced](overlays/figure_9_overlay.png)
Figure 9 of Luo et al. 2026 (CC BY 4.0), with markers added.

![Figure 9, close-up](overlays/figure_9_zoom_maturity-wo-multimodal-fusion.png)
Close-up of Figure 9 of Luo et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Reading the PDF.** 1,796 dots in Figure 7 (panels of 200, 200, 200, 200, 200, 199, 199, 200, 198) and 420 in Figure 9. Largest tick residual of any axis calibration: 9.1e-06 axis units.
2. **Controls.** Random Forest: 200 of 200 dots within tolerance at seed 42; at most 1 at any other seed 0-100, and at most 1 with the stream shifted by 1-999 draws. Proposed Method: 198 of 198 (against 0 and 1). Figure 9: 420 of 420 at seed 42, at most 0 at any other seed.
3. **Unconstrained fit.** True values = 25.0000 + 5.0000 z (every panel, to 0.0001). x minus true = sigma z' with sigma 3.17801, 3.17822, 3.12512, 2.72553, 2.83374, 2.68952, 2.46411, 2.14766, 1.83803 (intercept under 0.0001); largest residual 9.4e-05.
4. **Figure 7 against Table 3.** From the plotted dots, Random Forest has RMSE 3.141 and R2 0.542 (Table 3: 1.284 and 0.681); Proposed Method 1.682 and 0.885 (0.758 and 0.891). The dots' RMSE is 2.2 to 2.7 times Table 3's in all nine panels. Table 3's RMSE and R2 imply a true-value SD of 2.21-2.30 in every row; the plotted true values have SD 4.64-5.24.
5. **No common test set.** The same test partitions would give the same true values in every panel; across the 36 panel pairs the largest correlation of true values at the same stream index is 0.21.
6. **Figure 9 against Table 5.** 20 dots per variant against "five runs". The dots' sample mean minus the printed mean is -0.0036 to +0.0063, sample SD minus printed SD -0.0054 to +0.0022: the printed values are the generator's parameters, not statistics of the dots.
7. **Box plots drawn from the dots.** The 21 boxes equal the 25th/75th percentiles of their 20 dots (largest difference 5.2e-07 score units), the whiskers the most extreme dots within 1.5 IQR.
8. **Jitter.** The 420 row positions equal `row + uniform(-0.1, 0.1)`; they are `random_sample()` draws 552-971 of the seed-42 stream, right after the 420 normals (which consume draws 0-551).

## Not explained

- **The noise scales `sigma`.** They differ per panel, are not round, and are not the Table 3 RMSEs (ratio 2.4 to 2.7); where they come from is unknown. Only their form (true value plus scaled normals) is established.
- **Mismatch with Table 3 (item 4).** The dots and the printed RMSE and R2 cannot describe the same predictions; this does not say which is the measurement.
- **What the 200 dots are.** Table 1 lists 320 postharvest fiber quality records; no test-set size is given for the main split, and Figure 7 names neither a quality indicator nor a unit.
- **Tables 3-5 and Figure 8.** Printed values are used as inputs and were not tested for a generator; Figure 8 was not examined.
- **How the values reached the figures.** A match does not say; no data were requested.

## Technical notes

- The stream is NumPy's legacy normal (polar method, `numpy_legacy:normal:even`); `rng.normal(loc, scale, n)` is `loc + scale z`. 420 normals consume 552 doubles, so the uniforms start at draw 552.
- The screen's own script (see "Generator details") lists 2,193 dot coordinates in 35 blocks and compares PDF points with a float32-size tolerance, so it reports 2 reproduced and 2,187 within its fit tolerance. This repository uses the axis-unit tolerances above.

## Open checks

- The authors' plotting script or records (on request) would show what the dots are.
- No earlier version (preprint, thesis) was searched for.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Related reproductions

- [Sensors-2026-PMC13259201-10.3390--s26113456-ablation-f1-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13259201-10.3390--s26113456-ablation-f1-dots): Li L, Song Y, Zhang Y, Guo P, Wang X, Ma Z, Yan S. *An AI-Driven Multimodal Sensing Framework Integrating UAV Imagery and Environmental Sensors for Intelligent Farmland Monitoring*, Sensors 2026. Shared author: Shuo Yan (same name and ORCID in both articles, China Agricultural University). Its Figure 8 dots follow the same pattern: `np.random.seed(42)`, `normal(mean, sd, n)` per group, then the jitter as the next uniform draws.
- [Sensors-2026-PMC13074706-10.3390--s26072045-seed-viability-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13074706-10.3390--s26072045-seed-viability-dots): Shi L, Chen Z, Li C, Hu Y, Wang X, Wang H, Song Y. *An AI-Driven Dual-Spectral Vision–Language Sensing Framework for Intelligent Agricultural Phenotyping*, Sensors 2026. Shared author: Xintong Wang (same name; Peking University in both affiliation lists; not confirmed by ORCID). Its Figure 7 dots are `np.random.seed(42)` then `normal(mean, sd, 50)` per model with Table 4 values.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `396.61875767275563 + -18.00597510222839 * np.random.standard_normal(200)` | — | 0–199 | 0 of 198 |
| F2B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam2' | `np.random.seed(43)`, then `396.61874674274674 + -18.005971467410358 * np.random.standard_normal(200)` | — | 0–199 | 0 of 198 |
| F3B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam3' | `np.random.seed(44)`, then `396.6188660843878 + -18.005973681712636 * np.random.standard_normal(200)` | — | 0–199 | 0 of 198 |
| F4B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam4' | `np.random.seed(45)`, then `527.6611615720128 + -18.00597068281304 * np.random.standard_normal(200)` | — | 0–199 | 0 of 199 |
| F5B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam5' | `np.random.seed(46)`, then `527.661503371813 + -18.005979210144858 * np.random.standard_normal(200)` | — | 0–199 | 0 of 198 |
| F6B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam6' | `np.random.seed(47)`, then `527.661362804194 + -18.005989165104655 * np.random.standard_normal(167)` | — | 0–166 | 0 of 166 |
| F6B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam6' | `np.random.seed(47)`, then `527.6613835847301 + -18.0059852553363 * np.random.standard_normal(200)` | — | 168–199 | 0 of 31 |
| F7B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam7' | `np.random.seed(48)`, then `658.7036602500392 + -18.005965066900302 * np.random.standard_normal(171)` | — | 0–170 | 0 of 170 |
| F7B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam7' | `np.random.seed(48)`, then `658.7034823359363 + -18.005967239513634 * np.random.standard_normal(200)` | — | 172–199 | 0 of 27 |
| F8B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam8' | `np.random.seed(49)`, then `658.7041756312657 + -18.005976268191016 * np.random.standard_normal(200)` | — | 0–199 | 1 of 199 |
| F9B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam9' | `np.random.seed(50)`, then `658.7038656908451 + -18.00597450024912 * np.random.standard_normal(200)` | — | 84–199 | 0 of 115 |
| F9B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam9' | `np.random.seed(50)`, then `658.7037620019895 + -18.005974144405627 * np.random.standard_normal(83)` | — | 17–82 | 1 of 64 |
| F9B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 18], y 'p18-fam9' | `np.random.seed(50)`, then `658.7038016577288 + -18.00598544838949 * np.random.standard_normal(16)` | — | 0–15 | 0 of 16 |
| F10B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam0' | `np.random.seed(42)`, then `np.random.normal(220.43432990748022, 10.832052789662232, 20)` | — | 0–19 | 0 of 19 |
| F10B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam0' | `np.random.seed(42)`, then `np.random.normal(230.0627997539937, 10.832051831941543, 40)` | — | 20–39 | 0 of 18 |
| F10B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam0' | `np.random.seed(42)`, then `np.random.normal(238.48772861059717, 9.628493258265701, 60)` | — | 40–59 | 0 of 19 |
| F10B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam0' | `np.random.seed(42)`, then `np.random.normal(203.5844375395292, 12.03561523324445, 80)` | — | 60–79 | 0 of 19 |
| F10B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam0' | `np.random.seed(42)`, then `np.random.normal(245.70910500936705, 9.62849815974778, 100)` | — | 80–99 | 0 of 18 |
| F10B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam0' | `np.random.seed(42)`, then `np.random.normal(251.72693174151058, 9.628494457689987, 120)` | — | 100–119 | 0 of 18 |
| F10B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam0' | `np.random.seed(42)`, then `np.random.normal(261.3553891663033, 8.424927919326548, 140)` | — | 120–139 | 0 of 19 |
| F10B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam1' | `np.random.seed(42)`, then `np.random.normal(343.246845968153, 14.17984872873544, 160)` | — | 140–159 | 0 of 18 |
| F10B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam1' | `np.random.seed(42)`, then `np.random.normal(350.981350754063, 12.890772745366597, 180)` | — | 160–179 | 0 of 19 |
| F10B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam1' | `np.random.seed(42)`, then `np.random.normal(362.58304064231584, 12.890771144722464, 200)` | — | 180–199 | 0 of 19 |
| F10B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam1' | `np.random.seed(42)`, then `np.random.normal(326.4889052398893, 15.46891921192593, 220)` | — | 200–219 | 0 of 20 |
| F10B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam1' | `np.random.seed(42)`, then `np.random.normal(372.89562752246366, 11.601692300667718, 240)` | — | 220–239 | 0 of 20 |
| F10B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam1' | `np.random.seed(42)`, then `np.random.normal(379.34104704941734, 12.890771513948643, 260)` | — | 240–259 | 0 of 19 |
| F10B14 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam1' | `np.random.seed(42)`, then `np.random.normal(396.0990029281601, 10.312603446630309, 280)` | — | 260–279 | 0 of 19 |
| F10B15 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam2' | `np.random.seed(42)`, then `np.random.normal(481.7128843548902, 15.22627820974277, 300)` | — | 280–299 | 0 of 18 |
| F10B16 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam2' | `np.random.seed(42)`, then `np.random.normal(490.27768424697524, 14.274638307200787, 320)` | — | 300–319 | 0 of 20 |
| F10B17 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam2' | `np.random.seed(42)`, then `np.random.normal(500.7457411458142, 13.322994490593107, 340)` | — | 320–339 | 0 of 19 |
| F10B18 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam2' | `np.random.seed(42)`, then `np.random.normal(461.72844029918593, 16.177921009638172, 360)` | — | 340–359 | 0 of 19 |
| F10B19 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam2' | `np.random.seed(42)`, then `np.random.normal(509.3104731435159, 13.322996095886086, 380)` | — | 360–379 | 0 of 19 |
| F10B20 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam2' | `np.random.seed(42)`, then `np.random.normal(514.0687322237883, 13.32299711425021, 400)` | — | 380–399 | 0 of 18 |
| F10B21 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam2' | `np.random.seed(42)`, then `np.random.normal(528.3432730279798, 11.419679474746932, 420)` | — | 400–419 | 0 of 18 |
| F10B22 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13431386.1/PMC13431386.1.pdf [page 21], x 'p21-fam2' | `np.random.seed(42)`, then `np.random.normal(509.3104731435159, 13.322996095886086, 379)` | — | 360–378 | 0 of 19 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Sensors-2026-PMC13431386-10.3390--s26144493-cotton-fiber-quality-plots.csv` | the 2,216 dots read from the PDF |
| `axes.csv`, `fig9_boxes.csv` | axis calibration; Figure 9 box and whisker edges |
| `table3_baselines.csv`, `table5_ablation.csv` | Tables 3 and 5 from the article XML (✓ marks of "Full model" from the PDF) |
| `replay.py`, `compare.csv` | regenerates every value with NumPy; published, generated, difference |
| `checks.py` | the supporting observations |
| `extract_figure_points.py` | reads dots and axes from `sources/` (not committed) |
| `make_overlays.py`, `overlays/` | the overlay figures |
| `requirements.txt`, `.gitignore` | dependencies; `sources/` and logs are not committed |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python extract_figure_points.py   # needs sources/10.3390--s26144493.pdf
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (funding statement). "This research received no external funding."
