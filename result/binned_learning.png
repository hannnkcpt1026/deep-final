# Data-Driven Binning for Deep Learning in Motor Insurance Pricing

Does actuarial **data-driven binning** of continuous risk factors (GAM effects → optimal depth-3 trees → tariff classes, after Henckaerts et al., 2018) help not only classical GLMs but also **feed-forward neural networks (FFNN)** and **Combined Actuarial Neural Networks (CANN)**?

We answer this on the French MTPL data (`freMTPL2freq`, `freMTPL2sev`, CASdatasets 1.2-1) separately for **claim frequency** (Poisson) and **claim severity** (Gamma), with 10 seeds per neural network, Diebold–Mariano tests, and a combined pure-premium comparison.

## Main results (test set)

**Part A – Frequency** (mean Poisson deviance; NN = mean over 10 seeds)

| Architecture | Raw | Binned | Change | Binned better (seeds) | DM *p* |
|---|---|---|---|---|---|
| GLM  | 0.24119 | **0.23801** | −1.32% | – | <0.001 |
| FFNN | 0.23845 | **0.23745** | −0.42% | 10/10 | 0.001 |
| CANN | 0.23773 | **0.23702** | −0.30% | 10/10 | 0.026 |

GAM: 0.23825 · intercept-only: 0.25213 · best model: CANN-Binned.

**Part B – Severity** (mean weighted Gamma deviance)

| Architecture | Raw | Binned | Change | Binned better (seeds) | DM *p* |
|---|---|---|---|---|---|
| GLM  | **1.23620** | 1.24448 | +0.67% | – | 0.10 |
| FFNN | 1.25905 | **1.24473** | −1.14% | 9/10 | 0.034 |
| CANN | **1.23632** | 1.24436 | +0.65% | 0/10 | 0.11 |

GAM: 1.23415 · intercept-only: **1.21417** (no model beats it on the test set, although all do on validation: the severity signal is weak).

**Pure premium** (frequency × severity × loading 1.38): Gini indices 0.26–0.28 for all tariffs, bootstrap intervals ±0.09; Raw-vs-Binned differences are not significant. Risk ranking comes from the frequency models.

**Conclusion:** binning helps every architecture where the signal is strong (frequency), but not where it is weak (severity).

## Repository layout

```
├── get_data.sh            download CASdatasets 1.2-1 (pinned commit), only the two .rda files
├── run_pipeline.sh        run every step end to end
├── requirements.txt       Python packages (R >= 4.3 with mgcv also required)
├── src/                   pipeline scripts, numbered in run order
│   ├── common.py          shared helpers, metrics, seed list
│   ├── 01_load_data.py … 17_verify.py
├── results/               outputs of the full 10-seed run (JSON)
├── figures/               figures used in the slides
└── slides/                Beamer source (presentation.tex) and compiled PDF
```

| Step | Script | What it does |
|---|---|---|
| 1–2 | `01_load_data.py`, `02_prepare_split.py` | Read data; clip `ClaimNb` ≤ 4 and `Exposure` ≤ 1; log density; stratified 70/15/15 policy split; severity table with training 99.5% cap |
| 3 | `03_fit_glm_gam.R` | GLM-Raw and GAM (`mgcv::bam`): Poisson with log-exposure offset, Gamma with weights *N* |
| 4–5 | `04_find_bins.py`, `05_apply_bins.py` | Cut points from GAM terms; applied to all policies |
| 6 | `06_fit_binned_glm.R` | GLM-Binned |
| 7 | `07_train_nn.py` | FFNN / CANN, Raw / Binned, one run per seed (JAX) |
| 8–10 | `08_…`, `09_…`, `10_diebold_mariano.py` | Metrics, seed summaries, Diebold–Mariano tests |
| 11 | `11_figures.py` | Figures |
| 12–16 | `12_…` – `16_premium_figure.py` | Severity for all test policies; pure premium; Gini and balance |
| 17 | `17_verify.py` | Independent checks (scikit-learn deviance, Python GLM refit, slide numbers) |

## How to run

```bash
pip install -r requirements.txt          # plus R >= 4.3 with mgcv
./get_data.sh                            # ~10 MB
./run_pipeline.sh                        # 10 seeds, about 15–20 min on 2 CPU cores
SEEDS=1,2 ./run_pipeline.sh              # quick test
```

Outputs go to `outputs/` (set `OUT_DIR` to change). To rebuild the slides: `cd slides && pdflatex presentation.tex` (run twice).

## Method notes

- **Split:** policy-level 70/15/15, stratified by 1(*N* > 0), `random_state=2026`; shared by frequency and severity. Scaling, GAMs, bins and the severity cap use training data only.
- **Binning:** for each numerical variable, the GAM term at each unique value, weighted by its number of training policies, is approximated by a depth-3 tree (≤ 8 contiguous bins). Because a depth-3 tree on one variable is exactly a partition into at most 8 intervals, the cut points are found **exactly by dynamic programming** under the evtree criterion *n*·log(MSE) + 4α(*m*+1)·log(*n*), α = 1 (the `evtree` R package searches the same objective with a genetic algorithm). Every variable ends up with 8 bins.
- **Neural networks:** dense 64–32 ReLU, Adam (lr 1e-3), batch 10,000, up to 200 epochs, early stopping with patience 15 on validation deviance, best weights restored. FFNN output bias starts at the training mean; CANN = fixed GLM (Raw or Binned) + NN correction on the log scale with a zero-initialised output layer.
- **Metrics:** mean Poisson deviance; mean Gamma deviance weighted by *N*; A/E ratio; two-sided Diebold–Mariano tests on per-policy test losses (NN losses averaged over seeds).
- **Pure premium:** frequency × severity × loading factor (uncapped / capped training total = 1.385). Gini from the Lorenz curve of actual uncapped losses ordered by premium; 500 bootstrap resamples of test policies.
- **Reproducibility:** all steps are deterministic; a clean run reproduces `results/` exactly.

## References

- Henckaerts, R., Antonio, K., Clijsters, M., and Verbelen, R. (2018). A data driven binning strategy for the construction of insurance tariff classes. *Scandinavian Actuarial Journal*, 2018(8), 681–705.
- Holvoet, F., Antonio, K., and Henckaerts, R. (2025). Neural networks for insurance pricing with frequency and severity data: a benchmark study from data preprocessing to technical tariff. *North American Actuarial Journal*, 29(3), 519–562.
- Schelldorfer, J. and Wüthrich, M. V. (2019). Nesting classical actuarial models into neural networks. SSRN 3320525.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*.
- Dutang, C. and Charpentier, A. CASdatasets: Insurance datasets, version 1.2-1. https://github.com/dutangc/CASdatasets (GPL ≥ 2).
