# Data-Driven Binning for Motor Insurance Pricing

Does grouping continuous risk factors into data-driven bins help neural networks, or only
classical GLMs? We compare GLM, GAM, FFNN and CANN on 678k French motor policies, with
10 random seeds per neural network.

**Finding:** binning improves every architecture for claim *frequency*, but not consistently
for claim *severity*, where the signal is weak.

> Group project (Ho, Hsu, Chang, Tsai). I am Hsu: I set the overall direction and wrote code for
> the FFNN and CANN models. See [Contributions](#contributions).

![Frequency: raw vs binned](result/raw_vs_binned.png)

## Results (test set)

**Claim frequency**, mean Poisson deviance, lower is better (neural networks: mean of 10 seeds)

| Model | Raw | Binned | Change | Seeds where binned is better |
|---|---|---|---|---|
| GLM | 0.24119 | 0.23801 | -1.32% | - |
| FFNN | 0.23845 | 0.23745 | -0.42% | 10/10 |
| CANN | 0.23773 | **0.23702** | -0.30% | 10/10 |

References: GAM 0.23825, intercept-only 0.25213. CANN-Binned is 1.7% below GLM-Raw.

**Claim severity**, weighted mean Gamma deviance, lower is better

| Model | Raw | Binned | Change | Seeds where binned is better |
|---|---|---|---|---|
| GLM | 1.23620 | 1.24448 | +0.67% | - |
| FFNN | 1.25905 | 1.24473 | -1.14% | 9/10 |
| CANN | 1.23632 | 1.24436 | +0.65% | 0/10 |

References: GAM 1.23415, intercept-only **1.21417**. No severity model beats the
intercept-only reference on average.

**Pure premium** (frequency x severity x loading): Gini is 0.26 to 0.28 for every model. All
raw-vs-binned bootstrap intervals include zero, so ranking performance is not distinguishable.

## Method

1. **Data:** `freMTPL2freq` and `freMTPL2sev` (CASdatasets 1.2-1). Claims clipped at 4, exposure at
   1 year. Policy-level 70/15/15 split, stratified by whether a claim occurred.
2. **Binning:** fit a GAM on the training set, then cut each smooth effect into at most 8 intervals,
   found exactly by dynamic programming (after Henckaerts et al., 2018).
3. **Models:** GLM and GAM in R; FFNN and CANN in JAX (64-32 ReLU, Adam, early stopping).
   CANN keeps the GLM prediction fixed and learns a correction on the log scale.
4. **Evaluation:** deviance, actual/expected ratio, paired comparison over seeds, and Gini with
   500 bootstrap resamples.

![GAM effects and bins](result/gam_smooth.png)

## Run

Needs Python 3, R with `mgcv`, and git.

```bash
pip install -r requirements.txt
bash get_data.sh
bash run_pipeline.sh              # all 10 seeds, writes to outputs/
SEEDS=1,2 bash run_pipeline.sh    # quick test
```

## Files

```
src/             pipeline steps 01 to 17, in run order
figure/          saved metrics (JSON) behind the tables above
result/          figures
data_train.py, train_binned.py, gam_binning.R, binned_results/
                 earlier single-seed PyTorch version
```

The earlier PyTorch version has different claim counts in its test set (5,404 vs 3,968), so its
deviances (about 0.31) are **not comparable** with the tables above.

## Limitations

- One dataset and one train/test split.
- Severity: the top 0.5% of claims are capped in training and restored through a loading factor.
- Predicted total premium is 10 to 12% above the observed total on the test set.

## Contributions

| Member | Contribution |
|---|---|
| Ho | Report, slide revision |
| Hsu | Overall project direction, code (FFNN and CANN models) |
| Chang | Code for binning and for models with binned inputs, first draft of slides |
| Tsai | Code, slides |

## References

- Henckaerts et al. (2018). A data driven binning strategy for the construction of insurance tariff classes. *Scandinavian Actuarial Journal*.
- Schelldorfer and Wüthrich (2019). Nesting classical actuarial models into neural networks. SSRN 3320525.
- Dutang and Charpentier. CASdatasets. https://github.com/dutangc/CASdatasets
