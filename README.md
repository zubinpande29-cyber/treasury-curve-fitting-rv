# Treasury Curve Fitting and Relative Value Signal

Fits daily Nelson-Siegel-Svensson and cubic spline curves to Treasury par yields, tests two hypothetical mean-reversion relative value trades on the residuals, and runs rolling PCA.

**Data:** REAL daily US Treasury par yields (official Treasury CSV, 2020-01-02 to 2025-12-31, 1,500 observations, 11 tenors). HYPOTHETICAL: all trading P&L, positions, costs and execution assumptions. No synthetic observations are used.

## Results

From `outputs/summary.json` and `outputs/results.txt` (fixed $1,000 per bp gross DV01, costs included):

| Metric | Value |
|---|---|
| Mean daily fit RMSE, NSS / spline | 3.54 bp / 2.11 bp |
| PCA variance explained, PC1 / PC2 / PC3 (latest) | 80.7% / 11.0% / 2.9% |
| Butterfly net P&L, net Sharpe | -$20,200, -0.63 (gross Sharpe 0.31) |
| Butterfly net P&L at doubled costs | -$50,400 |
| Slope net P&L, net Sharpe | +$25,400, 0.21 (gross Sharpe 0.32) |
| Slope net P&L at doubled costs | +$11,800 |

![Daily fit RMSE, hypothetical cumulative net P&L, and latest PCA loadings](outputs/research.png)

## How to run

Needs Python 3 with numpy, pandas, scipy, scikit-learn and matplotlib.

```sh
python3 run_project.py
python3 -m pytest -q                      # or: python3 -m unittest discover -s tests -v
```

The raw yield cache is in `data/`. To refresh it (needs network): `python3 download_data.py`.

## Limits

- Weak or null result: the butterfly loses money net of costs, the slope trade is small with a Sharpe of 0.21, and there is no statistically established alpha.
- Smoothing accuracy is not evidence of a profitable signal. The spline is non-interpolating, so in-sample RMSE is an imperfect model comparison against NSS.
- NSS had 34 days with parameters near an optimizer bound (0 non-converged days).
- All P&L is hypothetical, with a close-execution convention on indicative par yields (not traded closes) and a cost assumption of 0.1 bp of yield per dollar of changed DV01.
- Omitted: security selection, carry, financing, convexity, market liquidity, and any notional or capital return claim.

## Details

Real daily Treasury par yields with daily Nelson-Siegel-Svensson (NSS) and cubic spline fits, tenor residuals, hypothetical relative value trades and rolling PCA.

To refresh the raw cache, use `python3 download_data.py`. Existing files are preserved. `data/sources.json` records each source URL, actual UTC download timestamp and content hash. Download failures, if any, append to `data/download_failures.log`. The cached source is the official Treasury daily par yield CSV endpoint. No synthetic observations are used. All trading results and execution assumptions are hypothetical.

The loader sorts dates, rejects duplicates, retains common maturities and drops incomplete rows without filling holidays or missing quotes. Yields arrive in percent and are converted to basis points for residuals and P&L. NSS uses conditional linear coefficient fits inside bounded multistart nonlinear decay optimization. The cubic regression spline uses fixed interior knots at the one, five and ten year maturities. Both are par-yield smoothers, not discount curve bootstraps. Residuals are observed minus fitted yield. The spline is deliberately non-interpolating; its extra flexibility makes in-sample RMSE an imperfect model comparison.

The butterfly feature is the NSS residual spread with yield weights negative one quarter at two years, positive one half at five years and negative one quarter at ten years. The slope feature is half the observed ten year minus two year yield. Each feature uses a rolling z-score against the previous sixty-three observations. A positive deviation sets the position to plus one times the weight vector, and a positive weight gains when that yield falls (P&L is minus weight times yield change times DV01), implementing mean reversion. Both weight vectors have zero signed DV01 and unit gross DV01. The butterfly is DV01 neutral but not duration-time neutral.

A signal observed at close t enters at close t+1 and earns its first daily yield-change P&L at close t+2. This is a hypothetical close execution convention because the Treasury observations are indicative par yields rather than traded security closes. Gross risk is fixed at one thousand dollars per basis point. P&L is negative signed leg DV01 times the next holding interval yield change. Costs are one tenth of a yield basis point per dollar of changed leg DV01, including entry, exit, reversals and terminal liquidation. The report also doubles this assumed cost. There is no notional or capital return claim.

Each calendar test year chooses a z-score entry threshold from a fixed grid using only the preceding trading year's net Sharpe. Initial years without sufficient training and feature warmup are excluded. Thresholds are held fixed during each test year. Training trades use the same entry delay and costs. At year boundaries pending old signals are discarded; existing positions are liquidated through the ordinary turnover calculation. Positions reset for the new year's signals. No fitting, standardization or threshold selection uses future dates. Daily NSS fitting is cross-sectional, using only the current curve. PCA uses the prior trading year of daily basis point changes, refits approximately monthly, and saves the window end date, all tenor loadings and explained variance. Covariance PCA preserves each tenor's actual yield-change variance. Signs are aligned to the prior fit; component rotations remain possible.

`outputs/` contains clean observations, NSS parameters and convergence flags, residuals and tenor diagnostics, signals, daily positions, gross and net P&L, annual threshold choices, rolling PCA, a summary JSON, a printed result log and a chart. `Project_Notes.md` is regenerated from the executed analysis output. Tests check entry timing, transaction accounting, future-data isolation, source integrity, curve fits and PCA orthogonality.

Inspect net results honestly: smoothing accuracy is not evidence of a profitable signal. The study omits security selection, carry, financing, convexity and market liquidity, and provides no statistically established alpha claim.
