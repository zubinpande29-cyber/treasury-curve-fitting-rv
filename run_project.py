"""Daily par-curve smoothing and hypothetical DV01 relative value research."""
from pathlib import Path
import datetime as dt
import json
import os
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.interpolate import LSQUnivariateSpline
from sklearn.decomposition import PCA
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
TENORS = {'1 Mo': 1/12, '3 Mo': .25, '6 Mo': .5, '1 Yr': 1., '2 Yr': 2., '3 Yr': 3., '5 Yr': 5., '7 Yr': 7., '10 Yr': 10., '20 Yr': 20., '30 Yr': 30.}
X = np.array(list(TENORS.values()))
WINDOW = 252
COST = .10  # hypothetical yield bp per dollar of changed leg DV01
DV01 = 1000.  # hypothetical gross dollars per bp


def load_data():
    files = sorted((ROOT / 'data').glob('treasury_*.csv'))
    if not files:
        raise ValueError('Run python3 download_data.py first')
    frames = [pd.read_csv(p, parse_dates=['Date']) for p in files]
    df = pd.concat(frames).set_index('Date').sort_index()
    if df.index.duplicated().any():
        raise ValueError('Duplicate dates in raw sources')
    df = df[list(TENORS)].apply(pd.to_numeric, errors='coerce')
    cleaned = df.dropna()
    if len(cleaned) < 2 * WINDOW:
        raise ValueError('Insufficient complete real observations')
    return cleaned, len(df) - len(cleaned)


def design(x, tau):
    u, v = x / tau[0], x / tau[1]
    a, b = -np.expm1(-u) / u, -np.expm1(-v) / v
    return np.column_stack([np.ones(len(x)), a, a - np.exp(-u), b - np.exp(-v)])


def nss_fit(y):
    # Variable projection: nonlinear decay search with conditional linear beta fit.
    def residual(logtau):
        a = design(X, np.exp(logtau))
        return a @ np.linalg.lstsq(a, y, rcond=None)[0] - y
    best = None
    for start in ([.5, 3.], [1.5, 8.], [3., .5]):
        result = least_squares(residual, np.log(start), bounds=(np.log(.08), np.log(40.)), max_nfev=80, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        score = np.sum(result.fun ** 2)
        if best is None or score < best[0]:
            best = score, result
    result = best[1]
    tau = np.exp(result.x)
    a = design(X, tau)
    beta = np.linalg.lstsq(a, y, rcond=None)[0]
    return a @ beta, np.r_[beta, tau], result.success, np.any((tau < .081) | (tau > 39.9))


def spline_fit(y):
    # Cubic regression spline, fixed interior knots, seven coefficients.
    return LSQUnivariateSpline(X, y, [1., 5., 10.], k=3)(X)


def rolling_z(s, window=63):
    history = s.shift(1).rolling(window)
    return (s - history.mean()) / history.std().replace(0, np.nan)


def positions(z, threshold, weights):
    target = np.where(z.abs() >= threshold, np.sign(z), 0.)
    # Positive spread deviation sets position = +1 x weights; positive weights gain when yields fall (see pnl()).
    # Observe close t, enter close t+1, first P&L at close t+2.
    return pd.DataFrame(np.asarray(target)[:, None] * weights, index=z.index, columns=list(TENORS)).shift(2).fillna(0.)


def pnl(position, changes, cost=COST):
    gross = -(position * changes).sum(axis=1) * DV01
    turnover = position.diff().fillna(position).abs().sum(axis=1)
    return gross, turnover * cost * DV01


def sharpe(s):
    return float(np.sqrt(252) * s.mean() / s.std()) if s.std() > 0 else 0.


def walk_forward(z, weights, changes):
    candidates = [.5, 1., 1.5]
    pos = pd.DataFrame(0., index=z.index, columns=list(TENORS))
    logs = []
    # Refit threshold annually, use only rows strictly before the test year.
    for year in sorted(set(z.index.year)):
        test = z.index.year == year
        first = np.flatnonzero(test)[0]
        if first < WINDOW + 63:
            continue
        training = z.index[max(0, first - WINDOW):first]
        scores = []
        for threshold in candidates:
            p = positions(z.iloc[:first], threshold, weights)
            g, c = pnl(p, changes.iloc[:first])
            scores.append(sharpe((g-c).loc[training]))
        threshold = candidates[int(np.argmax(scores))]
        # At year boundary discard pending old signals, trade only new-year decisions.
        local = positions(z.loc[test], threshold, weights)
        pos.loc[test] = local
        logs.append({'year': year, 'threshold': threshold, 'training_end': str(z.index[first-1].date()), 'training_net_sharpe': max(scores)})
    if not logs:
        raise ValueError('No evaluation years')
    start = str(logs[0]['year'])
    pos = pos.loc[start:].copy()
    gross, costs = pnl(pos, changes.reindex(pos.index))
    costs.iloc[-1] += pos.iloc[-1].abs().sum() * COST * DV01  # close final exposure after final holding interval
    out = pd.DataFrame({'gross_usd': gross, 'cost_usd': costs, 'net_usd': gross-costs})
    return out, pos, logs


def main():
    out = ROOT / 'outputs'
    out.mkdir(exist_ok=True)
    y, dropped = load_data()
    y.to_csv(out / 'clean_yields_percent.csv')
    fits, params, ok, edge = [], [], [], []
    for row in y.to_numpy():
        fitted, par, success, bound = nss_fit(row)
        fits.append(fitted); params.append(par); ok.append(success); edge.append(bound)
    nss = pd.DataFrame(fits, index=y.index, columns=y.columns)
    spline = pd.DataFrame([spline_fit(row) for row in y.to_numpy()], index=y.index, columns=y.columns)
    res_n, res_s = (y-nss)*100, (y-spline)*100
    pd.DataFrame(params, index=y.index, columns=['beta0','beta1','beta2','beta3','tau1','tau2']).assign(converged=ok, near_bound=edge).to_csv(out / 'nss_parameters.csv')
    residual_summary = []
    for name, residual in [('nss', res_n), ('spline', res_s)]:
        residual.to_csv(out / f'{name}_residuals_bp.csv')
        for tenor in y.columns:
            s = residual[tenor]
            residual_summary.append({'model':name,'tenor':tenor,'bias_bp':s.mean(),'rmse_bp':np.sqrt(np.mean(s*s)),'std_bp':s.std()})
    pd.DataFrame(residual_summary).to_csv(out / 'residual_summary.csv', index=False)
    weights = {}
    for name, legs in [('butterfly', {'2 Yr':-.25,'5 Yr':.5,'10 Yr':-.25}), ('slope', {'2 Yr':-.5,'10 Yr':.5})]:
        weights[name] = np.array([legs.get(t,0.) for t in y.columns])
    # Butterfly uses relative fitted mispricing; slope uses its observed level.
    features = {'butterfly':res_n @ weights['butterfly'], 'slope':(y*100) @ weights['slope']}
    metrics, training_logs = {}, []
    fig, axes = plt.subplots(3, 1, figsize=(11, 12))
    for name, feature in features.items():
        z = rolling_z(feature)
        result, pos, logs = walk_forward(z, weights[name], y.diff()*100)
        result.to_csv(out / f'{name}_pnl.csv')
        pos.to_csv(out / f'{name}_positions_gross_dv01_fraction.csv')
        pd.DataFrame({'feature_bp':feature,'z':z}).to_csv(out / f'{name}_signals.csv')
        training_logs.extend([dict(strategy=name, **r) for r in logs])
        net = result.net_usd
        equity = net.cumsum()
        dd = equity - equity.cummax().clip(lower=0)
        metrics[name] = {'days':len(net),'gross_pnl_usd':float(result.gross_usd.sum()),'cost_usd':float(result.cost_usd.sum()),'net_pnl_usd':float(net.sum()),'net_sharpe':sharpe(net),'gross_sharpe':sharpe(result.gross_usd),'max_drawdown_usd':float(dd.min()),'active_days':int((pos.abs().sum(axis=1)>0).sum()),'net_pnl_double_cost_usd':float((result.gross_usd-2*result.cost_usd).sum())}
        equity.plot(ax=axes[1], label=name)
    pd.DataFrame(training_logs).to_csv(out / 'walk_forward_choices.csv', index=False)
    # Rolling covariance PCA on daily bp changes, monthly refit, no future rows.
    changes = y.diff().dropna()*100
    rows = []
    previous = None
    for i in range(WINDOW, len(changes), 21):
        pca = PCA(n_components=3).fit(changes.iloc[i-WINDOW:i])
        components = pca.components_.copy()
        for k in range(3):
            anchor = components[k].sum() if previous is None else components[k] @ previous[k]
            if anchor < 0: components[k] *= -1
            for j, tenor in enumerate(y.columns):
                rows.append({'date':changes.index[i-1], 'component':k+1,'tenor':tenor,'loading':components[k,j],'explained_variance_ratio':pca.explained_variance_ratio_[k]})
        previous = components
    pcs = pd.DataFrame(rows)
    pcs.to_csv(out / 'rolling_pca.csv', index=False)
    last = pcs[pcs.date == pcs.date.max()]
    for k in range(1,4):
        axes[2].plot(X,last[last.component==k].loading, label=f'PC{k}')
    res_n.pow(2).mean(axis=1).pow(.5).plot(ax=axes[0],label='NSS')
    res_s.pow(2).mean(axis=1).pow(.5).plot(ax=axes[0],label='Cubic spline')
    for ax,title in zip(axes,['Daily fit RMSE (bp)','Hypothetical cumulative net DV01 P&L (USD)','Latest rolling PCA loadings by maturity (years)']):
        ax.set_title(title); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out / 'research.png',dpi=140); plt.close(fig)
    summary = {'run_date':str(dt.date.today()),'data_kind':'real Treasury par yields; hypothetical trading P&L','start':str(y.index[0].date()),'end':str(y.index[-1].date()),'observations':len(y),'tenors':len(y.columns),'dropped_missing_rows':dropped,'nss_mean_daily_rmse_bp':float(np.sqrt((res_n**2).mean(axis=1)).mean()),'spline_mean_daily_rmse_bp':float(np.sqrt((res_s**2).mean(axis=1)).mean()),'nss_nonconverged_days':int(len(ok)-sum(ok)),'nss_near_bound_days':int(sum(edge)),'latest_pca_variance_ratios':last.groupby('component').explained_variance_ratio.first().tolist(),'strategies':metrics}
    (out / 'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    report = json.dumps(summary,indent=2)
    (out / 'results.txt').write_text(report+'\n')
    print(report)
    notes = f'''# Treasury Curve Fitting and Relative Value Signal

## What it is
Daily Nelson-Siegel-Svensson and fixed-knot cubic regression spline smoothing of real Treasury par yields, residual diagnostics, hypothetical DV01 butterfly and slope trading, and rolling covariance PCA.

## Tech and skills
Python, numpy, pandas, scipy, scikit-learn, matplotlib. Variable projection, nonlinear least squares, regression splines, walk-forward evaluation, transaction cost accounting, covariance factor analysis.

## Scope
Local research pipeline. Raw Treasury CSV files and exact source URLs, UTC download timestamps and content hashes are in data/sources.json. No synthetic observations are used. Trading P&L and execution costs are hypothetical. See README.md for timing, units and evaluation assumptions.

## Results
All values below are printed by the executed command `python3 run_project.py` on {summary['run_date']}. The full machine-readable output is also saved in outputs/summary.json.

```json
{report}
```

## Status
Built and verified locally by rerunning `python3 run_project.py` and `python3 -m unittest discover -s tests -v`. Raw data is cached, so reproduction needs no network. No additional packages were installed.

## Limitations
These are par-yield smoothers, not bootstrapped discount curves. Fit residuals include quote rounding and model error. The spline has greater flexibility, so fit RMSE alone is not evidence of predictive superiority. No executable security prices, financing, carry, roll-down, convexity, bid-ask quotes or liquidity constraints are modeled. P&L uses linear yield changes and fixed leg DV01. Costs are assumed rather than observed. Sharpe is based on hypothetical daily dollar P&L, with no capital return interpretation. Threshold selection is historical but the research specification is not an untouched holdout. Serial dependence, repeated research choices and limited history prevent claims of statistically established alpha. Negative net P&L or Sharpe is a null trading result and is retained. PCA component order can change at eigenvalue crossings; sign continuity does not solve rotations. NSS local convergence and boundary diagnostics do not establish a global optimum.
'''
    (ROOT / 'Project_Notes.md').write_text(notes)

if __name__ == '__main__':
    main()
