"""Shared helpers for the final project (crowding and momentum, 1980–2024)."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA = "/home/claude/final/data"
SIX = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'UMD']

EVENTS = {  # news-documented crowding / deleveraging months (fixed before testing)
    '1998-08': 'LTCM', '1998-09': 'LTCM', '2000-04': 'Tech bubble bursts', '2007-08': 'Quant quake',
    '2009-03': 'Momentum crash', '2009-04': 'Momentum crash', '2009-05': 'Momentum crash',
    '2020-03': 'COVID degrossing', '2020-11': 'Vaccine rotation', '2021-01': 'GameStop / degrossing',
    '2021-03': 'Archegos', '2024-07': 'AI crowded-trade unwind',
}


def load_ff():
    ff = pd.read_csv(f"{DATA}/ff_monthly.csv", index_col=0, parse_dates=True)
    ff.index = ff.index + pd.offsets.MonthEnd(0)
    return ff


FF = load_ff()


def residual_momentum(panel, ff=FF, window=36):
    """Blitz-Huij-Martens residual momentum from monthly returns.

    At month t: regress excess returns t-35..t on FF3 (needs all 36 months);
    score = mean(residual t-11..t-1) / std(residual t-11..t-1). Returned dated t (lag it before trading).
    """
    R = panel.pivot(index='date', columns='permno', values='ret').sort_index()
    f = ff.reindex(R.index)
    Y = R.sub(f['RF'], axis=0).to_numpy()
    X = np.column_stack([np.ones(len(R)), f[['Mkt-RF', 'SMB', 'HML']].to_numpy()])
    out = {}
    for i in range(window - 1, len(R)):
        y = Y[i - window + 1:i + 1]
        x = X[i - window + 1:i + 1]
        if np.isnan(x).any():
            continue
        ok = ~np.isnan(y).any(axis=0)
        if ok.sum() == 0:
            continue
        b = np.linalg.lstsq(x, y[:, ok], rcond=None)[0]
        e = y[:, ok] - x @ b
        e = e[window - 12:window - 1]                    # t-11 .. t-1
        s = e.mean(axis=0) / e.std(axis=0, ddof=1)
        out[R.index[i]] = pd.Series(s, index=R.columns[ok])
    sig = pd.concat(out, names=['date', 'permno']).rename('ResMom').reset_index()
    return sig


def report(r, name=''):
    """Annualized mean, Sharpe, t, and CAPM / FF6 alpha of a monthly return series."""
    r = r.dropna()
    j = pd.concat([r.rename('r'), FF[SIX]], axis=1, join='inner')
    capm = sm.OLS(j.r, sm.add_constant(j['Mkt-RF'])).fit()
    ff6 = sm.OLS(j.r, sm.add_constant(j[SIX])).fit()
    return pd.Series({'Return': r.mean() * 12, 'Sharpe': r.mean() / r.std() * np.sqrt(12),
                      't': r.mean() / r.std() * np.sqrt(len(r)),
                      'CAPM alpha': capm.params['const'] * 12, 'CAPM t': capm.tvalues['const'],
                      'FF6 alpha': ff6.params['const'] * 12, 'FF6 t': ff6.tvalues['const'],
                      'Months': len(r)}, name=name)


def vw(x):
    return np.average(x['ret'], weights=x['me_l1'])


def nyse_groups(d, sig='sig_l1'):
    """Winners / Middle / Losers from NYSE breakpoints on the lagged signal (class convention)."""
    q = d[d.exchcd == 1].groupby('date')[sig].quantile([.1, .3, .7, .9]).unstack()
    q.columns = ['p10', 'p30', 'p70', 'p90']
    d = d.drop(columns=[c for c in q.columns if c in d], errors='ignore').merge(q, left_on='date', right_index=True)
    d['grp'] = np.select([d[sig] >= d.p90, d[sig] <= d.p10, (d[sig] > d.p30) & (d[sig] < d.p70)],
                         ['Winners', 'Losers', 'Middle'], default='Other')
    return d


def thirds(d, var, group, min_n=10, ew=False):
    """VW (or EW) returns of low / medium / high thirds of `var` within a momentum group, each month."""
    x = d[d.grp == group].dropna(subset=[var])
    x = x.assign(t=x.groupby('date')[var].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False)))
    p = (x.groupby(['date', 't'])['ret'].mean() if ew else x.groupby(['date', 't']).apply(vw)).unstack()
    n = x.groupby(['date', 't']).size().unstack()
    p = p[(n >= min_n).all(axis=1)]
    p.columns = ['Low', 'Medium', 'High']
    return p


def vw_portfolio(sel):
    """Monthly return and one-sided turnover of a value-weighted portfolio of selected stock-months."""
    w = sel[['date', 'permno', 'me_l1', 'ret']].copy()
    w['w'] = w.me_l1 / w.groupby('date').me_l1.transform('sum')
    ret = w.assign(x=w.w * w.ret).groupby('date').x.sum()
    W = w.pivot(index='date', columns='permno', values='w').fillna(0)
    R = w.pivot(index='date', columns='permno', values='ret').fillna(0)
    drift = W.shift(1) * (1 + R.shift(1))
    drift = drift.div(drift.sum(axis=1), axis=0).fillna(0)
    return ret, ((W - drift).abs().sum(axis=1) / 2).iloc[1:]


def event_dummy(index):
    return pd.Series([d.strftime('%Y-%m') in EVENTS for d in index], index=index).astype(int)
