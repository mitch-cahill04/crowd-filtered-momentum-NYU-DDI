"""Run every pre-specified test and print one block per question."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from common import *

A = pd.read_parquet(f"{DATA}/panel_A.parquet")
B = pd.read_parquet(f"{DATA}/panel_B.parquet")
C = pd.read_parquet(f"{DATA}/panel_C.parquet")
pd.set_option('display.width', 220)


def main_test(d, var, label, ew=False):
    pw, pm = thirds(d, var, 'Winners', ew=ew), thirds(d, var, 'Middle', ew=ew)
    sw, sm_ = pw['Low'] - pw['High'], pm['Low'] - pm['High']
    gap = (sw - sm_).dropna()
    rw, rm, rg = report(sw), report(sm_), report(gap)
    return pd.Series({'Win Low': pw['Low'].mean() * 12, 'Win High': pw['High'].mean() * 12,
                      'Mid Low': pm['Low'].mean() * 12, 'Mid High': pm['High'].mean() * 12,
                      'Win L-H': rw['Return'], 't': rw['t'], 'FF6 a': rw['FF6 alpha'], 'FF6 t': rw['FF6 t'],
                      'Mid L-H': rm['Return'], 't(mid)': rm['t'],
                      'Gap': rg['Return'], 't(gap)': rg['t'], 'Months': rg['Months']}, name=label), sw, pw


def strategy(d, var, label, cost=0.0025, drop=0.30):
    W = d[d.grp == 'Winners'].dropna(subset=[var])
    W = W.assign(r=W.groupby('date')[var].rank(pct=True))
    lp, tlp = vw_portfolio(d[d.grp == 'Winners'])
    lf, tlf = vw_portfolio(W[W.r <= 1 - drop])
    sh, tsh = vw_portfolio(d[d.grp == 'Losers'])
    rows = []
    for name, r, to in [('Plain', lp - sh, tlp + tsh), ('Filtered', lf - sh, tlf + tsh)]:
        r = r.dropna()
        net = r - 2 * to.reindex(r.index).fillna(0) * cost
        s = report(r, f'{label}: {name}')
        s['Turnover'] = to.mean(); s['Net'] = net.mean() * 12
        rows.append(s)
    return pd.DataFrame(rows)[['Return', 'Sharpe', 'FF6 alpha', 'FF6 t', 'Turnover', 'Net', 'Months']]


def event_test(spread, label):
    """Mean of a monthly spread in event months vs other months (OLS on event dummy, plain SEs)."""
    s = spread.dropna()
    e = event_dummy(s.index)
    fit = sm.OLS(s, sm.add_constant(e)).fit()
    ev = s[e == 1]
    return pd.Series({'Normal months %/mo': fit.params['const'] * 100,
                      'Event months %/mo': (fit.params['const'] + fit.params.iloc[1]) * 100,
                      'Difference': fit.params.iloc[1] * 100, 't(diff)': fit.tvalues.iloc[1],
                      'Event months': int(e.sum()), 'Events negative': int((ev < 0).sum())}, name=label), \
        ev.rename(label)


def distress(r, label):
    r = r.dropna()
    wealth = (1 + r).cumprod()
    dd = (wealth / wealth.cummax() - 1).min()
    worst10 = r.nsmallest(10).index
    return pd.Series({'Mean %/mo': r.mean() * 100, 'Vol %/mo': r.std() * 100, 'Skew': r.skew(),
                      'Worst month %': r.min() * 100, 'Max drawdown %': dd * 100,
                      'Worst-10 that are events': int(event_dummy(worst10).sum())}, name=label)


if __name__ == '__main__':
    print('=' * 30, 'Q1 MAIN TEST (Low − High crowding, winners vs middle)')
    res, spreads, legs = [], {}, {}
    for d, var, lab in [(A, 'CROWD_full', 'A 1980–2000, full score'), (A, 'CROWD_monthly', 'A 1980–2000, monthly score'),
                        (B, 'CROWD_monthly', 'B 2002–2024, monthly score'), (C, 'CROWD_char', 'C 2002–2016, char score'),
                        (A, 'N_LONG', 'A 1980–2000, # strategies long'), (C, 'N_LONG', 'C 2002–2016, # strategies long')]:
        r, sw, pw = main_test(d, var, lab)
        res.append(r); spreads[lab] = sw; legs[lab] = pw
    print(pd.DataFrame(res).round(3).to_string())
    print('corr(full, monthly score) in A:', A[['CROWD_full', 'CROWD_monthly']].corr().iloc[0, 1].round(2),
          '| winners only:', A[A.grp == 'Winners'][['CROWD_full', 'CROWD_monthly']].corr().iloc[0, 1].round(2))
    print('corr(N_LONG, crowd) winners A:', A[A.grp == 'Winners'][['N_LONG', 'CROWD_full']].corr().iloc[0, 1].round(2),
          '| C:', C[C.grp == 'Winners'][['N_LONG', 'CROWD_char']].corr().iloc[0, 1].round(2))

    print('=' * 30, 'Q1b B by sub-period')
    sw = spreads['B 2002–2024, monthly score']
    for a, b in [('2002', '2008'), ('2009', '2015'), ('2016', '2024')]:
        print(a, b, report(sw.loc[a:b])[['Return', 't', 'FF6 alpha', 'FF6 t']].round(3).to_dict())

    print('=' * 30, 'Q2 STRATEGY plain vs filtered')
    print(pd.concat([strategy(A, 'CROWD_full', 'A full'), strategy(B, 'CROWD_monthly', 'B monthly'),
                     strategy(C, 'CROWD_char', 'C char'), strategy(A, 'N_LONG', 'A #strategies'),
                     strategy(C, 'N_LONG', 'C #strategies')]).round(3).to_string())

    print('=' * 30, 'Q3 EVENTS: High − Low crowded winners (positive = crowded did better)')
    ev_rows, ev_months = [], []
    for lab, s in spreads.items():
        row, evm = event_test(-s, lab)
        ev_rows.append(row); ev_months.append(evm)
    print(pd.DataFrame(ev_rows).round(2).to_string())
    print((pd.concat(ev_months, axis=1) * 100).round(1).to_string())
    # momentum strategy itself in event months
    for name, d in [('A', A), ('B', B)]:
        lw, _ = vw_portfolio(d[d.grp == 'Winners']); lo, _ = vw_portfolio(d[d.grp == 'Losers'])
        row, evm = event_test(lw - lo, f'{name} momentum L/S')
        print(row.round(2).to_dict()); print((evm * 100).round(1).to_dict())

    print('=' * 30, 'Q4 DISTRESS: crowded vs quiet winners (VW long-only legs, excess of nothing)')
    rows = []
    for lab, pw in legs.items():
        rows.append(distress(pw['High'], lab + ' | High'))
        rows.append(distress(pw['Low'], lab + ' | Low'))
    print(pd.DataFrame(rows).round(2).to_string())


def horizon(d, var, group='Winners', H=12):
    """Average cumulative VW return of High vs Low thirds over the H months after formation (event time)."""
    x = d[d.grp == group].dropna(subset=[var]).copy()
    x['t'] = x.groupby('date')[var].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False))
    x = x[x.t != 1]
    allret = d[['permno', 'date', 'ret']].copy()
    dates = np.sort(d.date.unique())
    pos = {dt: i for i, dt in enumerate(dates)}
    R = allret.pivot(index='date', columns='permno', values='ret').reindex(dates)
    paths = {0: [], 2: []}
    for dt, g in x.groupby('date'):
        i = pos[dt]
        if i + H > len(dates):
            continue
        for t, gg in g.groupby('t'):
            w = gg.set_index('permno').me_l1
            w = w / w.sum()
            fut = R.iloc[i:i + H][w.index].fillna(0)            # stocks that disappear earn 0 afterwards
            paths[t].append((fut @ w).to_numpy())              # buy-and-hold weights would drift; fixed weights kept simple
    lo, hi = np.mean(paths[0], axis=0), np.mean(paths[2], axis=0)
    return pd.DataFrame({'Low cum %': np.cumsum(lo) * 100, 'High cum %': np.cumsum(hi) * 100,
                         'High − Low month %': (hi - lo) * 100}, index=range(1, H + 1))


if __name__ == '__main__':
    print('=' * 30, 'Q5 HOLDING HORIZON (winners, months after formation)')
    for d, var, lab in [(A, 'CROWD_full', 'A full'), (B, 'CROWD_monthly', 'B monthly')]:
        print(lab); print(horizon(d, var).round(2).T.to_string())

    print('=' * 30, 'Q6 CROWDED SHORTS: losers by # strategies short (High − Low; positive = crowded shorts rallied)')
    for d, lab in [(A, 'A 1980–2000'), (C, 'C 2002–2016')]:
        p = thirds(d, 'N_SHORT', 'Losers')
        s = p['High'] - p['Low']
        print(lab, report(s)[['Return', 't', 'FF6 alpha', 'FF6 t']].round(3).to_dict())
        row, evm = event_test(s, lab)
        print(row.round(2).to_dict(), (evm * 100).round(1).to_dict())


if __name__ == '__main__':
    print('=' * 30, 'Q7 EQUAL-WEIGHTED CHECK (main test + events)')
    res, evs, evm_all = [], [], []
    for d, var, lab in [(A, 'CROWD_full', 'A full EW'), (B, 'CROWD_monthly', 'B monthly EW'), (C, 'CROWD_char', 'C char EW'),
                        (A, 'N_LONG', 'A #strat EW'), (C, 'N_LONG', 'C #strat EW')]:
        r_, sw, pw = main_test(d, var, lab, ew=True)
        res.append(r_)
        row, evm = event_test(-sw, lab); evs.append(row); evm_all.append(evm)
    print(pd.DataFrame(res).round(3).to_string())
    print(pd.DataFrame(evs).round(2).to_string())
    print((pd.concat(evm_all, axis=1) * 100).round(1).to_string())
