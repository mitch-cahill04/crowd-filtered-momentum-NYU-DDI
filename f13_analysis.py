"""13F hedge-fund crowding tests (PLAN.md add-on, 2026-12-10)."""
import numpy as np
import pandas as pd

from common import DATA, report, thirds

IN = "/home/claude/final/f13_in"
HF_EVENTS = {'2014-03': 'Momentum / Tiger-cub unwind', '2014-04': 'Momentum / Tiger-cub unwind',
             '2016-01': 'Hedge-fund degrossing', '2016-02': 'Hedge-fund degrossing',
             '2022-01': 'Growth-fund rout', '2022-05': 'Tiger Global losses'}
OLD_EVENTS = {'2020-03': 'COVID degrossing', '2020-11': 'Vaccine rotation', '2021-01': 'GameStop / degrossing',
              '2021-03': 'Archegos', '2024-07': 'AI crowded-trade unwind'}


def link():
    """13F stock-quarters -> CRSP permno via ticker, accepted only if prices agree within 20%."""
    cr = pd.read_csv(f"{IN}/crowd13f.csv.gz", dtype={'CUSIP': str, 'ticker': str}, parse_dates=['period'])
    cr = cr[(cr.period >= '2013-06-30') & (cr.period <= '2024-09-30')]
    cr['tk'] = cr.ticker.str.upper().str.split('/').str[0].str.strip()
    c = pd.read_pickle(f"{DATA}/crspm2002_2024.pkl")
    c = c[c.shrcd.isin([10, 11])].copy()
    c['mdate'] = pd.to_datetime(c.date) + pd.offsets.MonthEnd(0)
    c['tk'] = c.ticker.astype(str).str.upper()
    cand = c[c.mdate >= '2010-01-01'][['tk', 'permno']].drop_duplicates()
    px = c[['permno', 'mdate', 'prc', 'shrout']].assign(prc=lambda x: x.prc.abs())
    x = cr.merge(cand, on='tk').merge(px, left_on=['permno', 'period'], right_on=['permno', 'mdate'])
    x['dev'] = (x.px / x.prc - 1).abs()
    x = x[x.dev <= 0.20].sort_values('dev').drop_duplicates(['CUSIP', 'period'])
    x = x.sort_values('n_inst', ascending=False).drop_duplicates(['permno', 'period'])
    sh = x.shrout * 1000
    x['HF_OWN'] = (x.hf_shares / sh).clip(upper=1)
    x['INST_OWN'] = (x.inst_shares / sh).clip(upper=1.5)
    x['N_HF'] = x.n_hf
    x = x.sort_values(['permno', 'period'])
    prev = x.groupby('permno').period.shift()
    gap = (x.period - prev).dt.days
    x['dN_HF'] = np.where(gap.between(80, 100), x.N_HF - x.groupby('permno').N_HF.shift(), np.nan)
    stats = {'13F stock-quarters with ticker': len(cr), 'linked to CRSP': len(x),
             'price-check pass rate': len(x) / max(1, cr.merge(cand, on='tk')[['CUSIP', 'period']].drop_duplicates().shape[0])}
    return x[['permno', 'period', 'HF_OWN', 'INST_OWN', 'N_HF', 'dN_HF', 'n_inst', 'issuer', 'tk']], stats


def to_months(x):
    """Quarter-end holdings -> the 3 return months they are used for (3, 4, 5 months after quarter end)."""
    out = []
    for k in (3, 4, 5):
        out.append(x.assign(date=x.period + pd.offsets.MonthEnd(k)))
    return pd.concat(out)


def build():
    x, stats = link()
    B = pd.read_parquet(f"{DATA}/panel_B.parquet")
    B = B[(B.date >= '2013-09-30') & (B.date <= '2024-12-31')]
    d = B.merge(to_months(x).drop(columns='period'), on=['permno', 'date'], how='left')
    return d, x, stats


def coverage(d):
    has = d.HF_OWN.notna()
    cap = (d.me_l1 * has).groupby(d.date).sum() / d.groupby('date').me_l1.sum()
    w = d[d.grp == 'Winners']
    win = w.HF_OWN.notna().groupby(w.date).mean()
    return pd.DataFrame({'mcap share': cap, 'winners share': win})


def spread_table(d, var='HF_OWN'):
    rows = {}
    for grp in ['Winners', 'Middle']:
        for ew in [False, True]:
            p = thirds(d, var, grp, ew=ew)
            s = p.High - p.Low
            r = report(s)
            rows[(grp, 'EW' if ew else 'VW')] = {'Quiet (low)': p.Low.mean() * 12, 'Crowded (high)': p.High.mean() * 12,
                                                 'Crowded - quiet': r['Return'], 't': r['t'],
                                                 'FF6 alpha': r['FF6 alpha'], 'FF6 t': r['FF6 t'], 'Months': r['Months']}
    return pd.DataFrame(rows).T


def gap_test(d, var='HF_OWN', ew=False):
    """(crowded - quiet) among winners minus the same among middle stocks."""
    a = thirds(d, var, 'Winners', ew=ew)
    b = thirds(d, var, 'Middle', ew=ew)
    g = ((a.High - a.Low) - (b.High - b.Low)).dropna()
    return report(g)


def distress(p):
    def mdd(r):
        w = (1 + r).cumprod()
        return (w / w.cummax() - 1).min()
    return pd.DataFrame({k: {'Volatility (monthly %)': p[k].std() * 100, 'Worst month %': p[k].min() * 100,
                             'Max drawdown %': mdd(p[k]) * 100} for k in ['Low', 'High']}).rename(
        columns={'Low': 'Quiet', 'High': 'Crowded'})


def events(d, var='HF_OWN'):
    out = []
    for ew in [False, True]:
        p = thirds(d, var, 'Winners', ew=ew)
        s = (p.High - p.Low)
        for m, lab in {**HF_EVENTS, **OLD_EVENTS}.items():
            v = s[s.index.strftime('%Y-%m') == m]
            out.append({'month': m, 'event': lab, 'set': 'HF news' if m in HF_EVENTS else 'earlier list',
                        'w': 'EW' if ew else 'VW', 'spread %': v.iloc[0] * 100 if len(v) else np.nan})
    return pd.DataFrame(out).pivot_table(index=['set', 'month', 'event'], columns='w', values='spread %')


def validate_old_score(d):
    w = d[(d.grp == 'Winners')].dropna(subset=['HF_OWN', 'CROWD_monthly'])
    rc = w.groupby('date').apply(lambda g: g[['CROWD_monthly', 'HF_OWN']].rank().corr().iloc[0, 1])
    w = w.assign(t=w.groupby('date').CROWD_monthly.transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=['Quiet', 'Medium', 'Crowded'])))
    by = w.groupby('t', observed=True)[['HF_OWN', 'INST_OWN', 'N_HF']].mean()
    sz = d[(d.grp == 'Winners')].dropna(subset=['HF_OWN'])
    rs = sz.groupby('date').apply(lambda g: g[['me_l1', 'HF_OWN']].rank().corr().iloc[0, 1])
    return rc.mean(), (rc > 0).mean(), by, rs.mean()


def filter_test(d, var='HF_OWN', cut=0.7):
    """Plain = all winners with 13F data (VW) minus all losers (VW); filter drops the top 30% of `var` among winners."""
    L = d[d.grp == 'Losers'].groupby('date').apply(lambda g: np.average(g.ret, weights=g.me_l1))
    w = d[(d.grp == 'Winners')].dropna(subset=[var]).copy()
    w['pct'] = w.groupby('date')[var].rank(pct=True)
    vw = lambda g: np.average(g.ret, weights=g.me_l1)
    plain = w.groupby('date').apply(vw) - L
    filt = w[w.pct <= cut].groupby('date').apply(vw) - L
    return pd.DataFrame({'Plain momentum': report(plain), 'Drop HF-crowded winners': report(filt)}).T


if __name__ == '__main__':
    pd.set_option('display.width', 200)
    d, x, stats = build()
    print(stats)
    cov = coverage(d)
    print('coverage (mean / min):\n', cov.mean().round(3), '\n', cov.min().round(3))
    print(x.sort_values('HF_OWN', ascending=False).drop_duplicates('permno').head(10)[['period', 'tk', 'issuer', 'HF_OWN', 'N_HF']])
    rc, pos, by, rs = validate_old_score(d)
    print(f'\nOld score vs HF_OWN among winners: avg rank corr {rc:.3f}, positive in {pos:.0%} of months; size vs HF_OWN corr {rs:.3f}')
    print(by.round(3))
    for var in ['HF_OWN', 'N_HF', 'dN_HF', 'INST_OWN']:
        print(f'\n=== thirds by {var}')
        print(spread_table(d, var).round(3))
        print('gap winners-middle VW:', gap_test(d, var)[['Return', 't', 'FF6 alpha', 'FF6 t']].round(3).to_dict(),
              '| EW:', gap_test(d, var, ew=True)[['Return', 't', 'FF6 alpha', 'FF6 t']].round(3).to_dict())
    print('\nDistress (HF_OWN winners, VW):\n', distress(thirds(d, 'HF_OWN', 'Winners')).round(1))
    print('Distress (EW):\n', distress(thirds(d, 'HF_OWN', 'Winners', ew=True)).round(1))
    print('\nDistress, OLD score in same months (VW):\n', distress(thirds(d.dropna(subset=['HF_OWN']), 'CROWD_monthly', 'Winners')).round(1))
    ev = events(d)
    print('\nEvents (crowded - quiet winners, %):\n', ev.round(1))
    print(ev.groupby(level='set').mean().round(1))
    print('\nFilter:\n', filter_test(d).round(3))
    d.to_parquet(f"{DATA}/panel_13f.parquet", index=False)
