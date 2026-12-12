"""Position sizing with the hype score, and crash protection (vol-managed momentum). Rules in PLAN.md."""
import numpy as np
import pandas as pd
from common import DATA, report

A = pd.read_parquet(f"{DATA}/panel_A.parquet")
B = pd.read_parquet(f"{DATA}/panel_B.parquet")
UMD = pd.read_parquet(f"{DATA}/ff6_daily_1963.parquet")['UMD']
COST = 0.0025


def weighted_portfolio(sel, wcol):
    """Monthly return and one-sided turnover with weights ∝ wcol (drift-adjusted turnover)."""
    w = sel[['date', 'permno', wcol, 'ret']].dropna().copy()
    w = w[w[wcol] > 0]
    w['w'] = w[wcol] / w.groupby('date')[wcol].transform('sum')
    ret = w.assign(x=w.w * w.ret).groupby('date').x.sum()
    W = w.pivot(index='date', columns='permno', values='w').fillna(0)
    R = w.pivot(index='date', columns='permno', values='ret').fillna(0)
    drift = W.shift(1) * (1 + R.shift(1))
    drift = drift.div(drift.sum(axis=1), axis=0).fillna(0)
    return ret, ((W - drift).abs().sum(axis=1) / 2).reindex(ret.index).fillna(0)


def vol_scale(index, target=0.12, window=126, cap=2.0):
    """Scale for holding month t from daily UMD vol over the 126 trading days before month t starts."""
    vol = UMD.rolling(window).std() * np.sqrt(252)
    month_end_vol = vol.groupby(vol.index.to_period('M')).last()
    s = (target / month_end_vol).clip(upper=cap)
    s.index = s.index.to_timestamp('M')
    return s.shift(1).reindex(index)                 # known at the end of month t-1


def stats(r, to, name):
    r = r.dropna()
    net = r - 2 * to.reindex(r.index).fillna(0) * COST
    wealth = (1 + r).cumprod()
    s = report(r, name)
    return pd.Series({'Return': s['Return'], 'Sharpe': s['Sharpe'], 'FF6 alpha': s['FF6 alpha'], 'FF6 t': s['FF6 t'],
                      'Vol': r.std() * np.sqrt(12), 'Worst month': r.min(), 'Max drawdown': (wealth / wealth.cummax() - 1).min(),
                      'Net (25 bps)': net.mean() * 12, 'Net Sharpe': net.mean() / net.std() * np.sqrt(12)}, name=name)


def run(d, crowd, label):
    W = d[d.grp == 'Winners'].copy()
    W['rank'] = W.groupby('date')[crowd].rank(pct=True)
    W['w_plain'] = W.me_l1
    has = W[crowd].notna()                                  # as in pitch 2: hype versions use winners with a crowd score
    W['w_drop'] = np.where(has & (W['rank'] <= 0.70), W.me_l1, 0.0)
    W['w_half'] = np.where(has, np.where(W['rank'] > 0.70, 0.5, 1.0) * W.me_l1, 0.0)
    W['w_invrisk'] = W.me_l1 / W.VOL12_l1
    L = d[d.grp == 'Losers'].assign(w_plain=lambda x: x.me_l1)
    sh, tsh = weighted_portfolio(L, 'w_plain')
    rows, series = [], {}
    for name, col in [('Plain', 'w_plain'), ('Drop crowded (pitch 2)', 'w_drop'),
                      ('Half-weight crowded', 'w_half'), ('Inverse risk', 'w_invrisk')]:
        lg, tl = weighted_portfolio(W, col)
        r, to = (lg - sh).dropna(), (tl + tsh)
        rows.append(stats(r, to, f'{label} · {name}')); series[name] = (r, to)
    for base in ['Plain', 'Half-weight crowded']:
        r, to = series[base]
        s = vol_scale(r.index)
        rs = (s * r).dropna()
        to_s = (s * to + s.diff().abs().fillna(0) / 2).reindex(rs.index)   # rescaling the whole book also trades
        rows.append(stats(rs, to_s, f'{label} · {base} + crash protection'))
        series[base + ' + crash protection'] = (rs, to_s)
    return pd.DataFrame(rows), series


if __name__ == '__main__':
    pd.set_option('display.width', 220)
    for d, crowd, lab in [(A, 'CROWD_full', 'A 1980–2000'), (B, 'CROWD_monthly', 'B 2002–2024')]:
        t, ser = run(d, crowd, lab)
        print(t.round(3).to_string())
        s = vol_scale(ser['Plain'][0].index)
        print(lab, 'crash-protection scale: mean %.2f, min %.2f, max %.2f, share capped %.0f%%' %
              (s.mean(), s.min(), s.max(), 100 * (s >= 2).mean()))
        for ev in ['2009-04', '2020-11', '2021-01', '1998-08', '2000-04']:
            dt = pd.Timestamp(ev) + pd.offsets.MonthEnd(0)
            if dt in ser['Plain'][0].index:
                print('  ', ev, {k: round(v[0].get(dt, np.nan) * 100, 1) for k, v in ser.items()})
