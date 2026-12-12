"""Build the analysis panels used by the final notebook and save them to data/*.parquet.

A: 1980–2000 class panel with class signals (full crowd score, monthly crowd score, strategy-overlap count).
B: 2002–2024 CRSP monthly with rebuilt residual momentum and monthly crowd score.
C: 2002–2016 characteristics (~900 larger stocks) with a closer crowd score and strategy-overlap count.
"""
import numpy as np
import pandas as pd
from common import DATA, residual_momentum, nyse_groups

OVERLAP_SIGNALS = ['Accruals', 'AnnouncementReturn', 'AssetGrowth', 'BM', 'BookLeverage', 'CBOperProf',
                   'CompositeDebtIssuance', 'DivSeason', 'EP', 'EntMult', 'GP', 'IntanBM', 'InvestPPEInv',
                   'NOA', 'OScore', 'OrgCap', 'ReturnSkew', 'ShareIss1Y', 'ShareIss5Y', 'Size', 'roaq']


def monthly_clues(d):
    """Crowd clues that need only monthly returns and size. Higher = more crowded. Dated t."""
    d = d.sort_values(['permno', 'date'])
    g = d.groupby('permno')['ret']
    d['RET1M'] = d['ret']
    d['VOL12'] = g.transform(lambda s: s.rolling(12, min_periods=10).std())
    d['MAX3'] = g.transform(lambda s: s.rolling(3, min_periods=3).max())
    d['SMALL'] = -np.log(d['me'].where(d['me'] > 0))
    return d


def lag_and_rank(d, clues, score_name):
    g = d.groupby('permno')
    for c in clues:
        d[c + '_l1'] = g[c].shift(1)
        d[c + '_pct'] = d.groupby('date')[c + '_l1'].rank(pct=True)
    d[score_name] = d[[c + '_pct' for c in clues]].mean(axis=1, skipna=False)
    return d


def rank_score(d, clues, score_name):
    """Percentile-rank each lagged clue within month (tradable stocks) and average them."""
    for c in clues:
        d[c + '_pct'] = d.groupby('date')[c + '_l1'].rank(pct=True)
    d[score_name] = d[[c + '_pct' for c in clues]].mean(axis=1, skipna=False)
    return d


def overlap_counts(d, sig_frames, long_high=None, nyse=True):
    """Number of strategies with the stock in its long (top decile) / short (bottom decile) leg, lagged."""
    nl = pd.Series(0, index=d.index, dtype=float)
    ns = pd.Series(0, index=d.index, dtype=float)
    navail = pd.Series(0, index=d.index, dtype=float)
    for name, col in sig_frames.items():
        x = d[col]
        base = d[d.exchcd == 1] if nyse else d
        q = base.groupby('date')[col].quantile([.1, .9]).unstack()
        q.columns = ['lo', 'hi']
        lo = d['date'].map(q['lo'])
        hi = d['date'].map(q['hi'])
        top, bot = (x >= hi), (x <= lo)
        if long_high is not None and not long_high[name]:
            top, bot = bot, top
        nl += top.fillna(False).astype(float)
        ns += bot.fillna(False).astype(float)
        navail += x.notna().astype(float)
    return nl, ns, navail


def build_A():
    p = pd.read_parquet(f"{DATA}/panel_backbone_1980_2000.parquet")
    for s in ['ResidualMomentum', 'MaxRet', 'RealizedVol', 'DolVol', 'Illiquidity', 'STreversal'] + OVERLAP_SIGNALS:
        p = p.merge(pd.read_parquet(f"{DATA}/{s}.parquet"), on=['permno', 'date'], how='left')
    d = p.sort_values(['permno', 'date']).copy()
    d['MAX'] = -d['MaxRet']; d['VOL'] = -d['RealizedVol']
    d['TURN'] = -d['DolVol'] - np.log(d['me'].where(d['me'] > 0))
    d['ILLIQ'] = d['Illiquidity']; d['RET1M_full'] = -d['STreversal']
    d = monthly_clues(d)
    g = d.groupby('permno')
    d['me_l1'] = g['me'].shift(1)
    d['sig_l1'] = g['ResidualMomentum'].shift(1)
    for s in OVERLAP_SIGNALS:
        d[s + '_l1'] = g[s].shift(1)
    for c in ['MAX', 'VOL', 'TURN', 'ILLIQ', 'RET1M_full', 'RET1M', 'VOL12', 'MAX3', 'SMALL']:
        d[c + '_l1'] = g[c].shift(1)
    d = d.dropna(subset=['ret', 'me_l1', 'sig_l1'])
    d = d[d.me_l1 > 0]
    d = rank_score(d, ['MAX', 'VOL', 'TURN', 'ILLIQ', 'RET1M_full'], 'CROWD_full')
    d = rank_score(d, ['RET1M', 'VOL12', 'MAX3', 'SMALL'], 'CROWD_monthly')
    nl, ns, na = overlap_counts(d, {s: s + '_l1' for s in OVERLAP_SIGNALS})
    d['N_LONG'], d['N_SHORT'], d['N_AVAIL'] = nl, ns, na
    d = nyse_groups(d)
    keep = ['permno', 'date', 'exchcd', 'ret', 'me_l1', 'sig_l1', 'grp', 'CROWD_full', 'CROWD_monthly',
            'N_LONG', 'N_SHORT', 'N_AVAIL', 'VOL12_l1'] + [c for c in d if c.endswith('_pct')]
    d[keep].to_parquet(f"{DATA}/panel_A.parquet", index=False)
    return d[keep]


def load_crsp():
    c = pd.concat([pd.read_pickle(f"{DATA}/crspm19902001.pkl"), pd.read_pickle(f"{DATA}/crspm2002_2024.pkl")])
    c = c[c.shrcd.isin([10, 11]) & c.exchcd.isin([1, 2, 3])].copy()
    c['date'] = pd.to_datetime(c['date']) + pd.offsets.MonthEnd(0)
    c['ret'] = pd.to_numeric(c['ret'], errors='coerce')
    c['me'] = c['prc'].abs() * c['shrout']
    c = c.drop_duplicates(['permno', 'date'], keep='last')
    return c[['permno', 'date', 'exchcd', 'ret', 'me', 'prc']]


def build_B():
    c = load_crsp()
    sig = residual_momentum(c)
    d = c.merge(sig, on=['permno', 'date'], how='left').sort_values(['permno', 'date'])
    d = monthly_clues(d)
    g = d.groupby('permno')
    d['me_l1'] = g['me'].shift(1)
    d['sig_l1'] = g['ResMom'].shift(1)
    d['exchcd'] = g['exchcd'].shift(1).fillna(d['exchcd'])
    for c in ['RET1M', 'VOL12', 'MAX3', 'SMALL']:
        d[c + '_l1'] = g[c].shift(1)
    d = d[d.date >= '2002-01-31'].dropna(subset=['ret', 'me_l1', 'sig_l1'])
    d = d[d.me_l1 > 0]
    d = rank_score(d, ['RET1M', 'VOL12', 'MAX3', 'SMALL'], 'CROWD_monthly')
    d = nyse_groups(d)
    keep = ['permno', 'date', 'exchcd', 'ret', 'me_l1', 'sig_l1', 'grp', 'CROWD_monthly', 'VOL12_l1'] + \
           [c for c in d if c.endswith('_pct')]
    d[keep].to_parquet(f"{DATA}/panel_B.parquet", index=False)
    return d[keep]


CHAR_EXCLUDE = ['mom', 'indmom', 'mom12', 'momrev', 'strev', 'ivol', 'shvol', 'indrrev']  # momentum / crowd clues


def char_long_sides():
    """Long side of each characteristic, set from 1992–2001 data only (before the test period)."""
    ch = pd.read_pickle(f"{DATA}/characteristics19922001.pkl").reset_index()
    cols = [c for c in ch.columns if c not in ['date', 'permno', 're', 'rf', 'rme'] + CHAR_EXCLUDE]
    out = {}
    for c in cols:
        r = ch.groupby('date').apply(lambda g: g.loc[g[c] >= g[c].quantile(.9), 're'].mean()
                                     - g.loc[g[c] <= g[c].quantile(.1), 're'].mean())
        out[c] = r.mean() > 0
    return out


def build_C():
    ch = pd.read_pickle(f"{DATA}/characteristics20022016.pkl").reset_index()
    ch['date'] = pd.to_datetime(ch['date']) + pd.offsets.MonthEnd(0)
    B = pd.read_parquet(f"{DATA}/panel_B.parquet")[['permno', 'date', 'exchcd', 'ret', 'me_l1', 'sig_l1', 'grp']]
    d = ch.merge(B, on=['permno', 'date'], how='inner')
    # chars at date t are known at the start of month t (strev = last month's return): no extra lag
    d['SMALL'] = -d['size']
    for c in ['ivol', 'shvol', 'strev', 'SMALL']:
        d[c + '_pct'] = d.groupby('date')[c].rank(pct=True)
    d['CROWD_char'] = d[[c + '_pct' for c in ['ivol', 'shvol', 'strev', 'SMALL']]].mean(axis=1, skipna=False)
    # Published long side of each anomaly (how funds trade them). leverage, price, age dropped: direction ambiguous.
    sides = {'size': False, 'value': True, 'prof': True, 'fscore': True, 'debtiss': False, 'repurch': True,
             'nissa': False, 'growth': False, 'aturnover': True, 'gmargins': True, 'ep': True, 'sgrowth': False,
             'roaa': True, 'roea': True, 'sp': True, 'valuem': True, 'nissm': False, 'betaarb': False}
    nl, ns, na = overlap_counts(d, {c: c for c in sides}, long_high=sides, nyse=False)
    d['N_LONG'], d['N_SHORT'], d['N_AVAIL'] = nl, ns, na
    pd.Series(sides).to_csv(f"{DATA}/char_long_sides.csv")
    keep = ['permno', 'date', 'exchcd', 'ret', 'me_l1', 'sig_l1', 'grp', 'CROWD_char', 'N_LONG', 'N_SHORT', 'N_AVAIL',
            'ivol_pct', 'shvol_pct', 'strev_pct', 'SMALL_pct']
    d[keep].to_parquet(f"{DATA}/panel_C.parquet", index=False)
    return d[keep]


if __name__ == '__main__':
    import sys
    which = sys.argv[1:] or ['A', 'B']
    for w in which:
        out = {'A': build_A, 'B': build_B, 'C': build_C}[w]()
        print(w, out.shape, out.date.min().date(), out.date.max().date())
        print(out.groupby('date').grp.value_counts().unstack().mean().round(0).to_dict())

