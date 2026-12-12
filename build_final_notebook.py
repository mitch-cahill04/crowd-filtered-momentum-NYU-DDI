import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Hype vs. Momentum — Final: Does our crowding measure capture crowding?

**Mitch Cahill, Krittrin Olarnrak — Data Driven Investing with AI and Python, Fall 2026**

**Where we were (pitch 2, 1980–2000).** Dropping the 30% most "crowded" momentum winners *hurt*: crowded winners earned
more than quiet ones (FF6 alpha of quiet − crowded: −16% a year, t = −3.7), and the Sharpe ratio fell from 0.64 to 0.57.

**The feedback.** (1) Look at the recent sample. (2) Validate the measure on events where crowding was in the news
(FT/WSJ: hedge-fund liquidations). (3) Does the measure pick distress? (4) Look at stocks that sit in the long or short
leg of many trading strategies.

**Fixed before running anything new** (see the plan we wrote down first):
- Strategy unchanged: residual momentum, NYSE breakpoints, value-weighted, top decile minus bottom decile, signal lagged one month.
- Same main test: low-crowd minus high-crowd among winners, compared with the same gap among middle stocks (NYSE 30th–70th pct).
- Same filter: drop the 30% most crowded winners, 25 bps per trade.
- Event months chosen from news and research before looking at returns (Step 7).
- Value-weighted is the main convention (as in class); equal-weighted is reported as a check everywhere.
""")

md("## Setup — all data comes from the course GitHub")
code(r"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
%matplotlib inline
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = [10, 4]
import warnings; warnings.filterwarnings('ignore')

BASE = "https://raw.githubusercontent.com/amoreira2/UG54/refs/heads/main/assets/data"
FF = pd.read_csv(f"{BASE}/ff_monthly.csv", index_col=0, parse_dates=True)
FF.index = FF.index + pd.offsets.MonthEnd(0)
SIX = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'UMD']

# Crowding / deleveraging months documented in the news and research (fixed before testing)
EVENTS = {
    '1998-08': ('LTCM', 'Forced selling'), '1998-09': ('LTCM', 'Forced selling'),
    '2000-04': ('Tech bubble bursts', 'Forced selling'), '2007-08': ('Quant quake', 'Forced selling'),
    '2009-03': ('Momentum crash', 'Losers rebound'), '2009-04': ('Momentum crash', 'Losers rebound'),
    '2009-05': ('Momentum crash', 'Losers rebound'), '2020-03': ('COVID degrossing', 'Forced selling'),
    '2020-11': ('Vaccine rotation', 'Losers rebound'), '2021-01': ('GameStop squeeze', 'Losers rebound'),
    '2021-03': ('Archegos', 'Forced selling'), '2024-07': ('AI-trade unwind', 'Forced selling'),
}
print("loaded factors through", FF.index[-1].date())
""")

md("## Helper functions (same conventions as our earlier notebooks)")
code(r"""
def report(r, name=''):
    # Annualized mean, Sharpe, t-stat, CAPM and FF6 alpha of a monthly return series
    r = r.dropna()
    j = pd.concat([r.rename('r'), FF[SIX]], axis=1, join='inner')
    capm = sm.OLS(j.r, sm.add_constant(j['Mkt-RF'])).fit()
    ff6 = sm.OLS(j.r, sm.add_constant(j[SIX])).fit()
    return pd.Series({'Return': r.mean()*12, 'Sharpe': r.mean()/r.std()*np.sqrt(12), 't': r.mean()/r.std()*np.sqrt(len(r)),
                      'CAPM alpha': capm.params['const']*12, 'CAPM t': capm.tvalues['const'],
                      'FF6 alpha': ff6.params['const']*12, 'FF6 t': ff6.tvalues['const'], 'Months': len(r)}, name=name)

def vw(x):
    return np.average(x['ret'], weights=x['me_l1'])

def nyse_groups(d, sig='sig_l1'):
    # Winners (>= NYSE p90), Losers (<= p10), Middle (p30–p70) on the lagged momentum signal
    q = d[d.exchcd == 1].groupby('date')[sig].quantile([.1, .3, .7, .9]).unstack()
    q.columns = ['p10', 'p30', 'p70', 'p90']
    d = d.merge(q, left_on='date', right_index=True)
    d['grp'] = np.select([d[sig] >= d.p90, d[sig] <= d.p10, (d[sig] > d.p30) & (d[sig] < d.p70)],
                         ['Winners', 'Losers', 'Middle'], default='Other')
    return d

def thirds(d, var, group, ew=False, min_n=10):
    # Returns of the low / medium / high thirds of `var` within a momentum group, each month
    x = d[d.grp == group].dropna(subset=[var])
    x = x.assign(t=x.groupby('date')[var].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False)))
    p = (x.groupby(['date', 't'])['ret'].mean() if ew else x.groupby(['date', 't']).apply(vw)).unstack()
    n = x.groupby(['date', 't']).size().unstack()
    p = p[(n >= min_n).all(axis=1)]
    p.columns = ['Low', 'Medium', 'High']
    return p

def vw_portfolio(sel):
    # Monthly return and one-sided turnover of a value-weighted portfolio
    w = sel[['date', 'permno', 'me_l1', 'ret']].copy()
    w['w'] = w.me_l1 / w.groupby('date').me_l1.transform('sum')
    ret = w.assign(x=w.w * w.ret).groupby('date').x.sum()
    W = w.pivot(index='date', columns='permno', values='w').fillna(0)
    R = w.pivot(index='date', columns='permno', values='ret').fillna(0)
    drift = W.shift(1) * (1 + R.shift(1))
    drift = drift.div(drift.sum(axis=1), axis=0).fillna(0)
    return ret, ((W - drift).abs().sum(axis=1) / 2).iloc[1:]

def rank_score(d, clues, name):
    # Average of within-month percentile ranks of the (already lagged) clues
    for c in clues:
        d[c + '_pct'] = d.groupby('date')[c + '_l1'].rank(pct=True)
    d[name] = d[[c + '_pct' for c in clues]].mean(axis=1, skipna=False)
    return d

def overlap_counts(d, cols, long_high=None, nyse=True):
    # How many strategies hold the stock in their long leg (top decile) / short leg (bottom decile)
    nl = pd.Series(0.0, index=d.index); ns = pd.Series(0.0, index=d.index)
    for name, col in cols.items():
        base = d[d.exchcd == 1] if nyse else d
        q = base.groupby('date')[col].quantile([.1, .9]).unstack(); q.columns = ['lo', 'hi']
        top, bot = d[col] >= d.date.map(q.hi), d[col] <= d.date.map(q.lo)
        if long_high is not None and not long_high[name]:
            top, bot = bot, top
        nl += top.astype(float); ns += bot.astype(float)
    return nl, ns

def monthly_clues(d):
    # Crowd clues that need only monthly returns and size (higher = more crowded), dated t
    d = d.sort_values(['permno', 'date'])
    g = d.groupby('permno')['ret']
    d['RET1M'] = d['ret']                                                   # this month's return
    d['VOL12'] = g.transform(lambda s: s.rolling(12, min_periods=10).std())   # volatility of monthly returns
    d['MAX3']  = g.transform(lambda s: s.rolling(3, min_periods=3).max())     # biggest month of the last 3
    d['SMALL'] = -np.log(d['me'].where(d['me'] > 0))                          # small size, stands in for illiquidity
    return d

def is_event(index):
    return pd.Series([d.strftime('%Y-%m') in EVENTS for d in index], index=index).astype(int)
""")

md(r"""
## Step 1 — Sample A: 1980–2000 (the class panel)

Same as pitch 2, plus two new measures:
- a **monthly crowd score** (only needs monthly returns and size), so we can compare 1980–2000 with 2002–2024;
- a **"# strategies long"** count: in how many of 21 other anomaly strategies from the class signal menu the stock sits in the
  long leg (top NYSE decile). We leave out the momentum signals and the five crowd clues themselves. The menu stores every
  signal so that higher = long side (e.g. `Size` is exactly the reverse of company size), so the long leg is the top decile.
""")
code(r"""
OVERLAP_SIGNALS = ['Accruals', 'AnnouncementReturn', 'AssetGrowth', 'BM', 'BookLeverage', 'CBOperProf',
                   'CompositeDebtIssuance', 'DivSeason', 'EP', 'EntMult', 'GP', 'IntanBM', 'InvestPPEInv',
                   'NOA', 'OScore', 'OrgCap', 'ReturnSkew', 'ShareIss1Y', 'ShareIss5Y', 'Size', 'roaq']
p = pd.read_parquet(f"{BASE}/panel_backbone_1980_2000.parquet")
for s in ['ResidualMomentum', 'MaxRet', 'RealizedVol', 'DolVol', 'Illiquidity', 'STreversal'] + OVERLAP_SIGNALS:
    p = p.merge(pd.read_parquet(f"{BASE}/signals/{s}.parquet"), on=['permno', 'date'], how='left')
d = p.sort_values(['permno', 'date']).copy()

# Pitch-2 crowd clues (the menu stores them flipped; higher = more crowded after flipping)
d['MAX'] = -d['MaxRet']; d['VOL'] = -d['RealizedVol']
d['TURN'] = -d['DolVol'] - np.log(d['me'].where(d['me'] > 0))
d['ILLIQ'] = d['Illiquidity']; d['RET1M_full'] = -d['STreversal']
d = monthly_clues(d)

g = d.groupby('permno')
d['me_l1'] = g['me'].shift(1)
d['sig_l1'] = g['ResidualMomentum'].shift(1)
for c in OVERLAP_SIGNALS + ['MAX', 'VOL', 'TURN', 'ILLIQ', 'RET1M_full', 'RET1M', 'VOL12', 'MAX3', 'SMALL']:
    d[c + '_l1'] = g[c].shift(1)
d = d.dropna(subset=['ret', 'me_l1', 'sig_l1'])
d = d[d.me_l1 > 0]
d = rank_score(d, ['MAX', 'VOL', 'TURN', 'ILLIQ', 'RET1M_full'], 'CROWD_full')
d = rank_score(d, ['RET1M', 'VOL12', 'MAX3', 'SMALL'], 'CROWD_monthly')
d['N_LONG'], d['N_SHORT'] = overlap_counts(d, {s: s + '_l1' for s in OVERLAP_SIGNALS})
A = nyse_groups(d)
print(f"A: {len(A):,} stock-months, {A.date.min():%Y-%m} to {A.date.max():%Y-%m}")
print("correlation of full and monthly crowd score:", A[['CROWD_full', 'CROWD_monthly']].corr().iloc[0, 1].round(2))
""")

md(r"""
## Step 2 — Sample B: 2002–2024 (course CRSP monthly files)

The class signals stop in 2000, so we rebuild residual momentum ourselves from monthly returns: at month *t*, regress the
stock's excess returns over the last 36 months on the three Fama–French factors, then score = average residual over
months *t−11…t−1* divided by its standard deviation. We check it against the class signal on 1980–2000 first.

**Limits of this sample:** no daily data and no trading volume, so the crowd score uses only the four monthly clues;
the course file has no delisting returns.
""")
code(r"""
def residual_momentum(panel, window=36):
    R = panel.pivot(index='date', columns='permno', values='ret').sort_index()
    f = FF.reindex(R.index)
    Y = R.sub(f['RF'], axis=0).to_numpy()
    X = np.column_stack([np.ones(len(R)), f[['Mkt-RF', 'SMB', 'HML']].to_numpy()])
    out = {}
    for i in range(window - 1, len(R)):
        y, x = Y[i - window + 1:i + 1], X[i - window + 1:i + 1]
        ok = ~np.isnan(y).any(axis=0)                       # needs all 36 months
        if ok.sum() == 0 or np.isnan(x).any():
            continue
        b = np.linalg.lstsq(x, y[:, ok], rcond=None)[0]
        e = (y[:, ok] - x @ b)[window - 12:window - 1]       # residuals t-11 .. t-1
        out[R.index[i]] = pd.Series(e.mean(axis=0) / e.std(axis=0, ddof=1), index=R.columns[ok])
    return pd.concat(out, names=['date', 'permno']).rename('ResMom').reset_index()

# Check against the class signal on 1980–2000
mine = residual_momentum(p[['permno', 'date', 'ret']])
chk = mine.merge(p[['permno', 'date', 'ResidualMomentum']].dropna(), on=['permno', 'date'])
rho = chk.groupby('date').apply(lambda x: x.ResMom.corr(x.ResidualMomentum, method='spearman')).median()
print(f"Our rebuild vs the class signal, median monthly rank correlation: {rho:.2f}")
""")
code(r"""
crsp = pd.concat([pd.read_pickle(f"{BASE}/crspm19902001.pkl"), pd.read_pickle(f"{BASE}/crspm2002_2024.pkl")])
crsp = crsp[crsp.shrcd.isin([10, 11]) & crsp.exchcd.isin([1, 2, 3])].copy()
crsp['date'] = pd.to_datetime(crsp['date']) + pd.offsets.MonthEnd(0)
crsp['ret'] = pd.to_numeric(crsp['ret'], errors='coerce')
crsp['me'] = crsp['prc'].abs() * crsp['shrout']
crsp = crsp.drop_duplicates(['permno', 'date'], keep='last')[['permno', 'date', 'exchcd', 'ret', 'me']]

d = crsp.merge(residual_momentum(crsp), on=['permno', 'date'], how='left')
d = monthly_clues(d)
g = d.groupby('permno')
d['me_l1'] = g['me'].shift(1)
d['sig_l1'] = g['ResMom'].shift(1)
for c in ['RET1M', 'VOL12', 'MAX3', 'SMALL']:
    d[c + '_l1'] = g[c].shift(1)
d = d[d.date >= '2002-01-31'].dropna(subset=['ret', 'me_l1', 'sig_l1'])
d = d[d.me_l1 > 0]
d = rank_score(d, ['RET1M', 'VOL12', 'MAX3', 'SMALL'], 'CROWD_monthly')
B = nyse_groups(d)
print(f"B: {len(B):,} stock-months, {B.date.min():%Y-%m} to {B.date.max():%Y-%m}")

# Check: our long-short against the course's own residual-momentum portfolio (2001–2020 file)
lw, _ = vw_portfolio(B[B.grp == 'Winners']); lo, _ = vw_portfolio(B[B.grp == 'Losers'])
course = pd.read_parquet(f"{BASE}/longshort_29_2001_2020.parquet")['ResidualMomentum']
course.index = course.index + pd.offsets.MonthEnd(0)
j = pd.concat([(lw - lo).rename('ours'), course.rename('course')], axis=1).dropna()
print("correlation with the course's residual-momentum returns:", j.corr().iloc[0, 1].round(2),
      "| average return, ours vs course:", (j.mean() * 12).round(3).to_dict())
""")

md(r"""
## Step 3 — Sample C: 2002–2016 (course characteristics file, ~900 larger stocks)

This file has two clues the CRSP file lacks: **idiosyncratic volatility** and **share volume**. Its characteristics are
already dated at the start of the month (e.g. `strev` equals last month's return exactly), so no extra lag is needed.
Crowd score = idiosyncratic volatility, share volume, last month's return, small size.
"# strategies long" uses 18 anomaly characteristics, each with its published long side (leverage, price and age left out
because their direction is ambiguous).
""")
code(r"""
ch = pd.read_pickle(f"{BASE}/characteristics20022016.pkl").reset_index()
ch['date'] = pd.to_datetime(ch['date']) + pd.offsets.MonthEnd(0)
d = ch.merge(B[['permno', 'date', 'exchcd', 'ret', 'me_l1', 'sig_l1', 'grp']], on=['permno', 'date'])
d['SMALL'] = -d['size']
for c in ['ivol', 'shvol', 'strev', 'SMALL']:
    d[c + '_pct'] = d.groupby('date')[c].rank(pct=True)
d['CROWD_char'] = d[['ivol_pct', 'shvol_pct', 'strev_pct', 'SMALL_pct']].mean(axis=1, skipna=False)
LONG_SIDE = {'size': False, 'value': True, 'prof': True, 'fscore': True, 'debtiss': False, 'repurch': True,
             'nissa': False, 'growth': False, 'aturnover': True, 'gmargins': True, 'ep': True, 'sgrowth': False,
             'roaa': True, 'roea': True, 'sp': True, 'valuem': True, 'nissm': False, 'betaarb': False}
d['N_LONG'], d['N_SHORT'] = overlap_counts(d, {c: c for c in LONG_SIDE}, LONG_SIDE, nyse=False)
C = d
print(f"C: {len(C):,} stock-months, about {C.groupby('date').size().mean():.0f} stocks a month")
""")

md(r"""
## Step 4 — Feedback (1): the recent sample

Same test as pitch 2 in every sample. Negative "quiet − crowded" means crowded winners did *better*.
""")
code(r"""
def main_test(d, var, label, ew=False):
    pw, pm = thirds(d, var, 'Winners', ew), thirds(d, var, 'Middle', ew)
    sw, sm_ = pw['Low'] - pw['High'], pm['Low'] - pm['High']
    rw, rm, rg = report(sw), report(sm_), report((sw - sm_).dropna())
    row = pd.Series({'Quiet winners': pw['Low'].mean()*12, 'Crowded winners': pw['High'].mean()*12,
                     'Quiet − crowded (winners)': rw['Return'], 't': rw['t'], 'FF6 alpha': rw['FF6 alpha'], 'FF6 t': rw['FF6 t'],
                     'Quiet − crowded (middle)': rm['Return'], 'Winners minus middle': rg['Return'], 't (gap)': rg['t']}, name=label)
    return row, sw, pw

SETUPS = [(A, 'CROWD_full', '1980–2000 · pitch-2 score'), (A, 'CROWD_monthly', '1980–2000 · monthly score'),
          (B, 'CROWD_monthly', '2002–2024 · monthly score'), (C, 'CROWD_char', '2002–2016 · volume + ivol score')]
res_vw, res_ew, SPREAD_VW, SPREAD_EW, LEGS_VW = [], [], {}, {}, {}
for d, var, lab in SETUPS:
    r, s, pw = main_test(d, var, lab);        res_vw.append(r); SPREAD_VW[lab] = s; LEGS_VW[lab] = pw
    r, s, _ = main_test(d, var, lab, ew=True); res_ew.append(r); SPREAD_EW[lab] = s
print("VALUE-WEIGHTED (class convention)"); display(pd.DataFrame(res_vw).round(3))
print("EQUAL-WEIGHTED (check)");            display(pd.DataFrame(res_ew).round(3))
""")
code(r"""
# Momentum itself, and the filter, in each sample
def strategy(d, var, label, cost=0.0025, drop=0.30):
    W = d[d.grp == 'Winners'].dropna(subset=[var])
    W = W.assign(r=W.groupby('date')[var].rank(pct=True))
    lp, tlp = vw_portfolio(d[d.grp == 'Winners']); lf, tlf = vw_portfolio(W[W.r <= 1 - drop])
    sh, tsh = vw_portfolio(d[d.grp == 'Losers'])
    rows = []
    for name, r, to in [('Plain', lp - sh, tlp + tsh), ('Crowd-filtered', lf - sh, tlf + tsh)]:
        r = r.dropna(); net = r - 2 * to.reindex(r.index).fillna(0) * cost
        s = report(r, f"{label} · {name}"); s['Turnover/month'] = to.mean(); s['Net (25 bps)'] = net.mean()*12
        rows.append(s)
    return pd.DataFrame(rows)[['Return', 'Sharpe', 'FF6 alpha', 'FF6 t', 'Turnover/month', 'Net (25 bps)']]

STRAT = pd.concat([strategy(d, v, l) for d, v, l in SETUPS])
STRAT.round(3)
""")

md(r"""
## Step 5 — Feedback (2): validate on crowding events from the news

Event months (chosen before looking at returns): **LTCM** (Aug–Sep 1998), **tech bubble bursts** (Apr 2000; hedge funds
were heavily in tech — Brunnermeier & Nagel 2004), **quant quake** (Aug 2007; Khandani & Lo), **momentum crash**
(Mar–May 2009; Daniel & Moskowitz), **COVID degrossing** (Mar 2020), **vaccine rotation** (Nov 2020; record momentum
plunge), **GameStop squeeze / degrossing** (Jan 2021), **Archegos** fire sale (Mar 2021), **AI crowded-trade unwind**
(Jul 2024; Goldman prime brokerage: one of the sharpest de-grossing episodes in a decade).

First: are these really bad months for momentum? Then: what did *crowded* winners do relative to quiet ones?
""")
code(r"""
def event_test(s, label):
    s = s.dropna(); e = is_event(s.index)
    fit = sm.OLS(s, sm.add_constant(e)).fit()
    return pd.Series({'Normal months, %/mo': fit.params.iloc[0]*100, 'Event months, %/mo': (fit.params.sum())*100,
                      'Difference': fit.params.iloc[1]*100, 't': fit.tvalues.iloc[1], '# events': int(e.sum()),
                      '# negative': int((s[e == 1] < 0).sum())}, name=label)

rows = []
for lab, d in [('1980–2000', A), ('2002–2024', B)]:
    lw, _ = vw_portfolio(d[d.grp == 'Winners']); lo, _ = vw_portfolio(d[d.grp == 'Losers'])
    rows.append(event_test(lw - lo, f'Momentum long-short, {lab}'))
display(pd.DataFrame(rows).round(2))

print("Crowded − quiet winners (positive = crowded did better)")
ev = pd.DataFrame([event_test(-s, lab + ' · VW') for lab, s in SPREAD_VW.items()] +
                  [event_test(-s, lab + ' · EW') for lab, s in SPREAD_EW.items()])
display(ev.round(2))
""")
code(r"""
# Month by month. Equal-weighted: value-weighted thirds of ~100 winners can be one or two giant stocks
EV = []
for lab, key in [('1980–2000', '1980–2000 · pitch-2 score'), ('2002–2024', '2002–2024 · monthly score')]:
    s = -SPREAD_EW[key]
    for m, (name, kind) in EVENTS.items():
        dt = pd.Timestamp(m) + pd.offsets.MonthEnd(0)
        if dt in s.index:
            EV.append({'Month': m, 'Event': name, 'Type': kind, 'Crowded − quiet winners, %': s[dt]*100})
EV = pd.DataFrame(EV)
display(EV.round(1))
print(EV.groupby('Type')['Crowded − quiet winners, %'].agg(['mean', 'count']).round(1))
""")
code(r"""
# Why value-weighting misleads here: who dominates the crowded third of winners?
tick = pd.read_pickle(f"{BASE}/crspm2002_2024.pkl")[['permno', 'date', 'ticker']]
tick['date'] = pd.to_datetime(tick['date']) + pd.offsets.MonthEnd(0)
for m in ['2020-03-31', '2021-01-31']:
    x = B[(B.date == m) & (B.grp == 'Winners')].dropna(subset=['CROWD_monthly']).copy()
    x['third'] = pd.qcut(x.CROWD_monthly.rank(method='first'), 3, labels=['Quiet', 'Medium', 'Crowded'])
    x = x.merge(tick, on=['permno', 'date'], how='left')
    for t in ['Quiet', 'Crowded']:
        g = x[x.third == t]; top = g.assign(w=g.me_l1 / g.me_l1.sum()).nlargest(1, 'w').iloc[0]
        print(f"{m[:7]} {t:8s}: {len(g)} stocks, largest = {top.ticker} at {top.w:.0%} of the value-weighted third")
""")
code(r"""
SHORT = {'LTCM': 'LTCM', 'Tech bubble bursts': 'Tech burst', 'Quant quake': 'Quant',
         'Momentum crash': 'Rebound', 'COVID degrossing': 'COVID', 'Vaccine rotation': 'Vaccine',
         'GameStop squeeze': 'GameStop', 'Archegos': 'Archegos', 'AI-trade unwind': 'AI unwind'}
fig, ax = plt.subplots(figsize=(11, 4.6))
colors = {'Forced selling': '#D9772A', 'Losers rebound': '#3A5A9B'}
lbl = [f"{SHORT[r.Event]}\n{pd.Timestamp(r.Month):%b '%y}" for r in EV.itertuples()]
bars = ax.bar(range(len(EV)), EV['Crowded − quiet winners, %'], color=[colors[t] for t in EV.Type], width=0.7)
for b, v in zip(bars, EV['Crowded − quiet winners, %']):
    ax.text(b.get_x() + b.get_width()/2, v + (1 if v >= 0 else -1), f"{v:+.0f}", ha='center',
            va='bottom' if v >= 0 else 'top', fontsize=9, color='#333')
ax.axhline(0, color='#555', lw=0.8)
ax.set_xticks(range(len(EV)), lbl, fontsize=9.5)
ax.set_ylabel('Crowded − quiet winners, % that month', fontsize=10)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
for k, c in colors.items():
    ax.bar(0, 0, color=c, label=k)
ax.legend(frameon=False, loc='upper left', fontsize=9)
ax.grid(axis='x', visible=False); ax.spines[['top', 'right']].set_visible(False)
ax.set_ylim(min(EV.iloc[:, 3].min() - 6, -30), EV.iloc[:, 3].max() + 6)
plt.tight_layout(); plt.savefig('events.png', dpi=200); plt.show()
""")

md(r"""
## Step 6 — Feedback (3): does the measure pick distress?

Long-only, value-weighted crowded and quiet winners, monthly returns.
""")
code(r"""
def distress(r, label):
    r = r.dropna(); wealth = (1 + r).cumprod()
    return pd.Series({'Average %/mo': r.mean()*100, 'Volatility %/mo': r.std()*100, 'Worst month %': r.min()*100,
                      'Max drawdown %': (wealth / wealth.cummax() - 1).min()*100, 'Skew': r.skew()}, name=label)

DIST = pd.DataFrame([distress(pw[t], f"{lab} · {'crowded' if t == 'High' else 'quiet'}")
                     for lab, pw in LEGS_VW.items() for t in ['High', 'Low']])
DIST.round(2)
""")

md(r"""
## Step 7 — Feedback (4): stocks in the long or short leg of many strategies

Among **winners** (what we buy): split by how many other strategies are also long the stock.
Among **losers** (what we short): split by how many other strategies are also short it — a crowded short.
""")
code(r"""
rows, ev_rows = [], []
for d, lab in [(A, '1980–2000 (21 class signals)'), (C, '2002–2016 (18 characteristics)')]:
    for ew in [False, True]:
        w = 'EW' if ew else 'VW'
        r, s, pw = main_test(d, 'N_LONG', f"{lab} · {w}", ew)
        rows.append(r); ev_rows.append(event_test(-s, f"{lab} · winners, many longs − few · {w}"))
        pl = thirds(d, 'N_SHORT', 'Losers', ew)
        sl = pl['High'] - pl['Low']
        rs = report(sl)
        rows.append(pd.Series({'Crowded winners': np.nan, 'Quiet − crowded (winners)': np.nan,
                               'Losers: many shorts − few': rs['Return'], 't': rs['t'], 'FF6 alpha': rs['FF6 alpha'],
                               'FF6 t': rs['FF6 t']}, name=f"{lab} · losers · {w}"))
        ev_rows.append(event_test(sl, f"{lab} · losers, many shorts − few · {w}"))
OVER = pd.DataFrame(rows)
display(OVER[['Quiet winners', 'Crowded winners', 'Quiet − crowded (winners)', 'Losers: many shorts − few',
              't', 'FF6 alpha', 'FF6 t', 'Winners minus middle', 't (gap)']].round(3))
display(pd.DataFrame(ev_rows).round(2))
print("Correlation of '# strategies long' with our crowd score among winners:",
      A[A.grp == 'Winners'][['N_LONG', 'CROWD_full']].corr().iloc[0, 1].round(2), "(1980–2000),",
      C[C.grp == 'Winners'][['N_LONG', 'CROWD_char']].corr().iloc[0, 1].round(2), "(2002–2016)")
""")

md("## Step 8 — Do crowded winners crash later? (12 months after we pick them)")
code(r"""
def horizon(d, var, H=12):
    x = d[d.grp == 'Winners'].dropna(subset=[var]).copy()
    x['t'] = x.groupby('date')[var].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False))
    dates = np.sort(d.date.unique()); pos = {dt: i for i, dt in enumerate(dates)}
    R = d.pivot(index='date', columns='permno', values='ret').reindex(dates)
    paths = {0: [], 2: []}
    for dt, g in x[x.t != 1].groupby('date'):
        i = pos[dt]
        if i + H > len(dates):
            continue
        for t, gg in g.groupby('t'):
            w = gg.set_index('permno').me_l1; w = w / w.sum()
            paths[t].append((R.iloc[i:i + H][w.index].fillna(0) @ w).to_numpy())   # keep the tag, even after they calm down
    lo, hi = np.mean(paths[0], axis=0), np.mean(paths[2], axis=0)
    return pd.DataFrame({'Quiet, cumulative %': np.cumsum(lo)*100, 'Crowded, cumulative %': np.cumsum(hi)*100,
                         'Crowded − quiet that month %': (hi - lo)*100}, index=pd.Index(range(1, H + 1), name='Month'))

for d, var, lab in [(A, 'CROWD_full', '1980–2000'), (B, 'CROWD_monthly', '2002–2024')]:
    print(lab); display(horizon(d, var).round(2).T)
""")

md(r"""
## Step 9 — Two fixes we tried: size positions instead of dropping, and crash protection

Rules written down before running (see the plan). The short side is unchanged in every version.
- **Half weight:** keep the 30% most crowded winners, but at half their usual weight (pitch 2 dropped them entirely).
- **Inverse risk:** weight each winner by market cap ÷ volatility of its last 12 monthly returns.
- **Crash protection** (Barroso & Santa-Clara 2015): each month, scale the whole long-short position by
  12% ÷ realized volatility of the daily momentum factor over the previous 126 trading days, capped at 2×.
""")
code(r"""
UMD = pd.read_parquet(f"{BASE}/ff6_daily_1963.parquet")['UMD']
COST = 0.0025

def weighted_portfolio(sel, wcol):
    w = sel[['date', 'permno', wcol, 'ret']].dropna().copy()
    w = w[w[wcol] > 0]
    w['w'] = w[wcol] / w.groupby('date')[wcol].transform('sum')
    ret = w.assign(x=w.w * w.ret).groupby('date').x.sum()
    W = w.pivot(index='date', columns='permno', values='w').fillna(0)
    R = w.pivot(index='date', columns='permno', values='ret').fillna(0)
    drift = W.shift(1) * (1 + R.shift(1)); drift = drift.div(drift.sum(axis=1), axis=0).fillna(0)
    return ret, ((W - drift).abs().sum(axis=1) / 2).reindex(ret.index).fillna(0)

def vol_scale(index, target=0.12, window=126, cap=2.0):
    vol = UMD.rolling(window).std() * np.sqrt(252)
    s = (target / vol.groupby(vol.index.to_period('M')).last()).clip(upper=cap)
    s.index = s.index.to_timestamp('M')
    return s.shift(1).reindex(index)                       # known at the end of the month before

def summary(r, to, name):
    r = r.dropna(); net = r - 2 * to.reindex(r.index).fillna(0) * COST; wealth = (1 + r).cumprod(); s = report(r)
    return pd.Series({'Return': s['Return'], 'Sharpe': s['Sharpe'], 'FF6 alpha': s['FF6 alpha'], 'FF6 t': s['FF6 t'],
                      'Worst month': r.min(), 'Max drawdown': (wealth / wealth.cummax() - 1).min(),
                      'Net (25 bps)': net.mean() * 12}, name=name)

def fixes(d, crowd, label):
    W = d[d.grp == 'Winners'].copy()
    W['rank'] = W.groupby('date')[crowd].rank(pct=True)
    has = W[crowd].notna()
    W['w_plain'] = W.me_l1
    W['w_drop'] = np.where(has & (W['rank'] <= 0.70), W.me_l1, 0.0)
    W['w_half'] = np.where(has, np.where(W['rank'] > 0.70, 0.5, 1.0) * W.me_l1, 0.0)
    W['w_invrisk'] = W.me_l1 / W.VOL12_l1
    sh, tsh = weighted_portfolio(d[d.grp == 'Losers'].assign(w=lambda x: x.me_l1), 'w')
    rows, ser = [], {}
    for name, col in [('Plain', 'w_plain'), ('Drop crowded (pitch 2)', 'w_drop'), ('Half-weight crowded', 'w_half'),
                      ('Inverse risk', 'w_invrisk')]:
        lg, tl = weighted_portfolio(W, col); r = (lg - sh).dropna(); ser[name] = (r, tl + tsh)
        rows.append(summary(r, tl + tsh, f"{label} · {name}"))
    for base in ['Plain', 'Half-weight crowded']:
        r, to = ser[base]; sc = vol_scale(r.index); rs = (sc * r).dropna()
        to_s = (sc * to + sc.diff().abs().fillna(0) / 2).reindex(rs.index)
        ser[base + ' + crash protection'] = (rs, to_s)
        rows.append(summary(rs, to_s, f"{label} · {base} + crash protection"))
    return pd.DataFrame(rows), ser

FIX_A, SER_A = fixes(A, 'CROWD_full', '1980–2000')
FIX_B, SER_B = fixes(B, 'CROWD_monthly', '2002–2024')
display(pd.concat([FIX_A, FIX_B]).round(3))
sc = vol_scale(SER_B['Plain'][0].index)
print(f"2002–2024 scale: average {sc.mean():.2f}x, range {sc.min():.2f}–{sc.max():.2f}")
for m in ['2009-04', '2021-01']:
    dt = pd.Timestamp(m) + pd.offsets.MonthEnd(0)
    print(m, {k: f"{v[0][dt]*100:+.1f}%" for k, v in SER_B.items()})
""")

md(r"""
## Step 10 — Bonus: real hype data from WallStreetBets (preliminary)

We downloaded every r/wallstreetbets post from Dec 2018 to Dec 2020 (free Arctic Shift archive; download notebook
`WSB_Download_Colab.ipynb`) and counted, per month, the posts mentioning each ticker (`$GME` or an ALL-CAPS ticker,
counted before the 4 pm close on the last weekday). The archive was too overloaded to finish 2021–2024 before the deadline.

**Put `wsb_mentions_monthly.csv` next to this notebook** (in Colab: the folder icon on the left → upload).
Rules fixed before downloading: hyped = mentioned in at least 3 posts by at least 2 people that month; not hyped = 0 posts.
Significance is judged against 200 random reshuffles of the hyped/not labels (random labels alone gave t-stats
spread more widely than a normal t-test assumes).
""")
code(r"""
# Real tickers that are mostly ordinary words or WSB slang (fixed before seeing any Reddit data)
STOPLIST = set('A AI ALL AM AN AND ANY APE APES ARE AS AT ATH BE BEAR BEST BIG BLUE BRO BULL BUY BY CALL CALLS CAN CASH CEO CFO COO CPI CTO DD DEEP DO EAT EDIT EOD EPS ETF EV EVER FAST FD FDS FED FIVE FOR FREE FUN GAIN GDP GO GOLD GOOD HAS HE HEAR HIGH HODL HOLD HOME HUGE I IF IMHO IMO IN IPO IRA IS IT ITM JOB KEY LIFE LOL LOSS LOVE LOW LUCK MAN MOON NEW NEXT NOW OF ON ONCE ONE OP OPEN OR OTM OUT PEAK PICK PLAY PM POST PRO PUT PUTS QQQ REAL RED RH RIP ROCK ROTH RSI RUN SAVE SEC SEE SELL SO SPY SUN TA TECH TEN THE TLDR TO TOO TRUE TV UK UP US USA USD VERY WELL WORK WOW WSB YOLO'.split())
MIN_POSTS, MIN_AUTHORS = 3, 2

m = pd.read_csv('wsb_mentions_monthly.csv')
m = m[(m.month <= '2020-12') & ~m.token.isin(STOPLIST)]               # Jan 2021 = only New Year's Eve after the close
m['mdate'] = pd.PeriodIndex(m['month'], freq='M').to_timestamp('M')
print(f"{m.groupby('month').total_posts.first().sum():,} posts, {m.month.nunique()} months")

tick = pd.read_pickle(f"{BASE}/crspm2002_2024.pkl")[['permno', 'date', 'ticker']].dropna()
tick['mdate'] = pd.to_datetime(tick['date']) + pd.offsets.MonthEnd(0); tick['ticker'] = tick.ticker.astype(str).str.upper()
tick = tick[tick.groupby(['mdate', 'ticker']).permno.transform('nunique') == 1]   # drop tickers shared by 2 stocks
x = m.merge(tick[['mdate', 'ticker', 'permno']].drop_duplicates(), left_on=['mdate', 'token'], right_on=['mdate', 'ticker'])
x = x.groupby(['permno', 'mdate'], as_index=False).agg(posts=('posts', 'sum'), authors=('authors', 'max'))
x['date'] = x['mdate'] + pd.offsets.MonthEnd(1)                       # mentions in month t -> return in month t+1
W_ = B[(B.date >= '2019-02-28') & (B.date <= '2021-01-31')].merge(x[['permno', 'date', 'posts', 'authors']], on=['permno', 'date'], how='left')
W_[['posts', 'authors']] = W_[['posts', 'authors']].fillna(0)
W_['WSB'] = np.select([(W_.posts >= MIN_POSTS) & (W_.authors >= MIN_AUTHORS), W_.posts == 0], ['Hyped', 'Not'], 'Some')

def hyped_spread(d, group, ew=False):
    z = d[(d.grp == group) & d.WSB.isin(['Hyped', 'Not'])]
    p = (z.groupby(['date', 'WSB'])['ret'].mean() if ew else z.groupby(['date', 'WSB']).apply(vw)).unstack()
    n = z.groupby(['date', 'WSB']).size().unstack().reindex(columns=['Hyped', 'Not']).fillna(0)
    return p[(n >= 5).all(axis=1)]

def wsb_t(d, ew):
    pw, pm = hyped_spread(d, 'Winners', ew), hyped_spread(d, 'Middle', ew)
    sw = pw['Hyped'] - pw['Not']
    return pw, sw, (sw - (pm['Hyped'] - pm['Not'])).dropna()

rng = np.random.default_rng(0)
base = W_[W_.WSB.isin(['Hyped', 'Not']) & W_.grp.isin(['Winners', 'Middle'])].copy()
groups = base.groupby(['date', 'grp']).indices
rows = []
for ew in [False, True]:
    pw, sw, gap = wsb_t(W_, ew)
    fake = []
    for _ in range(200):
        lab = base.WSB.to_numpy().copy()
        for idx in groups.values():
            lab[idx] = rng.permutation(lab[idx])
        fake.append(report(wsb_t(base.assign(WSB=lab), ew)[1])['t'])
    t_real = report(sw)['t']
    rows.append(pd.Series({'Hyped winners %/yr': pw['Hyped'].mean() * 1200, 'Not-hyped winners %/yr': pw['Not'].mean() * 1200,
                           'Gap t': t_real, 'FF6 t': report(sw)['FF6 t'], 'Share of reshuffles as extreme': np.mean(np.abs(fake) >= abs(t_real)),
                           'Months': len(sw)}, name='EW' if ew else 'VW'))
display(pd.DataFrame(rows).round(3))

lp, _ = vw_portfolio(W_[W_.grp == 'Winners']); lf, _ = vw_portfolio(W_[(W_.grp == 'Winners') & (W_.WSB != 'Hyped')])
sh, _ = vw_portfolio(W_[W_.grp == 'Losers'])
print(f"Momentum Feb 2019–Jan 2021: plain {(lp - sh).mean() * 1200:+.1f}%/yr, dropping hyped winners {(lf - sh).mean() * 1200:+.1f}%/yr")
""")
code(r"""
# How much is Tesla?
tk = tick[['permno', 'mdate', 'ticker']].rename(columns={'mdate': 'date'})
z = W_.merge(tk, on=['permno', 'date'], how='left')
for lab, zz in [('all', z), ('without TSLA', z[z.ticker != 'TSLA'])]:
    p = hyped_spread(zz, 'Winners'); s = p['Hyped'] - p['Not']
    print(f"{lab}: hyped {p['Hyped'].mean() * 1200:.0f}% vs not {p['Not'].mean() * 1200:.0f}% a year, t {report(s)['t']:.2f}")
print("most frequent hyped winners:", z[(z.grp == 'Winners') & (z.WSB == 'Hyped')].ticker.value_counts().head(10).to_dict())
""")

md(r"""
## What we found

1. **Recent sample.** Momentum itself earned about nothing in 2002–2024 (the course's own residual-momentum returns agree).
   Crowded winners still did *not* do worse than quiet ones: equal-weighted they did better, as in 1980–2000;
   value-weighted the gap is flat. The filter hurt in every sample.
2. **Validation on news events.** These months were bad for momentum (it lost in 7 of 9 recent events). Our crowded winners
   fell more than quiet winners when crowded positions were *sold* (LTCM, the 2000 tech burst, the quant quake, COVID, Archegos),
   but rose far more when beaten-down stocks *rebounded* (2009, Nov 2020, the GameStop squeeze).
3. **Distress.** Yes — crowded winners have about twice the volatility, worse worst-months and deeper drawdowns. But they also
   earned more on average, so the measure flags risk, not bad returns.
4. **Many strategies.** In 1980–2000, winners that many other strategies also buy did *better*; in 2002–2016 it made no
   difference. Losers that many strategies short kept falling (no squeeze) — but the characteristics file ends in 2016,
   so January 2021 could not be tested.
5. **Later crash?** No: crowded winners are still ahead of quiet ones a year after we pick them, in both samples.
6. **Two fixes.** Holding crowded winners at half weight lands between keeping and dropping them — still worse than plain.
   Crash protection cut the April 2009 loss from −17% to −5% and the worst month in 2002–2024 from −17% to −12%,
   but it lowered the Sharpe ratio in both samples on our residual-momentum strategy.
7. **WallStreetBets (preliminary, Feb 2019–Jan 2021).** Winners hyped on Reddit also did *better* (about 60% vs 15% a year,
   value-weighted), the same direction as everything else — but with 21 usable months, random reshuffles match it 10% of the
   time, and Tesla is about half of it.

**What our measure really captures:** small, volatile, recently-jumping stocks — retail "lottery" risk. Hedge funds'
crowded longs are mostly the opposite: large, liquid names (in our data the quiet third of winners was 53% Apple in March 2020,
while Tesla was 88% of the crowded third in January 2021). To measure *institutional* crowding we would need holdings data —
13F hedge-fund ownership, short interest, or prime-brokerage crowding lists — and daily data for the recent period.

**Caveats.** Few event months (3 before 2002, 9 after), many tests run, no delisting returns after 2001, and the
characteristics file covers only ~900 larger stocks and ends in 2016.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "Hype_vs_Momentum_Final.ipynb")
print("written", len(cells), "cells")
