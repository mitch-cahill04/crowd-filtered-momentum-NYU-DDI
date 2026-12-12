"""WallStreetBets hype test (pre-registered in PLAN.md). Input: wsb_mentions_monthly.csv from the Colab download."""
import numpy as np
import pandas as pd
from common import DATA, report, vw_portfolio, event_dummy

# Real tickers that are mostly ordinary words or WSB slang (fixed before seeing any Reddit data)
STOPLIST = set("""
A I AM AN AND ANY ARE AS AT BE BIG BY CAN CEO CFO COO CTO DD DO EOD EPS ETF FOR GO GOOD HAS HE HOLD IF IN IPO IS IT
ITM LOL LOVE MOON NEW NOW OF ON ONE OR OTM OUT PM POST REAL RH RSI SEC SO TA THE TO UK UP US USA USD WSB YOLO FD FDS
ATH IMO IMHO TLDR EDIT GDP CPI FED IRA ROTH OP ALL OPEN RUN SAVE TV WELL WORK BUY SELL CALL CALLS PUT PUTS APE APES
HODL GAIN LOSS BEAR BULL EV AI NEXT FUN TOO FAST PLAY GOLD CASH LIFE BEST TRUE KEY FREE LOW HIGH HUGE RIP TECH JOB
PEAK ROCK SPY QQQ ARE VERY EVER SEE PICK PRO LUCK ONCE MAN BRO DEEP RED BLUE HOME WOW EAT SUN FIVE TEN HEAR GOOG
""".split()) - {"GOOG"}   # GOOG is a real, commonly discussed ticker; keep it
MIN_POSTS, MIN_AUTHORS = 3, 2


def load_mentions(path):
    m = pd.read_csv(path)
    m = m[~m.token.isin(STOPLIST)]
    m['mdate'] = pd.PeriodIndex(m['month'], freq='M').to_timestamp('M')
    return m


def ticker_map():
    """CRSP ticker -> permno for each month; tickers held by two permnos that month are dropped."""
    c = pd.read_pickle(f"{DATA}/crspm2002_2024.pkl")[['permno', 'date', 'ticker']].dropna()
    c['mdate'] = pd.to_datetime(c['date']) + pd.offsets.MonthEnd(0)
    c['ticker'] = c['ticker'].astype(str).str.upper()
    n = c.groupby(['mdate', 'ticker']).permno.transform('nunique')
    return c[n == 1][['mdate', 'ticker', 'permno']].drop_duplicates()


def attach(B, mentions, tmap):
    x = mentions.merge(tmap, left_on=['mdate', 'token'], right_on=['mdate', 'ticker'])
    x = x.groupby(['permno', 'mdate'], as_index=False).agg(posts=('posts', 'sum'), authors=('authors', 'max'))
    x['date'] = x['mdate'] + pd.offsets.MonthEnd(1)                # mentions in month t -> return in month t+1
    last = mentions['mdate'].max() + pd.offsets.MonthEnd(1)      # partial downloads: stop at the last month we have
    d = B[(B.date >= '2019-02-28') & (B.date <= min(last, pd.Timestamp('2024-12-31')))].merge(x[['permno', 'date', 'posts', 'authors']],
                                                                    on=['permno', 'date'], how='left')
    d[['posts', 'authors']] = d[['posts', 'authors']].fillna(0)
    d['WSB'] = np.select([(d.posts >= MIN_POSTS) & (d.authors >= MIN_AUTHORS), d.posts == 0], ['Hyped', 'Not'], 'Some')
    return d


def hyped_spread(d, group, ew=False):
    x = d[(d.grp == group) & d.WSB.isin(['Hyped', 'Not'])]
    f = (lambda g: g['ret'].mean()) if ew else (lambda g: np.average(g['ret'], weights=g['me_l1']))
    p = x.groupby(['date', 'WSB']).apply(f).unstack()
    n = x.groupby(['date', 'WSB']).size().unstack()
    p = p[(n.reindex(columns=['Hyped', 'Not']).fillna(0) >= 5).all(axis=1)]      # at least 5 stocks each side
    return p, n


def run(d):
    out = {}
    for w in ['VW', 'EW']:
        pw, nw = hyped_spread(d, 'Winners', ew=(w == 'EW'))
        pm, _ = hyped_spread(d, 'Middle', ew=(w == 'EW'))
        sw, sm_ = pw['Hyped'] - pw['Not'], pm['Hyped'] - pm['Not']
        gap = (sw - sm_).dropna()
        rw, rm, rg = report(sw), report(sm_), report(gap)
        e = event_dummy(sw.index)
        out[w] = {'Hyped winners %/yr': pw['Hyped'].mean() * 12 * 100, 'Not-hyped winners %/yr': pw['Not'].mean() * 12 * 100,
                  'Hyped − not, winners %/yr': rw['Return'] * 100, 't': rw['t'], 'FF6 alpha %': rw['FF6 alpha'] * 100,
                  'FF6 t': rw['FF6 t'], 'Hyped − not, middle %/yr': rm['Return'] * 100, 't(mid)': rm['t'],
                  'Gap %/yr': rg['Return'] * 100, 't(gap)': rg['t'], 'Months': rw['Months'],
                  'Avg hyped winners / month': nw['Hyped'].mean(),
                  'Event months %': {k.strftime('%Y-%m'): round(v * 100, 1) for k, v in sw[e == 1].items()}}
    # filter: drop hyped winners (VW, short side unchanged)
    lp, _ = vw_portfolio(d[d.grp == 'Winners']); lf, _ = vw_portfolio(d[(d.grp == 'Winners') & (d.WSB != 'Hyped')])
    sh, _ = vw_portfolio(d[d.grp == 'Losers'])
    out['filter'] = {'Plain %/yr': (lp - sh).mean() * 1200, 'Drop hyped %/yr': (lf - sh).mean() * 1200}
    return out


if __name__ == '__main__':
    import sys
    B = pd.read_parquet(f"{DATA}/panel_B.parquet")
    d = attach(B, load_mentions(sys.argv[1]), ticker_map())
    print(d.groupby('grp').WSB.value_counts(normalize=True).unstack().round(3))
    for k, v in run(d).items():
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})


def placebo(d, n=200, seed=0):
    """Shuffle the Hyped/Not labels among stocks within each month and group (same counts); t-stats of the fake spreads."""
    rng = np.random.default_rng(seed)
    base = d[d.WSB.isin(['Hyped', 'Not']) & d.grp.isin(['Winners', 'Middle'])].copy()
    keys = base.groupby(['date', 'grp']).indices
    out = []
    for _ in range(n):
        lab = base.WSB.to_numpy().copy()
        for idx in keys.values():
            lab[idx] = rng.permutation(lab[idx])
        x = base.assign(WSB=lab)
        row = {}
        for w in ['VW', 'EW']:
            pw, _ = hyped_spread(x, 'Winners', ew=w == 'EW'); pm, _ = hyped_spread(x, 'Middle', ew=w == 'EW')
            sw = pw['Hyped'] - pw['Not']
            row[w] = report(sw)['t']; row[w + ' gap'] = report((sw - (pm['Hyped'] - pm['Not'])).dropna())['t']
        out.append(row)
    return pd.DataFrame(out)


def placebo_pvalue(real_t, fake_t):
    """Share of shuffled samples at least as extreme as the real t-stat (two-sided)."""
    return float((fake_t.abs() >= abs(real_t)).mean())
