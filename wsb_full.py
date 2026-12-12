import numpy as np, pandas as pd, warnings, time; warnings.filterwarnings('ignore')
from common import DATA, report
import wsb_analysis as A
B = pd.read_parquet(f"{DATA}/panel_B.parquet")
m = A.load_mentions('wsb_in/wsb_mentions_full.csv')
tm = A.ticker_map()
d = A.attach(B, m, tm)
tk = tm.rename(columns={'mdate': 'date'})
PER = {'Complete: Feb 2019 – Feb 2021': ('2019-02-28', '2021-02-28'),
       'Sampled: Mar 2021 – Dec 2024': ('2021-03-31', '2024-12-31'),
       'All: Feb 2019 – Dec 2024': ('2019-02-28', '2024-12-31')}
rows = []
for name, (a, b) in PER.items():
    x = d[(d.date >= a) & (d.date <= b)]
    t0 = time.time(); r = A.run(x); pl = A.placebo(x, n=200)
    for w in ['VW', 'EW']:
        v = r[w]
        rows.append({'period': name, 'w': w, 'hyped %/yr': v['Hyped winners %/yr'], 'not %/yr': v['Not-hyped winners %/yr'],
                     'diff %/yr': v['Hyped − not, winners %/yr'], 't': v['t'], 'FF6 t': v['FF6 t'],
                     'placebo share': A.placebo_pvalue(v['t'], pl[w]), 'gap t': v['t(gap)'],
                     'gap placebo': A.placebo_pvalue(v['t(gap)'], pl[w + ' gap']), 'months': v['Months'],
                     'hyped winners/mo': v['Avg hyped winners / month']})
    rows[-1]['plain mom %/yr'] = r['filter']['Plain %/yr']; rows[-1]['drop hyped %/yr'] = r['filter']['Drop hyped %/yr']
    z = x.merge(tk, on=['permno', 'date'], how='left')
    p, _ = A.hyped_spread(z[z.ticker != 'TSLA'], 'Winners'); s = p['Hyped'] - p['Not']
    print(f"{name}: without TSLA hyped {p['Hyped'].mean()*1200:.0f} vs not {p['Not'].mean()*1200:.0f}, t {report(s)['t']:.2f}; "
          f"top hyped winners {z[(z.grp=='Winners')&(z.WSB=='Hyped')].ticker.value_counts().head(8).to_dict()}  ({time.time()-t0:.0f}s)")
    if name.startswith('Sampled'):
        print('  event months VW:', r['VW']['Event months %'], ' EW:', r['EW']['Event months %'])
out = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(out.round(2).to_string())
out.to_csv('wsb_full_results.csv', index=False)
