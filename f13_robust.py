import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from common import thirds, report
from f13_analysis import HF_EVENTS, OLD_EVENTS, spread_table, distress
d = pd.read_parquet('data/panel_13f.parquet')
print('share of linked rows with HF_OWN > 0.5:', (d.HF_OWN > .5).mean() / d.HF_OWN.notna().mean())
def ev_stats(d, label):
    for ew in [False, True]:
        p = thirds(d, 'HF_OWN', 'Winners', ew=ew); s = (p.High - p.Low).dropna()
        m = s.index.strftime('%Y-%m')
        for name, E in [('HF news', HF_EVENTS), ('all 11', {**HF_EVENTS, **OLD_EVENTS})]:
            e = s[m.isin(list(E))]; o = s[~m.isin(list(E))]
            rng = np.random.default_rng(0)
            sims = np.array([s.sample(len(e), random_state=int(i)).mean() for i in rng.integers(0, 1e9, 2000)])
            t = (e.mean() - o.mean()) / np.sqrt(e.var() / len(e) + o.var() / len(o))
            print(f"{label:14s} {'EW' if ew else 'VW'} {name:8s}: event avg {e.mean()*100:5.1f}%  other months {o.mean()*100:4.1f}%  "
                  f"neg {int((e<0).sum())}/{len(e)}  t {t:4.1f}  random-months share <= {np.mean(sims <= e.mean()):.3f}")
ev_stats(d, 'all')
d2 = d.copy(); d2.loc[d2.HF_OWN > .5, ['HF_OWN']] = np.nan
ev_stats(d2, 'drop HF>50%')
print(spread_table(d2).round(3).to_string())
print(distress(thirds(d2, 'HF_OWN', 'Winners')).round(1))
# what do HF-crowded winners look like
w = d[d.grp=='Winners'].dropna(subset=['HF_OWN'])
w = w.assign(t=w.groupby('date').HF_OWN.transform(lambda s: pd.qcut(s.rank(method='first'),3,labels=['Quiet','Medium','Crowded'])))
print(w.groupby('t',observed=True).agg(HF_OWN=('HF_OWN','median'),N_HF=('N_HF','median'),INST=('INST_OWN','median'),
      mcap_bn=('me_l1',lambda s:s.median()/1e6), old_score=('CROWD_monthly','mean'), vol=('VOL12_l1','median')).round(3))
