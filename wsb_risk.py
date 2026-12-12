import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from common import DATA
import wsb_analysis as A
B = pd.read_parquet(f"{DATA}/panel_B.parquet")
d = A.attach(B, A.load_mentions('wsb_in/wsb_mentions_full.csv'), A.ticker_map())
for name, (a, b) in {'Complete': ('2019-02-28', '2021-02-28'), 'Sampled': ('2021-03-31', '2024-12-31'), 'All': ('2019-02-28', '2024-12-31')}.items():
    x = d[(d.date >= a) & (d.date <= b)]
    for ew in [False, True]:
        p, _ = A.hyped_spread(x, 'Winners', ew=ew)
        dd = ((1 + p).cumprod() / (1 + p).cumprod().cummax() - 1).min()
        print(f"{name:9s} {'EW' if ew else 'VW'}: vol hyped {p.Hyped.std()*100:.1f} vs not {p.Not.std()*100:.1f}; worst month {p.Hyped.min()*100:.0f} vs {p.Not.min()*100:.0f}; "
              f"max dd {dd.Hyped*100:.0f} vs {dd.Not*100:.0f}; hyped lost more in {(p.Hyped < p.Not).mean():.0%} of months")
