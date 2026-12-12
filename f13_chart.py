import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, warnings; warnings.filterwarnings('ignore')
from common import thirds
from f13_analysis import HF_EVENTS, OLD_EVENTS
d = pd.read_parquet('data/panel_13f.parquet')
p = thirds(d, 'HF_OWN', 'Winners'); s = (p.High - p.Low) * 100
E = {**HF_EVENTS, **OLD_EVENTS}
short = {'2014-03':'Mar 2014\nmomentum\nunwind','2014-04':'Apr 2014\nmomentum\nunwind','2016-01':'Jan 2016\nfund\nde-grossing',
 '2016-02':'Feb 2016\nfund\nde-grossing','2020-03':'Mar 2020\nCOVID','2020-11':'Nov 2020\nvaccine\nrotation','2021-01':'Jan 2021\nGameStop',
 '2021-03':'Mar 2021\nArchegos','2022-01':'Jan 2022\ngrowth-fund\nrout','2022-05':'May 2022\nTiger\nGlobal','2024-07':'Jul 2024\nAI\nunwind'}
ms = sorted(E)
NB = {'2014-03': 4.4, '2014-04': -0.2, '2016-01': -8.4, '2016-02': -5.3, '2020-03': -5.8, '2020-11': -12.4, '2021-01': 3.5, '2021-03': -1.1, '2022-01': -4.3, '2022-05': -7.0, '2024-07': -7.7}  # from the final notebook, Step 11
v = [NB[m] for m in ms]
col = {'Hedge-fund blowups in the news': '#D9772A', 'Earlier crowding list': '#3A5A9B'}
c = [col['Hedge-fund blowups in the news'] if m in HF_EVENTS else col['Earlier crowding list'] for m in ms]
plt.rcParams['font.family'] = 'DejaVu Sans'
fig, ax = plt.subplots(figsize=(11, 4.6))
bars = ax.bar(range(len(ms)), v, color=c, width=0.7)
for b, x in zip(bars, v):
    ax.text(b.get_x() + b.get_width()/2, x + (0.4 if x >= 0 else -0.4), (f"{x:+.1f}" if abs(x) < 0.5 else f"{x:+.0f}").replace("-", "−"), ha='center', va='bottom' if x >= 0 else 'top', fontsize=10, color='#333')
ax.axhline(0, color='#555', lw=0.8)
ax.set_xticks(range(len(ms)), [short[m] for m in ms], fontsize=9)
ax.set_ylabel('Hedge-fund-crowded − quiet winners,\n% that month', fontsize=10)
ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
for k, cc in col.items(): ax.bar(0, 0, color=cc, label=k)
ax.legend(frameon=False, loc='upper right', fontsize=9.5)
ax.spines[['top', 'right']].set_visible(False)
ax.set_ylim(-15, 8)
plt.tight_layout(); plt.savefig('hf_events.png', dpi=200)
print(dict(zip(ms, np.round(v, 1))))
