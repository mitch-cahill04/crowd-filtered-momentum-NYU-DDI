import json
src = open('/home/claude/final/f13_tools.py').read()
def md(s): return {"cell_type":"markdown","metadata":{},"source":s}
def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s}
cells = [
md("""# 13F hedge-fund crowding download for "Hype vs Momentum"

Downloads the SEC's free **Form 13F data sets** (every big investment manager's quarterly stock holdings, 2013–2024),
and counts for each stock and quarter **how many institutions and how many likely hedge funds hold it**.
Then it looks up each stock's ticker with the free OpenFIGI service.

**How to run:**
1. In **step 3**, type your name and school email into `USER_AGENT` (the SEC blocks downloads without one).
   Optional: paste a free OpenFIGI API key (sign up at openfigi.com/api) into `OPENFIGI_KEY` to make step 6 about 30× faster.
2. `Runtime → Run all` and allow Google Drive access (progress is saved there).
3. Step 4 prints one line per SEC file (47 files, ~1–2 min each). **If Colab disconnects, `Run all` again** — finished files are skipped.
4. At the end it downloads **`crowd13f.csv.gz`** and **`managers13f.csv.gz`**. Upload both to Claude.

You can run this at the same time as the WallStreetBets notebook, in a separate tab."""),
md("## 1. Save progress to Google Drive"),
code("""from google.colab import drive
drive.mount('/content/drive')
import os
FOLDER = '/content/drive/MyDrive/f13_project'
os.makedirs(FOLDER, exist_ok=True)
os.chdir(FOLDER)
print('working in', FOLDER)"""),
md("## 2. Download and counting code (no need to read it)"),
code(src),
md("## 3. Settings — fill in USER_AGENT"),
code("""USER_AGENT = 'Your Name your.email@school.edu'   # <-- REQUIRED: your name and email
OPENFIGI_KEY = ''                                 # optional free key from openfigi.com/api (much faster step 6)

import requests
assert '@' in USER_AGENT and 'Your Name' not in USER_AGENT, 'Put your real name and email in USER_AGENT first.'
session = requests.Session()
session.headers['User-Agent'] = USER_AGENT
r = session.head(SEC_BASE + ZIPS[-1], timeout=60)
print('SEC reachable' if r.status_code == 200 else f'SEC answered {r.status_code} - check USER_AGENT')"""),
md("## 4. Download and process all 47 SEC files (the long step — safe to re-run)"),
code("""t0 = time.time()
run_all(session, folder='f13_out')
print(f'done in {(time.time() - t0) / 60:.0f} minutes')"""),
md("## 5. Combine quarters, flag hedge-fund-like managers"),
code("""crowd, managers = combine('f13_out')
print(f'{len(crowd):,} stock-quarters, {managers.cik.nunique():,} concentrated managers, '
      f'{managers[managers.hf].cik.nunique():,} ever flagged hedge-fund-like')
managers[managers.hf].groupby('name').size().sort_values(ascending=False).head(25)"""),
md("## 6. Look up tickers (OpenFIGI; safe to re-run)"),
code("""popular = crowd.groupby('CUSIP').n_inst.max()
cusips = sorted(popular[popular >= 5].index)
figi_map(requests.Session(), cusips, 'cusip_map.csv', api_key=OPENFIGI_KEY or None)
cmap = pd.read_csv('cusip_map.csv', dtype=str).fillna('')
print(f"{(cmap.ticker != '').mean():.0%} of {len(cmap):,} CUSIPs got a ticker")"""),
md("## 7. Save and download the two result files — upload both to Claude"),
code("""cmap = cmap.drop_duplicates('cusip')
out = crowd.merge(cmap.rename(columns={'cusip': 'CUSIP'}), on='CUSIP', how='inner')
out = out[out.ticker != '']
out.to_csv('crowd13f.csv.gz', index=False)
managers.to_csv('managers13f.csv.gz', index=False)
print(f'{len(out):,} rows saved')
from google.colab import files
files.download('crowd13f.csv.gz')
files.download('managers13f.csv.gz')"""),
]
nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
json.dump(nb, open('/home/claude/final/F13_Download_Colab.ipynb','w'), indent=1)
print('ok')
