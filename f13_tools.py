"""SEC Form 13F data sets -> stock-quarter crowding counts (for "Hype vs Momentum").

Runs in Google Colab (or any Python with requests + pandas + pyarrow). Used by F13_Download_Colab.ipynb.

Per quarter (period of report) and CUSIP it counts:
  n_inst / inst_shares : all 13F filers holding the stock
  n_conc / conc_shares : concentrated managers (20-300 stock positions, name not a bank/insurer/index giant/wealth adviser)
  n_hf   / hf_shares   : hedge-fund proxy = concentrated managers whose recent portfolio turnover is above the median
Rules: original 13F-HR filings only (amendments ignored); the first filing per manager and quarter wins;
shares only (no principal amounts, no options). VALUE is in $1000s before 2023-01-03 and in dollars after.
"""
import json
import os
import re
import time
import zipfile

import numpy as np
import pandas as pd

SEC_BASE = "https://www.sec.gov/files/structureddata/data/form-13f-data-sets/"
ZIPS = ([f"{y}q{q}_form13f.zip" for y in range(2013, 2024) for q in range(1, 5) if (y, q) >= (2013, 2)]
        + ["01jan2024-29feb2024_form13f.zip", "01mar2024-31may2024_form13f.zip",
           "01jun2024-31aug2024_form13f.zip", "01sep2024-30nov2024_form13f.zip"])

NOT_HF = re.compile(r"\b(?:" + "|".join([
    r"BANK", r"BANCORP", r"BANCSHARES", r"BANKSHARES", r"TRUST CO", r"TRUST COMPANY", r"NATIONAL ASSOCIATION", r"N\.A\.",
    r"INSURANCE", r"ASSURANCE", r"LIFE", r"MUTUAL", r"PENSION", r"RETIREMENT", r"TEACHERS", r"EMPLOYEES", r"UNIVERSITY",
    r"COLLEGE", r"ENDOWMENT", r"FOUNDATION", r"STATE OF", r"COMMONWEALTH", r"COUNTY", r"VANGUARD", r"BLACKROCK",
    r"STATE STREET", r"FMR", r"FIDELITY", r"T\. ?ROWE", r"CAPITAL RESEARCH", r"GEODE", r"NORTHERN TRUST", r"DIMENSIONAL",
    r"INVESCO", r"FRANKLIN", r"WELLINGTON", r"JPMORGAN", r"J\.P\. ?MORGAN", r"MORGAN STANLEY", r"GOLDMAN SACHS",
    r"WELLS FARGO", r"UBS", r"CREDIT SUISSE", r"DEUTSCHE", r"BARCLAYS", r"BNP", r"SOCIETE GENERALE", r"NOMURA", r"MIZUHO",
    r"NUVEEN", r"TIAA", r"PRINCIPAL FINANCIAL", r"AMERIPRISE", r"LPL", r"RAYMOND JAMES", r"EDWARD JONES", r"SCHWAB",
    r"WEALTH", r"PRIVATE CLIENT", r"FAMILY OFFICE", r"PLANNING", r"FINANCIAL ADVIS[OE]RS?", r"FINANCIAL SERVICES",
    r"FINANCIAL GROUP", r"FINANCIAL NETWORK", r"INVESTMENT COUNSEL", r"BROKERAGE", r"SECURITIES", r"PRIVATE BANK",
    r"RETIREMENT", r"ESTATE", r"ADVISORY SERVICES"]) + r")\b")

SMALL_MIN, SMALL_MAX = 20, 300


def _read(z, names, table, cols, chunksize=None):
    f = z.open(names[table])
    return pd.read_csv(f, sep="\t", usecols=lambda c: c in cols, dtype=str, quoting=3, on_bad_lines="skip",
                       encoding="utf-8", encoding_errors="replace", chunksize=chunksize)


def _date(s):
    return pd.to_datetime(s.str.strip().str.title(), format="%d-%b-%Y", errors="coerce")


def process_zip(path, seen):
    """One SEC zip -> (agg by period x cusip, small-manager holdings, manager list). `seen` = set of 'cik|period'."""
    z = zipfile.ZipFile(path)
    names = {os.path.basename(n).upper(): n for n in z.namelist()}
    sub = _read(z, names, "SUBMISSION.TSV", {"ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE", "CIK", "PERIODOFREPORT"})
    sub = sub[sub.SUBMISSIONTYPE.str.strip().str.upper() == "13F-HR"].copy()
    sub["filed"], sub["period"] = _date(sub.FILING_DATE), _date(sub.PERIODOFREPORT) + pd.offsets.MonthEnd(0)
    sub = sub.dropna(subset=["filed", "period"])
    sub["cik"] = sub.CIK.str.strip().str.lstrip("0")
    cov = _read(z, names, "COVERPAGE.TSV", {"ACCESSION_NUMBER", "FILINGMANAGER_NAME"})
    sub = sub.merge(cov, on="ACCESSION_NUMBER", how="left")
    sub = sub.sort_values("filed").drop_duplicates(["cik", "period"])
    key = sub.cik + "|" + sub.period.dt.strftime("%Y-%m-%d")
    sub = sub[~key.isin(seen)]
    acc = sub.set_index("ACCESSION_NUMBER")

    parts = []
    for ch in _read(z, names, "INFOTABLE.TSV", {"ACCESSION_NUMBER", "NAMEOFISSUER", "CUSIP", "VALUE", "SSHPRNAMT",
                                                "SSHPRNAMTTYPE", "PUTCALL"}, chunksize=1_000_000):
        ch = ch[ch.ACCESSION_NUMBER.isin(acc.index)]
        ch = ch[(ch.SSHPRNAMTTYPE.str.strip().str.upper() == "SH") & (ch.PUTCALL.fillna("").str.strip() == "")]
        ch = ch.assign(CUSIP=ch.CUSIP.str.strip().str.upper())
        ch = ch[ch.CUSIP.str.len() == 9]
        ch = ch.assign(shares=pd.to_numeric(ch.SSHPRNAMT, errors="coerce"), value=pd.to_numeric(ch.VALUE, errors="coerce"))
        parts.append(ch[["ACCESSION_NUMBER", "NAMEOFISSUER", "CUSIP", "shares", "value"]])
    info = pd.concat(parts) if parts else pd.DataFrame(columns=["ACCESSION_NUMBER", "NAMEOFISSUER", "CUSIP", "shares", "value"])
    info = info[info.shares > 0]
    info = info.join(acc[["cik", "period", "filed", "FILINGMANAGER_NAME"]], on="ACCESSION_NUMBER")
    info["value"] = info.value * np.where(info.filed < "2023-01-03", 1000.0, 1.0)
    h = info.groupby(["cik", "period", "CUSIP"], as_index=False).agg(shares=("shares", "sum"), value=("value", "sum"),
                                                                     issuer=("NAMEOFISSUER", "first"))
    mgr = h.groupby(["cik", "period"]).agg(n_pos=("CUSIP", "size"), tot_value=("value", "sum")).reset_index()
    mgr = mgr.merge(sub[["cik", "period", "FILINGMANAGER_NAME"]].rename(columns={"FILINGMANAGER_NAME": "name"}),
                    on=["cik", "period"], how="left")
    h["px"] = h.value / h.shares
    agg = h.groupby(["period", "CUSIP"]).agg(n_inst=("cik", "size"), inst_shares=("shares", "sum"),
                                              px=("px", "median"), issuer=("issuer", "first")).reset_index()
    small_ids = mgr[(mgr.n_pos >= SMALL_MIN) & (mgr.n_pos <= SMALL_MAX)][["cik", "period"]]
    small = h.merge(small_ids, on=["cik", "period"])[["cik", "period", "CUSIP", "shares"]]
    return agg, small, mgr


def download(session, fname, dest, log=print):
    for attempt in range(8):
        try:
            with session.get(SEC_BASE + fname, stream=True, timeout=120) as r:
                if r.status_code == 200:
                    with open(dest + ".tmp", "wb") as f:
                        for b in r.iter_content(1 << 20):
                            f.write(b)
                    os.replace(dest + ".tmp", dest)
                    return
                log(f"    {fname}: HTTP {r.status_code}, retry in {10 * (attempt + 1)}s")
        except Exception as e:
            log(f"    {fname}: {type(e).__name__}, retry in {10 * (attempt + 1)}s")
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"could not download {fname}. If HTTP 403: set USER_AGENT to your name + email.")


def run_all(session, folder="f13_out", zips=ZIPS, log=print, keep_zip=False):
    """Download + process each zip in filing order; resumable (finished zips are skipped)."""
    os.makedirs(folder, exist_ok=True)
    seen = set()
    for i, fname in enumerate(zips):
        tag = fname.replace("_form13f.zip", "")
        done = f"{folder}/{tag}_mgr.parquet"
        if os.path.exists(done):
            m = pd.read_parquet(done)
            seen |= set(m.cik + "|" + m.period.dt.strftime("%Y-%m-%d"))
            continue
        t0 = time.time()
        zpath = f"{folder}/{fname}"
        if not os.path.exists(zpath):
            download(session, fname, zpath, log)
        agg, small, mgr = process_zip(zpath, seen)
        agg.to_parquet(f"{folder}/{tag}_agg.parquet", index=False)
        small.to_parquet(f"{folder}/{tag}_small.parquet", index=False)
        mgr.to_parquet(done + ".tmp", index=False)
        os.replace(done + ".tmp", done)          # written last = marks the zip as finished
        seen |= set(mgr.cik + "|" + mgr.period.dt.strftime("%Y-%m-%d"))
        if not keep_zip:
            os.remove(zpath)
        log(f"{i + 1:>2}/{len(zips)} {tag}: {len(mgr):,} managers, {len(agg):,} stock-quarters, "
            f"{(time.time() - t0) / 60:.1f} min")
        time.sleep(1)


def combine(folder="f13_out", zips=ZIPS):
    """All zips -> one table per period x cusip with institution, concentrated-manager and hedge-fund-proxy counts."""
    tags = [z.replace("_form13f.zip", "") for z in zips if os.path.exists(f"{folder}/{z.replace('_form13f.zip', '')}_mgr.parquet")]
    agg = pd.concat([pd.read_parquet(f"{folder}/{t}_agg.parquet") for t in tags])
    small = pd.concat([pd.read_parquet(f"{folder}/{t}_small.parquet") for t in tags])
    mgr = pd.concat([pd.read_parquet(f"{folder}/{t}_mgr.parquet") for t in tags])

    agg = agg.sort_values("n_inst", ascending=False)
    first = agg.groupby(["period", "CUSIP"])[["px", "issuer"]].first()
    agg = agg.groupby(["period", "CUSIP"])[["n_inst", "inst_shares"]].sum().join(first).reset_index()

    # turnover of each concentrated manager: share of this quarter's positions not held last quarter
    small = small.sort_values(["cik", "period"])
    per = small.groupby(["cik", "period"]).CUSIP.apply(frozenset).reset_index()
    per["prev_period"] = per.groupby("cik").period.shift()
    per["prev_set"] = per.groupby("cik").CUSIP.shift()
    gap = (per.period - per.prev_period).dt.days
    ok = per.prev_set.notna() & gap.between(80, 100)
    per["turnover"] = np.nan
    per.loc[ok, "turnover"] = [1 - len(a & b) / len(a) for a, b in zip(per.CUSIP[ok], per.prev_set[ok])]
    per["turn4"] = per.groupby("cik").turnover.transform(lambda s: s.rolling(4, min_periods=1).mean())

    mgr["name_ok"] = ~mgr.name.fillna("").str.upper().str.contains(NOT_HF)
    m = per[["cik", "period", "turn4"]].merge(mgr[["cik", "period", "name", "name_ok", "n_pos", "tot_value"]],
                                              on=["cik", "period"], how="left")
    m["conc"] = m.name_ok
    med = m[m.conc].groupby("period").turn4.transform("median")
    m["hf"] = False
    m.loc[m.conc, "hf"] = m.loc[m.conc, "turn4"] >= med
    small = small.merge(m[["cik", "period", "conc", "hf"]], on=["cik", "period"])
    c = small[small.conc].groupby(["period", "CUSIP"]).agg(n_conc=("cik", "size"), conc_shares=("shares", "sum"))
    f = small[small.hf].groupby(["period", "CUSIP"]).agg(n_hf=("cik", "size"), hf_shares=("shares", "sum"))
    out = agg.set_index(["period", "CUSIP"]).join(c).join(f).reset_index()
    for col in ["n_conc", "conc_shares", "n_hf", "hf_shares"]:
        out[col] = out[col].fillna(0)
    return out, m


# ---------------------------------------------------------------- CUSIP -> ticker (OpenFIGI)
FIGI = "https://api.openfigi.com/v3/mapping"


def figi_map(session, cusips, out_csv, api_key=None, log=print):
    """Map CUSIPs to US tickers; resumable (appends to out_csv)."""
    done = set(pd.read_csv(out_csv, dtype=str).cusip) if os.path.exists(out_csv) else set()
    todo = [c for c in cusips if c not in done]
    per, wait = (100, 0.3) if api_key else (10, 2.6)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-OPENFIGI-APIKEY"] = api_key
    log(f"{len(done):,} mapped already, {len(todo):,} to go (~{len(todo) / per * wait / 60:.0f} min)")
    for i in range(0, len(todo), per):
        batch = todo[i:i + per]
        for attempt in range(10):
            try:
                r = session.post(FIGI, headers=headers, timeout=60,
                                 data=json.dumps([{"idType": "ID_CUSIP", "idValue": c, "exchCode": "US"} for c in batch]))
                code = r.status_code
            except Exception:
                code = -1
            if code == 200:
                break
            time.sleep(60 if code == 429 else 10)
        else:
            raise RuntimeError("OpenFIGI keeps failing; re-run this cell later (it resumes).")
        rows = []
        for c, res in zip(batch, r.json()):
            d = [x for x in res.get("data", []) if x.get("ticker")]
            x = d[0] if d else {}
            rows.append({"cusip": c, "ticker": x.get("ticker", ""), "name": x.get("name", ""),
                         "sectype": x.get("securityType", "")})
        pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
        if (i // per) % 50 == 0:
            log(f"  {i + len(batch):,}/{len(todo):,}")
        time.sleep(wait)
