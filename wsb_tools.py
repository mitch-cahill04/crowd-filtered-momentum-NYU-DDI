"""WallStreetBets download + monthly ticker-mention counts.

Runs in Google Colab (or any Python with requests + pandas). Used by WSB_Download_Colab.ipynb.
"""
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

API = "https://arctic-shift.photon-reddit.com/api/posts/search"
FIELDS = "id,created_utc,author,title,selftext"

# ---------------------------------------------------------------- download

def _epoch(day):
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def fetch_month(session, month_start, subreddit="wallstreetbets", sleep=1.0, log=print, every=25):
    """All submissions created in one calendar month (UTC), paging forward by created_utc.

    'Timeout. Maybe slow down a bit' (HTTP 422) or 429: keep the same request, wait longer each time, retry.
    Prints progress every `every` pages.
    """
    start = pd.Timestamp(month_start)
    after, end = _epoch(start.strftime("%Y-%m-%d")), _epoch((start + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d"))
    rows, seen, limit, fails, pages, t0 = [], set(), "auto", 0, 0, time.time()
    while after < end:
        params = {"subreddit": subreddit, "after": after, "before": end, "limit": limit, "sort": "asc", "fields": FIELDS}
        try:
            r = session.get(API, params=params, timeout=90)
            code = r.status_code
        except Exception:
            code = -1
        if code != 200:
            fails += 1
            if code == 400 and limit == "auto":                   # 'auto' refused outright: use 100
                limit = 100; continue
            if fails > 40:
                raise RuntimeError(f"archive kept refusing ({code}); stopped at {start:%Y-%m}. Re-run later to resume.")
            if fails % 5 == 0:
                log(f"   archive busy ({code}), waiting... ({fails} tries)")
            wait = float(r.headers.get("X-RateLimit-Reset", 0)) if code == 429 else 0
            time.sleep(max(wait, min(5 * fails, 60))); continue
        fails = 0
        batch = r.json().get("data") or []
        if not batch:
            break
        new = [b for b in batch if b["id"] not in seen]
        rows.extend(new); seen.update(b["id"] for b in new)
        last = max(int(b["created_utc"]) for b in batch)
        after = last + 1 if not new else last                    # same-second bursts: re-ask from that second once
        pages += 1
        if pages % every == 0:
            log(f"   {start:%Y-%m}: {len(rows):,} posts so far, up to "
                f"{datetime.fromtimestamp(last, tz=timezone.utc):%Y-%m-%d}, {time.time() - t0:.0f}s")
        if new:
            time.sleep(sleep)
    df = pd.DataFrame(rows, columns=FIELDS.split(","))
    log(f"{start:%Y-%m}: {len(df):,} posts ({time.time() - t0:.0f}s)")
    return df


def download_range(session, first="2018-07", last="2024-12", folder="wsb_raw", log=print):
    """Resumable: one compressed CSV per month; months already on disk are skipped."""
    os.makedirs(folder, exist_ok=True)
    for m in pd.period_range(first, last, freq="M"):
        path = os.path.join(folder, f"{m}.csv.gz")
        if os.path.exists(path):
            continue
        df = fetch_month(session, m.start_time, log=log)
        df.to_csv(path + ".tmp", index=False, compression="gzip")
        os.replace(path + ".tmp", path)                        # only finished months count as done

# ---------------------------------------------------------------- counting

CASHTAG = re.compile(r"(?<![A-Za-z0-9$])\$([A-Za-z]{1,5})(?![A-Za-z0-9])")
CAPS = re.compile(r"(?<![A-Za-z0-9$])([A-Z]{2,5})(?![A-Za-z0-9])")
EXCLUDED_AUTHORS = {"AutoModerator"}


def trade_month(created_utc):
    """Month t the post belongs to: before 4 pm New York on the last weekday of its month -> that month, else next."""
    ny = pd.to_datetime(pd.Series(created_utc, dtype="int64"), unit="s", utc=True).dt.tz_convert("America/New_York")
    month_end = ny.dt.tz_localize(None).dt.to_period("M").dt.to_timestamp("M")
    wd = month_end.dt.weekday
    last_wd = month_end - pd.to_timedelta(((wd - 4).clip(lower=0)), unit="D")   # Sat->Fri, Sun->Fri
    cutoff = last_wd.dt.normalize() + pd.Timedelta(hours=16)
    late = ny.dt.tz_localize(None) >= cutoff
    per = ny.dt.tz_localize(None).dt.to_period("M")
    return (per + late.astype(int)).astype(str).to_numpy()


def tokens(title, body):
    text = f"{title or ''}\n{body or ''}"
    cash = {m.upper() for m in CASHTAG.findall(text)}
    caps = set(CAPS.findall(text))
    return cash, caps


def count_month(df):
    """Per (trade month, token): # posts with the token as ALL-CAPS word or cashtag, # cashtag posts, # authors."""
    if df.empty:
        return pd.DataFrame(columns=["month", "token", "posts", "cashtag_posts", "authors"]), pd.DataFrame()
    df = df[~df["author"].isin(EXCLUDED_AUTHORS)].copy()
    df["month"] = trade_month(df["created_utc"].astype("int64"))
    recs = []
    for r in df[["month", "author", "title", "selftext"]].itertuples(index=False):
        cash, caps = tokens(r.title, r.selftext if isinstance(r.selftext, str) else "")
        for t in cash | caps:
            recs.append((r.month, t, t in cash, r.author))
    if not recs:
        return pd.DataFrame(columns=["month", "token", "posts", "cashtag_posts", "authors"]), df.groupby("month").size()
    x = pd.DataFrame(recs, columns=["month", "token", "cash", "author"])
    out = x.groupby(["month", "token"]).agg(posts=("cash", "size"), cashtag_posts=("cash", "sum"),
                                            authors=("author", lambda a: a[a != "[deleted]"].nunique()))
    return out.reset_index(), df.groupby("month").size()


def build_counts(folder="wsb_raw", out="wsb_mentions_monthly.csv", min_posts=1, valid=None, log=print):
    parts, totals = [], []
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".csv.gz"):
            continue
        df = pd.read_csv(os.path.join(folder, f), compression="gzip", dtype={"title": str, "selftext": str, "author": str})
        c, tot = count_month(df)
        if valid is not None:
            c = c[c.token.isin(valid)]
        parts.append(c); totals.append(tot)
        log(f"counted {f}: {len(df):,} posts, {len(c):,} month-token rows")
    counts = pd.concat(parts).groupby(["month", "token"], as_index=False).sum()   # a post can spill into next month's file
    counts = counts[counts.posts >= min_posts].sort_values(["month", "posts"], ascending=[True, False])
    total = pd.concat(totals).groupby(level=0).sum().rename("total_posts").reset_index().rename(columns={"index": "month"})
    counts = counts.merge(total, on="month", how="left")
    counts.to_csv(out, index=False)
    log(f"wrote {out}: {len(counts):,} rows, months {counts.month.min()} to {counts.month.max()}")
    return counts
