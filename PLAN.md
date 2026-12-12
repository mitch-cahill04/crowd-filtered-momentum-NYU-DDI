# Final project plan — fixed before running any new tests (2026-12-06)

Responds to professor feedback on "Hype vs. Momentum":
(1) look at the recent sample, (2) validate the crowding measure on news-documented crowding events,
(3) does the measure pick distress?, (4) crowding as "stocks in the long/short legs of many strategies".

## Strategy (unchanged)
Residual momentum, NYSE breakpoints, value-weighted, D10 long / D1 short, monthly, signal lagged one month.
Winners = top decile (>= NYSE p90). Middle stocks = NYSE p30–p70. Losers = bottom decile.
Filter = drop the 30% most crowded winners. 25 bps per trade.

## Samples
- A. 1980–2000: class panel + class signals (as in pitch 2).
- B. 2002–2024: CRSP monthly (course files crspm19902001 + crspm2002_2024; 1990–2001 used only for history).
  Residual momentum rebuilt from monthly returns: at month t, regress excess returns t-35..t on FF3,
  score = mean(residuals t-11..t-1) / std(residuals t-11..t-1). Validated against the class signal on 1983–2000.
  No delisting returns in the course file (limitation).
- C. 2002–2016: course "characteristics" file (~900 larger stocks) with ivol and share volume.

## Crowding measures
1. Full crowd score (A only): avg percentile of MaxRet, RealizedVol, volume/size, Illiquidity, last-month return.
2. Monthly crowd score (A and B): avg percentile of last-month return, 12-month vol of monthly returns,
   max monthly return over last 3 months, small size (proxy for illiquidity; Illiquidity–size rank corr ≈ −0.9 in A).
   No volume clue available in B. Bridge: compare with full score in A.
3. Characteristics crowd score (C): avg percentile of ivol, share volume, last-month return, small size.
4. Strategy-overlap crowding ("in many strategies"): number of other anomaly strategies (top/bottom NYSE decile)
   a stock sits in. A: 21 class signals (excluding momentum- and crowd-clue signals). C: characteristics excluding
   momentum/crowd ones, with each characteristic's long side set from 1992–2001 data only.

## Events (from news/literature; fixed now)
1998-08, 1998-09 (LTCM); 2000-04 (tech bubble burst); 2007-08 (quant quake); 2009-03..05 (momentum crash);
2020-03 (COVID degrossing); 2020-11 (vaccine momentum crash); 2021-01 (GameStop / degrossing);
2021-03 (Archegos); 2024-07 (AI crowded-trade unwind).

## Tests
- Main test (as before): quiet − crowded among winners vs middle stocks; FF6 alpha.
- Strategy: plain vs filtered, gross and net.
- Validation: crowded − quiet winners in event months vs other months (regression on event dummy).
- Distress: worst months, skewness, max drawdown of crowded vs quiet winners; share of worst-10 months that are events.
- Holding horizon: cumulative returns of crowded vs quiet winners over 12 months after formation.

## Amendment (2026-12-06, before any panel C results were looked at)
Characteristics' long sides estimated from 1992–2001 came out at odds with the published anomalies (e.g. large and
low-profitability as the long side). Switched to the published direction of each anomaly, which is how funds trade them,
and dropped leverage, price and age (direction ambiguous). 18 strategies.

## Add-on: WallStreetBets test (written 2026-12-06, before any Reddit data was downloaded)
- Data: all r/wallstreetbets submissions (title + body), Jul 2018 – Dec 2024, from the Arctic Shift archive.
- Month assignment: New York time; a post counts toward month t if made before 4 pm on the last weekday of t (no look-ahead).
- Ticker match: `$TICKER` (1–5 letters) or an ALL-CAPS word of 2–5 letters, matched to the CRSP ticker in that month
  (tickers shared by two stocks that month dropped); stoplist of common words/slang (IT, ALL, ON, DD, YOLO, CEO, ...).
  Each post counts once per ticker. AutoModerator excluded.
- Hyped = mentioned in at least 3 posts by at least 2 different authors in month t. Not hyped = 0 posts.
- Sample: formation Jan 2019 – Nov 2024 (2002–2024 panel, same residual momentum and groups).
- Tests (same as main): hyped − not-hyped winners vs the same among middle stocks, VW and EW, FF6 alpha;
  filter = drop hyped winners; event months inside the window (Mar 2020, Nov 2020, Jan 2021, Mar 2021, Jul 2024).
- Exploratory: ~6 years only.
- Amendment (before any Reddit data): random fake mention labels showed the equal-weighted t-stat is too optimistic
  (spread of t ≈ 1.5 instead of 1). Significance for the WSB test is therefore judged by a placebo: Hyped/Not labels
  reshuffled within month and group 200 times; report the share of shuffles at least as extreme as the real t.

## Add-on: position sizing and crash protection (written 2026-12-06, before running)
Long side only changes; short side (all losers, value-weighted) unchanged. Samples A (pitch-2 score) and B (monthly score).
1. Hype sizing:
   - Half weight: the 30% most crowded winners get half their value weight (compare: plain = full, filter = zero).
   - Inverse risk: winner weight ∝ market cap ÷ volatility of its last 12 monthly returns.
2. Crash protection (Barroso & Santa-Clara 2015): scale the whole long-short position in month t by
   12% ÷ realized volatility of the daily momentum factor (UMD, course file) over the last 126 trading days before t,
   capped at 2x. Then the same scaling on top of the half-weight version.
Reported: return, Sharpe, FF6 alpha (t), worst month, max drawdown, net of 25 bps (scaling changes add trading).
- Amendment (2026-12-06 18:15, after seeing only post counts per month, no ticker counts or returns): to make the
  download feasible (~90k posts/hour with post bodies), mentions are counted from post TITLES only, for every month.
- Amendment withdrawn (2026-12-06 18:16): the download continues with titles AND post bodies, as originally planned.

## Add-on: direct hedge-fund crowding from 13F filings (written 2026-12-10, before any 13F returns were computed)
Data: SEC Form 13F data sets (filings Jul 2013 – Nov 2024; holdings quarters 2013Q2 – 2024Q3). Original 13F-HR only,
first filing per manager-quarter, shares only (no options/principal). CUSIP -> ticker via OpenFIGI; ticker -> CRSP permno,
accepted only if the 13F price (value / shares) is within 20% of CRSP |price| at quarter end (catches wrong matches and renames).
- Hedge-fund proxy (no official label exists): manager holds 20–300 stocks, name is not a bank / insurer / pension /
  index or mutual-fund giant / wealth adviser, and its trailing 4-quarter portfolio turnover is above the median of such managers.
- Timing: holdings at quarter end Q are public ~45 days later, so they are used for returns starting 3 months after Q
  (March holdings -> June, July, August returns). No look-ahead.
- Measures (stock-quarter):
  PRIMARY  HF_OWN  = shares held by hedge-fund-proxy managers / shares outstanding.
  Secondary N_HF   = number of hedge-fund-proxy holders;  dN_HF = change in N_HF vs previous quarter (funds piling in);
            INST_OWN = all 13F institutions' share of shares outstanding.
- Tests (same machinery as main; sample = return months Sep 2013 – Dec 2024, panel B residual momentum, NYSE groups):
  1. Validation of our old score: rank correlation of CROWD_monthly with HF_OWN among winners; average HF_OWN in each
     third of the old score. (Is the old score real crowding?)
  2. Quiet vs crowded thirds of HF_OWN within winners and within middle stocks, VW and EW; crowded − quiet, FF6 alpha.
  3. Distress: volatility, worst month, max drawdown of crowded vs quiet winners.
  4. Event months. Existing list inside the window (2020-03, 2020-11, 2021-01, 2021-03, 2024-07) plus hedge-fund crowding
     episodes from news (added now, before results): 2014-03, 2014-04 (momentum / crowded tech-biotech unwind, Tiger cubs hit),
     2016-01, 2016-02 (worst hedge-fund start since 2008, tech/healthcare funds), 2022-01, 2022-05 (growth-fund rout, Tiger Global).
  5. Filter: drop the 30% highest-HF_OWN winners; compare with plain momentum (return, Sharpe, FF6 alpha).
- Coverage check reported: share of CRSP market cap and of winners matched each quarter. Unmatched stocks are dropped
  from the HF tests (not set to zero).
- Amendment (2026-12-10 13:20, before any 2021–2024 ticker counts or returns were seen): the archive is too slow to download
  every day of Feb 2021 – Dec 2024 before the deadline. From Feb 2021 the download takes the same days from every month
  (pass 1 = day 1 of each month, pass 2 = day 15, then 8, 22, ...), stopped when time runs out. For these sampled months the
  rules are applied to the sampled days as they are (hyped = 3+ posts by 2+ authors in the sampled days; not hyped = 0 posts
  in the sampled days), so "hyped" there means heavily discussed. Results reported for Feb 2019 – Jan 2021 (complete months),
  Feb 2021 – Dec 2024 (sampled) and the full period, each with the 200-reshuffle placebo.
