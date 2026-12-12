# Hype vs Momentum: a crowding filter for residual momentum

**Mitch Cahill, Krittrin Olarnrak — Data Driven Investing with AI and Python, Fall 2026**

## Question
Momentum buys recent winners. Do *crowded* winners do worse than quiet ones, so that skipping them improves momentum?
And does our crowding measure actually capture crowding?

## Files
- `Hype_vs_Momentum_Final.ipynb` — final analysis. Runs as-is in Google Colab; loads all data from the course GitHub (~2 minutes).
- `Crowd_Filtered_Momentum.ipynb` — pitch 2 analysis (1980–2000).
- `WSB_Download_Colab_v5.ipynb` + `wsb_mentions_monthly.csv` — WallStreetBets download (resumable, day by day) and monthly ticker-mention counts.
- `F13_Download_Colab.ipynb` + `crowd13f.csv.gz` — SEC 13F hedge-fund holdings download and stock-quarter crowding counts (2013–2024).
- `slides/` — final presentation (`Hype_vs_Momentum_Full.pptx`, PDF copy; speaker notes hold the script).
- `code/` — Python scripts behind every number (`build_data.py` → `run_tests.py`, `run_extra.py`, `f13_analysis.py`, `wsb_full.py`); `code/slides/` builds the deck.
- `figures/` — charts used in the slides.
- `PLAN.md` — tests, measures and event months written down before running the final analysis.

## What we did
- **Strategy:** residual momentum (Blitz, Huij and Martens 2011), NYSE breakpoints, value-weighted, top minus bottom decile, monthly.
- **Crowd score:** average percentile of five clues (biggest daily return, volatility, volume vs size, illiquidity, last month's return);
  a four-clue monthly version for 2002–2024, where the course data has no volume or daily returns.
- **Samples:** 1980–2000 (class panel), 2002–2024 (course CRSP monthly; residual momentum rebuilt, rank corr 0.93 with the class signal),
  2002–2016 (course characteristics, ~900 larger stocks).
- **Validation:** 12 crowding/deleveraging months from news and research (LTCM, 2000 tech burst, 2007 quant quake, 2009 momentum crash,
  COVID degrossing, vaccine rotation, GameStop, Archegos, July 2024 AI unwind).
- **Many strategies:** how many other anomaly strategies hold a stock in their long or short leg.

## What we found
1. Dropping the 30% most crowded winners lowered returns in every sample (1980–2000: 8.7% → 7.7%).
2. After 2000, momentum itself earned about nothing; crowded winners still did not lag quiet ones.
3. In news events, crowded winners fell more in forced-selling episodes (avg −6%) but rose far more when beaten-down stocks rebounded (avg +19%).
4. Crowded winners carry about twice the volatility and deeper drawdowns, but higher average returns.
5. Being in many strategies' long legs did not predict a crash.
6. Two fixes didn't help either: holding crowded winners at half weight (instead of dropping them) still trailed plain momentum,
   and crash protection (scaling down when momentum is volatile) cut the April 2009 loss from −17% to −5% but lowered the Sharpe ratio.

7. WallStreetBets, 2019–2024 (1.2M posts: every post to Jan 2021, 5 days a month after): hyped winners did better before
   GameStop (57% vs 17% a year, reshuffles match it 16% of the time), no different after (equal-weighted worse, not reliable),
   and always swung ~1.6× as much.

8. Direct hedge-fund crowding from SEC 13F filings (2013–2024): our old score is nearly unrelated to it (rank correlation 0.07).
   Hedge-fund-crowded winners show no average penalty (+1% a year, t ≈ 0.2) but lost in 9 of 11 crisis months
   (about −4% on average) and had deeper drawdowns (−30% vs −23%).

**Verdict:** our score captures small, volatile, lottery-like stocks, not hedge-fund crowding. Real hedge-fund crowding is a
different, timing risk: calm most of the time, hit when funds are forced to sell.
