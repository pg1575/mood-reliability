"""Reliability check for your own data. Input: a CSV with one row per post, a date column and a numeric score column.
Usage: python check_series.py posts.csv --date date --score sentiment [--freq D|W] [--target 0.8]"""

import argparse, pandas as pd
from reliability import anova, posts_needed

a = argparse.ArgumentParser()
a.add_argument("csv")
a.add_argument("--date", default="date")
a.add_argument("--score", default="score")
a.add_argument("--freq", default="D")
a.add_argument("--target", type=float, default=0.8)
o = a.parse_args()
d = pd.read_csv(o.csv, usecols=[o.date, o.score]).dropna()
g = pd.to_datetime(d[o.date]).dt.to_period(o.freq).astype(str)
r = anova(d[o.score].values, g.values)
per = {"D": "day", "W": "week"}.get(o.freq, o.freq)
print(f"{r['N']} posts over {r['k']} {per}s, about {r['n_per_day']:.0f} per {per}")
print(f"Reliability of the {per} average: {r['rel']:.2f} (95% interval {r['rel_lo']:.2f} to {r['rel_hi']:.2f})")
n = float(posts_needed(r["icc"], o.target))
lo = float(posts_needed(r["icc_hi"], o.target))
print(
    f"Posts per {per} needed for reliability {o.target}: "
    + (f"about {n:,.0f}" if n < float("inf") else "cannot be estimated, no signal detected")
    + (f" (at least {lo:,.0f})" if lo < float("inf") else "")
)
