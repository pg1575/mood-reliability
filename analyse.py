"""Main analysis of the 2026 Bluesky study: how reliable is each daily (and weekly) average, and how many posts does it need?
Usage: python analyse.py results                       uses results/bluesky_scores.parquet
       python analyse.py results raw.parquet models    scores new posts first, then keeps only topic, date and scores"""

import os, re, sys
import numpy as np, pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from reliability import anova, posts_needed, split_half
from stats_tools import bh, clean, spillover

HOLIDAY = re.compile(r"\b(christmas|xmas|holiday\w*|thanksgiving|santa|new year\w*)\b", re.I)
MEASURES = {
    "sent_neg": "VADER negative",
    "sent_compound": "VADER compound",
    "tf_neg": "Transformer negative",
    "tf_distress": "Transformer distress",
    "holiday": "Holiday words (control)",
}


def score(raw, models):
    """Score every post, then drop the text and the author codes."""
    from emotion_model import train

    posts = pd.read_parquet(raw)
    collected = len(posts)
    posts = posts[posts.post.str.len() > 0].sort_values("time").drop_duplicates(["topic", "author"])
    print("posts collected", collected, "| kept after one post per author and topic", len(posts))
    vader = SentimentIntensityAnalyzer()
    v = [vader.polarity_scores(text) for text in posts.post]
    posts["sent_neg"] = [x["neg"] for x in v]
    posts["sent_compound"] = [x["compound"] for x in v]
    posts["holiday"] = posts.post.str.contains(HOLIDAY).astype(float)
    embed, classifiers = train(models)
    x = embed(posts.post)
    for name, model in classifiers.items():
        posts[name] = model.predict_proba(x)[:, 1]
    return posts.drop(columns=["post", "author", "time"])


def reliability_table(d):
    """One row per topic and measure: daily and weekly reliability, intervals, p-values and posts needed."""
    week = lambda s: ((s - s.min()).dt.days // 7).values
    rows = []
    for topic, g in d.groupby("topic"):
        for column, name in MEASURES.items():
            day, wk = anova(g[column].values, g.date.values), anova(g[column].values, week(g.date))
            rows.append(
                dict(
                    measure=name,
                    topic=topic,
                    posts=len(g),
                    per_day=len(g) / g.date.nunique(),
                    rel_day=day["rel"],
                    lo=day["rel_lo"],
                    hi=day["rel_hi"],
                    p=day["p"],
                    split_half=split_half(g[column].values, g.date.values, 100)[1],
                    rel_week=wk["rel"],
                    week_lo=wk["rel_lo"],
                    week_hi=wk["rel_hi"],
                    needed=float(posts_needed(day["icc"])),
                    needed_at_least=float(posts_needed(day["icc_hi"])),
                )
            )
    table = pd.DataFrame(rows)
    mood = table.measure != MEASURES["holiday"]
    table.loc[mood, "q"] = bh(table[mood].p)  # Benjamini-Hochberg over the 32 mood series
    return table


def spillover_table(d, shuffles=1000):
    """Spillover between topics in the real data and in series shifted in time, which removes any real link."""
    rng, rows = np.random.default_rng(0), []
    for column in list(MEASURES)[:4]:
        x = clean(d.pivot_table(index="date", columns="topic", values=column, aggfunc="mean"))
        real, days = spillover(x), len(x)
        null = np.array(
            [
                spillover(np.column_stack([np.roll(x[:, j], rng.integers(7, days - 7)) for j in range(x.shape[1])]))
                for _ in range(shuffles)
            ]
        )
        rows.append(
            (
                MEASURES[column],
                real,
                null.mean(),
                np.percentile(null, 2.5),
                np.percentile(null, 97.5),
                (1 + (null >= real).sum()) / (shuffles + 1),
            )
        )
    return pd.DataFrame(
        rows, columns=["score", "spillover %", "scrambled mean %", "scrambled 2.5%", "scrambled 97.5%", "p"]
    )


def main(results, raw=None, models=None):
    os.makedirs(results, exist_ok=True)
    path = f"{results}/bluesky_scores.parquet"
    if raw:
        score(raw, models).to_parquet(path)
    d = pd.read_parquet(path)
    table = reliability_table(d)
    table.to_csv(f"{results}/reliability_bluesky_2026.csv", index=False)
    mood = table[table.measure != MEASURES["holiday"]]
    print(
        table[["measure", "topic", "per_day", "rel_day", "lo", "hi", "needed_at_least"]].round(2).to_string(index=False)
    )
    print(
        f"\n{len(mood)} mood series: median reliability {mood.rel_day.median():.2f}, highest {mood.rel_day.max():.2f}, at least 0.50: {(mood.rel_day >= .5).sum()}, significant after correction: {(mood.q < .05).sum()}"
    )
    links = spillover_table(d)
    links.to_csv(f"{results}/spillover_bluesky.csv", index=False)
    print("\n" + links.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
