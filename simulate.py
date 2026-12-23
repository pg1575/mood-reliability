"""Does the method work? Builds daily series whose true reliability is known, from the real daily post counts and the real
(skewed) post scores of the Bluesky sample, and checks what the method says about them.
Usage: python simulate.py results"""

import sys
import numpy as np, pandas as pd
from reliability import anova, reliability

TOPICS, SCORES, TRUE = ("ptsd", "depression", "mental health"), ("sent_neg", "tf_distress"), (0.0, 0.2, 0.5, 0.8)


def simulate(d, reps=2000, seed=1):
    """One row per simulated series: the estimate, whether the interval holds the truth, and whether p < 0.05."""
    out = []
    for topic in TOPICS:
        for column in SCORES:
            g = d[d.topic == topic]
            counts, pool = g.groupby("date").size().values, g[column].values
            pool = (pool - pool.mean()) / pool.std()
            day, per_day, rng = np.repeat(np.arange(len(counts)), counts), counts.mean(), np.random.default_rng(seed)
            for true in TRUE:
                icc = true / (true + per_day * (1 - true)) if true > 0 else 0.0
                sd = np.sqrt(icc / (1 - icc))
                for _ in range(reps):
                    y = rng.choice(pool, len(day)) + (rng.normal(0, sd, len(counts))[day] if sd > 0 else 0)
                    a = anova(y, day)
                    covered = a["rel_lo"] <= reliability(a["n_per_day"], icc) <= a["rel_hi"]
                    out.append((f"{topic}, {column}", int(per_day), true, a["rel"], covered, a["p"] < 0.05))
    return pd.DataFrame(out, columns=["series", "posts_per_day", "true", "estimate", "covered", "detected"])


def main(results):
    e = simulate(pd.read_parquet(f"{results}/bluesky_scores.parquet"))
    e[["true", "series", "estimate"]].to_parquet(f"{results}/simulation_estimates_bluesky.parquet")
    q = lambda p: (lambda x: np.percentile(x, p))
    table = e.groupby(["series", "posts_per_day", "true"], sort=False).agg(
        median_estimate=("estimate", "median"),
        low=("estimate", q(2.5)),
        high=("estimate", q(97.5)),
        coverage=("covered", "mean"),
        detected=("detected", "mean"),
    )
    table = table.reset_index()
    table.columns = [
        "series",
        "posts_per_day",
        "true_reliability",
        "median_estimate",
        "est_2.5%",
        "est_97.5%",
        "CI_coverage",
        "share_p<.05",
    ]
    table.to_csv(f"{results}/simulation_check_bluesky.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
