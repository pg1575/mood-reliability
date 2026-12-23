"""How well does the reliability test work on its own, without a language model?
Rule: report a change only if p < 0.05 and the reliability is at least 0.50. Uses the same curves as agent_experiment.py, plus many new ones.
Usage: python gate_check.py <results_dir> [curves of each kind]"""

import sys, numpy as np, pandas as pd
from reliability import anova
from agent_experiment import curve, TOPICS, wilson

rule = lambda a: a["p"] < 0.05 and a["rel"] >= 0.5
if __name__ == "__main__":
    R = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    d = pd.read_parquet(f"{R}/bluesky_scores.parquet")
    rows = []
    for name, N, seed in (("the 40 curves shown to the model", 20, None), ("new curves", n, 777)):
        for kind in ("noise", "signal"):
            A = [
                anova(
                    *curve(
                        d,
                        TOPICS[i % len(TOPICS)],
                        kind,
                        np.random.default_rng([i, kind == "signal"] if seed is None else [seed, i, kind == "signal"]),
                    )
                )
                for i in range(N)
            ]
            k = sum(rule(a) for a in A)
            rel = np.array([a["rel"] for a in A])
            lo, hi = wilson(k, N)
            rows.append((name, kind, N, k, k / N, lo, hi, np.median(rel), rel.min(), rel.max()))
    r = pd.DataFrame(
        rows,
        columns=["curves", "kind", "n", "rule says change", "share", "lo", "hi", "median reliability", "min", "max"],
    )
    r.to_csv(f"{R}/gate_check.csv", index=False)
    print(r.round(4).to_string(index=False))
