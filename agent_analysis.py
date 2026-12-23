"""Analysis of the AI test: how often the model was right, the tests between the three ways of use, and the direction it claimed.
Usage: python agent_analysis.py results      reads every agent_runs_*.csv in the folder"""

import glob, re, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest
from agent_experiment import TOPICS, curve, wilson

WAYS = {"plain": "On its own", "careful": "Warned about chance", "agent": "Agent with the reliability tool"}


def direction(report):
    """Direction of the measure that a report claims, taken from the first word that says it."""
    text = str(report).lower()
    up = re.search(r"increas|\bris(?:e|es|ing)|\brose\b|upward", text)
    down = re.search(r"decreas|declin|\bdrop|\bfell\b|downward", text)
    if not up and not down:
        return "none"
    return "up" if up and (not down or up.start() < down.start()) else "down"


def answers(results):
    """All answers of the model, with the direction that each curve really took (second half against first half)."""
    scores = pd.read_parquet(f"{results}/bluesky_scores.parquet")
    files = sorted(glob.glob(f"{results}/agent_runs_*.csv"))
    r = pd.concat(
        [pd.read_csv(f).assign(label="positivity" if "positivity" in f else "negativity") for f in files],
        ignore_index=True,
    )
    truth = {}
    for kind in ("noise", "signal"):
        for i in range(r.trial.max() + 1):
            v, day = curve(scores, TOPICS[i % len(TOPICS)], kind, np.random.default_rng([i, kind == "signal"]))
            truth[kind, i] = "up" if v[day >= 14].mean() > v[day < 14].mean() else "down"
    r["truth"] = [truth[k, i] for k, i in zip(r.kind, r.trial)]
    r["claim"] = r.report.map(direction)
    r["ok"] = (r.answer == "yes") == (r.kind == "signal")
    return r


def mcnemar(r, kind, a, b):
    """Exact McNemar test on the same curves."""
    t = r[r.kind == kind].pivot(index="trial", columns="condition", values="ok")
    x, y = int((t[a] & ~t[b]).sum()), int((~t[a] & t[b]).sum())
    return x, y, binomtest(x, x + y).pvalue if x + y else 1.0


def main(results):
    r = answers(results)
    m = r[r.label == "negativity"]
    rows = []
    for way, name in WAYS.items():
        q = m[m.condition == way]
        noise, signal = q[q.kind == "noise"], q[q.kind == "signal"]
        cells = [(~noise.ok).sum(), signal.ok.sum(), q.ok.sum()]
        rows.append(
            [name]
            + [
                f"{k} ({wilson(k, n)[0]:.0%} to {wilson(k, n)[1]:.0%})"
                for k, n in zip(cells, (len(noise), len(signal), len(q)))
            ]
        )
    table = pd.DataFrame(rows, columns=["way of use", "false reports on noise", "real changes found", "right answers"])
    table.to_csv(f"{results}/agent_summary.csv", index=False)
    print(table.to_string(index=False))
    print("\nExact McNemar tests (right in the first only, right in the second only, p)")
    print("  noise, agent and on its own:      ", mcnemar(m, "noise", "agent", "plain"))
    print("  real change, agent and warned:    ", mcnemar(m, "signal", "agent", "careful"))
    print("\nDirection claimed in false reports on noise")
    for label in r.label.unique():
        q = r[(r.label == label) & (r.condition == "plain") & (r.kind == "noise") & (r.answer == "yes")]
        up = q[q.claim == "up"]
        print(
            f"  numbers called {label}: {len(q)} reports, {len(up)} claim an increase, {(up.truth == 'up').sum()} of these really rose"
        )
    print("\nReal changes accepted by the warned model")
    for label in r.label.unique():
        q = r[(r.label == label) & (r.condition == "careful") & (r.kind == "signal")]
        print(
            f"  numbers called {label}: "
            + ", ".join(
                f"{q[q.truth == d].ok.sum()} of {(q.truth == d).sum()} {w}"
                for d, w in (("up", "increases"), ("down", "decreases"))
            )
        )


if __name__ == "__main__":
    main(sys.argv[1])
