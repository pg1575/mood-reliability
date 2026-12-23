"""Refresh the numbers in the web page from the saved results.
Usage: python web_page.py results docs/index.html

The page is one self-contained file. Its numbers sit in the script tag with id="data", as JSON:
  real    daily averages, spread, post counts and reliabilities of the 40 real curves
  tests   the 40 curves of the AI test and the three answers to each
  ex      two small example data sets for "Check your own data"
Only dates and scores go into the page: no post text, names or IDs."""

import glob, json, re, sys
import numpy as np, pandas as pd
from agent_experiment import TOPICS, curve
from reliability import anova

MEASURES = {
    "sent_neg": "VADER negative",
    "sent_compound": "VADER compound",
    "tf_neg": "Transformer negative",
    "tf_distress": "Transformer distress",
    "holiday": "Holiday words (control)",
}
ORDER = ["panic attack", "anxiety", "depression", "mental health", "adhd", "autism", "ocd", "ptsd"]


def number(x, digits=4):
    return round(float(x), digits) if np.isfinite(x) else None


def real_curves(scores, table):
    out = []
    for topic in ORDER:
        by_day = scores[scores.topic == topic].groupby("date")
        curves = []
        for column, name in MEASURES.items():
            row = table.loc[(name, topic)]
            curves.append(
                dict(
                    avg=[number(x) for x in by_day[column].mean()],
                    sd=[number(x) or 0 for x in by_day[column].std()],
                    rel=number(row.rel_day),
                    lo=number(row.lo),
                    hi=number(row.hi),
                    need=number(row.needed, 1),
                    least=number(row.needed_at_least, 1),
                )
            )
        out.append(dict(topic=topic, n=by_day.size().tolist(), m=curves))
    return out


def ai_test(scores, answers):
    out = []
    for kind in ("noise", "signal"):
        for i in range(20):
            topic = TOPICS[i % len(TOPICS)]
            v, day = curve(scores, topic, kind, np.random.default_rng([i, kind == "signal"]))
            said = answers[(answers.kind == kind) & (answers.trial == i)].set_index("condition")
            assert abs(anova(v, day)["rel"] - said.reliability.iloc[0]) < 6e-4  # the same curve that the model saw
            out.append(
                dict(
                    real=int(kind == "signal"),
                    topic=topic,
                    per=round(len(v) / 28),
                    rel=float(said.reliability.iloc[0]),
                    up=int(v[day >= 14].mean() > v[day < 14].mean()),
                    y=[number(v[day == k].mean(), 3) for k in range(28)],
                    ai=[
                        [int(said.loc[c, "answer"] == "yes"), said.loc[c, "report"]]
                        for c in ("plain", "careful", "agent")
                    ],
                )
            )
    return out


def examples(scores):
    ptsd = scores[scores.topic == "ptsd"].sort_values("date", kind="stable")
    holiday = scores[scores.topic == "anxiety"].groupby("date").holiday.agg(["size", "sum"])
    return dict(
        ptsd=dict(
            day=(ptsd.date - scores.date.min()).dt.days.tolist(),
            score=[number(x) for x in ptsd.sent_neg],
        ),
        holiday=dict(n=holiday["size"].tolist(), hits=holiday["sum"].astype(int).tolist()),
    )


def main(results, page):
    scores = pd.read_parquet(f"{results}/bluesky_scores.parquet")
    table = pd.read_csv(f"{results}/reliability_bluesky_2026.csv").set_index(["measure", "topic"])
    answers = pd.read_csv([f for f in glob.glob(f"{results}/agent_runs_*.csv") if "positivity" not in f][0])
    data = dict(
        start=str(scores.date.min().date()),
        real=real_curves(scores, table),
        tests=ai_test(scores, answers),
        ex=examples(scores),
    )
    block = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    html = open(page, encoding="utf8").read()
    html, n = re.subn(
        r'(<script id="data" type="application/json">).*?(</script>)',
        lambda m: m[1] + block + m[2],
        html,
        flags=re.S,
    )
    assert n == 1, "The page has no data block"
    open(page, "w", encoding="utf8").write(html)
    print(f"{page}: {len(data['real']) * len(MEASURES)} real curves, {len(data['tests'])} test curves")


if __name__ == "__main__":
    main(*sys.argv[1:3])
