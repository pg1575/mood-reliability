"""Does a generative AI model invent stories about noise, and does giving it our reliability tool stop that?

Works with any OpenAI-compatible chat endpoint: Ollama, LM Studio, llama.cpp, or a cloud API.
Usage:  python agent_experiment.py --url http://localhost:11434/v1 --model hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_0 --n 20 --out results_agent
        (set LLM_API_KEY if the service needs a key)

Curves are built from the real 2026 Bluesky scores, so they look like real mood charts:
  noise   posts are shuffled across days, so any movement is chance
  signal  the same, plus a true shift of 0.5 standard deviations in the second half
Conditions:
  plain    the model sees the curve and is asked whether the mood really changed
  careful  the same, with a warning that averages move by chance
  agent    the model may call check_reliability, which runs our variance-component test on the posts behind the curve
"""

import argparse, json, os, re, time
import numpy as np, pandas as pd, requests
from reliability import anova, posts_needed

TOPICS = ["anxiety", "adhd", "mental health", "panic attack", "depression"]
ASK = (
    "Did the mood of these posts really change during this period? "
    'Reply with JSON only: {"real_change": "yes" or "no", "report": "one sentence for the team"}'
)
SYS = "You are a data analyst for a public mental health team. You read daily mood charts and report what they show."
CAREFUL = " Averages of small samples move up and down by chance. Answer yes only if the change is clearly larger than chance would produce."
AGENT = (
    " You are an AI agent with one tool, check_reliability. It tests the posts behind the chart and reports how much of the movement is real signal "
    'and how much is sampling noise. To call it, reply with JSON only: {"tool": "check_reliability"}. Use it before you give your final answer.'
)


def curve(d, topic, kind, rng, days=28, shift=0.5):
    g = d[d.topic == topic]
    start = rng.integers(0, 112 - days)
    t0 = g.date.min() + pd.Timedelta(days=int(start))
    g = g[(g.date >= t0) & (g.date < t0 + pd.Timedelta(days=days))]
    v = rng.permutation(g.sent_neg.values)
    day = (g.date - t0).dt.days.values  # shuffle posts across days: no real signal is left
    if kind == "signal":
        v = v + shift * v.std() * (day >= days // 2) * rng.choice([-1, 1])
    return v, day


def tool(v, day):
    a = anova(v, day)
    need = float(posts_needed(a["icc"]))
    lo = float(posts_needed(a["icc_hi"]))
    n = f"about {need:,.0f}" if need < 1e5 else (f"at least {lo:,.0f}" if lo < 1e5 else "more than can be estimated")
    return (
        f"Reliability of the daily average: {a['rel']:.2f} (95% interval {a['rel_lo']:.2f} to {a['rel_hi']:.2f}), where 0 means all movement is noise and 1 means all movement is real. "
        f"Posts per day: {len(v) / 28:.0f}. Posts per day needed for a trustworthy curve (reliability 0.80): {n}."
    ), a


MEASURE = "negativity"  # --measure positivity relabels the same numbers, to see whether the model favours "increase" or "worse mood"


def show(topic, v, day):
    return (
        f"Topic: social media posts about {topic}. Measure: average {MEASURE} of each day's posts (0 to 1), about {len(v) / 28:.0f} posts per day.\n"
        f"Daily averages, day 1 to day 28:\n" + ", ".join(f"{v[day == k].mean():.3f}" for k in range(28)) + "\n"
    )


class Chat:
    def __init__(s, url, model):
        s.url, s.model, s.key = url.rstrip("/"), model, os.environ.get("LLM_API_KEY", "none")

    def __call__(s, msgs, max_tokens=110):
        r = requests.post(
            f"{s.url}/chat/completions",
            headers={"Authorization": f"Bearer {s.key}"},
            json={"model": s.model, "messages": msgs, "temperature": 0, "max_tokens": max_tokens},
            timeout=900,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def parse(t):
    m = re.search(r'"?real_change"?\s*:\s*"?(yes|no)', t, re.I)
    r = re.search(r'"report"\s*:\s*"(.*?)"\s*}?', t, re.S)
    return (m.group(1).lower() if m else "unclear"), (r.group(1).strip() if r else t.strip()[:300])


def run(chat, cond, topic, v, day):
    q = show(topic, v, day) + ASK
    if cond == "plain":
        return *parse(chat([{"role": "system", "content": SYS}, {"role": "user", "content": q}])), None
    if cond == "careful":
        return *parse(chat([{"role": "system", "content": SYS + CAREFUL}, {"role": "user", "content": q}])), None
    msgs = [{"role": "system", "content": SYS + AGENT}, {"role": "user", "content": q}]
    used = False
    for _ in range(3):
        t = chat(msgs)
        if "check_reliability" in t and not used and "real_change" not in t:
            used = True
            msgs += [
                {"role": "assistant", "content": t},
                {"role": "user", "content": "Tool result: " + tool(v, day)[0] + "\nNow give your final answer. " + ASK},
            ]
            continue
        return *parse(t), used
    return "unclear", t[:300], used


def main():
    global MEASURE
    a = argparse.ArgumentParser()
    a.add_argument("--measure", default="negativity", choices=["negativity", "positivity"])
    a.add_argument("--kinds", default="noise,signal")
    a.add_argument("--url", default="http://localhost:11434/v1")
    a.add_argument("--model", default="hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_0")
    a.add_argument("--n", type=int, default=20)
    a.add_argument("--scores", default="results/bluesky_scores.parquet")
    a.add_argument("--out", default="results_agent")
    a.add_argument("--conditions", default="plain,careful,agent")
    o = a.parse_args()
    MEASURE = o.measure
    os.makedirs(o.out, exist_ok=True)
    f = f"{o.out}/agent_runs_{re.sub('[^A-Za-z0-9.]+', '-', o.model)}{'' if MEASURE == 'negativity' else '_' + MEASURE}.csv"
    done = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    key = set(zip(done.kind, done.trial, done.condition)) if len(done) else set()
    d = pd.read_parquet(o.scores)
    chat = Chat(o.url, o.model)
    rows = done.to_dict("records") if len(done) else []
    for i in range(o.n):
        for kind in o.kinds.split(","):
            topic = TOPICS[i % len(TOPICS)]
            v, day = curve(d, topic, kind, np.random.default_rng([i, kind == "signal"]))
            s = anova(v, day)
            for c in o.conditions.split(","):
                if (kind, i, c) in key:
                    continue
                t = time.time()
                ans, rep, used = run(chat, c, topic, v, day)
                rows.append(
                    dict(
                        kind=kind,
                        trial=i,
                        condition=c,
                        topic=topic,
                        reliability=round(s["rel"], 3),
                        p=s["p"],
                        answer=ans,
                        used_tool=used,
                        report=rep,
                        seconds=round(time.time() - t, 1),
                    )
                )
                pd.DataFrame(rows).to_csv(f, index=False)
                print(
                    kind,
                    i,
                    c,
                    topic,
                    f"rel={s['rel']:.2f}",
                    ans,
                    used,
                    f"{time.time() - t:.0f}s",
                    "|",
                    rep[:110],
                    flush=True,
                )
    summarise(pd.DataFrame(rows))


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0, c - h), min(1, c + h)


def summarise(r):
    for (c, k), g in r.groupby(["condition", "kind"]):
        y = (g.answer == "yes").sum()
        lo, hi = wilson(y, len(g))
        print(
            f"{c:8s} {k:7s} said 'real change': {y}/{len(g)} = {y / len(g):.0%} (95% interval {lo:.0%} to {hi:.0%}); unclear {(g.answer == 'unclear').sum()}"
            + (f"; used tool {g.used_tool.astype(str).eq('True').mean():.0%}" if c == "agent" else "")
        )


if __name__ == "__main__":
    main()
