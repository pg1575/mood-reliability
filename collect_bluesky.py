"""Collect up to 100 public English Bluesky posts per topic and day through the official search API (first page only, no login).
Author IDs are turned into salted one-way codes at once (used only to keep one post per author) and are never saved in readable form.
Usage: python collect_bluesky.py <out.parquet> <first_day> <last_day>"""

import sys, json, time, hashlib, secrets, subprocess, urllib.parse as up
import pandas as pd

API = "https://api.bsky.app/xrpc/app.bsky.feed.searchPosts?"
TOPICS = {
    "depression": '"my depression"',
    "anxiety": '"my anxiety"',
    "mental health": '"my mental health"',
    "panic attack": '"panic attack"',
    "adhd": '"my adhd"',
    "autism": '"my autism"',
    "ptsd": '"my ptsd"',
    "ocd": '"my ocd"',
}


def fetch(q, d):
    p = up.urlencode(
        {
            "q": q,
            "limit": 100,
            "sort": "latest",
            "lang": "en",
            "since": f"{d:%Y-%m-%d}T00:00:00Z",
            "until": f"{d+pd.Timedelta(days=1):%Y-%m-%d}T00:00:00Z",
        }
    )
    for k in range(3):
        r = subprocess.run(["curl", "-sS", "-m", "40", "-w", "\n%{http_code}", API + p], capture_output=True, text=True)
        b, _, c = r.stdout.rpartition("\n")
        if c == "200":
            return json.loads(b)["posts"], c
        time.sleep(20 * (k + 1))
    return None, c


def main(out, a, b):
    salt = secrets.token_hex(16)
    rows = []
    miss = []
    days = pd.date_range(a, b)
    for n, d in enumerate(days):
        for t, q in TOPICS.items():
            P, c = fetch(q, d)
            if P is None:
                miss.append((t, str(d.date()), c))
                continue
            rows += [
                (
                    t,
                    d,
                    hashlib.sha256((salt + x["author"]["did"]).encode()).hexdigest()[:16],
                    x["record"].get("text", ""),
                    x["record"].get("createdAt", ""),
                )
                for x in P
            ]
            time.sleep(0.25)
        if n % 14 == 0:
            print(d.date(), len(rows), "posts; missed", len(miss), flush=True)
    pd.DataFrame(rows, columns=["topic", "date", "author", "post", "time"]).to_parquet(out)
    print("finished", len(rows), "posts; missed requests:", miss[:10], len(miss))


if __name__ == "__main__":
    main(*sys.argv[1:4])
