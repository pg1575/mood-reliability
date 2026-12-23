"""Collect public Bluesky posts for this study with your own free account. No approval, API key or fee is needed.

Before you start
  1. Create a free account at https://bsky.app
  2. In Bluesky open Settings > Privacy and security > App passwords and add one. Never use your main password here.
  3. pip install requests pandas pyarrow

Try one day first, then the full period:
  python collect_with_login.py --start 2026-12-20 --end 2026-12-20
  python collect_with_login.py --start 2026-09-01 --end 2026-12-21

The script asks for your handle (like name.bsky.social) and the app password. It saves one file per day in raw_posts/, so you can
stop and restart at any time, then joins them into raw.parquet. Author names are replaced by codes at once and never saved.
After analysis, delete raw_posts/ and raw.parquet, and keep only the scores."""

import argparse, getpass, hashlib, os, secrets, sys, time
import pandas as pd, requests

# Edit these lists to change what is collected. Broad words give hundreds of posts a day but include news and jokes.
# The exact phrases from the first study ("my depression", ...) can be picked out of the results afterwards.
TOPICS = {
    "depression": ["depression", "depressed"],
    "anxiety": ["anxiety", "anxious"],
    "loneliness": ["lonely", "loneliness"],
    "therapy": ["therapy", "therapist"],
    "burnout": ["burnout", "burned out"],
    "adhd": ["adhd"],
    "panic attack": ["panic attack", "panic attacks"],
}


class Bluesky:
    def __init__(self, handle, password, base="https://bsky.social"):
        r = requests.post(
            f"{base}/xrpc/com.atproto.server.createSession",
            json={"identifier": handle, "password": password},
            timeout=40,
        )
        if r.status_code == 401:
            sys.exit("Bluesky did not accept that handle and app password. Check both and try again.")
        r.raise_for_status()
        s = r.json()
        self.access, self.refresh = s["accessJwt"], s["refreshJwt"]
        self.host = next(
            (
                x["serviceEndpoint"]
                for x in (s.get("didDoc") or {}).get("service", [])
                if x.get("id", "").endswith("#atproto_pds")
            ),
            base,
        )

    def _renew(self):
        r = requests.post(
            f"{self.host}/xrpc/com.atproto.server.refreshSession",
            headers={"Authorization": f"Bearer {self.refresh}"},
            timeout=40,
        )
        r.raise_for_status()
        s = r.json()
        self.access, self.refresh = s["accessJwt"], s["refreshJwt"]

    def get(self, params, tries=6):
        for k in range(tries):
            r = requests.get(
                f"{self.host}/xrpc/app.bsky.feed.searchPosts",
                params=params,
                headers={"Authorization": f"Bearer {self.access}"},
                timeout=60,
            )
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                wait = max(5, int(r.headers.get("ratelimit-reset", time.time() + 60)) - time.time())
                print(f"  rate limit reached, waiting {wait:.0f} s", flush=True)
                time.sleep(min(wait, 900))
                continue
            if r.status_code in (400, 401) and "ExpiredToken" in r.text:
                self._renew()
                continue
            if r.status_code >= 500:
                time.sleep(5 * (k + 1))
                continue
            sys.exit(f"Bluesky refused the request ({r.status_code}): {r.text[:200]}")
        sys.exit("Bluesky kept failing. Run the same command again later; finished days are kept.")

    def day(self, phrase, d, lang="en", max_pages=50):
        p = {
            "q": f'"{phrase}"',
            "limit": 100,
            "sort": "latest",
            "lang": lang,
            "since": f"{d:%Y-%m-%d}T00:00:00Z",
            "until": f"{d + pd.Timedelta(days=1):%Y-%m-%d}T00:00:00Z",
        }
        for _ in range(max_pages):
            j = self.get(p)
            yield from j.get("posts", [])
            if not j.get("cursor") or not j.get("posts"):
                return
            p["cursor"] = j["cursor"]
            time.sleep(0.2)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--start", required=True)
    a.add_argument("--end", required=True)
    a.add_argument("--folder", default="raw_posts")
    a.add_argument("--out", default="raw.parquet")
    o = a.parse_args()
    os.makedirs(o.folder, exist_ok=True)
    sf = f"{o.folder}/salt.txt"
    if not os.path.exists(sf):
        open(sf, "w").write(secrets.token_hex(16))
    salt = open(sf).read()
    code = lambda x: hashlib.sha256((salt + x).encode()).hexdigest()[:16]
    b = Bluesky(
        os.environ.get("BSKY_HANDLE") or input("Bluesky handle: ").strip().lstrip("@"),
        os.environ.get("BSKY_APP_PASSWORD") or getpass.getpass("App password (hidden while you type): ").strip(),
        os.environ.get("BSKY_BASE", "https://bsky.social"),
    )
    for d in pd.date_range(o.start, o.end):
        f = f"{o.folder}/{d:%Y-%m-%d}.parquet"
        if os.path.exists(f):
            continue
        rows = []
        for t, phrases in TOPICS.items():
            seen = set()
            for q in phrases:
                for x in b.day(q, d):
                    if x["uri"] in seen:
                        continue
                    seen.add(x["uri"])
                    rows.append(
                        (t, d, code(x["author"]["did"]), x["record"].get("text", ""), x["record"].get("createdAt", ""))
                    )
        n = pd.DataFrame(rows, columns=["topic", "date", "author", "post", "time"])
        n.to_parquet(f + ".part")
        os.replace(f + ".part", f)
        print(d.date(), len(n), "posts", n.groupby("topic").size().to_dict(), flush=True)
    files = sorted(x for x in os.listdir(o.folder) if x.endswith(".parquet"))
    pd.concat([pd.read_parquet(f"{o.folder}/{x}") for x in files], ignore_index=True).to_parquet(o.out)
    print(f"Saved {o.out} from {len(files)} days. Next: python analyse_bluesky.py {o.out} models results")


if __name__ == "__main__":
    main()
