<h1 align="center">How Many Posts Make a Mood?</h1>

<p align="center"><b>A reliability-aware agentic AI framework for daily mental health sentiment</b></p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-5a4fcf">
  <img alt="41,104 posts" src="https://img.shields.io/badge/posts-41%2C104-0a9e8f">
  <img alt="September to December 2026" src="https://img.shields.io/badge/period-Sep%E2%80%93Dec%202026-ee4266">
  <img alt="Manuscript in preparation" src="https://img.shields.io/badge/status-manuscript%20in%20preparation-f2a600">
</p>

Daily mood charts average the sentiment of social media posts. With few posts a day, the line moves by chance.
This project measures how much of that movement is real, shows that a generative AI model invents stories about the rest,
and builds an AI agent that checks the data before it speaks.

<p align="center"><img src="docs/page.png" width="900" alt="The web page with 15 posts a day, where the curve and the letters shake, and with 1,905 posts a day, where both are calm"></p>

<p align="center"><img src="figures/Fig7.png" width="760" alt="Right and wrong answers of the AI model on its own, warned about chance, and as an agent with the reliability tool"></p>

## What we found

| Question | Answer |
| --- | --- |
| Are daily mood curves reliable? | **No.** Across 32 series the median reliability was 0.00, and none reached 0.50 |
| How many posts would they need? | **3 to 20 times more** than we had: at least 390 a day for depression and anxiety, 1,300 for ADHD |
| Does generative AI invent stories about noise? | **Yes.** It reported a change in 18 of 20 noise curves, almost always an increase |
| Does a careful prompt fix this? | **No.** The false stories stopped, but it then missed all 9 real decreases |
| Does our agent fix this? | **Mostly.** No false stories, and 18 of 20 real changes found |
| Should the AI make the decision? | **No.** A fixed rule in code got all 40 curves right. Let code decide and let AI explain |

<p align="center"><img src="figures/Fig6.png" width="720" alt="Posts per day needed for a reliable daily curve, in general and for eight topics"></p>

## The web page

Open [`docs/index.html`](docs/index.html) in any browser. It is one file and needs no server and no installation.

- **Add posts** with a slider and watch the noise settle, or draw other posts from the same days and see whether the curve survives.
- **Browse the 40 real curves** with their reliability and the posts that each one would need.
- **Guess which charts are noise** and compare your answers with the AI model's, chart by chart.
- **Check your own CSV file.** It never leaves your computer.

The page uses the same formulas as `reliability.py`. After a new analysis, `python web_page.py results docs/index.html` refreshes its numbers.
To put the page online once the repository is public, go to Settings > Pages and deploy from the branch `main`, folder `/docs`.

## How the agent works

<p align="center"><img src="figures/Fig2.png" width="680" alt="The agent calls a reliability tool, then explains the change or holds back"></p>

1. You give the agent a mood curve and ask whether the mood changed.
2. The agent calls the reliability tool.
3. The tool splits the movement into signal and noise, in ordinary code.
4. The agent explains the change if the curve is reliable. If not, it says the movement looks like noise.

## Check your own data

Use the web page, or the command line. One row per post, with a date and a numeric score:

```bash
pip install -r requirements.txt
python check_series.py posts.csv --date date --score sentiment
python check_series.py posts.csv --date date --score sentiment --freq W     # weekly instead of daily
```

```text
600 posts over 30 days, about 20 per day
Reliability of the day average: 0.90 (95% interval 0.83 to 0.94)
Posts per day needed for reliability 0.8: about 9 (at least 5)
```

## Reproduce the paper

Everything below runs from the saved scores in `results/`, so no data collection is needed. Random seeds are fixed.

| Command | What it gives |
| --- | --- |
| `python analyse.py results` | Reliability, posts needed, weekly averages and the spillover check (Sects. 5.2 and 5.3) |
| `python simulate.py results` | Test of the method on series with a known answer (Fig. 3) |
| `python gate_check.py results` | The fixed rule on 40 and on 3,000 curves (Sect. 5.4) |
| `python agent_analysis.py results` | Table 2, the McNemar tests and the direction analysis |
| `python figures.py results` | All seven figures, in `figures/` |

## Run the AI test yourself

It works with any service that follows the OpenAI chat format. With [Ollama](https://ollama.com) on your own computer:

```bash
ollama pull hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_0      # the same model file as in the paper
python agent_experiment.py --model hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_0 --n 20 --out my_run
python agent_experiment.py --model hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_0 --n 20 --out my_run --measure positivity
```

For a cloud model, change `--url` and `--model` and set `LLM_API_KEY`. Pick a model that answers directly, because long "thinking" output is cut off.

## Collect new data

You need a free Bluesky account and an app password (Settings > Privacy and security > App passwords). Get ethics clearance first.

```bash
python collect_with_login.py --start 2026-12-20 --end 2026-12-20    # try one day first
python collect_with_login.py --start 2026-09-01 --end 2026-12-21    # safe to stop and restart
python emotion_model.py models results                              # download the small language model and GoEmotions
python analyse.py results_full raw.parquet models                   # score, analyse, keep only the scores
```

Then delete `raw_posts/` and `raw.parquet`. The script never stores readable author names.
`collect_bluesky.py` is the smaller sampler, without a login, that gave the data in this study.

## Files

| File | Purpose |
| --- | --- |
| `reliability.py` | The core method: reliability, 95% intervals and posts needed |
| `check_series.py` | Reliability check for any dataset |
| `analyse.py`, `stats_tools.py` | Main analysis |
| `simulate.py`, `gate_check.py` | Checks on series with a known answer |
| `agent_experiment.py`, `agent_analysis.py` | The generative and agentic AI test |
| `embed.py`, `emotion_model.py` | Transformer mood scores |
| `figures.py` | Figures |
| `docs/index.html`, `web_page.py` | The web page, and the script that refreshes its numbers |
| `collect_bluesky.py`, `collect_with_login.py` | Data collection |
| `results/` | Post-level scores, result tables and every answer of the AI model |
| `docs/literature_search_log.csv` | Database searches for related work, with hit counts |

The `positivity` file in `results/` holds the two cases reported in the paper, plus four extra answers from a run that was stopped early.

## Data and privacy

`results/bluesky_scores.parquet` has one row per post with its topic, date and scores. It holds no text, usernames or IDs.
Posts show what people wrote. They are not a diagnosis.

## Limits

One platform, English posts, at most 100 posts per topic and day, one small AI model and 40 test curves. Larger models may behave differently.

## Authors

Prakarsh Goel, Geetesh Dalal and Dipika Jain. Manuscript in preparation. Claude (Anthropic) was used to help write the code.

The page is set in [Archivo](https://github.com/Omnibus-Type/Archivo) (SIL Open Font License 1.1).
