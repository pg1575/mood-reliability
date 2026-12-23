"""The figures of the paper: vector PDF and 600 dpi PNG at the journal's column width (129 mm).
One colour code throughout: coral = noise or wrong, teal = real signal or right, indigo = the AI agent.
Usage: python figures.py results [figure numbers]      writes figures/Fig1.pdf, figures/Fig1.png and so on"""

import sys, os, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.colors import LinearSegmentedColormap as LSC, to_rgba, to_rgb
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path
from scipy.stats import gaussian_kde
from agent_analysis import answers
from agent_experiment import TOPICS, curve
from simulate import main as run_simulation

NOISE, SIGNAL, AGENT, GOLD, INK, INK2, SOFT, GRID = (
    "#ee4266",
    "#0a9e8f",
    "#5a4fcf",
    "#f2a600",
    "#14172b",
    "#5c6076",
    "#f5f5fa",
    "#e4e5ee",
)
MM = 1 / 25.4
W = 129
RAMP = LSC.from_list("ramp", [NOISE, "#f29b6b", "#f3cf7a", "#6cc3a6", SIGNAL])
DIV = LSC.from_list("div", ["#2f2a8f", AGENT, "#a9a3ea", "#ffffff", "#f9b1c0", NOISE, "#a3143b"])
plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.edgecolor": "#b9bccb",
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "figure.facecolor": "white",
        "axes.axisbelow": True,
    }
)
NAMES = [
    ("mental health", "General mental health"),
    ("anxiety", "Anxiety"),
    ("panic attack", "Panic attack"),
    ("adhd", "ADHD"),
    ("depression", "Depression"),
    ("autism", "Autism"),
    ("ocd", "OCD"),
    ("ptsd", "PTSD"),
]


def fig(w, h):
    return plt.figure(figsize=(w * MM, h * MM))


def save(f, R, n):
    os.makedirs("figures", exist_ok=True)
    f.savefig(f"figures/{n}.pdf", dpi=600)
    f.savefig(f"figures/{n}.png", dpi=400)
    plt.close(f)


def letter(a, l, x=0, y=1.03):
    a.text(x, y, l, transform=a.transAxes, fontweight="bold", fontsize=9.5, va="bottom", ha="left")


def glow(a, x, y, c, y0, top=0.38):
    """Colour wash under a line that fades out towards the axis."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = np.zeros((256, 1, 4))
    g[..., :3] = to_rgb(c)
    g[..., 3] = np.linspace(0, top, 256)[:, None]
    im = a.imshow(g, extent=[x.min(), x.max(), y0, y.max()], origin="lower", aspect="auto", zorder=1.5)
    im.set_clip_path(PathPatch(Path(np.r_[[[x[0], y0]], np.c_[x, y], [[x[-1], y0]]]), transform=a.transData))


def card(a, x, y, w, h, fc, ec=None, lw=1, r=2.2, z=2):
    a.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc, lw=lw, zorder=z)
    )


def tint(c, k):
    return tuple(1 - k * (1 - v) for v in to_rgb(c))


def grad_line(a, x0, x1, y, c0, c1, lw, log=False, n=60, z=2):
    xs = np.geomspace(x0, x1, n + 1) if log else np.linspace(x0, x1, n + 1)
    C = LSC.from_list("g", [c0, c1])
    for i in range(n):
        a.plot(xs[i : i + 2], [y, y], color=C(i / (n - 1)), lw=lw, solid_capstyle="butt", zorder=z)


def fig1(R, trial=0):
    d = pd.read_parquet(f"{R}/bluesky_scores.parquet")
    f = fig(W, 88)
    G = f.add_gridspec(2, 2, left=0.098, right=0.992, bottom=0.098, top=0.925, wspace=0.07, hspace=0.33)
    rng = np.random.default_rng(5)
    x = np.arange(1, 29)
    top = [None, None]
    for j, (kind, c, t) in enumerate((("noise", NOISE, "Noise"), ("signal", SIGNAL, "Real change"))):
        v, day = curve(d, TOPICS[trial % 5], kind, np.random.default_rng([trial, kind == "signal"]))
        m = np.array([v[day == k].mean() for k in range(28)])
        a = f.add_subplot(G[0, j])
        b = f.add_subplot(G[1, j])
        glow(a, x, m, c, 0.1)
        a.plot(x, m, color=c, lw=1.7, zorder=3, solid_joinstyle="round")
        a.scatter(x, m, s=13, color=c, ec="white", lw=0.7, zorder=4)
        a.set_ylim(0.1, 0.272)
        b.scatter(
            day + 1 + rng.uniform(-0.33, 0.33, len(v)), v, s=2.6, color=c, alpha=0.33, lw=0, zorder=2, rasterized=True
        )
        b.plot(x, m, color="white", lw=3.6, zorder=3)
        b.plot(x, m, color=INK, lw=1.4, zorder=4)
        b.set_ylim(-0.02, 0.9)
        for q, l, s in ((a, "ab"[j], t), (b, "cd"[j], "The posts behind it")):
            q.set_xlim(0.2, 28.8)
            q.set_xticks([1, 7, 14, 21, 28])
            q.grid(axis="y", color=GRID, lw=0.6)
            letter(q, l)
            q.text(
                0.06,
                1.035,
                s,
                transform=q.transAxes,
                color=c if q is a else INK2,
                fontweight="bold" if q is a else "normal",
                fontsize=8.5 if q is a else 8,
                va="bottom",
            )
            if j:
                q.set_yticklabels([])
            if kind == "signal":
                q.axvline(14.5, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=5)
        b.set_xlabel("Day", labelpad=1.5)
        if not j:
            a.set_ylabel("Daily average")
            b.set_ylabel("Score of each post")
            b.annotate(
                "daily average",
                (20, m[19]),
                (21.5, 0.79),
                fontsize=7.8,
                fontweight="bold",
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkB=2),
            )
    save(f, R, "Fig1")


def fig2(R):
    f = fig(W, 71)
    a = f.add_axes([0, 0, 1, 1])
    a.set_xlim(0, 129)
    a.set_ylim(0, 71)
    a.axis("off")
    rng = np.random.default_rng(11)

    def arrow(p, q, c=INK2, dash=False, rad=0):
        a.annotate(
            "",
            q,
            p,
            arrowprops=dict(
                arrowstyle="-|>",
                color=c,
                lw=1.1,
                ls=(0, (3, 2.2)) if dash else "-",
                shrinkA=0,
                shrinkB=0,
                mutation_scale=8,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=5,
        )

    # 1 curve
    card(a, 2, 40, 35, 28, SOFT, "#cfd1de", 0.8)
    a.text(19.5, 63.3, "Mood curve", ha="center", va="center", fontweight="bold", fontsize=8.5)
    x = np.linspace(6, 33, 24)
    y = 53.8 + 3.1 * np.convolve(rng.normal(size=26), [0.5, 0.35, 0.15], "valid")
    a.plot(x, y, color=NOISE, lw=1.4, zorder=4, solid_joinstyle="round")
    a.scatter(x[-1], y[-1], s=12, color=NOISE, ec="white", lw=0.6, zorder=5)
    a.text(
        19.5, 44.3, "Did the mood\nreally change?", ha="center", va="center", color=INK2, fontsize=7.5, linespacing=1.2
    )
    # 2 agent
    card(a, 47, 40, 35, 28, AGENT)
    a.text(64.5, 63.3, "AI agent", ha="center", va="center", fontweight="bold", fontsize=8.5, color="white", zorder=6)
    N = [(56, 57.2), (56, 52.8), (64.5, 58.6), (64.5, 55), (64.5, 51.4), (73, 55)]
    for i in (0, 1):
        for k in (2, 3, 4):
            a.plot(*zip(N[i], N[k]), color="white", alpha=0.45, lw=0.7, zorder=5)
    for k in (2, 3, 4):
        a.plot(*zip(N[k], N[5]), color="white", alpha=0.45, lw=0.7, zorder=5)
    a.scatter(*zip(*N), s=17, color="white", zorder=6)
    a.text(
        64.5,
        44.3,
        "a language model\nthat can call a tool",
        ha="center",
        va="center",
        fontsize=7.5,
        color="white",
        zorder=6,
        linespacing=1.2,
    )
    # 3 tool
    card(a, 92, 40, 35, 28, "white", AGENT, 1.4)
    a.text(
        109.5,
        63.3,
        "Reliability tool",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=8.5,
        color=AGENT,
        zorder=6,
    )
    card(a, 96, 53.2, 9, 4.6, SIGNAL, r=1, z=4)
    card(a, 105.6, 53.2, 17.4, 4.6, NOISE, r=1, z=4)
    a.text(100.5, 55.4, "signal", ha="center", va="center", fontsize=6.8, color="white", zorder=6, fontweight="bold")
    a.text(114.3, 55.4, "noise", ha="center", va="center", fontsize=6.8, color="white", zorder=6, fontweight="bold")
    a.text(
        109.5,
        45.6,
        "splits the movement\ninto signal and noise,\nin ordinary code",
        ha="center",
        va="center",
        color=INK2,
        fontsize=7.3,
        linespacing=1.17,
    )
    arrow((37, 54), (46.6, 54))
    arrow((82, 57), (91.6, 57), AGENT)
    arrow((92, 51), (82.4, 51), AGENT)
    a.text(87, 58.2, "calls", ha="center", va="bottom", fontsize=7.3, color=AGENT)
    a.text(87, 49.6, "result", ha="center", va="top", fontsize=7.3, color=AGENT)
    # decision
    card(a, 50.5, 13.5, 28, 11, INK, r=5.5)
    a.text(64.5, 19, "Reliable?", ha="center", va="center", color="white", fontweight="bold", fontsize=9, zorder=6)
    arrow((64.5, 40), (64.5, 24.9))
    # outcomes
    card(a, 2, 5, 35, 28, tint(SIGNAL, 0.13), SIGNAL, 1.2)
    a.text(
        19.5,
        28.4,
        "Explain the change",
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=8.5,
        color="#066a60",
        zorder=6,
    )
    xs = np.linspace(6, 33, 24)
    ys = 18.6 + np.where(xs < 19.5, -2, 2.4) + 0.55 * rng.normal(size=24)
    a.plot(xs, ys, color=SIGNAL, lw=1.4, zorder=4)
    a.scatter(xs[-1], ys[-1], s=12, color=SIGNAL, ec="white", lw=0.6, zorder=5)
    a.text(
        19.5,
        9.4,
        "and state how reliable\nthe curve is",
        ha="center",
        va="center",
        color=INK2,
        fontsize=7.5,
        linespacing=1.2,
    )
    card(a, 92, 5, 35, 28, tint(NOISE, 0.11), NOISE, 1.2)
    a.text(
        109.5, 28.4, "Hold back", ha="center", va="center", fontweight="bold", fontsize=8.5, color="#a3143b", zorder=6
    )
    xs = np.linspace(96, 123, 24)
    a.plot(xs, 19 + 1.7 * rng.normal(size=24), color=NOISE, lw=1.2, alpha=0.85, zorder=4)
    a.text(
        109.5,
        9.4,
        "report noise and the\nposts needed per day",
        ha="center",
        va="center",
        color=INK2,
        fontsize=7.5,
        linespacing=1.2,
    )
    arrow((50.5, 19), (37.4, 19), SIGNAL)
    arrow((78.5, 19), (91.6, 19), NOISE)
    a.text(44, 20.3, "yes", ha="center", va="bottom", fontsize=8, color="#066a60", fontweight="bold")
    a.text(85, 20.3, "no", ha="center", va="bottom", fontsize=8, color="#a3143b", fontweight="bold")
    arrow((109.5, 33), (109.5, 39.6), INK2, True)
    a.text(107.6, 36.5, "collect more posts and check again", ha="right", va="center", fontsize=7.3, color=INK2)
    save(f, R, "Fig2")


def fig3(R):
    p = f"{R}/simulation_estimates_bluesky.parquet"
    if not os.path.exists(p):
        run_simulation(R)
    e = pd.read_parquet(p)
    s = pd.read_csv(f"{R}/simulation_check_bluesky.csv")
    f = fig(W, 66)
    a = f.add_axes([0.125, 0.155, 0.56, 0.72])
    T = [0, 0.2, 0.5, 0.8]
    g = np.linspace(-0.72, 1, 600)
    for i, t in reversed(list(enumerate(T))):
        k = gaussian_kde(e[e.true == t].estimate.values, 0.18)(g)
        k = k / k.max() * (1.28 if i < 3 else 1.2)
        c = RAMP(t / 0.8)
        a.fill_between(g, i, i + k, color=c, alpha=0.82, lw=0, zorder=10 - i)
        a.plot(g, i + k, color="white", lw=1.3, zorder=10 - i + 0.1)
        a.plot([t, t], [i, i + 1.02], color=INK, lw=1.3, zorder=10 - i + 0.2, solid_capstyle="round")
        a.plot([-0.72, 1], [i, i], color="#c8cad8", lw=0.6, zorder=10 - i + 0.15)
    a.set_yticks(np.arange(4) + 0.22, [f"{t:.2f}" for t in T], color=INK, fontweight="bold", fontsize=8.5)
    a.spines["left"].set_visible(False)
    a.set_xlim(-0.72, 1)
    a.set_ylim(0, 4.3)
    a.set_xticks([-0.5, 0, 0.5, 1], ["\u22120.5", "0", "0.5", "1"])
    a.set_xlabel("Estimated reliability", labelpad=2)
    f.text(0.012, 0.5, "True reliability", rotation=90, va="center", ha="left")
    f.text(
        0.765,
        0.935,
        "95% interval\nholds the truth",
        ha="center",
        va="center",
        fontsize=7.8,
        color=INK2,
        linespacing=1.15,
    )
    f.text(0.92, 0.935, "Test finds\na signal", ha="center", va="center", fontsize=7.8, color=INK2, linespacing=1.15)
    pr = lambda lo, hi: (
        f"{100 * lo + 1e-9:.0f}%"
        if round(100 * lo + 1e-9) == round(100 * hi + 1e-9)
        else f"{100 * lo + 1e-9:.0f}\u2013{100 * hi + 1e-9:.0f}%"
    )
    for i, t in enumerate(T):
        z = s[s.true_reliability == t]
        y = 0.155 + 0.72 * (i + 0.3) / 4.3
        f.text(
            0.765,
            y,
            pr(z.CI_coverage.min(), z.CI_coverage.max()),
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
        f.text(
            0.92,
            y,
            pr(z["share_p<.05"].min(), z["share_p<.05"].max()),
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#a3143b" if t == 0 else INK,
        )
    save(f, R, "Fig3")


def fig4(R):
    d = pd.read_parquet(f"{R}/bluesky_scores.parquet")
    d["date"] = pd.to_datetime(d.date)
    f = fig(W, 97)
    K = [k for k, _ in NAMES]
    TEAL = LSC.from_list("t", ["#ffffff", "#c9ece6", "#5fc2b4", SIGNAL, "#04463f"])
    ax = []
    L = 0.243
    for c, y0, t, l in (
        ("sent_neg", 0.565, "Mood: average negative score (VADER)", "a"),
        ("holiday", 0.135, "Control: share of posts with holiday words", "b"),
    ):
        P = d.pivot_table(index="topic", columns="date", values=c, aggfunc="mean").loc[K]
        V = P.values
        Z = (V - V.mean(axis=1, keepdims=True)) / V.std(axis=1, keepdims=True) if c == "sent_neg" else V
        a = f.add_axes([L, y0, 0.745, 0.365])
        ax.append(a)
        D = md.date2num(P.columns)
        a.pcolormesh(
            np.r_[D, D[-1] + 1],
            np.arange(9),
            Z[::-1],
            cmap=DIV if c == "sent_neg" else TEAL,
            vmin=-3.2 if c == "sent_neg" else 0,
            vmax=3.2 if c == "sent_neg" else 0.2,
            linewidth=0,
            rasterized=True,
        )
        for k in range(0, 9):
            a.axhline(k, color="white" if 0 < k < 8 else GRID, lw=1.6 if 0 < k < 8 else 0.6)
        if c == "holiday":
            [a.axhline(k, color=GRID, lw=0.5) for k in range(1, 8)]
        a.set_yticks(np.arange(8) + 0.5, [n for _, n in NAMES][::-1], color=INK)
        a.xaxis_date()
        a.set_xticks(
            [md.date2num(pd.Timestamp(2026, m, 1)) for m in (9, 10, 11, 12)],
            ["1 Sep", "1 Oct", "1 Nov", "1 Dec"] if l == "b" else [],
        )
        a.spines[["left", "bottom"]].set_visible(False)
        a.set_xlim(D[0], D[-1] + 1)
        f.text(L, y0 + 0.377, t, fontsize=8.5, fontweight="bold", va="bottom")
        f.text(L - 0.03, y0 + 0.377, l, fontsize=9.5, fontweight="bold", va="bottom")
    n4, th = md.date2num(pd.Timestamp(2026, 11, 4)) + 0.5, md.date2num(pd.Timestamp(2026, 11, 26)) + 0.5
    a = ax[0]
    a.add_patch(Rectangle((n4 - 1.1, 4.93), 2.2, 1.14, fill=False, ec=INK, lw=1.2, zorder=6))
    a.annotate(
        "4 Nov: news, not mood",
        (n4 + 1.1, 6.07),
        (n4 + 5, 8.72),
        fontsize=7.5,
        ha="left",
        va="center",
        annotation_clip=False,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkA=1, shrinkB=0),
    )
    ax[1].annotate(
        "Thanksgiving",
        (th, 8),
        (th, 8.72),
        fontsize=7.5,
        ha="center",
        va="center",
        annotation_clip=False,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkA=1, shrinkB=0),
    )
    for x0, cm, lo, hi in ((L, DIV, "below", "above the topic\u2019s average"), (0.69, TEAL, "0%", "20%+")):
        c = f.add_axes([x0 + 0.055, 0.04, 0.13, 0.018])
        c.imshow(np.linspace(0, 1, 256)[None], cmap=cm, aspect="auto")
        c.set_yticks([])
        c.set_xticks([])
        [q.set(visible=True, color=GRID, lw=0.6) for q in c.spines.values()]
        f.text(x0 + 0.047, 0.049, lo, ha="right", va="center", fontsize=7.4, color=INK2)
        f.text(x0 + 0.193, 0.049, hi, ha="left", va="center", fontsize=7.4, color=INK2)
    f.text(L - 0.03, 0.049, "a", fontsize=8, fontweight="bold", va="center", ha="right")
    f.text(0.69, 0.049, "b", fontsize=8, fontweight="bold", va="center", ha="right")
    save(f, R, "Fig4")


def fig5(R):
    t = pd.read_csv(f"{R}/reliability_bluesky_2026.csv")
    K = [k for k, _ in NAMES]
    M = [
        ("VADER negative", "VADER\nnegative"),
        ("VADER compound", "VADER\ncompound"),
        ("Transformer negative", "Transformer\nnegative"),
        ("Transformer distress", "Transformer\ndistress"),
        ("Holiday words (control)", "Holiday\ncontrol"),
    ]
    f = fig(W, 74)
    y = np.arange(8)[::-1]
    for j, (m, lab) in enumerate(M):
        z = t[t.measure == m].set_index("topic").loc[K]
        a = f.add_axes([0.243 + j * 0.1515, 0.14, 0.137, 0.70])
        ctl = j == 4
        a.axvspan(0.8, 1.06, color=tint(SIGNAL, 0.22), lw=0, zorder=0)
        a.axvline(0, color="#b9bccb", lw=0.7, zorder=1)
        a.axvline(0.8, color=SIGNAL, lw=1, zorder=1)
        for q in y:
            a.axhline(q, color=GRID, lw=0.5, zorder=0)
        for q, r in zip(y, z.itertuples()):
            c = RAMP(np.clip(r.rel_day, 0, 0.8) / 0.8)
            a.plot([max(r.lo, -1), r.hi], [q, q], color=c, lw=2.6, alpha=0.38, solid_capstyle="round", zorder=2)
            a.scatter(r.rel_day, q, s=26, color=c, ec="white", lw=0.8, zorder=3)
        a.set_xlim(-1.04, 1.06)
        a.set_ylim(-0.6, 7.6)
        a.set_xticks([-1, 0, 0.8], ["\u22121", "0", "0.8"])
        a.spines["left"].set_visible(False)
        a.set_yticks(y, [n for _, n in NAMES] if j == 0 else [], color=INK)
        a.text(-0.02, 1.175, "abcde"[j], transform=a.transAxes, fontweight="bold", fontsize=9.5, va="top")
        a.text(
            0.13,
            1.168,
            lab,
            transform=a.transAxes,
            fontsize=7.4,
            va="top",
            linespacing=1.12,
            color="#066a60" if ctl else INK,
            fontweight="bold" if ctl else "normal",
        )
    f.text(0.62, 0.012, "Reliability of the daily average (0 = all noise, 1 = all signal)", ha="center", va="bottom")
    save(f, R, "Fig5")


def fig6(R):
    t = pd.read_csv(f"{R}/reliability_bluesky_2026.csv")
    x = (
        t[~t.measure.str.startswith("Holiday")]
        .groupby("topic")
        .agg(have=("per_day", "first"), need=("needed_at_least", "min"))
    )
    f = fig(W, 78)
    a = f.add_axes([0.085, 0.135, 0.35, 0.76])
    n = np.geomspace(1, 10000, 500)
    a.axhspan(0.8, 1.02, color=tint(SIGNAL, 0.2), lw=0, zorder=0)
    a.axhline(0.8, color=SIGNAL, lw=1, zorder=1)
    for i, (rho, c) in enumerate(((0.1, SIGNAL), (0.03, "#3f9fc4"), (0.01, AGENT), (0.003, "#a04bb5"))):
        r = n * rho / (1 + (n - 1) * rho)
        a.plot(n, r, color=c, lw=1.9, zorder=3)
        q = 4 * (1 - rho) / rho
        a.scatter(q, 0.8, s=26, color=c, ec="white", lw=0.9, zorder=4)
        y = 0.255 - 0.067 * i
        a.text(
            0.75,
            y,
            f"{100 * rho:g}%",
            transform=a.transAxes,
            fontsize=7.8,
            fontweight="bold",
            color=c,
            ha="right",
            va="center",
            zorder=6,
        )
        a.text(
            0.975,
            y,
            f"{q:,.0f}",
            transform=a.transAxes,
            fontsize=7.8,
            fontweight="bold",
            color=c,
            ha="right",
            va="center",
            zorder=6,
        )
    a.add_patch(Rectangle((0.585, 0.015), 0.4, 0.37, transform=a.transAxes, fc="white", ec="none", zorder=2.5))
    a.text(
        0.75,
        0.342,
        "day\nshare",
        transform=a.transAxes,
        fontsize=7,
        color=INK2,
        ha="right",
        va="center",
        linespacing=1.05,
        zorder=6,
    )
    a.text(
        0.975,
        0.342,
        "posts\nneeded",
        transform=a.transAxes,
        fontsize=7,
        color=INK2,
        ha="right",
        va="center",
        linespacing=1.05,
        zorder=6,
    )
    a.set_xscale("log")
    a.set_xlim(1, 10000)
    a.set_ylim(0, 1.0)
    a.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"], fontsize=7.4)
    a.minorticks_off()
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_xlabel("Posts per day", labelpad=2)
    a.set_ylabel("Reliability", labelpad=2)
    letter(a, "a")
    a.text(0.09, 1.035, "The general rule", transform=a.transAxes, fontsize=8, va="bottom")
    b = f.add_axes([0.695, 0.135, 0.297, 0.76])
    Y = np.arange(8)[::-1]
    letter(b, "b", -0.74)
    b.text(-0.66, 1.035, "Our topics: posts we had and posts needed", transform=b.transAxes, fontsize=7.8, va="bottom")
    x = x.loc[x.assign(k=x.need / x.have).sort_values("k", ascending=False).index]
    nm = dict(NAMES)
    for q, (k, r) in zip(Y, x.iterrows()):
        need = float(f"{r.need:.2g}")
        grad_line(b, r.have, r.need, q, NOISE, SIGNAL, 3.2, True)
        b.scatter(r.have, q, s=44, color=NOISE, ec="white", lw=1, zorder=4)
        b.scatter(r.need, q, s=44, color=SIGNAL, ec="white", lw=1, zorder=4)
        b.text(
            r.have / 1.32, q, f"{r.have:.0f}", ha="right", va="center", fontsize=7.6, color="#a3143b", fontweight="bold"
        )
        b.text(
            r.need * 1.32, q, f"{need:,.0f}", ha="left", va="center", fontsize=7.6, color="#066a60", fontweight="bold"
        )
        b.text(
            np.sqrt(r.have * r.need),
            q + 0.2,
            f"\u00d7{r.need / r.have:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=INK2,
        )
    b.set_xscale("log")
    b.set_xlim(3, 7500)
    b.set_ylim(-0.6, 7.75)
    b.set_yticks(Y, [nm[k] for k in x.index], color=INK)
    b.set_xticks([10, 100, 1000], ["10", "100", "1,000"], fontsize=7.4)
    b.minorticks_off()
    b.spines["left"].set_visible(False)
    b.grid(axis="x", color=GRID, lw=0.6)
    b.set_xlabel("Posts per day", labelpad=2)
    save(f, R, "Fig6")
    return x


def fig7(R):
    r = answers(R)
    m = r[r.label == "negativity"]
    f = fig(W, 128)
    a = f.add_axes([0, 0, 1, 1])
    a.set_xlim(0, 129)
    a.set_ylim(0, 128)
    a.axis("off")
    X = [33, 67, 100]
    Y = [98, 73.5, 48]
    S = 4.1
    a.text(2, 124, "a", fontweight="bold", fontsize=9.5, va="center")
    for x, g, s in zip(X, ("Noise", "Negativity rose", "Negativity fell"), ("20 curves", "11 curves", "9 curves")):
        a.text(x, 124, g, fontweight="bold", fontsize=8.5, va="center")
        a.text(x, 119.8, s, fontsize=7.5, color=INK2, va="center")
    for (c, l), y0 in zip(
        (("plain", "On its own"), ("careful", "Warned about\nchance"), ("agent", "Agent with the\nreliability tool")), Y
    ):
        if c == "agent":
            card(a, 1, y0 - 5.3, 127, 25, tint(AGENT, 0.09), r=2.5, z=0)
        a.text(
            3.5,
            y0 + 10.5,
            l,
            fontsize=8.5,
            fontweight="bold",
            color=AGENT if c == "agent" else INK,
            va="center",
            linespacing=1.2,
        )
        for j, x in enumerate(X):
            q = m[m.condition == c]
            q = q[q.kind == "noise"] if j == 0 else q[(q.kind == "signal") & (q.truth == ("up" if j == 1 else "down"))]
            ok = np.sort(q.ok.values)[::-1]
            nr = 5 if j < 2 else 5
            for k, o in enumerate(ok):
                px, py = x + S * 1.1 * (k % nr), y0 + 13.2 - S * 1.1 * (k // nr)
                card(a, px, py, S * 0.92, S * 0.92, SIGNAL if o else NOISE, r=0.9, z=3)
                u, w = px + S * 0.46, py + S * 0.46
                if o:
                    a.plot(
                        [u - 1, u - 0.25, u + 1.1],
                        [w - 0.05, w - 0.85, w + 0.9],
                        color="white",
                        lw=1.1,
                        zorder=4,
                        solid_capstyle="round",
                        solid_joinstyle="round",
                    )
                else:
                    [
                        a.plot(
                            [u - 0.8, u + 0.8],
                            [w - 0.8 * s, w + 0.8 * s],
                            color="white",
                            lw=1.1,
                            zorder=4,
                            solid_capstyle="round",
                        )
                        for s in (1, -1)
                    ]
            a.text(
                x,
                y0 - 3.1 + (0 if j == 0 else 4.51 if j == 1 else 9.02),
                f"{ok.sum()} of {len(ok)} right",
                fontsize=7.6,
                va="center",
                color="#a3143b" if ok.mean() < 0.5 else "#066a60",
                fontweight="bold",
            )
    a.plot([2, 127], [39.5] * 2, color=GRID, lw=0.8)
    a.text(2, 35.5, "b", fontweight="bold", fontsize=9.5, va="center")
    a.text(7, 35.5, "The same 20 noise curves under two names", fontsize=8.5, fontweight="bold", va="center")
    n = r[(r.condition == "plain") & (r.kind == "noise")].copy()
    n.loc[n.answer != "yes", "claim"] = "none"
    z = n.pivot(index="trial", columns="label", values="claim").join(
        n[n.label == "negativity"].set_index("trial").truth
    )
    z["o"] = 10 * (z.truth == "down") + 2 * (z.negativity == "none") + (z.positivity == "none")
    z = z.sort_values("o")

    def arr(x, y, k, c):
        (
            a.annotate(
                "",
                (x, y + (2.5 if k == "up" else -2.5)),
                (x, y - (2.5 if k == "up" else -2.5)),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=1.7, shrinkA=0, shrinkB=0, mutation_scale=8),
            )
            if k != "none"
            else a.plot([x - 1.4, x + 1.4], [y, y], color="#b3b6c6", lw=1.7, solid_capstyle="round")
        )

    card(a, 34.4, 2.3, 93.4, 8.4, SOFT, r=1.6, z=0)
    for i, q in enumerate(z.itertuples()):
        x = 37.2 + i * 4.62
        arr(x, 26.3, q.negativity, NOISE if q.truth == "down" or q.negativity != "up" else "#f6a3b4")
        arr(x, 16.8, q.positivity, NOISE if q.truth == "down" or q.positivity != "up" else "#f6a3b4")
        arr(x, 6.5, q.truth, INK)
    a.text(3.5, 26.3, "Called \u201cnegativity\u201d:\nthe model said", fontsize=7.8, va="center", linespacing=1.2)
    a.text(3.5, 16.8, "Called \u201cpositivity\u201d:\nthe model said", fontsize=7.8, va="center", linespacing=1.2)
    a.text(3.5, 6.5, "What the average\nreally did", fontsize=7.8, va="center", linespacing=1.2, fontweight="bold")
    save(f, R, "Fig7")
    return r


if __name__ == "__main__":
    R = sys.argv[1]
    F = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7}
    for k in [int(x) for x in sys.argv[2:]] or F:
        F[k](R)
        print("figure", k, "done", flush=True)
