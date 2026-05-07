"""Benchmark packing strategies and generate comparison charts.

Simulates 5000 RAG retrieval scenarios with 20 candidate chunks and a
token budget that admits roughly 10. Compares four packing strategies on
"effective score", the attention-weighted sum of chunk relevance across the
packed context window.

Produces docs/before_after.png with two panels:
  Left:  Bar chart of mean effective scores (the quantitative result).
  Right: One representative trial showing how each strategy positions
         chunks of varying relevance against the model's attention curve.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ctxpack.packer import Chunk, pack
from ctxpack.attention import u_curve_weights

# ── parameters ─────────────────────────────────────────────────────────

SEED = 42
N_TRIALS = 5000
N_CHUNKS = 20
BUDGET_TOKENS = 800
CHUNK_TOK_LO, CHUNK_TOK_HI = 50, 120
REL_LO, REL_HI = 0.10, 0.95

STRATEGIES = ["random", "naive", "ends_first", "optimal"]
LABELS = {
    "random": "Random",
    "naive": "Naive\n(relevance order)",
    "ends_first": "Ends-First",
    "optimal": "Optimal",
}
COLORS = {
    "random": "#BDC3CB",
    "naive": "#8B9DAF",
    "ends_first": "#5B7A9D",
    "optimal": "#2C5F8A",
}

# ── helpers ────────────────────────────────────────────────────────────


def make_chunks(rng):
    return [
        Chunk(
            text=f"chunk_{i}",
            relevance=float(rng.uniform(REL_LO, REL_HI)),
            token_count=int(rng.integers(CHUNK_TOK_LO, CHUNK_TOK_HI)),
            id=f"c{i}",
        )
        for i in range(N_CHUNKS)
    ]


# ── benchmark ──────────────────────────────────────────────────────────


def run():
    rng = np.random.default_rng(SEED)
    eff_scores = {s: [] for s in STRATEGIES}

    for _ in range(N_TRIALS):
        chunks = make_chunks(rng)
        for strat in STRATEGIES:
            if strat == "random":
                result = pack(chunks, BUDGET_TOKENS, "naive")
                order = list(result.ordered_chunks)
                rng.shuffle(order)
                w = u_curve_weights(len(order))
                eff = float(sum(c.relevance * float(wi) for c, wi in zip(order, w)))
                eff_scores[strat].append(eff)
            else:
                result = pack(chunks, BUDGET_TOKENS, strat)
                eff_scores[strat].append(result.effective_score)

    return eff_scores, rng


def representative_trial(rng):
    """Run one trial and return per-position relevance for each strategy."""
    chunks = make_chunks(rng)
    profiles = {}
    n_packed = 0
    for strat in ["naive", "ends_first", "optimal"]:
        result = pack(chunks, BUDGET_TOKENS, strat)
        profiles[strat] = [c.relevance for c in result.ordered_chunks]
        n_packed = len(result.ordered_chunks)
    return profiles, n_packed


# ── chart ──────────────────────────────────────────────────────────────


def chart(eff_scores, rng):
    docs_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs"
    )
    os.makedirs(docs_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # ── Left: effective score bars ──────────────────────────────────
    means = [np.mean(eff_scores[s]) for s in STRATEGIES]
    stds = [np.std(eff_scores[s]) for s in STRATEGIES]
    labels = [LABELS[s] for s in STRATEGIES]
    bars = ax1.bar(
        labels,
        means,
        yerr=stds,
        color=[COLORS[s] for s in STRATEGIES],
        edgecolor="#333333",
        linewidth=0.8,
        capsize=5,
    )
    ax1.set_ylabel("Effective Attention-Weighted Score", fontsize=11)
    ax1.set_title(
        "Context Quality by Packing Strategy\n(5000 simulated retrievals)",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_ylim(min(means) * 0.92, max(means) * 1.12)

    for bar, m in zip(bars, means):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{m:.3f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    naive_mean = np.mean(eff_scores["naive"])
    opt_mean = np.mean(eff_scores["optimal"])
    pct = (opt_mean - naive_mean) / naive_mean * 100
    ax1.annotate(
        f"+{pct:.1f}%",
        xy=(3, opt_mean + 0.04),
        fontsize=14,
        fontweight="bold",
        color="#2C5F8A",
        ha="center",
    )

    # ── Right: position-relevance profiles ──────────────────────────
    profiles, n_packed = representative_trial(rng)
    positions = list(range(n_packed))
    attn = u_curve_weights(n_packed)

    line_styles = {
        "naive": {"color": "#8B9DAF", "marker": "s", "label": "Naive placement"},
        "ends_first": {"color": "#5B7A9D", "marker": "^", "label": "Ends-first placement"},
        "optimal": {"color": "#2C5F8A", "marker": "o", "label": "Optimal placement"},
    }
    for strat, style in line_styles.items():
        ax2.plot(
            positions,
            profiles[strat],
            marker=style["marker"],
            markersize=6,
            linewidth=1.5,
            color=style["color"],
            label=style["label"],
            alpha=0.85,
        )
    ax2.plot(
        positions,
        attn,
        "--",
        color="#CC3333",
        linewidth=2.5,
        label="Model attention curve",
    )
    ax2.set_xlabel("Position in Context Window", fontsize=11)
    ax2.set_ylabel("Value", fontsize=11)
    ax2.set_title(
        "Chunk Relevance vs. Attention Curve\n(single representative trial)",
        fontsize=12,
        fontweight="bold",
    )
    ax2.legend(loc="lower center", fontsize=9, ncol=2, framealpha=0.9)
    ax2.set_ylim(0, 1.12)

    plt.tight_layout(pad=2.5)
    path = os.path.join(docs_dir, "before_after.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path, pct


# ── summary ────────────────────────────────────────────────────────────


def summary(eff_scores):
    print(f"\n{'='*60}")
    print(f"  Benchmark: {N_TRIALS} trials, {N_CHUNKS} chunks, budget {BUDGET_TOKENS} tokens")
    print(f"{'='*60}\n")
    print(f"  {'Strategy':<16} {'Mean Score':>12} {'Std':>10}")
    print(f"  {'-'*40}")
    for s in STRATEGIES:
        em = np.mean(eff_scores[s])
        es = np.std(eff_scores[s])
        print(f"  {s:<16} {em:>12.4f} {es:>10.4f}")

    naive = np.mean(eff_scores["naive"])
    optimal = np.mean(eff_scores["optimal"])
    rand = np.mean(eff_scores["random"])
    pct = (optimal - naive) / naive * 100
    rand_pct = (naive - rand) / rand * 100

    print(f"\n  Naive vs Random:   {rand_pct:+.1f}%")
    print(f"  Optimal vs Naive:  {pct:+.1f}%")
    print(f"  Optimal vs Random: {(optimal - rand) / rand * 100:+.1f}%")
    return pct


# ── main ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running benchmark...")
    eff_scores, rng = run()
    pct = summary(eff_scores)
    path, _ = chart(eff_scores, rng)
    print(f"\n  Chart saved to {path}")
