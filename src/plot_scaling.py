import json
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")

WORKER_COUNTS = [1, 2, 4, 8, 16]
CURVE_WORKERS = [1, 8, 16]

COLORS = {1: "#2563eb", 2: "#7c3aed", 4: "#059669", 8: "#d97706", 16: "#dc2626"}


def load_nautilus(workers):
    # path = os.path.join(RESULTS_DIR, f"{workers}w_cpu_nautilus.json")
    path = os.path.join(
        RESULTS_DIR, "runs", "long_test(3)", f"{workers}w_cpu_long_test(3).json"
    )
    with open(path) as f:
        return json.load(f)


def plot_time_vs_workers():
    times = []
    for w in WORKER_COUNTS:
        data = load_nautilus(w)
        times.append(data["summary"]["total_time_min"])

    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(
        [str(w) for w in WORKER_COUNTS],
        times,
        color=[COLORS[w] for w in WORKER_COUNTS],
        width=0.55,
        edgecolor="white",
        linewidth=0.8,
    )
    for bar, t in zip(bars, times):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.06,
            f"{t:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="600",
        )

    ax.set_xlabel("Workers", fontsize=10, labelpad=8)
    ax.set_ylabel("Wall-clock time (min)", fontsize=10, labelpad=8)
    y_max = ((int(max(times)) // 5) + 1) * 5
    ax.set_ylim(0, y_max)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0)

    fig.tight_layout()
    out = os.path.join(DOCS_DIR, "time_vs_workers.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_reward_curves():
    fig, ax = plt.subplots(figsize=(6, 3.5))

    for w in CURVE_WORKERS:
        data = load_nautilus(w)
        iters = [it["iteration"] for it in data["iterations"]]
        rewards = [it["reward"] for it in data["iterations"]]
        ax.plot(iters, rewards, color=COLORS[w], linewidth=1.8, label=f"{w}w")

    ax.axhline(0, color="#94a3b8", linewidth=0.6, linestyle="--")
    ax.set_xlabel("Iteration", fontsize=10, labelpad=8)
    ax.set_ylabel("Mean reward", fontsize=10, labelpad=8)
    ax.legend(frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0)

    fig.tight_layout()
    out = os.path.join(DOCS_DIR, "reward_curves.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    os.makedirs(DOCS_DIR, exist_ok=True)
    plot_time_vs_workers()
    plot_reward_curves()
