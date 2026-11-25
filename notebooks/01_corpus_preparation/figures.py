"""Generate the figures shared by the executed notebook and the PDF."""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from wordcloud import WordCloud

from corpus import SEED

NAVY = "#183044"
TEAL = "#007a78"
BLUE = "#406d9b"
GRID = "#dde7ec"
BACKGROUND = "#f4f8fa"

SHORT_PRODUCTS = {
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit reporting and repair",
    "Credit card or prepaid card": "Credit card or prepaid card",
    "Checking or savings account": "Checking or savings account",
    "Money transfer, virtual currency, or money service": "Money transfers and services",
    "Vehicle loan or lease": "Vehicle loan or lease",
    "Payday loan, title loan, or personal loan": "Payday, title or personal loan",
}


def short_label(label):
    return SHORT_PRODUCTS.get(label, label)


def compact(count, _=None):
    return f"{count / 1_000_000:g}M" if count >= 1_000_000 else (
        f"{count / 1_000:g}k" if count >= 1_000 else f"{count:g}")


def bars(ax, values, title, xlabel="Occurrences", color=TEAL):
    values = list(reversed(values))
    labels, counts = zip(*values)
    ax.barh(labels, counts, color=color)
    ax.set(title=title, xlabel=xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(compact))
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)


def make_figures(summary, raw, normalized, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": NAVY,
                         "axes.labelcolor": NAVY, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "axes.spines.bottom": False, "xtick.color": NAVY, "ytick.color": NAVY,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    plots = {}

    def save(fig, name):
        path = output / (name + ".png")
        fig.savefig(path, dpi=175, facecolor="white")
        plt.close(fig)
        plots[name] = path

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.45), layout="constrained")
    bars(axes[0], [(w, n) for w, n, _ in summary["top_words"][:10]], "Most frequent words")
    freq, types = zip(*summary["vocab_frequency"])
    axes[1].scatter(freq, types, s=10, alpha=.55, color=BLUE, linewidths=0)
    axes[1].set(xscale="log", yscale="log", xlabel="Occurrences per term",
                ylabel="Distinct terms", title="Vocabulary frequency distribution")
    axes[1].grid(color=GRID, alpha=.8)
    save(fig, "vocabulary")

    clip = math.ceil(summary["lengths"]["Raw words"]["p99"])
    bins = np.linspace(0, clip, 37)
    fig, ax = plt.subplots(figsize=(9.6, 2.75), layout="constrained")
    for values, label, color in [(raw, "Raw words", BLUE), (normalized, "Normalized tokens", TEAL)]:
        ax.hist(np.minimum(values, clip), bins=bins, histtype="step", linewidth=2,
                color=color, label=label)
    ax.set(title=f"Document lengths with an overflow bin at {clip:,} words",
           xlabel="Words or tokens per document", ylabel="Documents")
    ax.yaxis.set_major_formatter(FuncFormatter(compact))
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    save(fig, "lengths")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.45), layout="constrained")
    for ax, name in zip(axes, ("Bigrams", "Trigrams")):
        bars(ax, summary["ngrams"][name][:9], name)
    save(fig, "ngrams")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.35), layout="constrained")
    bars(axes[0], summary["pos"][:10], "Penn Treebank POS tags", color=BLUE)
    bars(axes[1], summary["entities"][:10], "Predicted entity types")
    save(fig, "linguistics")

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.0), layout="constrained")
    for ax, (label, frequencies) in zip(axes.flat, summary["class_words"].items()):
        cloud = WordCloud(width=720, height=325, background_color=BACKGROUND, colormap="viridis",
                          random_state=SEED, max_words=55, prefer_horizontal=.92, margin=5)
        cloud.generate_from_frequencies(dict(frequencies))
        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(short_label(label))
        ax.axis("off")
    save(fig, "word_clouds")
    return plots
