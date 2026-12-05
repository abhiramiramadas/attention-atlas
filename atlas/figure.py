"""Render the README figures from the exported data:  python -m atlas.figure"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
DATA, ASSETS = ROOT / "docs" / "data", ROOT / "assets"
PAPER, INK, ACCENT, SOFT = "#f3eee4", "#1b2236", "#b8431b", "#5b6072"
CMAP = LinearSegmentedColormap.from_list("ink", ["#fbf8f2", INK])

plt.rcParams.update({"font.family": "DejaVu Sans Mono", "font.size": 9, "text.color": INK,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER})


def sharpest(maps):
    best = None
    for L, layer in enumerate(maps):
        for H, m in enumerate(layer):
            s = sum(max(r) for r in m) / len(m)
            if best is None or s > best[0]:
                best = (s, L, H, m)
    return best


def attention_figure(index):
    names = index["order"]
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.9))
    for ax, name in zip(axes, names):
        d = json.loads((DATA / f"{name}.json").read_text())
        s = d["samples"][0]
        _, L, H, m = sharpest(s["attention"]["cross"])
        ax.imshow(m, cmap=CMAP, vmin=0, vmax=1)
        ax.set_xticks(range(len(s["src"])), s["src"])
        ax.set_yticks(range(len(s["pred"])), s["pred"])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_color("#cfc6b4")
        ax.set_title(f"{d['title']}\n", fontsize=15, family="DejaVu Serif", color=INK, loc="left")
        ax.text(0, -0.9, f"layer {L + 1} · head {H + 1} · {d['final']['seq_acc']:.1%} exact",
                fontsize=8, color=ACCENT, transform=ax.transData)
        ax.set_xlabel("input  →", loc="left")
        ax.set_ylabel("←  output", loc="top")
    fig.tight_layout()
    fig.savefig(ASSETS / "attention.png", dpi=170)


def curves_figure(index):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    colors = [INK, ACCENT, "#2f6b4f", "#8a6d1f"]
    for name, c in zip(index["order"], colors):
        d = json.loads((DATA / f"{name}.json").read_text())
        h = d["history"]
        ax.plot([p["step"] for p in h], [p["seq_acc"] for p in h], color=c, lw=1.8, label=d["title"])
    ax.set_xlabel("training step")
    ax.set_ylabel("sequences exactly right")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(color="#cfc6b4", lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cfc6b4")
    ax.legend(frameon=False, ncol=4, loc="lower right")
    fig.tight_layout()
    fig.savefig(ASSETS / "training.png", dpi=170)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    index = json.loads((DATA / "index.json").read_text())
    attention_figure(index)
    curves_figure(index)
    print("wrote assets/attention.png and assets/training.png")
