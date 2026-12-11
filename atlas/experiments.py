"""
Reproducible experiments on what the attention heads do, and which ones matter.

    python -m atlas.experiments                 # 3 seeds x 4 tasks, ~20-40 min on a CPU
    python -m atlas.experiments --seeds 0       # quicker: one seed

Three questions, each answered with numbers rather than by looking at one picture:

1. Is a head's pattern stable across inputs?
   Every head is scored on 500 fresh examples for how much attention it puts on a fixed
   pattern (diagonal, anti-diagonal, same token, matching digit column, previous token).
   The mean says what the head does; the standard deviation says whether it does it on
   every input or only on some.

2. Does the model need that head?
   Ablation: switch one head off (zero its output) and measure exact-sequence accuracy on
   the same examples. A head can draw a beautiful pattern and still not matter, because
   another head carries the same information. Attention weights show where a head looks,
   not what the model uses, so pattern and ablation are reported side by side.

3. Is it the same head every time?
   Each task is retrained with different random seeds. The *role* (some head draws the
   diagonal) can be stable while *which* head takes it changes, because heads in a layer
   are interchangeable at initialisation.

Writes docs/data/experiments.json, EXPERIMENTS.md and assets/ablation.png.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import torch

from .tasks import TASKS, Task
from .train import train_task

ROOT = Path(__file__).resolve().parent.parent
KINDS = {"encoder_self": "enc", "decoder_self": "dec", "cross": "cross"}
N_EVAL = 500


# --------------------------------------------------------------------------- patterns
def pattern_masks(task: Task, src: torch.Tensor, tgt: torch.Tensor, kind: str) -> dict[str, torch.Tensor]:
    """0/1 masks (B, Lq, Lk) marking where each named pattern would put its attention."""
    B, Ls = src.shape
    Lt = tgt.shape[1]
    Lq, Lk = (Ls, Ls) if kind == "encoder_self" else (Lt, Lt) if kind == "decoder_self" else (Lt, Ls)
    q = torch.arange(Lq)[:, None]
    k = torch.arange(Lk)[None, :]
    out = {"diagonal": (q == k).float().expand(B, Lq, Lk)}
    if kind == "cross":
        out["anti-diagonal"] = (k == Ls - 1 - q).float().expand(B, Lq, Lk)
        # the source positions holding the token this output position is writing
        out["same token"] = (src[:, None, :] == tgt[:, :, None]).float()
        if task.name == "add":                       # 'abcd+efgh' -> sum digits least significant first
            col = torch.zeros(Lq, Lk)
            for j in range(min(Lq, 4)):
                col[j, 3 - j] = col[j, 8 - j] = 1.0
            out["digit column"] = col.expand(B, Lq, Lk)
    else:
        out["previous token"] = (k == q - 1).float().expand(B, Lq, Lk)
        if kind == "encoder_self":
            out["same token"] = (src[:, :, None] == src[:, None, :]).float()
    return out


@torch.no_grad()
def head_patterns(model, task: Task, src, tgt_in, tgt):
    """-> {head_id: {pattern: (mean, std) over examples}, plus 'entropy'}."""
    model.eval()
    model(src, tgt_in)
    maps = model.attention_maps()
    res = {}
    for kind, layers in maps.items():
        masks = pattern_masks(task, src, tgt, kind)
        for li, att in enumerate(layers):                 # att: (B, h, Lq, Lk)
            for h in range(att.shape[1]):
                a = att[:, h]
                hid = f"{KINDS[kind]}{li}.h{h}"
                scores = {}
                for name, m in masks.items():
                    has = (m.sum(-1) > 0).float()        # only query positions where the pattern is defined
                    per_ex = ((a * m).sum(-1) * has).sum(-1) / has.sum(-1).clamp_min(1)
                    scores[name] = (round(per_ex.mean().item(), 3), round(per_ex.std().item(), 3))
                ent = -(a.clamp_min(1e-9).log() * a).sum(-1) / torch.log(torch.tensor(float(a.shape[-1])))
                scores["entropy"] = (round(ent.mean().item(), 3), round(ent.std().item(), 3))
                res[hid] = scores
    return res


# --------------------------------------------------------------------------- ablation
def heads(model):
    for kind, mods in (("encoder_self", [l.self_attn for l in model.encoder]),
                       ("decoder_self", [l.self_attn for l in model.decoder]),
                       ("cross", [l.cross_attn for l in model.decoder])):
        for li, mha in enumerate(mods):
            for h in range(mha.h):
                yield f"{KINDS[kind]}{li}.h{h}", mha, h


@torch.no_grad()
def seq_acc(model, task, src, tgt):
    model.eval()
    pred = model.greedy_decode(src, task.bos_id, tgt.size(1))
    return (pred == tgt).all(1).float().mean().item()


def ablate(model, task, src, tgt):
    base = seq_acc(model, task, src, tgt)
    drops = {}
    for hid, mha, h in heads(model):
        mask = torch.ones(mha.h)
        mask[h] = 0.0
        mha.head_mask = mask
        drops[hid] = round(base - seq_acc(model, task, src, tgt), 4)
        mha.head_mask = None
    return base, drops


def ablate_blocks(model, task, src, tgt, base):
    """Switch off every head in one attention block at once (catches heads that back each other up)."""
    blocks = {}
    for hid, mha, h in heads(model):
        blocks.setdefault(hid.split(".")[0], mha)
    drops = {}
    for name, mha in blocks.items():
        mha.head_mask = torch.zeros(mha.h)
        drops[name] = round(base - seq_acc(model, task, src, tgt), 4)
        mha.head_mask = None
    return drops


def block_pattern(patterns, name):
    """Strongest score for a pattern within each attention block: compares layers."""
    out = {}
    for h, v in patterns.items():
        if name in v:
            b = h.split(".")[0]
            out[b] = max(out.get(b, 0.0), v[name][0])
    return out


def best(patterns, name):
    # the signature patterns are about reading the input, so only cross-attention heads compete
    cand = [(v[name][0], h) for h, v in patterns.items() if name in v and h.startswith("cross")]
    return max(cand) if cand else (None, None)


# --------------------------------------------------------------------------- main
KEY_PATTERN = {"copy": "diagonal", "reverse": "anti-diagonal", "sort": "same token", "add": "digit column"}


def run(seeds):
    out = {"n_eval": N_EVAL, "seeds": seeds, "tasks": {}}
    for name, task in TASKS.items():
        per_seed = []
        for seed in seeds:
            model, final = train_task(task, seed=seed, export=False, log_every=10**9)
            rng = random.Random(10_000 + seed)
            src, tgt_in, tgt = task.batch(N_EVAL, rng)
            pats = head_patterns(model, task, src, tgt_in, tgt)
            base, drops = ablate(model, task, src, tgt)
            block_drops = ablate_blocks(model, task, src, tgt, base)
            score, head = best(pats, KEY_PATTERN[name])
            per_seed.append({"seed": seed, "seq_acc": base, "final": final, "patterns": pats, "ablation": drops,
                             "block_ablation": block_drops, "block_pattern": block_pattern(pats, KEY_PATTERN[name]),
                             "key_pattern": KEY_PATTERN[name], "best_head": head, "best_score": score,
                             "best_head_drop": drops.get(head)})
            print(f"  {name} seed {seed}: acc {base:.1%}; best {KEY_PATTERN[name]} head {head} "
                  f"({score}), switching it off costs {drops.get(head, 0):.1%}")
        out["tasks"][name] = per_seed
    return out


def write_report(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = list(data["tasks"])
    head_ids = list(data["tasks"][tasks[0]][0]["ablation"])
    L = ["# Experiments: what the heads do, and which ones matter", "",
         f"Generated by `python -m atlas.experiments` · {len(data['seeds'])} seeds per task "
         f"({', '.join(map(str, data['seeds']))}) · every number is measured on {data['n_eval']} fresh examples.", "",
         "Attention weights show where a head *looks*, not what the model *uses*. So each head gets two "
         "numbers: how strongly and consistently it follows a pattern, and how much accuracy drops when it "
         "is switched off (ablation).", "",
         "## 1. The signature pattern, the head that draws it, and whether it matters", "",
         "| Task | Pattern | Seed | Accuracy | Head with the strongest pattern | Pattern mass (mean ± std over inputs) | Accuracy lost when that head is off |",
         "|---|---|---:|---:|---|---|---:|"]
    for t in tasks:
        for r in data["tasks"][t]:
            m, s = r["patterns"][r["best_head"]][r["key_pattern"]]
            L.append(f"| {t} | {r['key_pattern']} | {r['seed']} | {r['seq_acc']:.1%} | `{r['best_head']}` | "
                     f"{m:.2f} ± {s:.2f} | {r['best_head_drop']:.1%} |")
    L += ["", "Head names: `enc0.h2` = encoder layer 0, head 2; `dec` = decoder self-attention; "
          "`cross` = decoder reading the encoder.", "",
          "## 2. Which heads the model can't do without", "",
          "Accuracy lost when each head is switched off, averaged over seeds. Only heads costing at least "
          "5 points on some task are shown; the full table is in `docs/data/experiments.json`.", "",
          "| Head | " + " | ".join(tasks) + " |", "|---|" + "---:|" * len(tasks)]
    avg = {t: {h: statistics.mean(r["ablation"][h] for r in data["tasks"][t]) for h in head_ids} for t in tasks}
    for h in head_ids:
        if max(avg[t][h] for t in tasks) >= 0.05:
            L.append(f"| `{h}` | " + " | ".join(f"{avg[t][h]:.1%}" for t in tasks) + " |")
    L += ["", "![Accuracy lost per head](assets/ablation.png)", "",
          "## 3. Layers compared: switch off a whole block", "",
          "Single-head ablation misses heads that back each other up. Here every head in one block is "
          "switched off at once (mean accuracy lost over seeds), next to the block's strongest "
          "signature-pattern score.", "",
          "| Block | " + " | ".join(f"{t} lost" for t in tasks) + " | " + " | ".join(f"{t} pattern" for t in tasks) + " |",
          "|---|" + "---:|" * (2 * len(tasks))]
    blocks = list(data["tasks"][tasks[0]][0]["block_ablation"])
    for b in blocks:
        lost = [statistics.mean(r["block_ablation"][b] for r in data["tasks"][t]) for t in tasks]
        pat = [statistics.mean(r["block_pattern"].get(b, 0.0) for r in data["tasks"][t]) for t in tasks]
        shown = [f"{x:.2f}" if b.startswith("cross") else "–" for x in pat]   # signature patterns read the input
        L.append(f"| `{b}` | " + " | ".join(f"{x:.1%}" for x in lost) + " | " + " | ".join(shown) + " |")
    L += ["", "## 4. Same role, different head?", ""]
    for t in tasks:
        hs = [r["best_head"] for r in data["tasks"][t]]
        L.append(f"- **{t}**: strongest {data['tasks'][t][0]['key_pattern']} head per seed: "
                 + ", ".join(f"`{h}`" for h in hs)
                 + (" (the same head every time)." if len(set(hs)) == 1 else " (the role recurs; the head that takes it varies)."))
    L += ["", "## What these numbers do and don't show", "",
          "- A high pattern score means the head reliably puts its attention there. It does not prove the "
          "model relies on it: check the ablation column.",
          "- A small ablation drop doesn't mean a head does nothing. Another head may hold the same "
          "information (redundancy), so switching off one of a pair costs little while switching off both would.",
          "- Ablation by zeroing is crude: it changes the layer's output scale as well as removing information.",
          "- These are tiny models on toy tasks with exact answers, which is what makes clean measurements "
          "possible. The patterns are not claims about large language models.", ""]
    (ROOT / "EXPERIMENTS.md").write_text("\n".join(L))

    fig, axes = plt.subplots(1, len(tasks), figsize=(3.1 * len(tasks), 6.2), sharey=True)
    for ax, t in zip(axes, tasks):
        vals = [avg[t][h] * 100 for h in head_ids]
        ax.barh(range(len(head_ids)), vals, color="#7c6cf0")
        ax.set_title(t)
        ax.set_xlim(0, 100)
        ax.set_xlabel("accuracy lost (%)")
        ax.invert_yaxis()
    axes[0].set_yticks(range(len(head_ids)))
    axes[0].set_yticklabels(head_ids, fontsize=8)
    fig.suptitle("Switch off one head: how much exact-sequence accuracy is lost (mean over seeds)")
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "ablation.png", dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--report-only", action="store_true", help="rebuild the report from docs/data/experiments.json")
    args = ap.parse_args()
    if args.report_only:
        write_report(json.loads((ROOT / "docs" / "data" / "experiments.json").read_text()))
        return
    torch.set_num_threads(max(1, torch.get_num_threads()))
    data = run(args.seeds)
    (ROOT / "docs" / "data" / "experiments.json").write_text(json.dumps(data, separators=(",", ":")))
    write_report(data)
    print("wrote EXPERIMENTS.md, docs/data/experiments.json, assets/ablation.png")


if __name__ == "__main__":
    main()
