"""
Train the Transformer on one or more tasks and export everything the atlas viewer needs.

    python -m atlas.train                 # all tasks
    python -m atlas.train --task sort     # one task
    python -m atlas.train --task add --steps 8000
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import Config, Transformer, noam_lr, sinusoidal_table
from .tasks import TASKS, Task

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data"
CKPT = ROOT / "checkpoints"


def evaluate(model: Transformer, task: Task, rng: random.Random, n: int = 500):
    model.eval()
    src, _, tgt = task.batch(n, rng)
    pred = model.greedy_decode(src, task.bos_id, tgt.size(1))
    model.train()
    return (pred == tgt).float().mean().item(), (pred == tgt).all(1).float().mean().item()


def export_samples(model: Transformer, task: Task, rng: random.Random, k: int = 4):
    """Run k fresh examples and keep every attention map (rounded to keep the JSON small)."""
    model.eval()
    out = []
    for _ in range(k):
        src, _, tgt = task.batch(1, rng)
        pred = model.greedy_decode(src, task.bos_id, tgt.size(1))
        # Re-run with the model's own output as decoder input, so the maps show what it actually did.
        dec_in = torch.cat([torch.tensor([[task.bos_id]]), pred[:, :-1]], dim=1)
        model(src, dec_in)
        maps = {
            kind: [[[[round(w, 3) for w in row] for row in head] for head in layer[0].tolist()] for layer in layers]
            for kind, layers in model.attention_maps().items()
        }
        out.append({
            "src": task.decode(src[0].tolist()),
            "target": task.decode(tgt[0].tolist()),
            "pred": task.decode(pred[0].tolist()),
            "dec_in": task.decode(dec_in[0].tolist()),
            "attention": maps,
        })
    model.train()
    return out


def train_task(task: Task, steps: int | None = None, batch: int | None = None, warmup: int | None = None, seed: int = 0, log_every: int = 100, export: bool = True):
    torch.manual_seed(seed)
    rng, eval_rng = random.Random(seed), random.Random(seed + 1)
    steps = steps or task.steps
    warmup = warmup or task.warmup
    batch = batch or task.batch_size

    model = Transformer(Config(vocab=task.vocab, pad_id=task.pad_id, dropout=task.dropout))
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)  # 5.3
    if task.peak_lr is None:
        schedule = lambda s: noam_lr(s + 1, model.cfg.d_model, warmup)
    else:
        schedule = lambda s: task.peak_lr * min(1.0, (s + 1) / warmup)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)

    print(f"\n== {task.title} == vocab {task.vocab} | params {model.n_params():,} | steps {steps}")
    history, t0 = [], time.time()
    for step in range(1, steps + 1):
        src, tgt_in, tgt = task.batch(batch, rng)
        logits = model(src, tgt_in)
        loss = F.cross_entropy(logits.reshape(-1, task.vocab), tgt.reshape(-1),
                               ignore_index=task.pad_id, label_smoothing=0.1)  # 5.4
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == 1:
            tok, seq = evaluate(model, task, eval_rng, n=200)
            history.append({"step": step, "loss": round(loss.item(), 4), "lr": sched.get_last_lr()[0],
                            "token_acc": round(tok, 4), "seq_acc": round(seq, 4)})
            print(f"  step {step:5d} | loss {loss.item():.3f} | token {tok:6.1%} | sequence {seq:6.1%} | {time.time() - t0:5.0f}s")

    tok, seq = evaluate(model, task, eval_rng, n=1000)
    print(f"  final (1000 held-out examples): token {tok:.1%} | sequence {seq:.1%}")
    if not export:
        return model, {"token_acc": tok, "seq_acc": seq}

    CKPT.mkdir(exist_ok=True)
    torch.save({"config": model.config_dict(), "state": model.state_dict()}, CKPT / f"{task.name}.pt")

    DATA.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": task.name, "title": task.title, "description": task.description,
        "config": model.config_dict(),
        "training": {"batch": batch, "warmup": warmup, "schedule": "paper (5.3)" if task.peak_lr is None else f"warmup then constant {task.peak_lr}"},
        "params": model.n_params(), "steps": steps,
        "train_seconds": round(time.time() - t0, 1),
        "final": {"token_acc": tok, "seq_acc": seq},
        "history": history,
        "samples": export_samples(model, task, random.Random(seed + 2)),
    }
    (DATA / f"{task.name}.json").write_text(json.dumps(payload, separators=(",", ":")))
    return payload


def write_index(results):
    index_path = DATA / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"tasks": {}}
    for r in results:
        index["tasks"][r["name"]] = {"title": r["title"], "description": r["description"],
                                     "final": r["final"], "steps": r["steps"], "train_seconds": r["train_seconds"]}
    index["order"] = [t for t in TASKS if t in index["tasks"]]
    pe = sinusoidal_table(48, 128)
    index["positional_encoding"] = [[round(v, 3) for v in row] for row in pe.tolist()]
    index_path.write_text(json.dumps(index, separators=(",", ":")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS), help="train one task (default: all)")
    ap.add_argument("--steps", type=int, help="override the task's default number of steps")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    names = [args.task] if args.task else list(TASKS)
    results = [train_task(TASKS[n], steps=args.steps, seed=args.seed) for n in names]
    write_index(results)
    print(f"\nExported to {DATA.relative_to(ROOT)}/ - open docs/index.html to explore.")


if __name__ == "__main__":
    main()
