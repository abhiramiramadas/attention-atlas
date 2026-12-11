# Attention Atlas

**A Transformer built from scratch in PyTorch, straight from *Attention Is All You Need*, trained on four small tasks, with an interactive map of what every attention head learned.**

### → [Explore the atlas](https://abhiramiramadas.github.io/attention-atlas/)

![The sharpest cross-attention head for each task](assets/attention.png)

Each square is one attention head. Rows are the tokens the model is writing, columns are the input tokens it reads, and darker means more attention. Nobody told the model to do any of this; these patterns came out of training:

- **Copy** finds the diagonal: output *i* reads input *i*.
- **Reverse** finds the anti-diagonal.
- **Sort** drops position entirely and attends by *content*. To write a `b`, it looks at both `b`s, wherever they are.
- **Addition** lines up digit columns. To write each digit of the sum it reaches across the `+` for the matching digit of the other number.

---

## Results

All four tasks are trained on a laptop-class CPU in **about 6 minutes total**, using the same 664K-parameter model.

| Task | Example | Sequences exactly right | Tokens right | Steps | CPU time |
|---|---|---|---|---|---|
| Copy | `abbfc…` → `abbfc…` | **99.1%** | 99.9% | 1,500 | 71 s |
| Reverse | `abbfc…` → `…cfbba` | **100%** | 100% | 1,500 | 71 s |
| Sort | `dacb…` → `abcd…` | **97.7%** | 99.6% | 3,000 | 136 s |
| Addition | `0926+1500` → `62420` | **100%** | 100% | 2,500 | 87 s |

*"Exactly right" means every token is correct, on 1,000 new examples. The model generates them itself, one token at a time (greedy decoding), and never sees the answer.*

![Accuracy over training](assets/training.png)

---

## Experiments: what the heads do, and whether the model needs them

A pretty attention map doesn't prove a head matters ([Jain & Wallace, 2019](https://arxiv.org/abs/1902.10186)). So [`atlas/experiments.py`](atlas/experiments.py) retrains every task with 3 seeds and measures two things for every head on 500 fresh examples: **how strongly and consistently** it follows a pattern, and **how much accuracy drops** when it is switched off. Full tables: **[EXPERIMENTS.md](EXPERIMENTS.md)**. Re-run it from the *Experiments* workflow, or `python -m atlas.experiments`.

| Task | The pattern, measured | Switch off that one head | Switch off its whole block |
|---|---|---|---|
| Copy | a cross-attention head puts 100% of its attention on the diagonal, on every input (± 0.00) | 0% accuracy lost | **100% lost** (first cross-attention block) |
| Reverse | anti-diagonal, 100% (± 0.01) | ≤ 0.2% lost | **~100% lost** (same block) |
| Sort | same-letter attention, 93–94% (± 0.02–0.03) | ≤ 0.2% lost | **98% lost** (second cross-attention block) |
| Addition | matching digit columns, 93–100% | 3–44% lost, depending on the seed | 71–97% lost, depending on the block |

What that shows:

- **The patterns are real and stable.** The signature head follows its pattern on essentially every input, not just the examples shown in the atlas.
- **Heads back each other up.** For copy, reverse and sort, no single head is necessary, but the block it sits in is. Looking at one head at a time would wrongly suggest they do nothing. This matches [Michel et al., 2019](https://arxiv.org/abs/1905.10650), who found most heads in large models can be removed one at a time, while encoder–decoder attention depends most on having several heads.
- **Position vs content lives in different layers.** Copy and reverse route by position in the *first* cross-attention block. Sort, which routes by letter, depends on the *second*.
- **The role is stable, the head isn't.** Across seeds, the same pattern always appears, but in a different head number (for example, `cross0.h3` vs `cross0.h0`), because heads start out interchangeable.
- **Addition is the fragile one.** Almost every head matters, and one seed reached only 90.6% exact sums, so the 100% in the table above is a good seed, not a guarantee.

These are tiny models on toy tasks with exact answers, which is what makes clean measurements possible. They are not claims about large language models.

---

## What's inside

```
atlas/
  model.py    the Transformer: attention, multi-head, positional encoding, encoder, decoder
  tasks.py    copy / reverse / sort / addition data generators
  train.py    training loop + exports every attention map to docs/data/
  experiments.py  head patterns across inputs, single-head and whole-block ablations, 3 seeds
  figure.py   renders the images in this README
docs/
  index.html  the interactive atlas (no build step, no framework)
tests/        11 tests that check the model against the paper's definitions
```

Every piece maps to a section of the paper:

| Paper | Code | In one line |
|---|---|---|
| §3.2.1 | `scaled_dot_product_attention` | `softmax(QKᵀ/√dₖ)·V`: score every key against the query, then take a weighted mix of the values |
| §3.2.2 | `MultiHeadAttention` | split into *h* smaller heads so different heads can look for different things |
| §3.3 | `FeedForward` | a 2-layer MLP applied to every position on its own |
| §3.4 | `Transformer.embed` / `.out` | one embedding matrix shared with the output layer, scaled by √d_model |
| §3.5 | `sinusoidal_table` | sine/cosine "fingerprints" so the model knows token order |
| §3.1 | `EncoderLayer`, `DecoderLayer` | `LayerNorm(x + Dropout(Sublayer(x)))` around every block |
| §3.2.3 | `Transformer.tgt_mask` | causal mask, so the decoder can't peek at future tokens |
| §5.3 | `noam_lr` | Adam with warm-up, then 1/√step decay |
| §5.4 | `label_smoothing=0.1` | the model is trained never to be 100% sure |

No `nn.MultiheadAttention`, no `nn.Transformer`: every attention operation is written by hand.

### Model size

| | Paper (base) | Here |
|---|---|---|
| Layers | 6 | 2 |
| d_model | 512 | 128 |
| Heads | 8 | 4 |
| d_ff | 2048 | 256 |
| Parameters | 65M | 664K |

The architecture is the same; only the sizes are smaller.

---

## Run it

```bash
git clone https://github.com/abhiramiramadas/attention-atlas
cd attention-atlas
pip install -r requirements.txt

python -m atlas.train              # train all four tasks (~6 min on CPU) and export the data
python -m atlas.train --task sort  # or one task
python -m pytest                   # 11 tests
python -m atlas.figure             # re-render the README images

cd docs && python -m http.server 8000   # open http://localhost:8000
```

Trained data is already committed, so the atlas works without training anything.

---

## The tests

They check behaviour the paper describes, not just tensor shapes:

- attention weights in each row sum to 1, and the output matches the formula exactly
- masked positions get exactly zero weight
- **causality**: changing a future decoder token never changes an earlier prediction
- the positional encoding matches the sin/cos formula and is not a trained parameter
- the input and output embeddings really are one shared matrix
- the learning-rate schedule warms up, then halves when the step count quadruples
- a short end-to-end training run beats chance by a wide margin

---

## Things I learned building it

**The paper's learning rate doesn't fit every task.** With the §5.3 schedule, addition got stuck at about 40% token accuracy for 6,000 steps. It learned the leading digits (roughly "how big is the answer") but stayed at chance on the ones digit. A per-digit breakdown showed the problem; a steady, lower learning rate (5e-4) fixed it, reaching 100% in 1,500 steps. The paper's schedule was tuned for a 65M-parameter translation model, and at this size its peak (~4e-3) is too high for a task that needs exact arithmetic.

**Write the sum backwards.** Addition is easier when the answer comes out least-significant digit first, the way people add on paper. By the time the model writes a digit, the carry it depends on has already been written.

**Heads don't divide the work the way you'd expect.** On copy, one head draws a perfect diagonal, but others in the same layer stay blurry or seem to duplicate it. The atlas's grid view makes this easy to see.

**Sinusoidal encodings don't automatically handle longer sequences.** The paper hoped they might help a model handle lengths it never trained on. The copy model, trained only on length 10, gets 76% of tokens right at length 14 but 0% of whole sequences.

---

## Reference

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need.* NeurIPS. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)

MIT License · Abhirami Ramadas
