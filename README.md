# Char-Level GPT From Scratch (PyTorch)

A GPT-style, decoder-only transformer language model built from scratch in PyTorch, with no `transformers` library and no prebuilt attention modules. Every component (self-attention, multi-head splitting, the feed-forward network, residual connections, layer norm, dropout) is implemented by hand. The model is character-level and trained on roughly 64M characters of movie-review text on an Apple-Silicon GPU (MPS).

The point of the project was to understand the architecture, not just run one. I built it in clean, staged increments: a bigram baseline, then a single attention head, then one full transformer block, then a deep stack, then a scaled-up trained model. Each stage adds exactly one architectural idea and is benchmarked against the previous one, so the contribution of each piece is measurable rather than assumed.

Inspired by Andrej Karpathy's nanoGPT and "Let's build GPT."

---

## Results at a glance

Across the staged build, validation loss (character-level cross-entropy) fell from about 2.55 (bigram baseline) to 1.24, on a model with roughly 10.81M parameters.

Two things stood out. First, depth only became useful after adding residual connections and layer norm: a naive deep stack hits vanishing or exploding gradients and won't train, but once those fixes were in, a 3-block model passed a single block's converged floor by around step 2,500 and kept falling. Second, at the final scale the output crossed from noise into language. Earlier stages generate character "soup," pronounceable nonsense with roughly correct spacing; the final model produces recognizable words, punctuation, and quoted dialogue (see [Sample output](#sample-output)). For a model that generates one character at a time, with no concept of a word, that emergence was the result I was most pleased to see.

> A note on the final number: the Stage 6 run was stopped at step 9,500 for compute budget while the loss was still descending (about 0.005 per 500 steps, with no flattening). I report it as a checkpoint, not a converged floor. I apply the same standard throughout the benchmark table: any run cut off mid-descent is labeled that way rather than presented as a final result.

---

## Final architecture

Decoder-only transformer. Data flow:

```
       token embedding  +  positional embedding
                       |
              [ Transformer Block ]  x6
                       |
                  Linear head
                       |
                    logits
```

Each Transformer Block is pre-norm, meaning normalization sits on the path into each sublayer and never on the residual skip:

```python
x = x + MultiHeadAttention(LayerNorm(x))   # communicate: mix info across positions
x = x + FeedForward(LayerNorm(x))          # compute: process each position on its own
```

Components, all hand-built:

- Token and learned positional embeddings, summed, so the model gets both what the token is and where it sits.
- Multi-head causal self-attention: scaled dot-product attention with a lower-triangular causal mask, so each position attends only to itself and earlier positions. The total width is split across heads (`head_size = n_embd // n_head`); the heads run in parallel subspaces, get concatenated back to full width, and are then fused by an output projection.
- Per-position feed-forward: `Linear(n_embd, 4*n_embd) -> ReLU -> Linear(4*n_embd, n_embd)`, applied independently at every position. The ReLU is what stops the two linear layers from collapsing into one.
- Residual connections around every sublayer, giving gradients a clean identity path back to the early layers. This is what makes the deep stack trainable.
- Pre-norm LayerNorm on each sublayer's input (each sublayer gets its own).
- Dropout after the attention softmax, after the attention output projection, and after the feed-forward. It randomly zeroes a fraction of activations during training so the network can't over-rely on any single path, and it turns off automatically at evaluation.

Final hyperparameters:

| Parameter | Value |
|---|---|
| Context length (`block_size`) | 256 |
| Batch size | 64 |
| Embedding dim (`n_embd`) | 384 |
| Attention heads (`n_head`) | 6 (head size 64) |
| Layers (`n_layer`) | 6 |
| Dropout | 0.2 |
| Optimizer | AdamW, lr `3e-4` |
| Vocabulary | 96 unique characters |
| Parameters | ~10.81M |
| Device | Apple Silicon GPU (MPS), seed 1337 |

---

## How it was built (staged)

Each stage isolates one idea and measures it against the last.

| Stage | Adds | Why it matters |
|---|---|---|
| 1. Data prep | Char-level tokenization, train/val split, saved tensors | A fixed, reproducible 96-symbol vocabulary and pre-tokenized corpus. |
| 2. Bigram baseline | A bare lookup-table language model | Sets the floor any real architecture has to beat (about 2.55). |
| 3. Self-attention + positions | One attention head plus positional embeddings | Introduces attention-as-communication and gives the model position information. |
| 4. Full transformer block | Multi-head attention plus feed-forward | The two halves of a block: mix across positions, then compute per position. |
| 5. Trainable depth | Residual connections, LayerNorm, block stacking | The fixes that let a deep network actually train instead of diverging. |
| 6. Scale, regularize, train | Bigger `n_embd`/heads/layers, dropout, AdamW, long run | Turn capacity up and add the regularizers needed to use it without overfitting. |
| 7. Eval, sampling, this README | Final benchmarks, generation, write-up | Document the whole progression. |

---

## Benchmarks

Validation loss by stage. Runs stopped before the curve flattened are labeled honestly; they are not converged floors.

| Stage | Model | Config | Steps | Train | Val | Status |
|---|---|---|---|---|---|---|
| 2 | Bigram baseline | lookup table | n/a | n/a | ~2.55 | reference point |
| 3 | + 1 attention head + pos. emb. | n_embd 32, 1 head | 5k | 2.5465 | 2.5506 | converged |
| 4 | + multi-head attention | n_embd 32, 4 heads | 5k | 2.4835 | 2.4887 | near floor |
| 4 | + feed-forward (full block) | n_embd 32, 4 heads | 5k | 2.3574 | 2.3657 | cut off mid-descent, not a floor |
| 4 | full block (converged) | n_embd 32, 4 heads | 10k | 2.0835 | 2.0933 | converged floor |
| 5 | + residuals + LayerNorm, 3 blocks | n_embd 32, 3 layers, 4 heads | 5k | 1.8735 | 1.8856 | still descending, checkpoint |
| 6 | + scale-up + dropout + AdamW | n_embd 384, 6 layers, 6 heads | 10k* | 1.2228 | 1.2423 | still descending, checkpoint |

\* stopped at step 9,500 for compute budget.

Stage 6, the headline run (curve excerpt):

```
step 0:    train 4.0942 / val 4.1004
step 2000: train 1.4734 / val 1.4849
step 5000: train 1.3014 / val 1.3133
step 8000: train 1.2417 / val 1.2621
step 9500: train 1.2228 / val 1.2423   <- still descending at stop
```

### Key findings

Attention alone is cheap; the feed-forward is where the work happens. Multi-head attention without a feed-forward barely beat a single head (about 0.06 val). Adding the feed-forward bought the first large drop (full block, converged: 2.49 down to 2.09). Attention moves information between positions, while the feed-forward, where most of the parameters and per-position computation live, is what actually transforms it.

Depth is only worth it once gradients can flow. Stacking blocks naively would vanish or explode. With residual connections (an identity gradient path) and pre-norm LayerNorm holding the activation scale steady, a 3-block model passed the single-block 10k floor by around step 2,500 and kept improving. Depth trained stably and lowered loss at the same time.

The 32-wide models were never overfitting; they were under-capacity. The train/val gap stayed tiny (about 0.008 to 0.012) the whole way, which means the model was nowhere near memorizing 64M characters. Scaling to roughly 10.81M parameters dropped loss sharply (1.89 to 1.24) and the gap started to open (about 0.019), the first sign of the bigger model fitting training-specific quirks. Dropout and AdamW's decoupled weight decay are the two regularizers I added at this stage to keep that in check.

---

## Sample output

Prompt: `"The movie was"`. Final Stage 6 model, generated one character at a time:

```
The movie was even surrounded line of Jada's detroyal this movie.  "Bet.
The movie was by 4Pt company that Mat." It was one of the best and I think
of the worst, though. The movie was just the shock for wearing movie
'housemen. Had the become sickentiments' also brought out of this film
where all thumbs and fort
```

The grammar is still broken, but notice what the model has learned with no notion of a word as a unit: correct spelling of common words, sentence-like spacing and capitalization, paired quotation marks around dialogue, and even rough sentiment ("one of the best ... the worst"). At earlier stages this same prompt produced unpronounceable character noise.

---

## Engineering notes

MPS silent-failure bug, worth knowing if you train on Apple Silicon. On the MPS backend, operations that raise an error on CPU or CUDA can instead silently return corrupted output. My generation loop originally fed the full, growing context back into the model; once it exceeded `block_size`, the positional-embedding table (which has only `block_size` rows) received out-of-range indices. On CPU that throws an error. On MPS it quietly produced garbage past the context-length mark while still looking like it ran fine. The fix was to crop the model's input to the last `block_size` tokens (`idx_cond = idx[:, -block_size:]`) while letting the generated sequence keep growing. The takeaway I logged for myself: on MPS, code that runs but looks wrong is a failure mode of its own and won't always announce itself.

Reproducibility: fixed seed (`torch.manual_seed(1337)`). Runs are approximately reproducible on MPS, though not bit-exact.

---

## Running it

Requires PyTorch with MPS support (Apple Silicon).

The large tokenized tensors (`train_data.pt`, `val_data.pt`) are not committed to the repo. Generate them from `input.txt` first:

```bash
python data_prep.py
```

This writes the tokenized tensors into `artifacts/`:

```
artifacts/
  train_data.pt    # training token tensor   (generated)
  val_data.pt      # validation token tensor (generated)
  vocab.pt         # stoi / itos character maps (included in repo)
```

Then train:

```bash
python model.py
```

This runs the training loop, prints train and val loss every 500 steps, and generates a sample from the prompt `"The movie was"` at the end. Loss is the metric to judge by; sample quality is a weak signal at character level.

---

## Limitations and possible extensions

- Character-level modeling has a hard quality ceiling. With no word or subword units, fully grammatical long-range text isn't reachable at this scale. A BPE-style subword tokenizer would be the standard next step.
- The reported 1.24 is a checkpoint, not a floor. The loss was still descending when I stopped the run, so a longer run would push it lower.
- There is no final LayerNorm before the output projection (nanoGPT's `ln_f`), a standard addition I haven't made yet.
- There is no learning-rate schedule (warmup or decay) and no gradient clipping, both common stabilizers for larger or longer runs.
- Evaluation uses a single corpus and a single metric (validation loss), with no held-out downstream task.

---

## Credits

Architecture and approach follow Andrej Karpathy's nanoGPT and "Let's build GPT from scratch." I implemented and benchmarked it independently, stage by stage, as a learning project.