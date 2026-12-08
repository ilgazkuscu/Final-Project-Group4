# Notes: DNABERT-2 Full Fine-tuning

Status as of 2026-12-08. For results, see [README.md](README.md) and [results/README.md](results/README.md).

## Overview

`zhihan1996/DNABERT-2-117M` fine-tuned end-to-end for binary promoter classification. Every parameter
in the transformer backbone and the classification head is updated during training, in contrast to the
frozen-DNABERT-2 approach (see [bilstm-notes.md](bilstm-notes.md)), which locks the backbone and trains
only a logistic regression head on cached embeddings.

Relevant files:

| File | Role |
| --- | --- |
| `dnabert2_finetuned_model.py` | Model class, tokenization, integrated-gradients explanation |
| `dnabert2_finetuned_train.py` | Training loop, optimizer, data loading |
| `results/dnabert2_finetuned_state_dict_e10_b16_lr2e-05_wd0.05_llrd0.95_ls0.05_aug0.pt` | Best checkpoint (wd=0.05, hosted on Hugging Face) |
| `results/dnabert2_finetuned_state_dict_e10_b16_lr2e-05_wd0.10_llrd0.95_ls0.05_aug0.pt` | Variant checkpoint (wd=0.10, hosted on Hugging Face) |
| `results/dnabert2_finetuned_test_results_*.json` | Test metrics, confusion matrix, hyperparameters per variant |
| `results/dnabert2_finetuned_training_log_*.json` | Per-epoch train/val loss and val MCC per variant |

---

## Default hyperparameters

These are the CLI defaults in `dnabert2_finetuned_train.py`. Every value can be overridden at the
command line; `--quick` runs a small smoke-test subset.

| Parameter | Default | CLI flag | Notes |
| --- | --- | --- | --- |
| Epochs (max) | 10 | `--epochs` | Training stops earlier if patience is exhausted |
| Batch size | 16 | `--batch` | Dynamically padded per batch to the longest sequence in the batch |
| Learning rate (head) | 2e-5 | `--lr` | Base LR for the classification head; lower layers get less via LLRD |
| Warmup ratio | 0.10 | `--warmup-ratio` | Fraction of total steps used for linear warmup |
| Max gradient norm | 1.0 | `--max-grad-norm` | Gradient clipping |
| Early-stopping patience | 3 | `--patience` | Epochs without improvement in dev MCC before stopping |
| Weight decay | 0.05 | `--weight-decay` | Applied to all parameters except biases and LayerNorm weights |
| LLRD factor | 0.9 | `--llrd-factor` | Per-layer LR multiplier (see LLRD section below) |
| Label smoothing | 0.1 | `--label-smoothing` | Applied to cross-entropy loss on both train and val |
| Rev-comp augmentation | off | `--augment` | Doubles training data; dev and test sets are not augmented |
| Max token length | 128 | (constant) | 300 bp sequences tokenize to ≤ 80 tokens; 128 gives headroom |
| Random seed | 42 | (constant) | Set for both torch and numpy |

---

## Model architecture

DNABERT-2 uses a BERT-base-sized transformer (12 encoder layers, hidden size 768) pre-trained on a
multi-species genome corpus with a Byte-Pair Encoding tokenizer trained on DNA.  
`AutoModelForSequenceClassification` wraps the backbone with a two-class linear head on top of the
`[CLS]` token representation.

The classification head is randomly initialized; all other parameters are loaded from the HuggingFace
checkpoint. See **Loading workarounds** below for how the checkpoint is loaded.

---

## Training procedure

### Optimizer: layer-wise learning rate decay (LLRD)

A single learning rate across all 117 M parameters is too aggressive for the lower transformer layers,
which encode general genomic representations the pre-training already captured. LLRD assigns a
different LR to each depth:

```text
head (classifier)      →  base_lr            (e.g. 2e-5)
encoder layer 11       →  base_lr × 0.9¹
encoder layer 10       →  base_lr × 0.9²
...
encoder layer 0        →  base_lr × 0.9¹²
embeddings / other     →  base_lr × 0.9¹³
```

`get_layerwise_optimizer()` builds AdamW parameter groups by parsing parameter names
(`bert.encoder.layer.{i}.*`). Any parameter not matched by the encoder-layer pattern
(e.g. pooler, embeddings) falls into the lowest-LR tier. Bias and `LayerNorm.weight`
parameters are excluded from weight decay in every group.

Setting `--llrd-factor 1.0` disables LLRD and uses a flat learning rate.

### Loss: label smoothing

`nn.CrossEntropyLoss(label_smoothing=0.1)` is used instead of the HuggingFace model's
built-in loss (which uses plain cross-entropy). This penalises overconfident predictions
and narrows the train/val loss gap. The loss function is passed explicitly to `run_epoch()`
so it is used consistently during both training and validation passes.

### Learning rate schedule

Linear decay with linear warmup (`get_linear_schedule_with_warmup`). Warmup covers 10 % of
total steps (warmup ratio 0.10). The schedule step is called once per batch.

### Early stopping

The checkpoint is saved whenever the dev MCC improves. Training stops after `patience` (default 3)
consecutive epochs without improvement. This differs from v1, which used dev loss as the stopping
criterion; MCC is the target metric and directly reflects the classification threshold being used (0.5).

### Data augmentation

Each training sequence is extended with its reverse complement before tokenization:

```python
aug_seqs = train_seqs + [rev_comp(s) for s in train_seqs]
```

The complementation table is `str.maketrans("ACGTacgt", "TGCAtgca")`. Dev and test sequences are
not augmented. Augmentation is **off by default**; pass `--augment` to enable it for comparison runs.

**Does augmentation cause overfitting?** No — it is more likely to reduce it. Augmented sequences
are genuinely new token sequences the model has not seen, so doubling the training set acts as a
regularizer. The technique is standard in genomics deep learning (DeepSEA, DNABERT pretraining)
for exactly this reason. Because dev and test are not augmented there is no data leakage.

The one caveat is that augmented samples are correlated with their source (the reverse complement is
deterministically derived), so the information gain is less than 2×. This is preferable to no
augmentation but less valuable than independent new data.

**Label correctness.** The augmentation assumes `label(rev_comp(seq)) == label(seq)`. Biologically,
promoters are strand-specific — a promoter drives transcription in one direction, and the
complementary strand may not function as a promoter. Some promoter regions are bidirectional, but
many are not. If the `prom_300_all` dataset's negative examples include antisense strands of annotated
promoter regions, adding rev-comps of positives as positives could introduce label noise. The
`--augment` flag makes it straightforward to compare runs with and without augmentation; the
results JSON records `"rev_comp_augmentation": true/false` to keep the comparison clean.

### Gradient clipping

`nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` is applied before every optimizer step.

---

## Inference

`DNABERT2FineTunedModel._probs()` batches sequences, sorts by length within each batch (so sequences
of similar length are padded together, minimising wasted compute), then restores the original order
before returning probabilities. The classification threshold is 0.5.

### Explanation: Integrated Gradients

`explain()` attributes the promoter-vs-non-promoter logit margin (`logit[1] - logit[0]`) to individual
input tokens using Integrated Gradients:

1. A baseline embedding is built from all-`[PAD]` tokens.
2. The input embedding is interpolated toward the baseline in `steps=32` steps.
3. The gradient of the margin with respect to the interpolated embedding is computed at each step.
4. The attributions are `mean_gradient × (input_emb - baseline_emb)`, summed over the embedding
   dimension to get one score per token.
5. Each token score is spread uniformly across the base positions the BPE token spans
   (via `offset_mapping`), so the final output is a per-nucleotide attribution array.

This is the same interface as the frozen model's `explain()`, so the Streamlit app can call either
without branching.

---

## Loading workarounds

The published DNABERT-2 remote code does not load cleanly under transformers 5. Two workarounds are
applied in `load_pretrained_dnabert2_for_classification()`:

1. **Triton import skip.** The remote code's `modeling_bert.py` unconditionally imports `triton`,
   which is not installed. `dynamic_module_utils.check_imports` is monkey-patched to suppress the
   `ImportError` when triton is the only missing package.

2. **CPU state-dict load.** Using `from_pretrained()` with a standard BERT model causes the ALiBi
   positional bias buffer to be allocated on the meta device, which then fails when the model tries
   to use it. Instead the model is built from config with `from_config()`, and the HuggingFace
   checkpoint `pytorch_model.bin` is loaded with `torch.load(..., weights_only=True)` and applied
   via `load_state_dict(strict=False)`. The only expected missing keys are `bert.pooler.*` and
   `classifier.*` (the randomly-initialized classification head); any other missing key raises.

---

## v1 → v2 changes

| Aspect | v1 | v2 |
| --- | --- | --- |
| Optimizer | `AdamW(all params, lr=3e-5, wd=0.01)` | LLRD, `base_lr=2e-5`, `wd=0.05` |
| Loss | HuggingFace built-in (plain CE) | `nn.CrossEntropyLoss(label_smoothing=0.1)` |
| Early stopping | Dev loss | Dev MCC |
| Training data | Raw sequences | Raw sequences (rev-comp off by default; `--augment` to enable) |
| Warmup ratio | 0.06 | 0.10 |
| Patience | 2 | 3 |
| Max epochs | 6 | 10 |

---

## v1 results (baseline)

Best epoch: 3 (of 5 run before early stopping). Dev MCC 0.882, test MCC **0.866**.
Training time: ~32 hours on MPS (Apple Silicon).

Training log:

| Epoch | Train loss | Val loss | Val MCC |
| --- | --- | --- | --- |
| 1 | 0.271 | 0.219 | 0.852 |
| 2 | 0.168 | 0.222 | 0.860 |
| 3 | 0.117 | **0.215** | **0.882** ← saved |
| 4 | 0.077 | 0.256 | 0.876 |
| 5 | 0.052 | 0.283 | 0.878 |

Test confusion matrix: TN 2745, FP 190, FN 206, TP 2757.
Errors were nearly balanced (FP ≈ FN), indicating no strong threshold bias.

---

## Model variants

Two checkpoint variants have been trained and are available in `results/`:

| Variant | Weight decay | Test MCC | Checkpoint |
| --- | --- | --- | --- |
| wd=0.05 | 0.05 | **0.868** | `dnabert2_finetuned_state_dict_e10_b16_lr2e-05_wd0.05_llrd0.95_ls0.05_aug0.pt` |
| wd=0.10 | 0.10 | 0.864 | `dnabert2_finetuned_state_dict_e10_b16_lr2e-05_wd0.10_llrd0.95_ls0.05_aug0.pt` |

The wd=0.05 variant achieves the best test MCC and is the default selection in the app.

## Hugging Face hosting

Both checkpoints are hosted on Hugging Face at [alejandrog-alt/promoter-models](https://huggingface.co/alejandrog-alt/promoter-models). The Streamlit app downloads and caches these models on first startup, avoiding large file storage in the GitHub repository.

## Open items

- No comprehensive hyperparameter sweep is recorded. The defaults above are principled choices, not grid-searched values.
- Single run per variant; repeated seeds would give variance estimates.
- Increasing `--llrd-factor` toward 1.0 or reducing `--label-smoothing` to 0.05 are low-cost ablations if compute allows.
- An ensemble with the BiLSTM char model or the frozen-embedding logistic regression head is a likely further gain.
