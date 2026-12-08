# Notes: BiLSTM and Frozen DNABERT-2

Status as of 2026-11-21. These notes replace the earlier progress log, which described runs still in progress. For results, see [README.md](README.md) and [results/README.md](results/README.md).

## BiLSTM

**Runs.** One run for each tokenizer: char (single nucleotides), kmer (6-mers), bpe512, bpe4096. All four are finished. Each has a dev-results JSON and a test-results JSON from `--test`.

**Settings used by every run in this folder.** 1 layer, embedding 64, hidden 128, dropout 0.3, Adam lr 1e-3, batch 128, early stopping on dev loss (patience 4), at most 30 epochs.

**Results.**

- Dev MCC: char 0.858, bpe512 0.777, kmer 0.758, bpe4096 0.753.
- Test MCC: char 0.832, bpe512 0.750, kmer 0.736, bpe4096 0.717.
- The char model is best on both splits. The app registers all four BiLSTM checkpoints, so the choice of which one to present is a reporting decision.

**Tokenizers.** BPE vocabularies are trained on the training split only and saved inside each checkpoint. The 6-mer tokenizer uses 4,098 tokens (4^6 plus special tokens).

**Known differences from Alejandro's runs.** `../Alejandro/results/summary_test.csv` reports different BiLSTM test MCC values for the same tokenizers (for example 0.826 for char, against 0.832 here). These are separate training runs. Use one run set in the final report.

**Open items.**

- No tuning sweep is recorded in this folder. Alejandro's folder has a sweep over learning rate and hidden size.
- Single runs only. Repeated seeds would give variance estimates.
- Char training was slow: one epoch took about two hours of wall-clock time on this machine, which inflates the recorded total. Later epochs took 4–5 minutes each.

## Frozen DNABERT-2

**Method.** `zhihan1996/DNABERT-2-117M` with frozen weights. Each sequence is embedded once; the embeddings are cached in `results/`. A logistic regression head is fitted on the standardized embeddings.

**Selection (dev only).** Mean pooling beat CLS pooling (dev MCC 0.802 vs 0.762). C = 0.001 was best for mean pooling.

**Result (test, scored once).** MCC 0.7834, accuracy 0.8917, F1 0.8928, ROC-AUC 0.9510. Confusion matrix: TN 2609, FP 331, FN 310, TP 2670.

**Loading notes.** The published DNABERT-2 loading code did not work with transformers 5 on this machine, so `load_pretrained_dnabert2` in `dnabert2_frozen_model.py` works around it:

- It does not require triton.
- It sets the missing pad token ID.
- It builds the model on CPU and loads the weights directly. Loading on the meta device broke the attention-bias buffer.

**Explanations in the app.** Token occlusion (default) and an experimental gradient × input method. The gradient method shows a warning in the app because it did not track the model's behavior on validation.

## Next steps

1. Decide with the team which run set the final report uses (this folder or `../Alejandro/`).
2. Decide whether the fine-tuned DNABERT-2 is implemented here or reported from `../Alejandro/`.
