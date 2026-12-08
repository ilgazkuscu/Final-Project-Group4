# Training Scripts Guide

Status as of 2026-11-21. Run every command from `Code/Dan`, with the virtual environment active. For the results, see [README.md](README.md).

## Summary

| Script | Model | Status | Hardware | Typical run time (this machine) |
|---|---|---|---|---|
| `eda.py` | Exploratory plots | ✅ | CPU | not timed here |
| `logistic_regression_train.py` | Logistic regression | ✅ | CPU | not timed here (the results CSV has no timing column) |
| `bilstm_train.py` | BiLSTM | ✅ | GPU recommended | 15 min (BPE-512, BPE-4096) to 50 min (6-mer) to about 3.6 h wall-clock (char, one slow epoch inflated the total) |
| `dnabert2_frozen_train.py` | DNABERT-2, frozen | ✅ | GPU helpful | about 12 min for embeddings, then seconds for the head |
| `dnabert2_finetuned_train.py` | DNABERT-2, fine-tuned | ❌ stub | GPU required | not runnable |

Times are from the logs and JSON files in `results/`, on the laptop GPU used for this project.

## 1. `logistic_regression_train.py`

No command-line flags. It searches the 48 configurations on dev, then scores the selected one on test.

```bash
python logistic_regression_train.py
```

Writes to `results/`:

- `logistic_regression_model.pkl`: selected classifier, vectorizers and k list. The app loads this.
- `logistic_regression_dev_results.csv`: all 48 configurations, dev metrics
- `logistic_regression_test_results.json`: test metrics and confusion matrix

## 2. `bilstm_train.py`

```bash
python bilstm_train.py --tokenizer char             # train one tokenizer, report dev metrics
python bilstm_train.py --tokenizer all              # train all four tokenizers
python bilstm_train.py --tokenizer char --test      # score the saved model on test, no training
python bilstm_train.py --quick                      # tiny smoke test
```

Tokenizers: `char`, `kmer` (6-mers), `bpe512`, `bpe4096`. Default `--tokenizer` is `bpe512`.

Settings (defaults): `--emb 64`, `--hidden 128`, `--layers 1`, `--dropout 0.3`, `--lr 1e-3`, `--batch 128`, `--epochs 30`, `--patience 4` (early stopping on dev loss).

To keep a tuning run from overwriting another, use `--tag`:

```bash
python bilstm_train.py --tokenizer char --lr 5e-4 --tag lr5e-4
```

Writes to `results/`, where `<name>` is `bilstm_<tokenizer>` with an optional `_<tag>`:

- `<name>.pt`: best checkpoint, with weights, tokenizer state and config. The app loads this.
- `<name>_dev_results.json`: dev metrics, history, parameter count and training time
- `<name>_test_results.json`: test metrics (only with `--test`)
- `bilstm_summary.csv`: one row per run, for comparing tokenizers

Use `--test` once per final model. It reads the saved checkpoint and does not train.

## 3. `dnabert2_frozen_train.py`

```bash
python dnabert2_frozen_train.py            # full run
python dnabert2_frozen_train.py --quick    # smoke test on a small subset
python dnabert2_frozen_train.py --batch 16 # smaller embedding batches, if memory is tight
```

What it does: embeds every sequence once with the frozen model, caches the embeddings, searches pooling (CLS or mean) and C on dev, then scores the selected head on test. The first run downloads `zhihan1996/DNABERT-2-117M` from Hugging Face.

Writes to `results/`:

- `dnabert2_frozen_head.pkl`: head, scaler and pooling choice. The app loads this.
- `dnabert2_frozen_dev_results.csv`: every (pooling, C) tried
- `dnabert2_frozen_test_results.json`: test metrics and confusion matrix
- `dnabert2_embeddings_{train,dev,test}.npz`: cached embeddings. A re-run reuses them.
- `dnabert2_frozen_train.log`: log from the run

## 4. `dnabert2_finetuned_train.py`: not runnable

Stub. Every function raises `NotImplementedError`. See [MODELS_IMPLEMENTATION_TODO.md](MODELS_IMPLEMENTATION_TODO.md) for what is needed. The group's fine-tuned run is in `../Alejandro/`.

## 5. `eda.py`

```bash
python eda.py
```

Writes the figures in `eda_plots/`. See [eda_plots/README.md](eda_plots/README.md).

## Order to run

1. `eda.py` (optional)
2. `logistic_regression_train.py`
3. `bilstm_train.py --tokenizer all`, then `--test` for each tokenizer
4. `dnabert2_frozen_train.py`
5. `streamlit run app.py`

## Common problems

**Out of memory in DNABERT-2 embedding:** lower `--batch` in `dnabert2_frozen_train.py`.

**Loss does not decrease in the BiLSTM:** check the learning rate. The default 1e-3 works here. Higher rates were not tested in this folder.

**A checkpoint is missing in the app:** check that the training run finished and wrote the file to `results/`. The app shows a "Could not load ..." warning for each checkpoint that failed.
