# Model Tasks: Status and Remaining Work

Status as of 2026-12-08. For the overview, see [README.md](README.md). For what is built, see [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Status

| Model | Status | Files |
|---|---|---|
| Logistic regression | ✅ Done | `logistic_regression_train.py`, `logistic_regression_model.py` |
| BiLSTM (char, 6-mer, BPE-512, BPE-4096) | ✅ Done | `bilstm_train.py`, `bilstm_model.py` |
| DNABERT-2, frozen + logistic regression | ✅ Done | `dnabert2_frozen_train.py`, `dnabert2_frozen_model.py` |
| DNABERT-2, fully fine-tuned | ✅ Done | `dnabert2_finetuned_train.py`, `dnabert2_finetuned_model.py` |

## 1. Logistic regression: done

- Trained and searched on dev: 48 configurations.
- Selected: combined k=3–7, C=1.0, L1.
- Test scored once. Results in `results/logistic_regression_test_results.json`.
- Open: none in this folder.

## 2. BiLSTM: done

- Trained for four tokenizers. Test scored once per tokenizer with `--test`.
- Results in `results/bilstm_summary.csv` and the per-tokenizer JSON files.
- Open:
  - Dan's runs use one fixed setting. A tuning sweep is documented in `../Alejandro/`, not here. If the final report needs tuning evidence for this folder's runs, rerun with `--lr`, `--hidden` or `--tag`.
  - Each setting was run once. Repeated seeds would show how much the results vary.

## 3. DNABERT-2, frozen: done

- Embeddings cached; logistic regression head selected on dev (mean pooling, C = 0.001).
- Test scored once. Results in `results/dnabert2_frozen_test_results.json`.
- Open: none in this folder.

## 4. DNABERT-2, fully fine-tuned: done

Implemented with the following features:

1. **Model loading:** `AutoModelForSequenceClassification` with `zhihan1996/DNABERT-2-117M`, using the same workarounds as the frozen model for transformers 5 compatibility.
2. **Training loop:** Layer-wise learning rate decay (LLRD), AdamW optimizer, linear warmup (10% of steps), gradient clipping at 1.0, early stopping on dev MCC (not dev loss). Two variants trained with different weight decay settings (0.05 and 0.10).
3. **Checkpointing:** Best checkpoint saved and recorded in the training log. Two `.pt` files in `results/`.
4. **Model class:** Implements `predict`, `batch_predict`, and `explain` using Integrated Gradients (not token occlusion).
5. **Test:** Test set scored once per checkpoint variant. Results in `results/dnabert2_finetuned_test_results_*.json`.
6. **App integration:** Models loaded from Hugging Face (hosted at [alejandrog-alt/promoter-models](https://huggingface.co/alejandrog-alt/promoter-models)) and registered in `app.py`.

Training time: approximately 2–2.5 hours per variant on Apple Silicon MPS.

Best variant: weight decay 0.05, test MCC 0.868.

## 5. App

- The app registers all eight model entries: logistic regression, four BiLSTM variants, frozen DNABERT-2, and two fine-tuned DNABERT-2 variants (wd=0.05 and wd=0.10).
- Fine-tuned models are loaded from Hugging Face on startup.

## Checklist before the final report

- [x] Fine-tuned DNABERT-2 implementation complete.
- [x] All models integrated into the Streamlit app.
- [ ] Decide whether to add other explanations (e.g. Integrated Gradients variants).
- [ ] Confirm every number in `README.md` against the JSON and CSV files in `results/`.
