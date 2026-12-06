#!/usr/bin/env python3
"""
DNABERT-2 (117M) with full fine-tuning: every parameter (transformer backbone +
classification head) is trained on the promoter task, unlike dnabert2_frozen_train.py,
which only fits a logistic-regression head on frozen embeddings.

Improvements over v1:
  1. Layer-wise LR decay (LLRD): head uses base_lr, each lower transformer layer is
     scaled by llrd_factor (default 0.9), so pretrained lower layers change slowly.
  2. Lower default LR (2e-5) with higher weight decay (0.05).
  3. Early stopping on dev MCC instead of dev loss.
  4. Reverse complement augmentation: training set doubled by appending rev-comp of
     each sequence (--no-augment disables).
  5. Higher warmup ratio (0.10) and patience (3), more epochs (10).
  6. Label smoothing (0.1) in cross-entropy loss.
  7. Weight decay raised from 0.01 to 0.05.

The dev split is used only for early stopping (on dev MCC). The test set is scored
once, with the best-by-dev-MCC checkpoint.

Run (from Code/Dan):
    pixi run python dnabert2_finetuned_train.py            # full run
    pixi run python dnabert2_finetuned_train.py --quick    # smoke test on a tiny subset

Output files (results/):
    dnabert2_finetuned_state_dict.pt      best checkpoint (backbone + head), loaded by the app
    dnabert2_finetuned_test_results.json  test metrics, confusion matrix, hyperparameters
    dnabert2_finetuned_training_log.json  per-epoch train/dev loss and dev MCC
"""

import argparse
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score)
from torch import nn
from transformers import get_linear_schedule_with_warmup

from dnabert2_finetuned_model import (DNABERT2_NAME, MAX_LENGTH, get_device,
                                      load_pretrained_dnabert2_for_classification,
                                      tokenize_sequences)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path("../data/prom_300_all")
RESULTS_DIR = Path("results")
SEED = 42

_COMP_TABLE = str.maketrans("ACGTacgt", "TGCAtgca")


def rev_comp(seq: str) -> str:
    return seq[::-1].translate(_COMP_TABLE)


def augment_with_rev_comp(seqs: list[str], labels: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Double training data by appending the reverse complement of each sequence."""
    return seqs + [rev_comp(s) for s in seqs], np.concatenate([labels, labels])


def load_split(name: str) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    return df["sequence"].tolist(), df["label"].to_numpy()


def get_layerwise_optimizer(model, base_lr: float, weight_decay: float,
                            llrd_factor: float = 0.9) -> torch.optim.AdamW:
    """AdamW with layer-wise LR decay.

    The classification head uses base_lr. Each transformer encoder layer below it is
    multiplied by llrd_factor (depth increases toward the embeddings). Bias and
    LayerNorm parameters are excluded from weight decay throughout.
    """
    no_decay_suffixes = ("bias", "LayerNorm.weight")

    try:
        num_layers = len(model.bert.encoder.layer)
    except AttributeError:
        logger.warning("LLRD: could not find model.bert.encoder.layer; falling back to flat LR")
        return torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)

    def lr_for_name(name: str) -> float:
        if name.startswith("classifier"):
            return base_lr
        m = re.search(r"bert\.encoder\.layer\.(\d+)", name)
        if m:
            layer_idx = int(m.group(1))
            # layer (num_layers-1) is closest to head (depth=1), layer 0 is deepest
            depth = num_layers - layer_idx
            return base_lr * (llrd_factor ** depth)
        # embeddings, pooler, or anything else
        return base_lr * (llrd_factor ** (num_layers + 1))

    # Group parameters by (lr, apply_weight_decay) to minimise the number of groups
    from collections import defaultdict
    groups: dict[tuple[float, bool], list] = defaultdict(list)
    for name, param in model.named_parameters():
        lr = lr_for_name(name)
        apply_wd = not any(name.endswith(s) for s in no_decay_suffixes)
        groups[(lr, apply_wd)].append(param)

    param_groups = [
        {"params": params, "lr": lr, "weight_decay": weight_decay if apply_wd else 0.0}
        for (lr, apply_wd), params in groups.items()
    ]

    min_lr = min(g["lr"] for g in param_groups)
    max_lr = max(g["lr"] for g in param_groups)
    logger.info(f"LLRD: {len(param_groups)} param groups, lr range [{min_lr:.2e}, {max_lr:.2e}]")
    return torch.optim.AdamW(param_groups)


def iterate_batches(encodings: dict, labels: np.ndarray, tokenizer, batch_size: int,
                    device: str, shuffle: bool):
    """Yield (input_ids, attention_mask, labels) batches, dynamically padded per batch
    (encodings holds unpadded token-id lists, one per sequence, from tokenize_sequences)."""
    order = np.random.permutation(len(labels)) if shuffle else np.arange(len(labels))
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        batch_ids = [encodings["input_ids"][j] for j in idx]
        padded = tokenizer.pad({"input_ids": batch_ids}, return_tensors="pt")
        yield (padded["input_ids"].to(device), padded["attention_mask"].to(device),
               torch.as_tensor(labels[idx], dtype=torch.long).to(device))


def run_epoch(model, encodings, labels, tokenizer, batch_size, device, loss_fn,
              optimizer=None, scheduler=None, max_grad_norm=1.0):
    """One pass; trains if optimizer is given. Returns (mean loss, promoter probabilities)."""
    training = optimizer is not None
    model.train(training)
    total_loss, probs = 0.0, []
    for input_ids, attention_mask, y in iterate_batches(encodings, labels, tokenizer,
                                                        batch_size, device, shuffle=training):
        with torch.set_grad_enabled(training):
            out = model(input_ids, attention_mask=attention_mask)
            loss = loss_fn(out.logits, y)
        if training:
            assert optimizer is not None and scheduler is not None
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
        total_loss += loss.item() * len(y)
        probs.append(torch.softmax(out.logits, dim=-1)[:, 1].detach().cpu())
    return total_loss / len(labels), torch.cat(probs).numpy()


def compute_metrics(y_true, probs) -> dict:
    pred = (probs >= 0.5).astype(int)
    return {
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def build_hyperparameter_suffix(args) -> str:
    """Build a filename suffix from key hyperparameters to distinguish models."""
    parts = [
        f"e{args.epochs}",
        f"b{args.batch}",
        f"lr{args.lr:.0e}",
        f"wd{args.weight_decay:.2f}",
        f"llrd{args.llrd_factor:.2f}",
        f"ls{args.label_smoothing:.2f}",
        f"aug{'1' if args.augment else '0'}",
    ]
    return "_" + "_".join(parts)


def format_lr(lr: float) -> str:
    """Format learning rate for display (e.g., 2e-5 -> 2e-5)."""
    if lr >= 0.0001:
        return f"{lr:.0e}".replace('e-0', 'e-')
    return f"{lr:.0e}".replace('e-0', 'e-')


def update_model_registry(ckpt_path: Path, suffix: str, test_results: dict):
    """Append this model to the registry (or update if it already exists)."""
    registry_path = Path("../app/models/dan/dnabert2_finetuned_models.json")
    registry = {}
    if registry_path.exists():
        registry = json.loads(registry_path.read_text())

    hp = test_results["hyperparameters"]
    model_id = f"dnabert2_finetuned{suffix}"

    registry[model_id] = {
        "file": ckpt_path.name,
        "label": (f"Dan: DNABERT-2 (Fine-tuned) · "
                  f"epochs={hp['epochs']} · "
                  f"lr={format_lr(hp['learning_rate'])} · "
                  f"wd={hp['weight_decay']}"),
        "settings": (f"epochs={hp['epochs']}, batch_size={hp['batch_size']}, "
                     f"lr={format_lr(hp['learning_rate'])}, weight_decay={hp['weight_decay']}, "
                     f"lr_scheduler_decay={hp['llrd_factor']}, "
                     f"label_smoothing={hp['label_smoothing']}, "
                     f"augmentation={'on' if hp['rev_comp_augmentation'] else 'off'}"),
        "results_file": ckpt_path.with_suffix('.json').name.replace('state_dict', 'test_results'),
    }

    registry_path.write_text(json.dumps(registry, indent=2))
    logger.info(f"Updated registry: {registry_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.10)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=3, help="early stopping on dev MCC")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--llrd-factor", type=float, default=0.9,
                    help="per-layer LR decay factor (1.0 = flat LR)")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--augment", action="store_true",
                    help="double training data with reverse complement of each sequence")
    ap.add_argument("--quick", action="store_true", help="tiny subset smoke test")
    args = ap.parse_args()

    suffix = "_quick" if args.quick else build_hyperparameter_suffix(args)
    RESULTS_DIR.mkdir(exist_ok=True)
    ckpt_path = RESULTS_DIR / f"dnabert2_finetuned_state_dict{suffix}.pt"

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()
    logger.info(f"Device: {device}")

    # ── Load data ───────────────────────────────────────────────────────────
    train_seqs, y_train = load_split("train")
    val_seqs, y_val = load_split("dev")
    test_seqs, y_test = load_split("test")
    if args.quick:
        train_seqs, y_train = train_seqs[:200], y_train[:200]
        val_seqs, y_val = val_seqs[:50], y_val[:50]
        test_seqs, y_test = test_seqs[:50], y_test[:50]

    if args.augment:
        train_seqs, y_train = augment_with_rev_comp(train_seqs, y_train)
        logger.info(f"Rev-comp augmentation: training set doubled to {len(y_train):,} sequences")
    logger.info(f"Train: {len(y_train):,}  Dev: {len(y_val):,}  Test: {len(y_test):,}")

    # ── Load pretrained DNABERT-2 with a binary classification head ─────────
    logger.info(f"Loading pretrained {DNABERT2_NAME} ...")
    tokenizer, model = load_pretrained_dnabert2_for_classification(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  {n_params:,} trainable parameters")

    train_enc = tokenize_sequences(train_seqs, tokenizer)
    val_enc = tokenize_sequences(val_seqs, tokenizer)
    test_enc = tokenize_sequences(test_seqs, tokenizer)

    # ── Fine-tune ────────────────────────────────────────────────────────────
    steps_per_epoch = (len(y_train) + args.batch - 1) // args.batch
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    optimizer = get_layerwise_optimizer(model, base_lr=args.lr,
                                        weight_decay=args.weight_decay,
                                        llrd_factor=args.llrd_factor)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    logger.info(
        f"  Epochs {args.epochs}  batch {args.batch}  lr {args.lr}  "
        f"weight_decay {args.weight_decay}  llrd_factor {args.llrd_factor}  "
        f"label_smoothing {args.label_smoothing}  "
        f"warmup {warmup_steps}/{total_steps}  patience {args.patience} (on dev MCC)"
    )

    # Early stopping on dev MCC (higher is better)
    history, best_mcc, best_epoch, bad = [], -1.0, 0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, _ = run_epoch(model, train_enc, y_train, tokenizer, args.batch, device,
                               loss_fn, optimizer, scheduler, args.max_grad_norm)
        va_loss, va_probs = run_epoch(model, val_enc, y_val, tokenizer, args.batch, device,
                                      loss_fn)
        va_mcc = matthews_corrcoef(y_val, (va_probs >= 0.5).astype(int))
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                        "val_mcc": float(va_mcc)})
        logger.info(f"  epoch {epoch:2d}  train {tr_loss:.4f}  val {va_loss:.4f}  "
                    f"val MCC {va_mcc:.4f}  ({time.time()-t0:.0f}s)")
        if va_mcc > best_mcc:
            best_mcc, best_epoch, bad = va_mcc, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                logger.info("  early stopping")
                break
    seconds = time.time() - start

    # ── Reload best-by-dev-MCC checkpoint, report dev metrics ───────────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.to(device)
    _, va_probs = run_epoch(model, val_enc, y_val, tokenizer, args.batch, device, loss_fn)
    dev_metrics = compute_metrics(y_val, va_probs)
    logger.info(f"Selected epoch {best_epoch}, dev MCC {dev_metrics['mcc']:.4f}")

    # ── Single test-set evaluation ────────────────────────────────────────────
    _, test_probs = run_epoch(model, test_enc, y_test, tokenizer, args.batch, device, loss_fn)
    test_metrics = compute_metrics(y_test, test_probs)
    logger.info("=== Test set ===")
    for k in ("mcc", "accuracy", "f1", "roc_auc"):
        logger.info(f"  {k.upper()}: {test_metrics[k]:.4f}")
    (tn, fp), (fn, tp) = test_metrics["confusion_matrix"]
    logger.info(f"  TN={tn} FP={fp} FN={fn} TP={tp}")

    # ── Save results ──────────────────────────────────────────────────────────
    out = {
        "model": "DNABERT-2 (Full Fine-tuning v2)",
        "hyperparameters": {
            "pretrained_model": DNABERT2_NAME,
            "epochs": args.epochs,
            "batch_size": args.batch,
            "learning_rate": args.lr,
            "warmup_steps": warmup_steps,
            "max_grad_norm": args.max_grad_norm,
            "early_stopping_patience": args.patience,
            "early_stopping_criterion": "dev MCC",
            "max_length": MAX_LENGTH,
            "n_params": n_params,
            "weight_decay": args.weight_decay,
            "llrd_factor": args.llrd_factor,
            "label_smoothing": args.label_smoothing,
            "rev_comp_augmentation": args.augment,
        },
        "best_epoch": best_epoch,
        "dev_mcc": dev_metrics["mcc"],
        "train_seconds": seconds,
        "test_metrics": test_metrics,
    }
    (RESULTS_DIR / f"dnabert2_finetuned_test_results{suffix}.json").write_text(json.dumps(out, indent=2))
    (RESULTS_DIR / f"dnabert2_finetuned_training_log{suffix}.json").write_text(json.dumps(history, indent=2))
    logger.info(f"Saved checkpoint and results to {RESULTS_DIR}/")

    update_model_registry(ckpt_path, suffix, out)


if __name__ == "__main__":
    main()
