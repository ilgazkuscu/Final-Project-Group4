"""Rerun ALL my models with every setting I tried, on Dan's cleaned data, and save every model to files.

What it trains (38 models, with the same code and settings as my steps 2-6):
- Logistic regression: k = 3, 4, 5, 6 x counts / TF-IDF x C = 0.01, 0.1, 1.0    24 models  (~5 min)
- BPE tokenizers (512 and 4,096 tokens), trained again on the cleaned train set              (~1 min)
- BiLSTM: char, 6-mers, BPE 512, BPE 4096, plus my 3 tuning runs on char           7 models  (~1 h)
- DNABERT-2 frozen + logistic regression: C = 0.01, 0.1, 1.0                       3 models  (~15 min)
- DNABERT-2 fine-tuned: learning rate 2e-5, 3e-5, 5e-5, 8e-5                       4 models  (~2.5 h)
Every model is scored on dev and on test with my evaluate() from common.py.

Nothing in models/ or results/ is changed. Everything goes to clean_run/:
    clean_run/results/     results.csv, preds_*.csv and summary_all_models.csv (my new numbers)
    clean_run/alejandro_model_files/   every model + models.json + alejandro_models.py (the code that
                                       loads and runs them) + README.md  ->  give this folder to my classmate
    clean_run/embeddings/              DNABERT-2 vectors of the cleaned data (not needed to use the models)

Put alejandro_models.py next to this script. Run from Code/Alejandro (GPU; about 4 hours, so overnight is best):
    python run_all_clean.py --data "<folder with Dan's cleaned train/dev/test CSVs>" --quick   # 2-5 min check
    python run_all_clean.py --data "<same folder>"
    python run_all_clean.py --data "<same folder>" --only logreg bilstm     # only some parts
If it stops (error, laptop closed), run the same command again: finished models are skipped.
--quick uses a small sample and 1 epoch, and writes to clean_run_quick/ instead.
"""
import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

import common
from common import CODE_DIR, evaluate, load_dnabert, mean_pool

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PARTS = ["logreg", "bilstm", "frozen", "finetuned"]

# ---- every setting I tried (edit here if a run is missing) ----
LOGREG_K = [3, 4, 5, 6]
LOGREG_FEATURES = ["counts", "tfidf"]
LOGREG_C = [0.01, 0.1, 1.0]
BILSTM_RUNS = [  # name, tokenizer, embedding size, hidden size, learning rate (batch 64, <= 20 epochs, patience 3)
    ("bilstm_char", "char", 64, 128, 1e-3),
    ("bilstm_kmer", "kmer", 64, 128, 1e-3),
    ("bilstm_bpe512", "bpe512", 64, 128, 1e-3),
    ("bilstm_bpe4096", "bpe4096", 64, 128, 1e-3),
    ("bilstm_char_h256", "char", 64, 256, 1e-3),    # my tuning runs
    ("bilstm_char_lr2e-3", "char", 64, 128, 2e-3),
    ("bilstm_char_lr5e-4", "char", 64, 128, 5e-4),
]
FROZEN_C = [0.01, 0.1, 1.0]
FINETUNE_LRS = [2e-5, 3e-5, 5e-5, 8e-5]  # batch 32, <= 3 epochs, patience 1, warmup 10%
TOKENIZER_NAMES = {"char": "single letters", "kmer": "overlapping 6-letter chunks",
                   "bpe512": "BPE, 512 tokens", "bpe4096": "BPE, 4,096 tokens"}

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="folder with Dan's cleaned train, dev and test CSV files")
parser.add_argument("--only", nargs="+", choices=PARTS, default=PARTS, help="run only these parts")
parser.add_argument("--quick", action="store_true", help="small sample and 1 epoch, just to check the code runs")
args = parser.parse_args()

OUT = CODE_DIR / ("clean_run_quick" if args.quick else "clean_run")
RESULTS, APP, EMB = OUT / "results", OUT / "alejandro_model_files", OUT / "embeddings"
for folder in (RESULTS, APP, EMB):
    folder.mkdir(parents=True, exist_ok=True)
common.RESULTS_DIR = RESULTS  # evaluate() now writes to clean_run/results, not to results/


# ---------------------------------------------------------------- data
def load_clean(folder):
    """Find the train, dev and test CSV files in Dan's folder (columns: sequence, label)."""
    folder = Path(folder)
    csvs = sorted(folder.glob("*.csv"))
    out = []
    for split, words in [("train", ["train"]), ("dev", ["dev", "val"]), ("test", ["test"])]:
        hits = [p for p in csvs if any(w in p.stem.lower() for w in words)]
        if len(hits) != 1:
            sys.exit(f"Can't tell which file is the {split} set in {folder}. CSV files: {[p.name for p in csvs]}")
        df = pd.read_csv(hits[0])
        if not {"sequence", "label"} <= set(df.columns):
            sys.exit(f"{hits[0].name} needs the columns 'sequence' and 'label' (it has {list(df.columns)})")
        print(f"{split}: {hits[0].name}, {len(df):,} rows")
        out.append(df[["sequence", "label"]].reset_index(drop=True))
    return out


train, dev, test = load_clean(args.data)
if args.quick:
    train, dev, test = (df.sample(min(n, len(df)), random_state=0).reset_index(drop=True)
                        for df, n in [(train, 600), (dev, 150), (test, 150)])
SPLITS = {"train": train, "dev": dev, "test": test}
DATA_NAME = Path(args.data).name + (" (quick sample)" if args.quick else "")

# ---------------------------------------------------------------- list of finished models (models.json)
MANIFEST = APP / "models.json"
entries = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def done(name):
    return name in entries and (APP / entries[name]["file"]).exists()


def add(name, kind, file, label, settings, dev_row, test_row):
    entries[name] = {"kind": kind, "file": file, "label": label, "settings": settings, "data": DATA_NAME,
                     "dev_mcc": dev_row["mcc"], "test_mcc": test_row["mcc"]}
    MANIFEST.write_text(json.dumps(entries, indent=2))


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def seed():
    torch.manual_seed(0)
    np.random.seed(0)


# ---------------------------------------------------------------- 1. logistic regression (step 2)
def part_logreg():
    for k in LOGREG_K:
        for features in LOGREG_FEATURES:
            for C in LOGREG_C:
                name = f"logreg_{features}_k{k}_C{C}"
                if done(name):
                    continue
                vectorizer = (CountVectorizer if features == "counts" else TfidfVectorizer)(
                    analyzer="char", ngram_range=(k, k), lowercase=False)
                model = make_pipeline(vectorizer, MaxAbsScaler(), LogisticRegression(C=C, max_iter=2000))
                start = time.time()
                model.fit(train.sequence, train.label)
                seconds = time.time() - start
                n_params = model[-1].coef_.size + 1
                d = evaluate(name, dev.label, model.predict_proba(dev.sequence)[:, 1], "dev", seconds, n_params)
                t = evaluate(name, test.label, model.predict_proba(test.sequence)[:, 1], "test", seconds, n_params)
                joblib.dump(model, APP / f"{name}.joblib")
                kind = "TF-IDF" if features == "tfidf" else "counts"
                add(name, "logreg", f"{name}.joblib", f"Alejandro · LogReg · {kind} · k={k} · C={C}",
                    f"{kind} of overlapping {k}-letter chunks + logistic regression, C = {C}", d, t)


# ---------------------------------------------------------------- 2. BPE tokenizers (step 3) + BiLSTM (step 4)
def part_bpe():
    from tokenizers import Tokenizer, models, trainers
    for vocab_size in [512, 4096]:
        path = APP / f"bpe{vocab_size}.json"
        if path.exists():
            continue
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["[PAD]", "[UNK]"],
                                      initial_alphabet=list("ACGT"), show_progress=False)
        tokenizer.train_from_iterator(train.sequence, trainer)  # cleaned train split only
        tokenizer.save(str(path))
        print(f"Saved {path.name}")


def part_bilstm():
    import step4_bilstm as s4
    s4.MODELS_DIR = APP  # make_encoder() reads the new BPE files from the new folder
    part_bpe()
    max_epochs, patience, batch = (1 if args.quick else 20), 3, 64
    for name, tok, emb, hidden, lr in BILSTM_RUNS:
        if done(name):
            continue
        print(f"\n=== {name} ===")
        seed()
        encode, vocab_size = s4.make_encoder(tok)
        X = {s: [encode(seq)[0] for seq in df.sequence] for s, df in SPLITS.items()}
        y = {s: df.label.values for s, df in SPLITS.items()}
        model = s4.BiLSTM(vocab_size, emb, hidden).to(s4.DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        path = APP / f"{name}.pt"
        settings = {"tokenizer": tok, "emb": emb, "hidden": hidden, "lr": lr, "batch": batch,
                    "epochs": max_epochs, "patience": patience}

        best_loss, bad_epochs, start = float("inf"), 0, time.time()
        for epoch in range(1, max_epochs + 1):
            train_loss, _ = s4.run_epoch(model, X["train"], y["train"], batch, optimizer)
            dev_loss, _ = s4.run_epoch(model, X["dev"], y["dev"], batch)
            print(f"epoch {epoch}: train loss {train_loss:.4f} | dev loss {dev_loss:.4f}")
            if dev_loss < best_loss:
                best_loss, bad_epochs = dev_loss, 0
                torch.save({"state": model.state_dict(), "args": settings, "vocab_size": vocab_size}, path)
            else:
                bad_epochs += 1
                if bad_epochs == patience:
                    print("Early stopping: dev loss stopped improving")
                    break
        seconds = time.time() - start

        model.load_state_dict(torch.load(path)["state"])
        n_params = sum(p.numel() for p in model.parameters())
        d = evaluate(name, y["dev"], s4.run_epoch(model, X["dev"], y["dev"], batch)[1], "dev", seconds, n_params)
        t = evaluate(name, y["test"], s4.run_epoch(model, X["test"], y["test"], batch)[1], "test", seconds, n_params)
        lr_text = f"{lr:.0e}".replace("e-0", "e-")  # 0.002 -> 2e-3
        changed = [f"emb {emb}"] * (emb != 64) + [f"hidden {hidden}"] * (hidden != 128) + [f"lr {lr_text}"] * (lr != 1e-3)
        add(name, "bilstm", path.name, " · ".join([f"Alejandro · BiLSTM · {tok}", *changed]),
            f"BiLSTM, tokens = {TOKENIZER_NAMES[tok]}; embedding {emb}, hidden {hidden}, learning rate {lr_text}", d, t)
        del model, optimizer
        free_gpu()


# ---------------------------------------------------------------- 3. DNABERT-2 frozen + logistic regression (step 5)
@torch.no_grad()
def embed(bert, tokenizer, sequences, batch=64):
    vectors = []
    for i in range(0, len(sequences), batch):
        enc = tokenizer(sequences[i:i + batch], padding=True, return_tensors="pt")
        ids, mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
        vectors.append(mean_pool(bert(ids, attention_mask=mask)[0], mask).cpu())
    return torch.cat(vectors).numpy()


def part_frozen():
    names = {C: f"dnabert2_frozen_logreg_C{C}" for C in FROZEN_C}
    if all(done(n) for n in names.values()):
        return
    missing = [s for s in SPLITS if not (EMB / f"dnabert2_embeddings_{s}.npy").exists()]
    if missing:
        tokenizer, bert = load_dnabert()
        bert = bert.to(DEVICE).eval()
        for s in missing:
            print(f"Embedding {s} ({len(SPLITS[s]):,} sequences) on {DEVICE}...")
            np.save(EMB / f"dnabert2_embeddings_{s}.npy", embed(bert, tokenizer, SPLITS[s].sequence.tolist()))
        del bert
        free_gpu()
    X = {s: np.load(EMB / f"dnabert2_embeddings_{s}.npy") for s in SPLITS}

    for C, name in names.items():
        if done(name):
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        start = time.time()
        model.fit(X["train"], train.label)
        seconds = time.time() - start
        n_params = model[-1].coef_.size + 1  # trainable weights only (DNABERT-2 stays frozen)
        d = evaluate(name, dev.label, model.predict_proba(X["dev"])[:, 1], "dev", seconds, n_params)
        t = evaluate(name, test.label, model.predict_proba(X["test"])[:, 1], "test", seconds, n_params)
        joblib.dump(model, APP / f"{name}.joblib")
        add(name, "dnabert2_frozen", f"{name}.joblib", f"Alejandro · DNABERT-2 frozen · C={C}",
            f"Pretrained DNABERT-2 (not changed) -> 768 numbers -> logistic regression, C = {C}", d, t)


# ---------------------------------------------------------------- 4. DNABERT-2 fine-tuned (step 6)
def part_finetuned():
    import step6_dnabert_finetune as s6
    from transformers import get_linear_schedule_with_warmup
    max_epochs, patience, batch = (1 if args.quick else 3), 1, 32
    for lr in FINETUNE_LRS:
        tag = f"lr{lr:.0e}".replace("e-0", "e-")  # 5e-05 -> lr5e-5
        name = f"dnabert2_finetuned_{tag}"
        if done(name):
            continue
        print(f"\n=== {name} ===")
        seed()
        tokenizer, bert = load_dnabert()
        model = s6.DNABertClassifier(bert).to(s6.DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max_epochs * int(np.ceil(len(train) / batch))
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
        path = APP / f"{name}.pt"

        best_loss, bad_epochs, start = float("inf"), 0, time.time()
        for epoch in range(1, max_epochs + 1):
            train_loss, _ = s6.run_epoch(model, train, tokenizer, batch, optimizer, scheduler)
            dev_loss, _ = s6.run_epoch(model, dev, tokenizer, batch)
            print(f"epoch {epoch}: train loss {train_loss:.4f} | dev loss {dev_loss:.4f} | {time.time() - start:.0f}s")
            if dev_loss < best_loss:
                best_loss, bad_epochs = dev_loss, 0
                torch.save(model.state_dict(), path)
            else:
                bad_epochs += 1
                if bad_epochs == patience:
                    print("Early stopping: dev loss stopped improving")
                    break
        seconds = time.time() - start

        model.load_state_dict(torch.load(path))
        n_params = sum(p.numel() for p in model.parameters())
        d = evaluate(name, dev.label, s6.run_epoch(model, dev, tokenizer, batch)[1], "dev", seconds, n_params)
        t = evaluate(name, test.label, s6.run_epoch(model, test, tokenizer, batch)[1], "test", seconds, n_params)
        add(name, "dnabert2_finetuned", path.name, f"Alejandro · DNABERT-2 fine-tuned · lr {tag[2:]}",
            f"All DNABERT-2 weights fine-tuned, learning rate {tag[2:]}", d, t)
        del model, optimizer, scheduler, bert
        free_gpu()


# ---------------------------------------------------------------- run
for part in PARTS:
    if part in args.only:
        print(f"\n########## {part} ##########")
        {"logreg": part_logreg, "bilstm": part_bilstm, "frozen": part_frozen, "finetuned": part_finetuned}[part]()

# Mark the best model on dev in each group (logreg, bilstm, frozen, fine-tuned)
for kind in {e["kind"] for e in entries.values()}:
    group = {n: e for n, e in entries.items() if e["kind"] == kind}
    best = max(group, key=lambda n: group[n]["dev_mcc"])
    for n in group:
        entries[n]["best_on_dev"] = n == best
MANIFEST.write_text(json.dumps(entries, indent=2))

# 200 test rows + my saved test predictions, for `python alejandro_models.py --check`
pick = np.random.RandomState(0).choice(len(test), min(200, len(test)), replace=False)
check = pd.DataFrame({"sequence": test.sequence.values[pick], "label": test.label.values[pick]})
for name in entries:
    preds = RESULTS / f"preds_{name}_test.csv"
    if preds.exists():
        check[name] = pd.read_csv(preds).prob.values[pick]
check.to_csv(APP / "check_rows.csv", index=False)

summary = pd.DataFrame([{"model": n, "group": e["kind"], "dev_mcc": e["dev_mcc"], "test_mcc": e["test_mcc"],
                         "best_on_dev": e["best_on_dev"]} for n, e in entries.items()])
summary.to_csv(RESULTS / "summary_all_models.csv", index=False)
pd.set_option("display.width", 200)
print(f"\n{len(entries)} models finished (data: {DATA_NAME}):")
print(summary.to_string(index=False))
# The code that loads and runs the models goes in the same folder, so the folder is all my classmate needs
# My copy of DNABERT-2 (the one common.py loads). It works on Windows without triton, so the
# DNABERT-2 models don't need Hugging Face. About 470 MB, copied once.
dnabert_copy = Path(getattr(common, "DNABERT_NAME", ""))
if not (dnabert_copy / "config.json").exists():
    dnabert_copy = common.MODELS_DIR / "dnabert2_hf"
if (dnabert_copy / "config.json").exists():
    if not (APP / "dnabert2_hf" / "config.json").exists():
        print(f"\nCopying DNABERT-2 from {dnabert_copy} (about 470 MB)...")
        shutil.copytree(dnabert_copy, APP / "dnabert2_hf", dirs_exist_ok=True)
else:
    print("\nWARNING: no local DNABERT-2 copy found; the DNABERT-2 models will download it from Hugging Face")
loader = Path(__file__).parent / "alejandro_models.py"
if loader.exists():
    shutil.copy2(loader, APP / loader.name)
else:
    print(f"\nWARNING: {loader.name} not found next to this script; copy it into {APP} yourself")
(APP / "README.md").write_text(f"""# Alejandro's models ({len(entries)} models, trained on {DATA_NAME})

Each model file only stores the learned weights. `alejandro_models.py` has the code that loads them,
turns the letters into tokens and runs the model. Keep it in this folder.

```python
from alejandro_models import load_alejandro_models   # run from this folder, or add it to sys.path

models, problems = load_alejandro_models()            # nothing heavy is loaded yet
for m in models:
    print(m.name, m.label, m.dev_mcc, m.test_mcc)
m = models[0]
m.predict("ACGT...")                  # {{"prediction": 1, "probability": 0.97}}  (1 = promoter)
m.batch_predict(["ACGT...", "TTGA..."])   # DataFrame: sequence, prediction, probability
```

Command line, in this folder:
- `python alejandro_models.py --list` lists the models with their dev and test MCC
- `python alejandro_models.py --check` checks that they give the same predictions as in my runs
- `python alejandro_models.py --model bilstm_char ACGT...` classifies a sequence

The DNABERT-2 models use the copy of DNABERT-2 in `dnabert2_hf/` (no download needed, and it works on
Windows without triton). If a DNABERT-2 model gives a triton error, run `pip uninstall triton`: DNABERT-2
then uses normal PyTorch attention.

Packages: torch, transformers, tokenizers, scikit-learn, joblib, pandas, numpy, einops.
""", encoding="utf-8")
print(f"\nResults: {RESULTS}\nModel files: {APP}  ->  give this folder to my classmate")
