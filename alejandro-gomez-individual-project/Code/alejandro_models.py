"""Load and run Alejandro's saved models (no training). Works in any app or script.

This file lives in the alejandro_model_files folder made by run_all_clean.py, next to the model files
and models.json (the list of models). Each model is loaded the first time it is used.

In Python:
    from alejandro_models import load_alejandro_models
    models, problems = load_alejandro_models()       # or load_alejandro_models("path/to/the/folder")
    m = models[0]
    m.name, m.label, m.details, m.dev_mcc, m.test_mcc
    m.predict("ACGT...")                             # {"prediction": 1, "probability": 0.97}  (1 = promoter)
    m.batch_predict(["ACGT...", "TTGA..."])          # DataFrame: sequence, prediction, probability
    m.predict_with_features("ACGT...")               # logistic regression: prediction + top k-mers
    m.explain("ACGT...")                             # BiLSTM / DNABERT-2: importance of each letter

Command line (in this folder):
    python alejandro_models.py --list                          # all models with dev and test MCC
    python alejandro_models.py ACGT...                         # best model on dev
    python alejandro_models.py --model bilstm_char ACGT...     # one model (names from --list)
    python alejandro_models.py --check                         # same predictions as my test runs?
"""
import argparse
import gc
import itertools
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

FOLDER = Path(__file__).parent  # the folder with the model files and models.json
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DNABERT_HUB = "zhihan1996/DNABERT-2-117M"  # only used if the folder has no dnabert2_hf copy
THRESHOLD = 0.5   # P(promoter) >= 0.5 -> PROMOTER, same as in my scores
PAD, UNK = 0, 1   # BiLSTM special token ids


def clean(seq):
    return str(seq).upper().replace(" ", "").replace("\n", "").replace("\r", "")


# ---------------------------------------------------------------- BiLSTM (same code as step4_bilstm.py)
def make_encoder(name, folder, k=6):
    """encode(seq) -> token ids, exactly as in training."""
    if name == "char":
        vocab = {c: i + 2 for i, c in enumerate("ACGT")}
        return lambda seq: [vocab.get(c, UNK) for c in seq]
    if name == "kmer":
        kmers = ["".join(p) for p in itertools.product("ACGT", repeat=k)]
        vocab = {kmer: i + 2 for i, kmer in enumerate(kmers)}
        return lambda seq: [vocab.get(seq[i:i + k], UNK) for i in range(len(seq) - k + 1)]
    from tokenizers import Tokenizer
    bpe = Tokenizer.from_file(str(Path(folder) / f"{name}.json"))  # bpe512 or bpe4096
    return lambda seq: bpe.encode(seq).ids


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim=64, hidden=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, ids):
        lengths = (ids != PAD).sum(1).clamp(min=1).cpu()
        x = pack_padded_sequence(self.embedding(ids), lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(x)
        h = torch.cat([h[-2], h[-1]], dim=1)
        return self.out(h).squeeze(1)


# ---------------------------------------------------------------- DNABERT-2 (same code as steps 5 and 6)
def dnabert_source(folder):
    """My copy of DNABERT-2 in the folder (works on Windows without triton), else Hugging Face."""
    local = Path(folder) / "dnabert2_hf"
    return str(local) if (local / "config.json").exists() else DNABERT_HUB


def load_dnabert(name=DNABERT_HUB):
    """Pretrained DNABERT-2 tokenizer and base model."""
    from transformers import AutoModel, AutoTokenizer, BertConfig

    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    # Passing the config avoids a known "config_class is not consistent" loading error.
    config = BertConfig.from_pretrained(name)
    bert = AutoModel.from_pretrained(name, trust_remote_code=True, config=config)
    return tokenizer, bert


@lru_cache(maxsize=2)
def pretrained_dnabert(source):
    """One shared copy of the unchanged DNABERT-2 for all the frozen models."""
    tokenizer, bert = load_dnabert(source)
    return tokenizer, bert.to(DEVICE).eval()


def mean_pool(hidden, mask):
    """Average the token vectors of each sequence, ignoring padding (same as in training)."""
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)


class DNABertClassifier(nn.Module):
    """Same layers as in step6_dnabert_finetune.py, so the saved weights fit."""

    def __init__(self, bert):
        super().__init__()
        self.bert = bert
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(bert.config.hidden_size, 1))

    def forward(self, ids, mask):
        hidden = self.bert(ids, attention_mask=mask)[0]
        return self.head(mean_pool(hidden, mask)).squeeze(1)


# ---------------------------------------------------------------- loaders: file -> function(sequences) -> logits
# A logit is the model's score before the sigmoid: P(promoter) = 1 / (1 + exp(-logit)).
def load_logreg(path, folder):
    pipeline = joblib.load(path)
    run = lambda seqs: pipeline.decision_function(seqs)
    run.pipeline = pipeline  # kept for the k-mer table
    return run


def load_bilstm(path, folder):
    # my own file: a dict with the weights and the training settings
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    settings = ckpt["args"]
    net = BiLSTM(ckpt["vocab_size"], settings["emb"], settings["hidden"])
    net.load_state_dict(ckpt["state"])
    net.to(DEVICE).eval()
    encode = make_encoder(settings["tokenizer"], folder)

    @torch.no_grad()
    def run(seqs, batch_size=256):
        logits = []
        for i in range(0, len(seqs), batch_size):
            ids_list = [encode(s) or [UNK] for s in seqs[i:i + batch_size]]
            ids = torch.full((len(ids_list), max(map(len, ids_list))), PAD)
            for row, x in enumerate(ids_list):
                ids[row, :len(x)] = torch.tensor(x)
            logits.extend(net(ids.to(DEVICE)).float().cpu().tolist())
        return logits
    return run


def load_frozen(path, folder):
    head = joblib.load(path)
    tokenizer, bert = pretrained_dnabert(dnabert_source(folder))

    @torch.no_grad()
    def run(seqs, batch_size=32):
        vectors = []
        for i in range(0, len(seqs), batch_size):
            enc = tokenizer(seqs[i:i + batch_size], padding=True, return_tensors="pt")
            ids, mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
            vectors.append(mean_pool(bert(ids, attention_mask=mask)[0], mask).float().cpu())
        return head.decision_function(torch.cat(vectors).numpy())
    return run


def load_finetuned(path, folder):
    tokenizer, bert = load_dnabert(dnabert_source(folder))
    model = DNABertClassifier(bert)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE).eval()

    @torch.no_grad()
    def run(seqs, batch_size=32):
        logits = []
        for i in range(0, len(seqs), batch_size):
            enc = tokenizer(seqs[i:i + batch_size], padding=True, return_tensors="pt")
            logits.extend(model(enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)).float().cpu().tolist())
        return logits
    return run


LOADERS = {"logreg": load_logreg, "bilstm": load_bilstm,
           "dnabert2_frozen": load_frozen, "dnabert2_finetuned": load_finetuned}

# Memory: each DNABERT-2 model needs about 0.5 GB, and free online servers have little memory.
# So only ONE of my DNABERT-2 models is kept loaded; choosing another one unloads the previous one.
BIG_KINDS = {"dnabert2_frozen", "dnabert2_finetuned"}
_loaded_big = []


# ---------------------------------------------------------------- one object per model
class AlejandroModel:
    """predict(sequence) and batch_predict(sequences), like the other models in the team app.

    Explanations (the same displays as the team app):
    - logistic regression: predict_with_features() -> the k-mers that push toward or away from promoter
    - BiLSTM and DNABERT-2: explain() -> one importance score per letter (in-silico mutagenesis)
    """

    def __init__(self, name, entry, folder=FOLDER):
        self.name, self.entry, self.folder = name, entry, Path(folder)
        self.label = entry["label"] + (" ★ best on dev" if entry.get("best_on_dev") else "")
        self.details = entry["settings"]
        self.data = entry.get("data")
        self.dev_mcc, self.test_mcc = entry["dev_mcc"], entry["test_mcc"]
        self.supports_features = entry["kind"] == "logreg"  # the team app then shows the k-mer table
        self._run = None  # loaded the first time it is needed

    def logits(self, sequences):
        if self._run is None:
            if self.entry["kind"] in BIG_KINDS:
                for other in list(_loaded_big):
                    other.unload()
            self._run = LOADERS[self.entry["kind"]](self.folder / self.entry["file"], self.folder)
            if self.entry["kind"] in BIG_KINDS:
                _loaded_big.append(self)
        return np.asarray(self._run(list(sequences)), dtype=float)

    def predict_proba(self, sequences):
        return 1 / (1 + np.exp(-self.logits(sequences)))

    def unload(self):
        self._run = None
        if self in _loaded_big:
            _loaded_big.remove(self)
        if self.entry["kind"] == "dnabert2_frozen":
            pretrained_dnabert.cache_clear()  # also free the shared pretrained DNABERT-2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def predict(self, sequence):
        p = float(self.predict_proba([clean(sequence)])[0])
        return {"prediction": int(p >= THRESHOLD), "probability": p}

    def batch_predict(self, sequences):
        seqs = [clean(s) for s in sequences]
        probs = [float(p) for p in self.predict_proba(seqs)] if seqs else []
        return pd.DataFrame({
            "sequence": seqs,
            "prediction": [int(p >= THRESHOLD) for p in probs],
            "probability": probs,
        })

    def predict_with_features(self, sequence, top_n=15):
        """Logistic regression only: prediction + the k-mers with the largest contributions.

        contribution = k-mer value (TF-IDF or count) x weight, and
        logit = intercept + sum of all contributions (so the table is the exact explanation).
        """
        seq = clean(sequence)
        result = self.predict(seq)
        pipeline = self._run.pipeline  # loaded by predict() above
        vectorizer, scaler, lr = pipeline[0], pipeline[1], pipeline[-1]
        x = vectorizer.transform([seq]).tocsr()
        weights = lr.coef_[0] / scaler.scale_  # the scaler only divides each feature by a constant
        kmers = vectorizer.get_feature_names_out()
        rows = [{"kmer": kmers[j], "tfidf": float(v), "coef": float(weights[j]),
                 "contribution": float(v * weights[j])} for j, v in zip(x.indices, x.data)]
        rows.sort(key=lambda r: -abs(r["contribution"]))
        for r in rows:
            r["direction"] = "supports" if r["contribution"] > 0 else "opposes"
        result.update(top_contributing=rows[:top_n], total_features_present=len(rows))
        return result

    def explain(self, sequence, batch_size=None):
        """In-silico mutagenesis: change each letter to each of the other 3 letters and measure how
        much the logit drops. Positive = the letter supports PROMOTER; negative = it opposes it."""
        seq = clean(sequence)
        original = self.logits([seq])[0]
        mutants, position = [], []
        for i, letter in enumerate(seq):
            for other in "ACGT":
                if other != letter:
                    mutants.append(seq[:i] + other + seq[i + 1:])
                    position.append(i)
        drop = original - self.logits(mutants)
        per_base = np.zeros(len(seq))
        count = np.zeros(len(seq))
        np.add.at(per_base, position, drop)
        np.add.at(count, position, 1)
        return {"per_base": (per_base / np.maximum(count, 1)).tolist(), "covered": len(seq)}


def load_alejandro_models(folder=FOLDER, only=None):
    """Returns (list of models, list of problems). Nothing heavy is loaded here.
    only: optional list of model names to use (the others are skipped, with no warning)."""
    folder = Path(folder)
    manifest = folder / "models.json"
    if not manifest.exists():
        return [], [f"Alejandro's models: {manifest} not found"]
    models, problems = [], []
    for name, entry in json.loads(manifest.read_text()).items():
        if only is not None and name not in only:
            continue
        needed = [entry["file"]]
        if entry["kind"] == "bilstm" and "bpe" in name:
            needed.append(f"{name.split('_')[1]}.json")  # bilstm_bpe512 -> bpe512.json
        missing = [f for f in needed if not (folder / f).exists()]
        if missing:
            problems.append(f"{entry['label']}: missing {', '.join(missing)}")
        else:
            models.append(AlejandroModel(name, entry, folder))
    return models, problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify DNA sequences with my saved models.")
    parser.add_argument("sequences", nargs="*", help="one or more DNA sequences (300 letters each)")
    parser.add_argument("--model", help="model name from --list, or 'all' (default: best on dev)")
    parser.add_argument("--folder", default=str(FOLDER), help="folder with my model files")
    parser.add_argument("--list", action="store_true", help="list my models")
    parser.add_argument("--check", action="store_true",
                        help="compare with my saved test predictions (check_rows.csv)")
    args = parser.parse_args()
    models, problems = load_alejandro_models(args.folder)
    for p in problems:
        print("WARNING:", p)
    by_name = {m.name: m for m in models}
    if not models:
        raise SystemExit("No models found.")

    if args.list:
        print(pd.DataFrame([{"name": m.name, "dev MCC": m.dev_mcc, "test MCC": m.test_mcc,
                             "best on dev": "★" if m.entry.get("best_on_dev") else ""} for m in models])
              .to_string(index=False))
    elif args.check:
        rows = pd.read_csv(Path(args.folder) / "check_rows.csv")
        print(f"Checking {len(rows)} test rows against my saved test predictions:")
        n_ok = 0
        for m in models:
            if m.name not in rows:
                print(f"  {m.name:28s} no saved predictions to compare with")
                continue
            p = np.asarray(m.predict_proba(rows.sequence.tolist()), dtype=float)
            m.unload()  # free memory before the next model
            diff = np.abs(p - rows[m.name].values).max()
            same = ((p >= THRESHOLD) == (rows[m.name].values >= THRESHOLD)).mean()
            ok = same == 1 and diff < 1e-3
            n_ok += ok
            print(f"  {m.name:28s} {'OK' if ok else 'DIFFERENT':9s} largest difference {diff:.1e}, same label {same:.1%}")
        print(f"{n_ok} of {len(models)} models OK")
    elif not args.sequences:
        parser.error("give at least one sequence, or use --list / --check")
    else:
        if args.model == "all":
            chosen = models
        elif args.model:
            if args.model not in by_name:
                parser.error(f"unknown model {args.model!r}; see --list")
            chosen = [by_name[args.model]]
        else:
            chosen = [max(models, key=lambda m: m.dev_mcc)]
        for m in chosen:
            for seq in args.sequences:
                r = m.predict(seq)
                label = "PROMOTER" if r["prediction"] == 1 else "NOT PROMOTER"
                print(f"{m.name:28s} {label:13s} P(promoter) = {r['probability']:.3f}  ({len(clean(seq))} letters)")
            if len(chosen) > 1:
                m.unload()
