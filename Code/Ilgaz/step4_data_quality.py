"""Step 4 - Data quality audit of prom_300_all (Ilgaz).

Questions:
  1. Is the task balanced? (class balance per split and per negative recipe)
  2. How were the negatives built? (match each negative to a promoter by shared 15-letter blocks)
  3. Is sequence entropy a safe feature, or a shortcut that only exists because of how the
     negatives were built?
  4. How does a normal k-mer model do on each kind of negative?

Runs on a laptop in about a minute. Reads Dan's cleaned data in Code/data/prom_300_all.
Writes results/data_quality_*.csv and prints every number used in Data_quality_findings.md.

AI use: Claude helped write this script.
"""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score

DATA = Path(__file__).parent.parent / "data" / "prom_300_all"
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
BLOCK, NBLOCKS = 15, 20

splits = {s: pd.read_csv(DATA / f"{s}.csv") for s in ("train", "dev", "test")}
for s, d in splits.items():
    d["split"] = s
data = pd.concat(splits.values(), ignore_index=True)


# 1. Class balance ---------------------------------------------------------------------
print("== 1. Class balance (share of promoters)")
for s, d in splits.items():
    print(f"  {s:5s} n={len(d):6,d}  promoters={d.label.mean():.3f}")


# 2. Negative recipe -------------------------------------------------------------------
def blocks(seq):
    return [seq[i * BLOCK:(i + 1) * BLOCK] for i in range(NBLOCKS)]

index = defaultdict(list)                  # (block position, block text) -> promoter row ids
prom = data[data.label == 1]
for rid, seq in zip(prom.index, prom.sequence):
    for j, b in enumerate(blocks(seq)):
        index[(j, b)].append(rid)

def best_parent(seq):
    hits = Counter()
    for j, b in enumerate(blocks(seq)):
        hits.update(index.get((j, b), ()))
    if not hits:
        return None, 0
    rid, n = hits.most_common(1)[0]
    return rid, n

shared, parent_split = [], []
for seq in data.sequence:
    rid, n = best_parent(seq)
    shared.append(n)
    parent_split.append(data.at[rid, "split"] if rid is not None else None)
data["shared_blocks"] = shared
data["parent_split"] = parent_split

neg = data.label == 0
data["group"] = np.where(data.label == 1, "promoter",
                np.where(data.shared_blocks == 8, "hybrid (8 of 20 blocks kept)", "no parent"))
print("\n== 2. How the negatives were built (all splits)")
print(data[neg].shared_blocks.value_counts().sort_index().to_string())
print(data.group.value_counts().to_string())
print("\n  test hybrids by split of their parent promoter:")
print(data[(data.split == "test") & (data.group.str.startswith("hybrid"))].parent_split.value_counts().to_string())

print("\n  class balance if the negatives are split by recipe:")
tab = data.groupby(["split", "group"]).size().unstack(fill_value=0)
print(tab.to_string())
tab.to_csv(OUT / "data_quality_groups_by_split.csv")


# 3. Entropy ---------------------------------------------------------------------------
def kmer_entropy(seq, k):
    c = Counter(seq[i:i + k] for i in range(len(seq) - k + 1))
    p = np.array(list(c.values()), float) / sum(c.values())
    return float(-(p * np.log2(p)).sum())

data["H3"] = [kmer_entropy(s, 3) for s in data.sequence]
print("\n== 3. Trinucleotide entropy (bits; max for 298 windows is log2(64) = 6)")
print(data.groupby("group").H3.describe()[["mean", "std", "min", "50%", "max"]].round(3).to_string())

def entropy_rule(train_df):
    """One-feature logistic regression on entropy, fit on train."""
    return LogisticRegression().fit(train_df[["H3"]], train_df.label)

tr, dv, te = (data[data.split == s] for s in ("train", "dev", "test"))
clf = entropy_rule(tr)
rows = []
for name, d in (("dev", dv), ("test", te)):
    p = clf.predict_proba(d[["H3"]])[:, 1]
    rows.append({"model": "entropy only", "split": name,
                 "mcc": round(matthews_corrcoef(d.label, p >= 0.5), 4),
                 "auc": round(roc_auc_score(d.label, p), 4)})
print(pd.DataFrame(rows).to_string(index=False))

# Promoters vs the no-parent negatives only: does entropy still separate?
sub = te[te.group != "hybrid (8 of 20 blocks kept)"]
p = clf.predict_proba(sub[["H3"]])[:, 1]
print(f"  test, promoters vs no-parent negatives only: entropy AUC {roc_auc_score(sub.label, p):.3f}")


# 4. A normal k-mer model on each kind of negative -------------------------------------
vec = TfidfVectorizer(analyzer="char", ngram_range=(6, 6), lowercase=False)
lr = LogisticRegression(C=1.0, max_iter=3000).fit(vec.fit_transform(tr.sequence), tr.label)
te = te.copy()
te["pred"] = (lr.predict_proba(vec.transform(te.sequence))[:, 1] >= 0.5).astype(int)
print("\n== 4. TF-IDF 6-mer logistic regression on test, by group")
print(f"  overall test MCC {matthews_corrcoef(te.label, te.pred):.4f}")
by = te.groupby("group").apply(lambda g: pd.Series({"n": len(g), "correct": (g.pred == g.label).mean()}),
                               include_groups=False)
print(by.round(3).to_string())
by.to_csv(OUT / "data_quality_logreg_by_group.csv")

# Balanced re-score: promoters vs no-parent negatives, promoters subsampled to equal size
rng = np.random.default_rng(0)
np_neg = te[te.group == "no parent"]
pos = te[te.label == 1].sample(len(np_neg), random_state=0)
bal = pd.concat([pos, np_neg])
print(f"  balanced test (promoters vs no-parent, {len(np_neg)} each): MCC {matthews_corrcoef(bal.label, bal.pred):.4f}")

