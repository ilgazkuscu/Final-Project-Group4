# Data quality findings (step 4, Ilgaz)

Script: `step4_data_quality.py` (about 15 s on a laptop, scikit-learn only). Reads Dan's cleaned data. Outputs: `results/data_quality_groups_by_split.csv`, `results/data_quality_logreg_by_group.csv`.

## Where the data comes from

- **Task:** `prom_300_all` from the GUE benchmark released with DNABERT-2 (Zhou et al., 2024). Uncleaned split sizes in the paper: 47,356 / 5,920 / 5,920.
- **Positives:** human promoters from EPDnew (Dreos et al., 2013), cut from -249 to +50 around the transcription start site. So the TSS is position 250 in every positive.
- **Negatives:** the DNABERT-2 paper only says "randomly substituted sequences" (and TATA-containing sequences for the TATA subset). The recipe it follows is DeePromoter's (Oubounyt et al., 2019): split each promoter into 20 pieces, replace 12 at random, keep 8 in place. DeePromoter's stated goal was a harder negative set that forces the model past easy promoter features.

## 1. Class balance: fine at the label level, not at the recipe level

| Split | Rows | Promoters |
|---|---|---|
| Train | 47,231 | 49.9% |
| Dev | 5,878 | 49.6% |
| Test | 5,898 | 50.2% |

The labels are balanced, so accuracy and MCC are not distorted by class imbalance. The imbalance is hidden inside the negative class:

| Split | Promoters | Hybrid negatives (8 of 20 blocks kept) | No-parent negatives |
|---|---|---|---|
| Train | 23,586 | 21,242 | 2,403 |
| Dev | 2,913 | 2,665 | 300 |
| Test | 2,963 | 2,625 | 310 |

About 90% of negatives are hybrids and only 10% look like other real DNA. One overall MCC averages over two very different tests.

## 2. The hybrids are an exact recipe match

For every negative I searched for the promoter that shares the most 15-letter blocks at the same positions. 26,532 negatives share **exactly 8** blocks with one promoter, which is the DeePromoter recipe. 2,907 share none, and almost none share 1 to 7.

Test hybrids mostly come from **train** promoters (2,091 of 2,625). A model that memorizes train promoters has already seen 40% of each of these negatives.

## 3. Entropy is a shortcut, not a safe feature

Trinucleotide entropy (bits, maximum about 5.93 for random letters at this length):

| Group | Mean | Std |
|---|---|---|
| Hybrid negatives | 5.774 | 0.071 |
| No-parent negatives | 5.574 | 0.170 |
| Promoters | 5.450 | 0.273 |

- A one-feature logistic regression on entropy, fit on train, scores **test MCC 0.639, ROC-AUC 0.900**. No biology, no motifs.
- It works because 60% of each hybrid is uniform random letters, which push entropy toward the maximum. Real DNA, promoter or not, is less random.
- On promoters vs the **no-parent** negatives only, entropy drops to **AUC 0.603**. The feature mostly measures "was this sequence randomized", not "is this a promoter".

So entropy is unsafe as a promoter feature. It is safe and useful as a **diagnostic**: if a cheap randomness score gets 0.64 MCC, part of every model's score is randomness detection.

## 4. A normal model on each kind of negative

TF-IDF 6-mer logistic regression (the group's baseline, k = 6, C = 1), trained on train, test MCC 0.758:

| Test group | n | Correct |
|---|---|---|
| Hybrid negatives | 2,625 | 94.8% |
| Promoters | 2,963 | 88.0% |
| **No-parent negatives** | 310 | **28.7%** |

On a balanced re-score, promoters vs no-parent negatives (310 each), MCC falls to **0.204**. The model is good at spotting randomized promoters and close to chance on real non-promoter DNA. This matches Alejandro's leakage check, where all models were weak on the real-DNA negatives except fine-tuned DNABERT-2.

## What this means for the project

1. The labels are balanced, so the class-imbalance worry does not apply. The real problem is that the negative class is a mix of two recipes, 90/10.
2. Headline MCCs mostly measure "real promoter vs randomized promoter". Report the no-parent subset separately.
3. Entropy should not be a model feature, and a high score from a simple model is not evidence of biology.
4. This is a known issue with negative sets in regulatory genomics: the choice of negatives changes what a model learns (Krützfeldt et al., 2020), and synthetic negatives can be separated by composition alone (Grešová et al., 2023; Patel et al., 2025 use dinucleotide-shuffled negatives for this reason).
5. A fairer next benchmark: genomic background negatives matched for GC, or dinucleotide-shuffled promoters, and Dan's mouse test set.

## References

- Dreos, R., et al. (2013). EPD and EPDnew. Nucleic Acids Research, 41(D1).
- Grešová, K., et al. (2023). Genomic benchmarks: a collection of datasets for genomic sequence classification. BMC Genomic Data, 24.
- Krützfeldt, L.-M., et al. (2020). The impact of different negative training data on regulatory sequence predictions. PLoS ONE, 15(12).
- Oubounyt, M., et al. (2019). DeePromoter: robust promoter predictor using deep learning. Frontiers in Genetics, 10:286.
- Patel, A., et al. (2025). DART-Eval: a comprehensive DNA language model evaluation benchmark on regulatory DNA. NeurIPS Datasets and Benchmarks.
- Zhou, Z., et al. (2024). DNABERT-2: efficient foundation model and benchmark for multi-species genome. ICLR 2024.

AI use: Claude helped search the sources and write the script and this note. I ran the script and checked the numbers.
