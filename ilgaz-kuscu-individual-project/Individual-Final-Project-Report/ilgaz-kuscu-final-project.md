---
title: "Tokenizers and Models for Human Promoter Detection"
subtitle: "Individual Final Report, DATS 6312 (Fall 2026), Group 4"
author: "Ilgaz Kuscu"
date: "December 8, 2026"
geometry: margin=1in
fontsize: 11pt
colorlinks: true
---

# 1. Introduction

Our group classifies 300-letter human DNA sequences as promoter or non-promoter, using the `prom_300_all` task from the GUE benchmark (Zhou et al., 2024). The project question is how much the tokenizer and the model type change the score, from k-mer counts up to a fine-tuned DNABERT-2.

## 1.1 Shared work and my part

Dan built the repository structure, the data cleaning, the report and slides in Quarto, and one full set of models. Alejandro built a second full set of models, the hyperparameter tuning, Integrated Gradients, and the deployed app.

My part sits before and beside those models:

1. **Exploratory data analysis and data quality audit** (`step1_eda.ipynb`, `step4_data_quality.py`): where the data comes from, how the non-promoters were made, whether the classes are balanced, and whether simple features like entropy are shortcuts.
2. **Logistic regression baseline** (`step2_logreg.ipynb`): k-mer counts and TF-IDF, k = 3 to 6.
3. **Order models** (`step2b_order_models.ipynb`): a shuffle control, Markov chains, and AR models, to measure how much of the signal is letter order and not letter percentages.
4. **BiGRU with attention** (`step3_gru_attention.ipynb`): a small recurrent model with attention pooling and a reverse-complement training run.
5. **Reproducibility check**: I ran every training script and the app from a fresh clone of `main` on a Colab GPU.

# 2. Background

**Score.** We report the Matthews correlation coefficient (MCC), the same metric as the DNABERT-2 paper. All choices are made on the dev set and each final model is scored on test once.

**Markov chain classifier.** A Markov chain of order k models the probability of the next letter given the previous k letters. I fit one chain per class and classify a sequence by which chain gives it the higher likelihood (Durbin et al., 1998). Order 0 only sees letter percentages. Higher orders see local order.

**GRU.** A gated recurrent unit reads the sequence one token at a time and keeps a hidden state (Cho et al., 2014). It has fewer weights than an LSTM of the same size. A bidirectional GRU reads left to right and right to left.

**Attention pooling.** A recurrent model gives one output vector per position. Mean pooling averages them. Attention pooling scores each position with one linear layer, turns the scores into weights with a softmax, and takes the weighted average (Bahdanau et al., 2015). The weights show where the model looks.

**Reverse complement.** DNA has two strands. The same region read from the other strand is the reverse complement (`AACG` becomes `CGTT`). Training on both readings is a common augmentation in genomics.

# 3. My work

## 3.1 EDA

Each split is balanced and every sequence has exactly 300 letters. Promoters are GC-rich (61.2% vs 54.4%), but GC alone is weak (dev MCC 0.34).

The main finding is how the non-promoters were built. About 90% of them share exactly 8 of 20 fifteen-letter blocks with one real promoter, at the same positions, and the other 12 blocks are uniform random letters. The last block (positions 286 to 300) is always kept. The remaining 10% look like real genomic fragments, and 13% of those have a TATA box at exactly position 219.

So the task is closer to "real promoter vs a promoter that is 60% random letters" than "promoter vs ordinary human DNA". I also found that most test non-promoters were built from train promoters, which the group report discusses as leakage.

## 3.2 Data quality audit

I traced the data to its source. The positives are EPDnew promoters (Dreos et al., 2013) cut from -249 to +50 around the start site. The DNABERT-2 paper describes the negatives only as "randomly substituted sequences" (Zhou et al., 2024). The recipe matches DeePromoter (Oubounyt et al., 2019): split a promoter into 20 pieces, replace 12 at random, keep 8 in place. DeePromoter built these negatives on purpose to be hard.

On Dan's cleaned data I then checked three things: class balance per split and per negative recipe, whether entropy is a safe feature, and how the baseline model does on each kind of negative. For each negative, I found the promoter that shares the most 15-letter blocks at the same positions.

## 3.3 Logistic regression

I trained 24 models (counts and TF-IDF, k = 3 to 6, C in 0.01, 0.1, 1) and chose on dev. The best was TF-IDF with k = 6 and C = 1. Its strongest promoter k-mers are ETS-like (`GGAAGT`, `CGGAAG`) and CCAAT-box k-mers. Its strongest non-promoter k-mers put `CG` next to `TA` (`TATACG`), which real DNA avoids, so they come from the random filler.

## 3.4 Order models

**Shuffle control.** I shuffled the letters inside every sequence, which keeps the letter percentages and destroys the order, then trained the same k-mer logistic regression on real and shuffled data.

**Markov chains** of order 0 to 8, one per class, with add-one smoothing.

**AR(p) models** on numeric encodings of the letters (for example G and C = 1, A and T = 0), with the fitted coefficients as features for a logistic regression.

## 3.5 BiGRU with attention

Single-letter tokens, embedding 64, hidden 128, learning rate 0.001, batch 64, early stopping on dev loss. These are the same sizes as Alejandro's BiLSTM so the two compare fairly. I ran three versions: mean pooling, attention pooling, and attention pooling with reverse-complement training (each training sequence is flipped to its reverse complement with probability 0.5). I trained on a Colab T4 GPU.

## 3.6 Reproducibility check

I cloned `main` fresh on Colab and ran every training script in `--quick` mode, plus the Streamlit app in test mode. Ten of twelve steps passed. Dan's two DNABERT-2 scripts failed with `dot() got an unexpected keyword argument 'trans_b'`, because Colab ships with the `triton` package. After `pip uninstall -y triton` both ran.

# 4. Results

## 4.1 Data quality

The labels are balanced (49.6% to 50.2% promoters in every split), so class imbalance does not distort MCC. The imbalance hides inside the negative class:

| Split | Promoters | Hybrid negatives | No-parent negatives |
|---|---|---|---|
| Train | 23,586 | 21,242 | 2,403 |
| Dev | 2,913 | 2,665 | 300 |
| Test | 2,963 | 2,625 | 310 |

26,532 negatives share exactly 8 of 20 blocks with one promoter, and 2,907 share none. Almost none fall in between, so the recipe is exact. 2,091 of the 2,625 test hybrids were built from a train promoter.

**Entropy is a shortcut.** A one-feature logistic regression on trinucleotide entropy reaches test MCC 0.639 (ROC-AUC 0.900). It works because the hybrids are 60% random letters (mean entropy 5.77 bits vs 5.45 for promoters). On promoters vs the no-parent negatives only, its ROC-AUC drops to 0.603. Entropy measures "was this sequence randomized", not "is this a promoter".

**The baseline on each kind of negative.** The TF-IDF 6-mer logistic regression (test MCC 0.758) gets 94.8% of hybrid negatives right but only 28.7% of no-parent negatives. On a balanced re-score of promoters vs no-parent negatives (310 each), its MCC is 0.204.

## 4.2 How much is order?

| k | Dev MCC, real order | Dev MCC, letters shuffled |
|---|---|---|
| 1 | 0.332 | 0.332 |
| 2 | 0.659 | 0.322 |
| 3 | 0.732 | 0.374 |
| 4 | 0.748 | 0.392 |
| 6 | 0.769 | 0.357 |

Letter percentages are worth about 0.33 to 0.39 MCC. Everything above that is order.

| Markov order | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Dev MCC | 0.337 | 0.554 | 0.629 | 0.651 | 0.684 | 0.709 | **0.740** | 0.725 | 0.611 |

Each extra letter of context helps up to order 6, then the chain overfits. The best AR model (GC encoding, p = 1, with mean and variance terms) reached dev MCC 0.586. Turning four letters into one number throws information away.

## 4.3 Models

| Model | Dev MCC | Test MCC | Weights |
|---|---|---|---|
| Markov chain, order 6 | 0.740 | not scored | 24,576 |
| Logistic regression, TF-IDF 6-mers | 0.785 | 0.755 | 4,097 |
| BiGRU + mean pooling | 0.845 | not scored | 149,826 |
| **BiGRU + attention** | **0.852** | **0.829** | 149,826 |
| BiGRU + attention + RC training | 0.837 | not scored | 149,826 |
| Reference: Alejandro's BiLSTM, single letters | 0.853 | 0.826 | 199,297 |
| Reference: Dan's DNABERT-2 fine-tuned | 0.883 | 0.878 | 117 million |

The BiGRU with attention ties the BiLSTM with 25% fewer weights. The 0.003 test gap is too small to call a win with one run each. It does not reach DNABERT-2.

## 4.4 Strand check

| Model | Dev MCC, forward strand | Dev MCC, reverse complement |
|---|---|---|
| BiGRU + mean pooling | 0.845 | 0.726 |
| BiGRU + attention | 0.852 | 0.722 |
| BiGRU + attention + RC training | 0.837 | 0.841 |

Reverse-complement training did not raise the benchmark score. Every sequence in this dataset points the same way, so the benchmark never rewards it. But models trained on one strand drop to about 0.72 when the input is flipped, and the RC-trained model holds 0.84 on both.

## 4.5 Where the attention looks

For promoters, the mean attention weight peaks at position 249. The transcription start site is position 250, where the EDA found the strongest positional signal (the Inr motif at 248 to 250). The model was never told where the start site is.

# 5. Summary and conclusions

1. The labels are balanced, but the negatives are 90% randomized promoters (the DeePromoter recipe) and 10% other DNA. Entropy alone reaches 0.64 test MCC, and the baseline drops to 0.20 MCC on the real-DNA negatives. Headline scores mostly measure randomness detection, and the real-DNA subset should be reported separately.
2. Letter order carries most of the signal. Shuffling the letters cuts a 6-mer model from 0.77 to 0.36 dev MCC.
3. A Markov chain, a model from the classical part of the course, reaches 0.74 with no training loop.
4. A BiGRU with attention matches the team's BiLSTM with fewer weights and gives an interpretable attention plot that lands on the start site.
5. Reverse-complement training is not free on this benchmark, but it is what makes a model usable on both strands.

What I learned: check how a benchmark was built before trusting its scores, and add one control (shuffling, strand flipping) for every claim.

Next steps: several seeds per model, test scores for the Markov chain, and a fairer negative set: GC-matched genomic background or dinucleotide-shuffled promoters, which other benchmarks use for this reason (Krützfeldt et al., 2020; Patel et al., 2025). Dan's mouse test set is a start.

# 6. Percentage of code from the internet

**[Ilgaz: fill this in before submitting. Use the formula from the project instructions.]**

AI use: the step 3 notebook, the step 4 data quality script and the reproducibility notebook were written and debugged with help from Claude. Claude also helped draft this report. I ran the code and I can explain each part.

# 7. References

Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. ICLR 2015.

Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. EMNLP 2014.

Dreos, R., Ambrosini, G., Cavin Perier, R., & Bucher, P. (2013). EPD and EPDnew, high-quality promoter resources in the next-generation sequencing era. Nucleic Acids Research, 41(D1).

Durbin, R., Eddy, S., Krogh, A., & Mitchison, G. (1998). Biological Sequence Analysis. Cambridge University Press.

Krützfeldt, L.-M., Schubach, M., & Kircher, M. (2020). The impact of different negative training data on regulatory sequence predictions. PLoS ONE, 15(12).

Oubounyt, M., Louadi, Z., Tayara, H., & Chong, K. T. (2019). DeePromoter: robust promoter predictor using deep learning. Frontiers in Genetics, 10:286.

Patel, A., et al. (2025). DART-Eval: a comprehensive DNA language model evaluation benchmark on regulatory DNA. NeurIPS Datasets and Benchmarks.

Zhou, Z., et al. (2024). DNABERT-2: Efficient foundation model and benchmark for multi-species genome. ICLR 2024.
