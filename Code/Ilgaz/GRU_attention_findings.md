# BiGRU + attention findings (step 3, Ilgaz)

Notebook: `step3_gru_attention.ipynb`, run on Google Colab (T4 GPU). Single-letter tokens, embedding 64, hidden 128, lr 0.001, batch 64, early stopping on dev loss (patience 3). Same embedding and hidden sizes as the team's single-letter BiLSTMs, so the numbers compare fairly.

## Dev results

| Run | Dev MCC | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| BiGRU + mean pooling | 0.8445 | 92.2% | 0.921 | 0.977 |
| **BiGRU + attention pooling** | **0.8521** | 92.6% | 0.926 | 0.979 |
| BiGRU + attention + RC training (forward strand) | 0.8366 | 91.8% | 0.919 | 0.969 |
| BiGRU + attention + RC training (forward + RC averaged) | 0.8434 | 92.1% | 0.922 | 0.970 |

## Test (scored once, for the dev-chosen run)

BiGRU + attention: MCC **0.8292**, accuracy 91.5%, F1 0.916, ROC-AUC 0.973. Confusion matrix: 2,656 / 279 / 225 / 2,738 (TN / FP / FN / TP).

For reference, the team's single-letter BiLSTMs on the cleaned data reach test MCC 0.833 (Dan) and 0.832 (Alejandro), with about 199,000 weights each (Group_Report.qmd, table 6.1). This model has 149,826.

## Strand check (dev MCC)

| Run | Forward strand | Reverse complement |
|---|---|---|
| BiGRU + mean pooling | 0.8445 | 0.7257 |
| BiGRU + attention | 0.8521 | 0.7223 |
| BiGRU + attention + RC training | 0.8366 | 0.8405 |

## Where the attention looks

For promoters, the mean attention weight peaks at position 249. The TSS is position 250. Attention rises steadily toward the TSS and drops after about 280. See `results/gru_attention_by_position.png` (produced by the notebook).

## Conclusions

1. **Attention pooling beats mean pooling** (0.852 vs 0.845 dev MCC) with the same GRU.
2. **The GRU ties the BiLSTM with 25% fewer weights** (test 0.829 vs 0.833 and 0.832; the gap is too small to call either way with one run each).
3. **Reverse-complement training did not raise the score here.** It cost about 0.015 dev MCC on the forward strand. Likely reason: every sequence in this dataset points the same way (TSS at 250), so reading the other strand is extra work the benchmark never rewards.
4. **But it makes the model strand-proof.** Models trained on one strand drop to about 0.72 on reverse-complemented input. The RC-trained model holds 0.84 on both. On real genomes, where a promoter can sit on either strand, that matters.
5. **The attention weights find the TSS without being told.** The peak at 249 matches the Inr signal at 248 to 250 from the EDA.

## Limitations

One run per setting (seed 0), so differences under about 0.01 MCC are not reliable. Attention weights show where the model looks, not proof of why it decides.

AI use: Claude helped write and debug the notebook and draft this note.
