# Team app: human promoter detection

**Online:** https://promoter-detector-group4.streamlit.app

If the app is asleep (no visits for 12 hours), click the button to wake it up and wait 1–2 minutes.

Pick a model, paste a 300-letter DNA sequence (A, C, G, T), and see the prediction and an explanation of what drove it.

## Models in the app (11)

| Model type | Dan | Alejandro (best on dev in each group) |
|---|---|---|
| Logistic regression on k-mers | combined k = 3–7, TF-IDF | k = 6, TF-IDF, C = 0.01 |
| BiLSTM | single letters, 6-mers, BPE-512, BPE-4096 | single letters, lr 5e-4 |
| DNABERT-2 frozen + logistic regression | ✓ | C = 0.01 |
| DNABERT-2 fine-tuned | ✓ | lr 3e-5 |

Explanations: k-mer contributions (logistic regression), in-silico mutagenesis (BiLSTM, Alejandro's models), token occlusion (Dan's frozen DNABERT-2), Integrated Gradients (Dan's fine-tuned DNABERT-2).

The training code and results for each model are in `Code/Dan` and `Code/Alejandro`.

## Run it on your computer

```
pip install -r requirements.txt
streamlit run app.py
```

The first time a DNABERT-2 model is used, its weights are downloaded from Hugging Face (about 0.5 GB each), so it takes a minute or two.

## What is in this folder

| File | What it is |
|---|---|
| `app.py` | The app |
| `model_code/` | The code that loads and runs each person's models: Dan's model classes (copied from `Code/Dan`) and Alejandro's `alejandro_models.py` (copied from `Code/Alejandro`) |
| `models/dan/`, `models/alejandro/` | Small model files and test results |
| `build_app.py` | Copies `model_code/` and `models/` from each person's folder. Run it again after retraining. |
| `requirements.txt` | Python packages |

Big files (DNABERT-2 weights, over GitHub's 100 MB limit) are on Hugging Face: [alejandrog-alt/promoter-models](https://huggingface.co/alejandrog-alt/promoter-models).
