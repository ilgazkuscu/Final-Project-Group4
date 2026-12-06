"""Team app: human promoter detection with every model type (Dan's and Alejandro's).

Self-contained: everything it needs is in this folder (Code/app). The big DNABERT-2 files
(over GitHub's 100 MB limit) are downloaded from Hugging Face the first time they are needed.
Run from this folder:  streamlit run app.py
"""

import streamlit as st
from pathlib import Path
import pandas as pd
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "model_code"))   # the code that loads each person's models

from logistic_regression_model import LogisticRegressionModel
from bilstm_model import BiLSTMModel
from dnabert2_frozen_model import DNABERT2FrozenModel
from dnabert2_finetuned_model import DNABERT2FineTunedModel
from alejandro_models import AlejandroModel, load_alejandro_models
from model_utils import (
    load_model,
    DummyLogisticRegressionModel,
    DummyBiLSTMModel,
    DummyDNABERTFrozenModel,
    DummyDNABERTFineTunedModel,
    ModelRegistry,
)

RESULTS_DIR = HERE / "models" / "dan"            # Dan's small model files and test results
ALEJANDRO_DIR = HERE / "models" / "alejandro"    # Alejandro's small model files + models.json

# Big files (DNABERT-2 weights) are on Hugging Face; a copy found in models/ is used first.
HF_REPO = "alejandrog-alt/promoter-models"
DAN_FINETUNED_REGISTRY = RESULTS_DIR / "dnabert2_finetuned_models.json"

# Alejandro's best model of each type (chosen on dev). The DNABERT-2 ones are big.
ALEJANDRO_SMALL = ["logreg_tfidf_k6_C0.01", "bilstm_char_lr5e-4"]
ALEJANDRO_BIG = ["dnabert2_frozen_logreg_C0.01", "dnabert2_finetuned_lr3e-5"]


def load_dan_finetuned_models() -> list[tuple[str, dict]]:
    """Load registered Dan finetuned DNABERT-2 models from registry.
    Returns list of (name, entry) tuples, where entry has 'file' and 'label' keys."""
    if DAN_FINETUNED_REGISTRY.exists():
        entries = json.loads(DAN_FINETUNED_REGISTRY.read_text())
        return list(entries.items())
    return []


def dan_finetuned_path(filename: str) -> str:
    """Dan's fine-tuned DNABERT-2: local file if present, else from Hugging Face."""
    local = RESULTS_DIR / filename
    if local.exists():
        return str(local)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_REPO, f"dan/{filename}")


class DownloadedAlejandroModel(AlejandroModel):
    """One of Alejandro's DNABERT-2 models: its files are downloaded from Hugging Face the first
    time it is used (so the app starts fast and only downloads what is selected)."""

    def logits(self, sequences):
        if self._run is None and not (self.folder / self.entry["file"]).exists():
            from huggingface_hub import snapshot_download
            self.folder = Path(snapshot_download(
                HF_REPO, allow_patterns=["alejandro/models.json", "alejandro/dnabert2_hf/*",
                                         f"alejandro/{self.name}.*"])) / "alejandro"
        return super().logits(sequences)

# BiLSTM checkpoints (one per tokenizer), in dropdown order
BILSTM_LABELS = {
    "char": "Dan: BiLSTM (char tokens)",
    "kmer": "Dan: BiLSTM (6-mer tokens)",
    "bpe512": "Dan: BiLSTM (BPE-512 tokens)",
    "bpe4096": "Dan: BiLSTM (BPE-4096 tokens)",
}


st.set_page_config(page_title="Promoter Detector", layout="wide")

st.title("🧬 Human Promoter Detection")
st.markdown(
    "Identify human DNA promoter sequences using multiple machine learning models."
)


# Initialize model registry
@st.cache_resource
def initialize_models():
    """Initialize and return (model registry, list of load errors)."""
    registry = ModelRegistry()
    load_errors = []

    # Load or create placeholder for logistic regression model
    model_path = RESULTS_DIR / "logistic_regression_model.pkl"
    if model_path.exists():
        clf, vectorizer, k = load_model(str(model_path))
        lr_model = LogisticRegressionModel(clf, vectorizer, k)
        registry.register("Dan: Logistic Regression (k-mer TF-IDF)", lr_model)
    else:
        # Register placeholder until trained model is available
        registry.register("Dan: Logistic Regression (k-mer TF-IDF)", DummyLogisticRegressionModel())

    # BiLSTM: one checkpoint per tokenizer (char is the best on dev and test)
    for kind, label in BILSTM_LABELS.items():
        try:
            registry.register(label, BiLSTMModel(str(RESULTS_DIR / f"bilstm_{kind}.pt")))
        except Exception as e:
            load_errors.append(f"{label}: {e}")
            registry.register(label, DummyBiLSTMModel())

    # DNABERT-2 frozen: pretrained model from the Hugging Face cache + saved LR head
    try:
        registry.register("Dan: DNABERT-2 (Frozen Embeddings)",
                          DNABERT2FrozenModel(str(RESULTS_DIR / "dnabert2_frozen_head.pkl")))
    except Exception as e:
        load_errors.append(f"DNABERT-2 (frozen): {e}")
        registry.register("Dan: DNABERT-2 (Frozen Embeddings)", DummyDNABERTFrozenModel())

    # DNABERT-2 fine-tuned: load all registered models from registry
    finetuned_models = load_dan_finetuned_models()
    if finetuned_models:
        for model_name, entry in finetuned_models:
            try:
                registry.register(entry["label"],
                                  DNABERT2FineTunedModel(dan_finetuned_path(entry["file"])))
            except Exception as e:
                load_errors.append(f"{entry['label']}: {e}")
                registry.register(entry["label"], DummyDNABERTFineTunedModel())
    else:
        # Fallback for no registry (backward compatibility)
        try:
            registry.register("Dan: DNABERT-2 (Fine-tuned)",
                              DNABERT2FineTunedModel(dan_finetuned_path("dnabert2_finetuned_state_dict.pt")))
        except Exception as e:
            load_errors.append(f"DNABERT-2 (fine-tuned): {e}")
            registry.register("Dan: DNABERT-2 (Fine-tuned)", DummyDNABERTFineTunedModel())

    # Alejandro's best model of each type. His DNABERT-2 models are built differently from
    # Dan's (mean of all tokens, one output), so they are loaded with his own code
    # (alejandro_models.py). Each one is loaded the first time it is used.
    try:
        small, problems = load_alejandro_models(ALEJANDRO_DIR, only=ALEJANDRO_SMALL)
        entries = json.loads((ALEJANDRO_DIR / "models.json").read_text())
        big = [DownloadedAlejandroModel(name, entries[name], ALEJANDRO_DIR) for name in ALEJANDRO_BIG]
        order = {name: i for i, name in enumerate(ALEJANDRO_SMALL + ALEJANDRO_BIG)}
        for m in sorted(small + big, key=lambda m: order[m.name]):
            registry.register(m.entry["label"].replace("Alejandro · ", "Alejandro: "), m)
        load_errors.extend(problems)
    except Exception as e:
        load_errors.append(f"Alejandro's models: {e}")

    return registry, load_errors


@st.cache_data
def load_results(filename: str):
    """Load a saved results JSON from results/, or None if it doesn't exist."""
    results_path = RESULTS_DIR / filename
    if results_path.exists():
        with open(results_path) as f:
            return json.load(f)
    return None


def show_base_attribution(model, sequence: str):
    """Per-base importance as a chart and a table. Works for any model with explain()."""
    if isinstance(model, DNABERT2FrozenModel):
        method = st.radio(
            "Attribution method",
            ["occlusion", "gradient"],
            format_func=lambda m: ("Token occlusion" if m == "occlusion"
                                   else "Gradient x input (experimental)"),
            horizontal=True,
            key="dnabert_attr_method",
        )
        if method == "gradient":
            st.warning(
                "Experimental: on validation this method did not track the model's behavior. "
                "Bases it ranks highest were less influential than random bases. "
                "Use token occlusion for explanations."
            )
            spinner = "Computing base importance (gradient x input)..."
            title = "🔍 Base Importance (Gradient x Input, experimental)"
            method_text = (
                "**Method:** the promoter logit is backpropagated to DNABERT-2's input embeddings, "
                "and each embedding is multiplied by its gradient. DNABERT-2 tokens span several "
                "bases, so each token's score is split evenly across its bases."
            )
        else:
            spinner = "Computing base importance (token occlusion)..."
            title = "🔍 Base Importance (Token Occlusion)"
            method_text = (
                "**Method:** each DNABERT-2 token is removed in turn (masked out of attention and "
                "pooling), and the change in the promoter logit is recorded. A token's score is "
                "split evenly across the bases it spans."
            )
        with st.spinner(spinner):
            exp = model.explain(sequence, method=method)
    elif isinstance(model, DNABERT2FineTunedModel):
        spinner = "Computing base importance (Integrated Gradients)..."
        title = "🔍 Base Importance (Integrated Gradients)"
        method_text = (
            "**Method:** [Integrated Gradients](https://arxiv.org/abs/1703.01365) attributes the "
            "promoter margin (promoter logit minus non-promoter logit) to each input token, by "
            "averaging gradients along a straight-line path from an all-[PAD] baseline to the "
            "input's token embeddings. DNABERT-2 tokens span several bases, so each token's score "
            "is split evenly across its bases."
        )
        with st.spinner(spinner):
            exp = model.explain(sequence)
    else:
        spinner = "Computing base importance (in-silico mutagenesis)..."
        title = "🔍 Base Importance (In-Silico Mutagenesis)"
        method_text = (
            "**Method:** each base is replaced in turn with each of the other three bases, and the "
            "change in the promoter logit is recorded. A base's importance is the average change "
            "across its three alternatives."
        )
        with st.spinner(spinner):
            exp = model.explain(sequence)
    eff = exp["per_base"]

    st.subheader(title)
    st.markdown(
        method_text + "\n\n"
        "Positive values support PROMOTER; negative values oppose it. Units are logits."
    )
    chart_df = pd.DataFrame({"importance": eff},
                            index=pd.RangeIndex(1, len(eff) + 1, name="position"))
    st.bar_chart(chart_df)

    top = sorted(range(len(eff)), key=lambda i: -abs(eff[i]))[:15]
    table = pd.DataFrame([{
        "position": i + 1,
        "base": sequence[i],
        "importance": float(eff[i]),
        "direction": "supports" if eff[i] > 0 else "opposes",
    } for i in top])
    st.markdown("**Most influential bases:**")
    st.dataframe(table.round(4), hide_index=True)

    if len(sequence) > exp["covered"]:
        st.caption(f"Only the first {exp['covered']} bases are scanned.")


def show_test_metrics(metrics: dict):
    """Show the scalar test metrics (skips the confusion matrix)."""
    for metric, value in metrics.items():
        if isinstance(value, float):
            st.metric(metric.upper(), f"{value:.4f}")


# Load models and results
registry, load_errors = initialize_models()
test_results = load_results("logistic_regression_test_results.json")
dnabert_test_results = load_results("dnabert2_frozen_test_results.json")
# For fine-tuned models, load from each model's specific results file
finetuned_models = load_dan_finetuned_models()
dnabert_finetuned_test_results = {}
for model_name, entry in finetuned_models:
    if "results_file" in entry:
        result = load_results(entry["results_file"])
        if result:
            dnabert_finetuned_test_results[entry["label"]] = result
# Fallback for single model (backward compatibility)
if not dnabert_finetuned_test_results:
    result = load_results("dnabert2_finetuned_test_results.json")
    if result:
        dnabert_finetuned_test_results["Dan: DNABERT-2 (Fine-tuned)"] = result

if not registry.list_models():
    st.error("No models available. Please run logistic_regression_train.py first.")
    st.stop()

# Sidebar with model selection
with st.sidebar:
    st.header("Model Selection")

    selected_model_name = st.selectbox(
        "Choose a model:",
        options=registry.list_models(),
        help="Select which model to use for predictions.",
    )

    selected_model = registry.get(selected_model_name)

    st.divider()
    st.header("Model Information")
    st.write(f"**Model:** {selected_model_name}")

    for err in load_errors:
        st.warning(f"Could not load {err}")

    # Show model-specific info
    if isinstance(selected_model, LogisticRegressionModel):
        # Handle both single k and combined k-mers
        if selected_model.is_combined:
            k_text = ", ".join(str(k) for k in selected_model.k_values)
            n_features = sum(len(v.vocabulary_) for v in selected_model.vectorizers)
            st.write(f"**Feature set:** combined k-mers, k = {k_text}")
            st.write(f"**TF-IDF features:** {n_features:,}")
        else:
            st.write(f"**K-mer size:** {selected_model.k_values[0]}")
        st.write("**Status:** ✅ Implemented and trained")
        if test_results:
            st.write(f"**Best config (dev):** {test_results['best_config']}")
            st.subheader("Test Set Metrics")
            show_test_metrics(test_results["test_metrics"])
    elif isinstance(selected_model, (BiLSTMModel, DNABERT2FrozenModel, DNABERT2FineTunedModel)):
        st.write("**Status:** ✅ Implemented and loaded")
        if isinstance(selected_model, BiLSTMModel):
            st.write(f"**Tokenizer:** {selected_model.tokenizer.kind}")
            test = load_results(f"bilstm_{selected_model.tokenizer.kind}_test_results.json")
        elif isinstance(selected_model, DNABERT2FrozenModel):
            st.write(f"**Pooling:** {selected_model.pooling}")
            test = dnabert_test_results
        else:
            st.write("**Training:** all parameters fine-tuned (transformer + classification head)")
            test = dnabert_finetuned_test_results.get(selected_model_name)
        if test:
            st.subheader("Test Set Metrics")
            show_test_metrics(test["test_metrics"])
    elif isinstance(selected_model, AlejandroModel):
        st.write("**Status:** ✅ Implemented (loaded at the first prediction)")
        st.write(f"**Settings:** {selected_model.details}")
        st.write(f"**Data:** {selected_model.data}")
        st.subheader("Metrics (chosen on dev, test scored once)")
        st.metric("Dev MCC", f"{selected_model.dev_mcc:.4f}")
        st.metric("Test MCC", f"{selected_model.test_mcc:.4f}")
    else:
        st.write("**Status:** 🔄 Placeholder (under development)")
        st.info(
            "This model is not yet implemented. It will return random predictions "
            "for demonstration purposes."
        )


# Main tabs
tab1, tab2, tab3 = st.tabs(["Single Sequence", "Batch Prediction", "About"])

# ── Tab 1: Single Sequence Prediction ──────────────────────────────────────
MIN_SEQ_LEN = 3  # shortest sequence accepted for prediction

with tab1:
    st.header("Single Sequence Prediction")

    col1, col2 = st.columns([2, 1])

    with col1:
        # Use text_area for multi-line display
        sequence_input = st.text_area(
            "Enter a DNA sequence (300 bp recommended):",
            placeholder="ATCGATCG...",
            height=150,
            help="Paste a DNA sequence. Press Tab or click elsewhere to update the preview. Expected length: 300 bp for optimal performance.",
            key="sequence_textarea",
        )

        # Clean the input (handles newlines and spaces from pasted sequences)
        sequence_input = sequence_input.upper().replace(" ", "").replace("\n", "")

    with col2:
        st.write("")  # spacing
        st.metric("Sequence Length", len(sequence_input))

    # Predict is always enabled; the input is checked when the button is pressed.
    if st.button("🔍 Predict", use_container_width=True):
        if len(sequence_input) < MIN_SEQ_LEN:
            st.session_state["analysis"] = None
            st.error(
                f"Please enter a DNA sequence of at least {MIN_SEQ_LEN} bp "
                f"(currently {len(sequence_input)} bp)."
            )
        elif any(c not in "ACGT" for c in sequence_input):
            st.session_state["analysis"] = None
            st.error("The sequence can only contain the bases A, C, G and T.")
        else:
            st.session_state["analysis"] = (selected_model_name, sequence_input)

    # Results are kept for the model and sequence that were last submitted, so they
    # survive reruns such as changing the attribution method.
    if st.session_state.get("analysis") == (selected_model_name, sequence_input):
        # Get prediction (the first use of a DNABERT-2 model may also download and load it)
        with st.spinner("Predicting..."):
            if selected_model.supports_features:
                result = selected_model.predict_with_features(sequence_input, top_n=15)
            else:
                result = selected_model.predict(sequence_input)

        # Display prediction
        col1, col2, col3 = st.columns(3)
        with col1:
            pred_text = "✅ PROMOTER" if result["prediction"] == 1 else "❌ NOT PROMOTER"
            st.metric("Prediction", pred_text)

        with col2:
            confidence = (
                result["probability"]
                if result["prediction"] == 1
                else 1 - result["probability"]
            )
            st.metric("Confidence", f"{confidence*100:.1f}%")

        with col3:
            if selected_model.supports_features:
                st.metric(
                    "Features Found",
                    result.get("total_features_present", 0),
                )
            else:
                is_real = isinstance(selected_model, (BiLSTMModel, DNABERT2FrozenModel, DNABERT2FineTunedModel,
                                                      AlejandroModel))
                st.metric("Model", "Trained" if is_real else "Placeholder")

        # Display contributing features (if available)
        if selected_model.supports_features and result.get("top_contributing"):
            st.subheader("🔍 Top Contributing K-mers")
            st.markdown(
                "**Method:** each k-mer in the sequence gets a contribution equal to its TF-IDF "
                "weight multiplied by the logistic regression coefficient learned for it. "
                "The contributions are added to the model's score, so the largest ones have the "
                "most influence on the prediction.\n\n"
                "Positive contributions support PROMOTER; negative ones oppose it."
            )

            # Split into supporting and opposing
            supporting = [x for x in result["top_contributing"] if x["direction"] == "supports"]
            opposing = [x for x in result["top_contributing"] if x["direction"] == "opposes"]

            if supporting:
                st.markdown("**K-mers Supporting Promoter:**")
                support_df = pd.DataFrame(supporting)
                st.dataframe(
                    support_df[["kmer", "tfidf", "coef", "contribution"]].round(4),
                    use_container_width=True,
                    hide_index=True,
                )

            if opposing:
                st.markdown("**K-mers Opposing Promoter:**")
                oppose_df = pd.DataFrame(opposing)
                st.dataframe(
                    oppose_df[["kmer", "tfidf", "coef", "contribution"]].round(4),
                    use_container_width=True,
                    hide_index=True,
                )

            # Explanation
            st.info(
                "**Column Explanations:**\n"
                "- **kmer**: The k-mer sequence found in your input\n"
                "- **tfidf**: Term frequency-inverse document frequency score (0-1)\n"
                "- **coef**: Logistic regression coefficient (higher = more promoter-like)\n"
                "- **contribution**: tfidf × coef (actual impact on prediction)"
            )
        elif isinstance(selected_model, AlejandroModel) and selected_model.entry["kind"].startswith("dnabert2"):
            # Changing every letter means 900 DNABERT-2 predictions: slow on the free online server
            # (it can get the app throttled), so this explanation only runs when someone asks for it.
            if st.button("🔍 Explain this prediction (about 1–2 minutes online)", key="explain_dnabert"):
                show_base_attribution(selected_model, sequence_input)
        elif isinstance(selected_model, (BiLSTMModel, DNABERT2FrozenModel, DNABERT2FineTunedModel,
                                         AlejandroModel)):  # in-silico mutagenesis
            show_base_attribution(selected_model, sequence_input)
        elif not selected_model.supports_features:
            st.info(
                "ℹ️ This model does not provide feature importance analysis yet. "
                "Select the Logistic Regression model for detailed k-mer contributions."
            )


# ── Tab 2: Batch Prediction ────────────────────────────────────────────────
with tab2:
    st.header("Batch Prediction")
    st.write("Upload a CSV file with a 'sequence' column to predict multiple sequences at once.")

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)

            if "sequence" not in df.columns:
                st.error("CSV must contain a 'sequence' column")
            else:
                st.write(f"Loaded {len(df)} sequences")

                if st.button("🔍 Predict All", use_container_width=True):
                    # Clean sequences
                    sequences = (
                        df["sequence"]
                        .astype(str)
                        .str.upper()
                        .str.replace(" ", "")
                        .str.replace("\n", "")
                        .tolist()
                    )

                    # Validate
                    valid = [s for s in sequences if len(s) >= 3 and all(c in "ACGT" for c in s)]
                    invalid_count = len(sequences) - len(valid)

                    if invalid_count > 0:
                        st.warning(
                            f"Skipping {invalid_count} sequences (too short or invalid characters)"
                        )

                    # Predict
                    results_df = selected_model.batch_predict(valid)

                    # Display results
                    st.subheader("Results")
                    st.dataframe(
                        results_df.assign(
                            prediction=results_df["prediction"].map(
                                {1: "Promoter", 0: "Not Promoter"}
                            ),
                            confidence=results_df["probability"].apply(
                                lambda p: f"{max(p, 1-p)*100:.1f}%"
                            ),
                        )[["sequence", "prediction", "confidence"]],
                        use_container_width=True,
                        hide_index=True,
                    )

                    # Download results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        "📥 Download Results as CSV",
                        csv,
                        "predictions.csv",
                        "text/csv",
                    )
        except Exception as e:
            st.error(f"Error reading file: {e}")


# ── Tab 3: About ──────────────────────────────────────────────────────────
with tab3:
    st.header("About this app")
    st.markdown("#### Tokenizers and Models for Human Promoter Detection")
    st.caption("Group 4 · DATS 6312 · The George Washington University · "
               "Alejandro Gomez, Dan Kerchner and Ilgaz Kuscu")
    st.markdown("""
Promoters are short DNA regions just before a gene. They mark where the cell starts reading the gene.
This app classifies a 300-letter DNA sequence as **promoter** or **non-promoter**, compares models built
with different tokenizers and architectures, and shows which positions drive each prediction.
All models were trained on the `prom_300_all` dataset from the GUE benchmark (DNABERT-2 paper),
after our team checked and cleaned it.
""")

    # Dan's logistic regression: describe the k-mer sizes it really uses
    dan_lr = [registry.get(n) for n in registry.list_models()
              if isinstance(registry.get(n), LogisticRegressionModel)]
    if dan_lr and dan_lr[0].is_combined:
        ks = dan_lr[0].k_values
        dan_lr_text = f"Dan: k = {min(ks)} to {max(ks)} combined"
    elif dan_lr:
        dan_lr_text = f"Dan: k = {dan_lr[0].k_values[0]}"
    else:
        dan_lr_text = "Dan"

    st.subheader("Model families")
    st.markdown(f"""
| Family | How it works | Versions in this app |
|---|---|---|
| **Logistic regression** | Splits the sequence into overlapping k-mers, weights them with TF-IDF and fits a logistic regression. Fast, small and fully interpretable: our baseline. | {dan_lr_text} · Alejandro: k = 6 |
| **BiLSTM** | Learns an embedding for each token and reads the sequence in both directions with an LSTM. | Dan: single letters, 6-mers, BPE 512 and BPE 4,096 · Alejandro: single letters |
| **DNABERT-2, frozen** | Uses the pretrained DNABERT-2 transformer (117M parameters) as a fixed feature extractor: averages its token vectors into 768 numbers per sequence and fits a logistic regression on top. | Dan · Alejandro |
| **DNABERT-2, fine-tuned** | Trains all DNABERT-2 weights on the promoter task, with a small classification head. The most accurate family, but larger and slower. | Dan: standard classification head · Alejandro: mean pooling with one output |
""")

    st.subheader("How predictions are explained")
    st.markdown("""
| Method | Used for | Idea |
|---|---|---|
| **k-mer contributions** | Logistic regression | The exact share of each k-mer in the score: its weight times its value. |
| **In-silico mutagenesis** | BiLSTM models and Alejandro's models | Changes each letter into the other three and measures how much the promoter score changes. |
| **Token occlusion** | Dan's frozen DNABERT-2 | Hides one token at a time and measures how much the promoter score changes. |
| **Integrated Gradients** | Dan's fine-tuned DNABERT-2 | Adds up the model's gradients along a path from a blank input to the real sequence. |

In every chart, positive values support **promoter** and negative values support **non-promoter**.
""")

    # One results table for the whole team, grouped by model family
    st.subheader("Test results")
    families = ["Logistic regression", "BiLSTM", "DNABERT-2, frozen", "DNABERT-2, fine-tuned"]
    alejandro_family = {"logreg": 0, "bilstm": 1, "dnabert2_frozen": 2, "dnabert2_finetuned": 3}
    rows = []
    for position, name in enumerate(registry.list_models()):
        model, family, mcc, results = registry.get(name), None, None, None
        if isinstance(model, AlejandroModel):
            family, mcc = alejandro_family.get(model.entry["kind"]), model.test_mcc
        elif isinstance(model, LogisticRegressionModel):
            family, results = 0, test_results
        elif isinstance(model, BiLSTMModel):
            family, results = 1, load_results(f"bilstm_{model.tokenizer.kind}_test_results.json")
        elif isinstance(model, DNABERT2FrozenModel):
            family, results = 2, dnabert_test_results
        elif isinstance(model, DNABERT2FineTunedModel):
            family, results = 3, dnabert_finetuned_test_results
        if mcc is None and results:
            mcc = results.get("test_metrics", {}).get("mcc")
        if family is None or mcc is None:
            continue  # models without saved test results are not listed
        rows.append({"order": (family, position), "Family": families[family], "Model": name,
                     "Test MCC": f"{mcc:.3f}"})
    if rows:
        rows.sort(key=lambda row: row["order"])
        st.dataframe(pd.DataFrame(rows).drop(columns="order"), use_container_width=True, hide_index=True)
    st.caption("Each team member trained and tuned their own models on the cleaned training data. "
               "MCC (Matthews correlation coefficient) is our main metric: it goes from −1 to 1, and 0 "
               "means random guessing. Select a model in the sidebar to see more of its metrics.")
