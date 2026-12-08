"""Promoter detector: my 7 models online (Streamlit Community Cloud), with an explanation for every prediction.

Small models (logistic regression, BiLSTM) are in the models/ folder of this GitHub repo.
The 2 DNABERT-2 models are too big for GitHub: they are downloaded from Hugging Face when the app
starts, once HF_REPO below is filled in.

Run on your laptop:  streamlit run streamlit_app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
SMALL_DIR = HERE / "models"   # small models, stored in this GitHub repo
HF_REPO = ""                  # e.g. "your-username/promoter-models" -> adds the 2 DNABERT-2 models

# My 7 models: the best on dev of each type, and one BiLSTM per tokenizer (dropdown order)
KEEP = ["dnabert2_finetuned_lr3e-5", "bilstm_char_lr5e-4", "dnabert2_frozen_logreg_C0.01",
        "bilstm_bpe512", "logreg_tfidf_k6_C0.01", "bilstm_kmer", "bilstm_bpe4096"]
BIG = ["dnabert2_finetuned_lr3e-5", "dnabert2_frozen_logreg_C0.01"]  # need Hugging Face

sys.path.insert(0, str(HERE))
from alejandro_models import load_alejandro_models  # noqa: E402

st.set_page_config(page_title="Promoter Detector", page_icon="🧬", layout="wide")


@st.cache_resource(show_spinner="Getting the models ready...")
def get_models():
    models, problems = load_alejandro_models(SMALL_DIR, only=[n for n in KEEP if n not in BIG])
    if HF_REPO:
        from huggingface_hub import snapshot_download
        folder = snapshot_download(HF_REPO, allow_patterns=["models.json", "dnabert2_hf/*"]
                                   + [f"{name}.*" for name in BIG])
        big, more_problems = load_alejandro_models(folder, only=BIG)
        models, problems = models + big, problems + more_problems
    order = {name: i for i, name in enumerate(KEEP)}
    return sorted(models, key=lambda m: order[m.name]), problems


@st.cache_data
def test_examples():
    return pd.read_csv(SMALL_DIR / "check_rows.csv", usecols=["sequence", "label"])


def pick_example():
    row = test_examples().sample(1).iloc[0]
    st.session_state["seq"] = row.sequence
    st.session_state["example"] = (row.sequence, int(row.label))


models, problems = get_models()
by_label = {m.label: m for m in models}

st.title("🧬 Human Promoter Detector")
st.write("Is this 300-letter piece of human DNA a **promoter** (the switch in front of a gene)? "
         "Pick a model, paste a sequence or use a test example, and see what the model looked at.")

with st.sidebar:
    st.header("Model")
    model = by_label[st.selectbox("Choose a model:", list(by_label))]
    st.write(f"**Settings:** {model.details}")
    st.write(f"**Data:** {model.data}")
    c1, c2 = st.columns(2)
    c1.metric("Dev MCC", f"{model.dev_mcc:.3f}")
    c2.metric("Test MCC", f"{model.test_mcc:.3f}")
    st.caption("Settings were chosen on dev; each model was scored on test once. "
               "★ = best on dev in its group.")
    for p in problems:
        st.warning(p)
    if not HF_REPO:
        st.info("The DNABERT-2 models appear once HF_REPO is set in streamlit_app.py.")

st.button("🎲 Use a test example", on_click=pick_example)
seq = st.text_area("DNA sequence (300 letters: A, C, G, T)", key="seq", height=120)
seq = seq.upper().replace(" ", "").replace("\n", "").replace("\r", "")
st.caption(f"Length: {len(seq)}")

if st.button("🔍 Predict", type="primary"):
    if not seq or any(c not in "ACGT" for c in seq):
        st.error("The sequence can only contain the letters A, C, G and T.")
        st.stop()
    if len(seq) != 300:
        st.warning("The models learned from 300-letter sequences only. "
                   "For other lengths the answer is not reliable.")

    with st.spinner("Predicting (the first DNABERT-2 prediction also loads the model)..."):
        if model.supports_features:
            result = model.predict_with_features(seq, top_n=15)
        else:
            result = model.predict(seq)
    p = result["probability"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", "✅ PROMOTER" if result["prediction"] == 1 else "❌ NOT PROMOTER")
    c2.metric("P(promoter)", f"{p:.1%}")
    example = st.session_state.get("example")
    if example and example[0] == seq:
        c3.metric("True label (test set)", "PROMOTER" if example[1] == 1 else "NOT PROMOTER")

    st.subheader("🔍 Why?")
    if model.supports_features:
        st.write("Each 6-letter chunk adds its **contribution** (value × weight) to the score. "
                 "Positive = pushes toward PROMOTER; negative = pushes away. "
                 "These are the chunks with the largest effect.")
        table = pd.DataFrame(result["top_contributing"]).rename(columns={"tfidf": "value", "coef": "weight"})
        st.dataframe(table[["kmer", "value", "weight", "contribution", "direction"]].round(4),
                     hide_index=True, use_container_width=True)
    else:
        with st.spinner("Changing each letter to see what matters (900 predictions)..."):
            per_base = np.array(model.explain(seq)["per_base"])
        st.write("Each letter was changed to the other 3 letters, and the bar shows how much the "
                 "promoter score dropped. **Tall positive bar** = the model needs this letter to say "
                 "promoter; **negative bar** = this letter pushes against promoter.")
        st.bar_chart(pd.DataFrame({"importance": per_base},
                                  index=pd.RangeIndex(1, len(per_base) + 1, name="position")))
        top = np.argsort(-np.abs(per_base))[:10]
        st.dataframe(pd.DataFrame({"position": top + 1, "letter": [seq[i] for i in top],
                                   "importance": per_base[top].round(4)}),
                     hide_index=True)

st.divider()
st.caption("Data: GUE prom_300_all (cleaned). Models: logistic regression, BiLSTM (4 tokenizers), "
           "DNABERT-2 frozen and fine-tuned. Only use 300-letter human DNA like the test set; "
           "for invented sequences the answer means nothing.")
