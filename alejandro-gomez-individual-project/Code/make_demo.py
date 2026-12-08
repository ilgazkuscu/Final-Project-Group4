"""Make the folder for my online demo on Streamlit Community Cloud. Run once from Code/Alejandro:

    python make_demo.py                   -> C:\\promoter-demo  (outside the team repo)
    python make_demo.py --out <folder>

It copies streamlit_app.py, alejandro_models.py and the SMALL models (logistic regression and BiLSTM)
into one folder, and writes requirements.txt with the same scikit-learn and transformers versions as
this laptop (so the saved models open the same way online). Then upload that folder to a new GitHub repo.
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "clean_run" / "alejandro_model_files"
SMALL = ["bilstm_char_lr5e-4", "bilstm_bpe512", "logreg_tfidf_k6_C0.01", "bilstm_kmer", "bilstm_bpe4096"]

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=str(HERE.parents[1].parent / "promoter-demo"))
args = parser.parse_args()
out = Path(args.out)
(out / "models").mkdir(parents=True, exist_ok=True)

for f in ["streamlit_app.py", "alejandro_models.py"]:
    shutil.copy2(HERE / f, out / f)

manifest = json.loads((SRC / "models.json").read_text())
files = ["models.json", "bpe512.json", "bpe4096.json"] + [manifest[name]["file"] for name in SMALL]
for f in files:
    shutil.copy2(SRC / f, out / "models" / f)
# 200 test rows for the "Use a test example" button (only the sequence and the true label)
pd.read_csv(SRC / "check_rows.csv", usecols=["sequence", "label"]).to_csv(out / "models" / "check_rows.csv", index=False)

import sklearn  # noqa: E402
try:
    import transformers
    transformers_line = f"transformers=={transformers.__version__}"
except ImportError:
    transformers_line = "transformers"
(out / "requirements.txt").write_text(f"""# CPU-only PyTorch (much smaller to install; Streamlit Cloud has no GPU)
--extra-index-url https://download.pytorch.org/whl/cpu
torch
# same version as on my laptop, so the .joblib files open the same way
scikit-learn=={sklearn.__version__}
tokenizers
joblib
numpy
pandas
streamlit
# for the DNABERT-2 models (downloaded from Hugging Face)
{transformers_line}
einops
huggingface_hub
""")

size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
print(f"Done: {out}  ({size:.1f} MB, {sum(1 for p in out.rglob('*') if p.is_file())} files)")
print("Next: create a new public GitHub repo and upload everything inside this folder.")
