"""Build this folder (Code/app) from each person's work, so the team app is self-contained.

Run from anywhere:   python Code/app/build_app.py

It COPIES (never changes) these files into Code/app:
- Dan's model classes (the code that loads and runs his models)   Code/Dan/*.py -> model_code/
- Dan's small model files and test results                        Code/Dan/results -> models/dan/
- Alejandro's model loader                                        Code/Alejandro/alejandro_models.py -> model_code/
- Alejandro's small model files + models.json                     Code/Alejandro/clean_run/... -> models/alejandro/
and writes requirements.txt with this computer's scikit-learn and transformers versions,
so the saved models open the same way online.

Big files (DNABERT-2 weights, over GitHub's 100 MB limit) are NOT copied: the app downloads
them from Hugging Face. Run this again after anyone updates their models, then commit Code/app.
"""
import json
import shutil
from pathlib import Path

APP = Path(__file__).resolve().parent
CODE = APP.parent
DAN, ALEJANDRO = CODE / "Dan", CODE / "Alejandro"
ALEJANDRO_FILES = ALEJANDRO / "clean_run" / "alejandro_model_files"
MAX_MB = 50  # anything bigger belongs on Hugging Face, not GitHub

DAN_CODE = ["model_utils.py", "logistic_regression_model.py", "bilstm_model.py",
            "dnabert2_frozen_model.py", "dnabert2_finetuned_model.py"]
DAN_MODELS = ["logistic_regression_model.pkl", "bilstm_char.pt", "bilstm_kmer.pt", "bilstm_bpe512.pt",
              "bilstm_bpe4096.pt", "dnabert2_frozen_head.pkl"]
ALEJANDRO_SMALL = ["logreg_tfidf_k6_C0.01", "bilstm_char_lr5e-4"]

copied, problems = [], []


def copy(src: Path, dst: Path):
    if not src.exists():
        problems.append(f"missing: {src}")
        return
    mb = src.stat().st_size / 1e6
    if mb > MAX_MB:
        problems.append(f"too big for GitHub ({mb:.0f} MB), put it on Hugging Face instead: {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied.append(f"{dst.relative_to(APP)}  ({mb:.2f} MB)")


# Dan
for f in DAN_CODE:
    copy(DAN / f, APP / "model_code" / f)
results = DAN / "results"
for f in DAN_MODELS + sorted(p.name for p in results.glob("*_test_results.json")):
    copy(results / f, APP / "models" / "dan" / f)

# Alejandro
copy(ALEJANDRO / "alejandro_models.py", APP / "model_code" / "alejandro_models.py")
manifest_path = ALEJANDRO_FILES / "models.json"
copy(manifest_path, APP / "models" / "alejandro" / "models.json")
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text())
    for name in ALEJANDRO_SMALL:
        copy(ALEJANDRO_FILES / manifest[name]["file"], APP / "models" / "alejandro" / manifest[name]["file"])

# requirements.txt with this computer's versions
import sklearn  # noqa: E402
try:
    import transformers
    transformers_line = f"transformers=={transformers.__version__}"
except ImportError:
    transformers_line = "transformers"
(APP / "requirements.txt").write_text(f"""# CPU-only PyTorch (much smaller to install; Streamlit Community Cloud has no GPU)
--extra-index-url https://download.pytorch.org/whl/cpu
torch
# same versions as the computer that saved the models
scikit-learn=={sklearn.__version__}
{transformers_line}
tokenizers
huggingface_hub
einops
joblib
numpy
pandas
streamlit
""")
copied.append("requirements.txt")

print(f"Copied {len(copied)} files into {APP}:")
for c in copied:
    print("   ", c)
if problems:
    print("\nCHECK:")
    for p in problems:
        print("   ", p)
