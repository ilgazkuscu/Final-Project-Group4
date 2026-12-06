"""
DNABERT-2 (117M) with full fine-tuning for promoter detection.

Shared by dnabert2_finetuned_train.py (training) and the Streamlit app (inference).
Unlike dnabert2_frozen_model.py, every parameter (transformer backbone + classification
head) is trained. Loading uses the same transformers-5-on-this-machine workarounds as
the frozen model: the remote code's hard `triton` import is skipped, and the model is
built from config and loaded with a plain state dict instead of `from_pretrained`,
which otherwise builds on the meta device and breaks the remote code's ALiBi buffer.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from model_utils import PromoterModel

DNABERT2_NAME = "zhihan1996/DNABERT-2-117M"
MAX_LENGTH = 128  # sequences are 300bp but DNABERT-2's BPE tokenizer gives <=80 tokens here


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_pretrained_dnabert2_for_classification(device: str | None = None, num_labels: int = 2):
    """Return (tokenizer, model) ready for full fine-tuning: a binary classification
    head on top of DNABERT-2, every parameter trainable, pretrained transformer
    weights loaded from the Hugging Face checkpoint."""
    from transformers import (AutoConfig, AutoModelForSequenceClassification,
                              AutoTokenizer, dynamic_module_utils)
    device = device or get_device()
    original_check = dynamic_module_utils.check_imports

    def check_imports(filename):
        try:
            return original_check(filename)
        except ImportError as e:
            if "triton" not in str(e) or "," in str(e).split("environment:")[-1]:
                raise
            return []
    dynamic_module_utils.check_imports = check_imports

    tokenizer = AutoTokenizer.from_pretrained(DNABERT2_NAME, trust_remote_code=True)
    config = AutoConfig.from_pretrained(DNABERT2_NAME, trust_remote_code=True)
    config.num_labels = num_labels
    if getattr(config, "pad_token_id", None) is None:
        config.pad_token_id = tokenizer.pad_token_id or 0

    from huggingface_hub import hf_hub_download
    model = AutoModelForSequenceClassification.from_config(config, trust_remote_code=True)
    state = torch.load(hf_hub_download(DNABERT2_NAME, "pytorch_model.bin"),
                       map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # The pooler (unused by this head) and the new classifier are expected to be
    # missing (randomly initialized); anything else missing would be a real problem.
    missing = [k for k in missing if not k.startswith("bert.pooler") and not k.startswith("classifier")]
    if missing:
        raise RuntimeError(f"DNABERT-2 weights failed to load; missing {missing[:5]}")
    return tokenizer, model.to(device)


def tokenize_sequences(sequences: list[str], tokenizer, max_length: int = MAX_LENGTH) -> dict:
    """Tokenize without padding (padding is applied per-batch at train/inference time)."""
    return tokenizer([s.upper() for s in sequences], truncation=True, max_length=max_length)


class DNABERT2FineTunedModel(PromoterModel):
    """Inference wrapper loaded from the full state-dict checkpoint written by
    dnabert2_finetuned_train.py. Every parameter was fine-tuned on the promoter task."""

    def __init__(self, model_path: str | None = None, device: str | None = None):
        self.name = "DNABERT-2 (Fine-tuned)"
        self.device = device or get_device()
        self.tokenizer = self.model = None
        if model_path:
            self.load_model(model_path)

    def load_pretrained_dnabert2(self):
        self.tokenizer, self.model = load_pretrained_dnabert2_for_classification(self.device)

    def load_model(self, path: str):
        """Load fine-tuned weights. Downloads the pretrained architecture from the
        Hugging Face cache first (cheap; it's already cached from the frozen model)."""
        if self.model is None:
            self.load_pretrained_dnabert2()
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    def save_model(self, path: str):
        """Saves the full fine-tuned state dict (backbone + head)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    @torch.no_grad()
    def _probs(self, sequences: list[str], batch_size: int = 64) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("No model loaded")
        self.model.eval()
        # Sort by length so batches pad little; restore original order at the end.
        order = np.argsort([len(s) for s in sequences])
        probs = np.zeros(len(sequences))
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            batch = [sequences[j].upper() for j in idx]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                                 max_length=MAX_LENGTH).to(self.device)
            logits = self.model(enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            probs[idx] = torch.softmax(logits, dim=-1)[:, 1].float().cpu().numpy()
        return probs

    def predict(self, sequence: str) -> dict:
        p = float(self._probs([sequence])[0])
        return {"sequence": sequence, "prediction": int(p >= 0.5), "probability": p,
                "model": self.name, "supports_features": False}

    def batch_predict(self, sequences: list[str]) -> pd.DataFrame:
        p = self._probs(sequences)
        return pd.DataFrame({"sequence": sequences, "prediction": (p >= 0.5).astype(int),
                             "probability": p})

    def _token_spans(self, seq: str):
        """Tokenize `seq` and return (encoding on device, [(start, end) per token])."""
        enc = self.tokenizer(seq, return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        return enc.to(self.device), offsets

    def _spread_to_bases(self, token_scores, offsets, n_bases: int) -> np.ndarray:
        """Split each token's score evenly across the bases it spans."""
        effects = np.zeros(n_bases)
        for t, (start, end) in enumerate(offsets):
            if end > start:  # skips [CLS]/[SEP]
                effects[start:end] += token_scores[t] / (end - start)
        return effects

    def explain(self, sequence: str, max_bases: int = 512, steps: int = 32) -> dict:
        """Integrated Gradients: attribute the promoter margin (logit[1] - logit[0])
        to each input token, then spread token scores evenly across the bases they
        span. The baseline is the sequence built entirely from the [PAD] token,
        interpolated toward the real input embeddings in `steps` steps.

        Returns {"per_base", "covered", "logit", "probability"}, matching the
        frozen model's explain() so the app can show either with the same code.
        """
        if self.model is None:
            raise RuntimeError("No model loaded")
        self.model.eval()
        seq = sequence.upper()[:max_bases]
        enc, offsets = self._token_spans(seq)
        input_ids, attention_mask = enc["input_ids"], enc["attention_mask"]
        baseline_id = self.tokenizer.pad_token_id or 0
        baseline_ids = torch.full_like(input_ids, baseline_id)

        embeddings_module = self.model.bert.embeddings

        def margin(ids: torch.Tensor) -> torch.Tensor:
            logits = self.model(ids, attention_mask=attention_mask).logits[0]
            return logits[1] - logits[0]

        captured = {}

        def grab(_module, _inputs, output):
            captured["out"] = output

        with torch.no_grad():
            handle = embeddings_module.register_forward_hook(grab)
            self.model(input_ids, attention_mask=attention_mask)
            input_embeds = captured["out"].clone()
            self.model(baseline_ids, attention_mask=attention_mask)
            baseline_embeds = captured["out"].clone()
            handle.remove()
            ref = float(margin(input_ids))

        delta = input_embeds - baseline_embeds
        total_grad = torch.zeros_like(input_embeds)

        def replace_with(embeds: torch.Tensor):
            def hook(_module, _inputs, _output):
                return embeds
            return hook

        for alpha in torch.linspace(0, 1, steps, device=self.device):
            interpolated = (baseline_embeds + alpha * delta).clone().detach().requires_grad_(True)
            handle = embeddings_module.register_forward_hook(replace_with(interpolated))
            try:
                logits = self.model(input_ids, attention_mask=attention_mask).logits[0]
                target = logits[1] - logits[0]
                grad = torch.autograd.grad(target, interpolated)[0]
            finally:
                handle.remove()
            total_grad += grad

        avg_grad = total_grad / steps
        token_scores = (avg_grad[0] * delta[0]).sum(-1).detach().cpu().numpy()
        effects = self._spread_to_bases(token_scores, offsets, len(seq))
        return {"per_base": effects, "covered": len(seq), "logit": ref,
                "probability": float(1 / (1 + np.exp(-ref)))}
