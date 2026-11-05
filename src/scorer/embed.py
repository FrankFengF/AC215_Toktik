"""
embed.py - frozen sentence encoder for the scorer's dense feature block

Purpose: turn texts into mean-pooled `sentence-transformers/all-MiniLM-L6-v2`
         vectors. The deployed scorer (TF-IDF + MiniLM ridge, docs/decisions.md
         2026-11-03) stacks them, standardised and scaled, next to the TF-IDF
         features. The encoder is frozen: nothing here is trained.
Inputs:  texts; the encoder settings stored in model.joblib (`bundle["encoder"]`)
Outputs: (n, 384) float32 array
Run:     not a script, use `from scorer.embed import SentenceEmbedder`

Why this lives in its own module
    train_scorer.py (training), score.py (api_service, evaluator) and
    permutation_test.py must embed identically: same weights (pinned revision),
    same truncation, same pooling. A second copy of this loop would drift.

torch and transformers are imported lazily, so importing the scorer package
(e.g. in unit tests or for a v1 bundle) does not need them.
"""

import os

import numpy as np


class SentenceEmbedder:
    """Mean-pooled sentence vectors from a frozen Hugging Face encoder.

    The model loads on first use and is never pickled; only the settings are,
    so a bundle stays small and loads without torch until something is scored.
    """

    def __init__(self, name, revision=None, max_length=384, batch_size=64, device=None):
        self.name = name
        self.revision = revision
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        # None -> SCORER_DEVICE env var, else cuda if available, else cpu. MPS is
        # opt-in only: its kernels are not bit-identical to CPU, and containers run on CPU.
        self.device = device
        self._tok = self._model = None

    def settings(self):
        """What a bundle stores to rebuild this embedder."""
        return {"name": self.name, "revision": self.revision,
                "max_length": self.max_length, "batch_size": self.batch_size}

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = self.device or os.getenv("SCORER_DEVICE", "").strip() or (
            "cuda" if torch.cuda.is_available() else "cpu")
        self._device = torch.device(device)
        self._tok = AutoTokenizer.from_pretrained(self.name, revision=self.revision)
        self._model = AutoModel.from_pretrained(self.name, revision=self.revision)
        self._model.to(self._device).eval()

    def encode(self, texts):
        """(n, d) float32 mean-pooled vectors, padding excluded from the mean."""
        import torch

        self._load()
        texts = [t if isinstance(t, str) else "" for t in texts]
        out = []
        with torch.no_grad():
            for b in range(0, len(texts), self.batch_size):
                enc = self._tok(texts[b:b + self.batch_size], truncation=True,
                                max_length=self.max_length, padding=True,
                                return_tensors="pt").to(self._device)
                h = self._model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                out.append(((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).float().cpu().numpy())
        dim = self._model.config.hidden_size
        return np.vstack(out) if out else np.zeros((0, dim), dtype=np.float32)

    def __getstate__(self):
        # never pickle the weights; they are re-read from the HF cache on first use
        state = self.__dict__.copy()
        state["_tok"] = state["_model"] = None
        state.pop("_device", None)
        return state


class DenseBlock:
    """Standardise encoder vectors with TRAIN statistics, then scale the block.

    The scale sets how much the 384 dense columns weigh against the TF-IDF rows
    (L2 norm 1) under one ridge alpha: standardised, the dense block alone has a
    row norm of ~sqrt(384) ~= 20 and would dominate. 0.01 was chosen by grouped
    CV in notebooks/05 (docs/experiments.md section 9 on the research branch).
    """

    def __init__(self, scale):
        self.scale = float(scale)
        self.mean = self.sd = None

    def fit(self, Z):
        self.mean = Z.mean(0)
        sd = Z.std(0)
        sd[sd == 0] = 1.0
        self.sd = sd
        return self

    def transform(self, Z):
        return (Z - self.mean) / self.sd * self.scale

    def state(self):
        return {"mean": self.mean, "sd": self.sd, "scale": self.scale}

    @classmethod
    def from_state(cls, state):
        block = cls(state["scale"])
        block.mean, block.sd = np.asarray(state["mean"]), np.asarray(state["sd"])
        return block


def stack_features(X_sparse, Z_block):
    """TF-IDF columns followed by the scaled dense block, as one CSR matrix."""
    from scipy.sparse import csr_matrix, hstack

    return hstack([X_sparse, csr_matrix(Z_block)]).tocsr()
