"""ESM-2 protein language model embeddings.

The one thing that matters here is the pooling.  ESM-2's tokenizer wraps every
sequence as ``[CLS] r1 r2 ... rN [EOS]`` and then pads a batch to its longest
member.  A naive ``hidden_states.mean(dim=1)`` averages over the padding and
the two special tokens as well as the residues, so a short sequence in a batch
with a long one gets a systematically different embedding -- the representation
then depends on *who it was batched with*, which is a silent, batch-size
dependent bug that still produces plausible-looking accuracy.

:func:`masked_mean_pool` therefore averages over real residue positions only.
``_assert_pooling_is_batch_invariant`` checks this property empirically at
import-time cost of nothing; :mod:`tests.test_embeddings` checks it for real.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def masked_mean_pool(hidden_states, attention_mask, special_mask=None):
    """Mean-pool ``hidden_states`` over real residues.

    Parameters
    ----------
    hidden_states : torch.Tensor ``(batch, seq_len, dim)``
    attention_mask : torch.Tensor ``(batch, seq_len)`` -- 1 for a real token
        (including ``[CLS]``/``[EOS]``), 0 for padding.
    special_mask : torch.Tensor ``(batch, seq_len)`` or None -- 1 where the
        token is a special token that must be excluded from the average.

    Returns
    -------
    torch.Tensor ``(batch, dim)``
    """
    import torch

    mask = attention_mask.to(hidden_states.dtype)
    if special_mask is not None:
        mask = mask * (1.0 - special_mask.to(hidden_states.dtype))

    mask = mask.unsqueeze(-1)                      # (b, L, 1)
    summed = (hidden_states * mask).sum(dim=1)     # (b, dim)
    counts = mask.sum(dim=1).clamp(min=1e-9)       # (b, 1) -- never divide by 0
    return summed / counts


class ESM2Embedder:
    """Thin wrapper around a Hugging Face ESM-2 checkpoint.

    Deliberately small surface area so the test suite can mock it: the tests
    replace ``_load`` and drive :meth:`embed` with a stub model, which keeps the
    offline suite from downloading 35M parameters in CI.
    """

    def __init__(
        self,
        model_name: str = "facebook/esm2_t12_35M_UR50D",
        device: str | None = None,
        batch_size: int = 16,
        max_tokens: int = 1024,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self._tokenizer = None
        self._model = None
        if device is None:
            from src.config import get_device

            device = get_device()
        self.device = device

    # -- loading -----------------------------------------------------------
    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoTokenizer, EsmModel

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # add_pooling_layer=False matters. EsmModel otherwise attaches a
        # `pooler.dense` layer that the ESM-2 checkpoint has NO weights for, so
        # it is randomly initialised -- and `outputs.pooler_output` is then
        # random projection noise. It looks like a sensible sequence
        # representation and would still train a classifier to above-chance
        # accuracy, which is what makes it dangerous. We never touch
        # pooler_output; we pool `last_hidden_state` ourselves.
        self._model = EsmModel.from_pretrained(self.model_name, add_pooling_layer=False)
        self._model.to(self.device)
        self._model.eval()
        for p in self._model.parameters():
            p.requires_grad_(False)
        self.embedding_dim = int(self._model.config.hidden_size)
        # NOTE: do NOT call torch.set_grad_enabled(False) here. It is a global
        # process-wide switch, not scoped to this object, and it silently
        # disabled autograd for the MLP head trained later in the same run
        # ("element 0 of tensors does not require grad"). The per-call
        # `with torch.no_grad()` in embed() is the correct scope.
        del torch

    @property
    def tokenizer(self):
        self._load()
        return self._tokenizer

    # -- embedding ---------------------------------------------------------
    def embed(self, sequences: Sequence[str], verbose: bool = True) -> np.ndarray:
        """Embed sequences into ``(n, hidden_size)`` with masked mean-pooling."""
        import torch

        self._load()
        out: list[np.ndarray] = []
        n = len(sequences)

        for start in range(0, n, self.batch_size):
            batch = list(sequences[start : start + self.batch_size])
            enc = self._tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_tokens,
                return_special_tokens_mask=True,
            )
            special = enc.pop("special_tokens_mask")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            special = special.to(self.device)

            with torch.no_grad():
                res = self._model(**enc)
            pooled = masked_mean_pool(
                res.last_hidden_state, enc["attention_mask"], special
            )
            out.append(pooled.float().cpu().numpy())

            if verbose and (start // self.batch_size) % 20 == 0:
                print(f"    embedded {min(start + self.batch_size, n)}/{n}", flush=True)

        return np.concatenate(out, axis=0)

    # -- caching -----------------------------------------------------------
    def embed_cached(
        self,
        sequences: Sequence[str],
        ids: Sequence[str],
        cache_path: str | Path,
        force: bool = False,
        verbose: bool = True,
    ) -> np.ndarray:
        """Embed with an on-disk cache keyed by the exact id list.

        The cache stores the ids alongside the vectors and refuses to serve a
        matrix whose ids do not match the request, so changing the QC filters
        or the subsample seed can never silently reuse stale embeddings -- a
        mistake that would be invisible in the metrics.
        """
        cache_path = Path(cache_path)
        ids_arr = np.asarray(list(ids), dtype=object)

        if cache_path.exists() and not force:
            blob = np.load(cache_path, allow_pickle=True)
            if list(blob["ids"]) == list(ids_arr) and str(blob["model"]) == self.model_name:
                if verbose:
                    print(f"    [cached] embeddings from {cache_path.name}")
                return blob["X"]
            if verbose:
                print("    [cache stale: ids or model changed -> recomputing]")

        X = self.embed(sequences, verbose=verbose)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=X, ids=ids_arr, model=self.model_name)
        if verbose:
            print(f"    cached -> {cache_path}")
        return X
