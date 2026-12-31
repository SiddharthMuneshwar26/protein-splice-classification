"""ESM-2 wrapper, with the model mocked so this runs offline in CI.

The property under test is the one that caused a real bug: pooling must ignore
padding and special tokens, so that a sequence's embedding does not depend on
which other sequences it was batched with.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.embeddings import ESM2Embedder, masked_mean_pool  # noqa: E402


# ---------------------------------------------------------------------------
# masked_mean_pool
# ---------------------------------------------------------------------------
def test_pooling_ignores_padding():
    """Padding positions must not drag the mean toward zero."""
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [99.0, 99.0]]])
    attention = torch.tensor([[1, 1, 0]])          # third position is padding

    pooled = masked_mean_pool(hidden, attention)
    assert torch.allclose(pooled, torch.tensor([[2.0, 2.0]]))


def test_pooling_excludes_special_tokens():
    """[CLS] and [EOS] must be excluded from the residue average."""
    hidden = torch.tensor([[[100.0], [2.0], [4.0], [100.0]]])
    attention = torch.tensor([[1, 1, 1, 1]])
    special = torch.tensor([[1, 0, 0, 1]])         # CLS ... EOS

    pooled = masked_mean_pool(hidden, attention, special)
    assert torch.allclose(pooled, torch.tensor([[3.0]]))


def test_pooling_with_both_special_and_padding():
    hidden = torch.tensor([[[50.0], [2.0], [6.0], [50.0], [-999.0]]])
    attention = torch.tensor([[1, 1, 1, 1, 0]])    # last is padding
    special = torch.tensor([[1, 0, 0, 1, 1]])      # CLS, EOS, and pad

    pooled = masked_mean_pool(hidden, attention, special)
    assert torch.allclose(pooled, torch.tensor([[4.0]]))


def test_pooling_is_batch_invariant():
    """The core regression test.

    The same sequence, once alone and once padded alongside a longer one, must
    pool to the same vector.  A naive ``.mean(dim=1)`` fails this.
    """
    short = torch.tensor([[1.0], [3.0]])                        # 2 real tokens
    long_ = torch.tensor([[1.0], [3.0], [5.0], [7.0]])          # 4 real tokens

    alone = masked_mean_pool(short.unsqueeze(0), torch.tensor([[1, 1]]))

    padded_hidden = torch.zeros(1, 4, 1)
    padded_hidden[0, :2, :] = short
    batched = masked_mean_pool(padded_hidden, torch.tensor([[1, 1, 0, 0]]))

    assert torch.allclose(alone, batched)
    assert torch.allclose(alone, torch.tensor([[2.0]]))

    naive = padded_hidden.mean(dim=1)
    assert not torch.allclose(naive, alone), (
        "this test is only meaningful if the naive mean really does differ"
    )


def test_pooling_never_divides_by_zero():
    """An all-masked row must produce zeros rather than NaN."""
    hidden = torch.randn(1, 3, 4)
    pooled = masked_mean_pool(hidden, torch.tensor([[0, 0, 0]]))
    assert torch.isfinite(pooled).all()
    assert torch.allclose(pooled, torch.zeros(1, 4))


# ---------------------------------------------------------------------------
# ESM2Embedder with a stub model
# ---------------------------------------------------------------------------
class _StubOutput:
    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state


class _StubTokenizer:
    """Encodes each residue as its index in a tiny alphabet, with CLS/EOS."""

    alphabet = "ACDEFGHIKLMNPQRSTVWY"

    def __call__(self, batch, return_tensors=None, padding=None, truncation=None,
                 max_length=None, return_special_tokens_mask=False):
        seqs = [s[:max_length - 2] if max_length else s for s in batch]
        longest = max(len(s) for s in seqs) + 2

        ids, attn, special = [], [], []
        for s in seqs:
            body = [self.alphabet.index(c) + 3 if c in self.alphabet else 2 for c in s]
            row = [0] + body + [1]
            pad = longest - len(row)
            ids.append(row + [2] * pad)
            attn.append([1] * len(row) + [0] * pad)
            special.append([1] + [0] * len(body) + [1] + [1] * pad)

        out = {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(attn),
            "special_tokens_mask": torch.tensor(special),
        }
        return _StubEncoding(out)


class _StubEncoding(dict):
    pass


class _StubModel:
    """Maps each token id to a deterministic vector, so pooling is predictable."""

    hidden_size = 8

    def __call__(self, input_ids=None, attention_mask=None, **kwargs):
        b, L = input_ids.shape
        h = input_ids.unsqueeze(-1).float().repeat(1, 1, self.hidden_size)
        h = h * torch.arange(1, self.hidden_size + 1).float()
        return _StubOutput(h)

    def to(self, device):
        return self

    def eval(self):
        return self

    def parameters(self):
        return iter([])


@pytest.fixture
def stub_embedder(monkeypatch):
    emb = ESM2Embedder(model_name="stub/esm2", device="cpu", batch_size=2)

    def fake_load(self):
        if self._model is None:
            self._tokenizer = _StubTokenizer()
            self._model = _StubModel()
            self.embedding_dim = _StubModel.hidden_size

    monkeypatch.setattr(ESM2Embedder, "_load", fake_load)
    return emb


def test_embed_shape(stub_embedder):
    seqs = ["ACDE", "KLMNPQ", "WY"]
    X = stub_embedder.embed(seqs, verbose=False)
    assert X.shape == (3, 8)
    assert np.isfinite(X).all()


def test_embed_is_batch_invariant_end_to_end(stub_embedder):
    """Embedding one at a time must match embedding as a padded batch."""
    seqs = ["ACDE", "KLMNPQRSTV", "WY"]

    together = stub_embedder.embed(seqs, verbose=False)
    alone = np.vstack([stub_embedder.embed([s], verbose=False) for s in seqs])

    np.testing.assert_allclose(together, alone, rtol=1e-6, atol=1e-6)


def test_embed_respects_batch_size(stub_embedder):
    """Results must not change when the batch size changes."""
    seqs = ["ACDE", "KLMNPQRSTV", "WY", "GGGG", "MMMMMM"]
    a = stub_embedder.embed(seqs, verbose=False)
    stub_embedder.batch_size = 5
    b = stub_embedder.embed(seqs, verbose=False)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_embed_cache_roundtrip(stub_embedder, tmp_path):
    seqs = ["ACDE", "KLMN"]
    ids = ["id1", "id2"]
    cache = tmp_path / "emb.npz"

    first = stub_embedder.embed_cached(seqs, ids, cache, verbose=False)
    assert cache.exists()
    second = stub_embedder.embed_cached(seqs, ids, cache, verbose=False)
    np.testing.assert_array_equal(first, second)


def test_cache_is_invalidated_when_ids_change(stub_embedder, tmp_path):
    """A stale cache must never be served for a different sequence set.

    Without the id check, changing a QC filter or the subsample seed would
    silently reuse embeddings belonging to other sequences -- invisible in the
    metrics and extremely hard to find afterwards.
    """
    cache = tmp_path / "emb.npz"
    stub_embedder.embed_cached(["ACDE", "KLMN"], ["id1", "id2"], cache, verbose=False)

    changed = stub_embedder.embed_cached(["WYWY", "GGGG"], ["id3", "id4"],
                                         cache, verbose=False)
    expected = stub_embedder.embed(["WYWY", "GGGG"], verbose=False)
    np.testing.assert_allclose(changed, expected, rtol=1e-6)
