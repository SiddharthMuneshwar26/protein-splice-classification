"""1D-CNN: architecture shapes and a short end-to-end training smoke test."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.genomic_cnn import (  # noqa: E402
    binary_metrics,
    build_cnn,
    predict_proba_cnn,
    summarise_folds,
    train_cnn_fold,
)
from src.preprocess import one_hot_batch  # noqa: E402


@pytest.fixture
def tiny_cnn_cfg(cfg):
    """The real config, but with epochs cut to 2 so the test is fast."""
    import copy

    c = copy.deepcopy(cfg)
    c["genomic"]["cnn"]["max_epochs"] = 2
    c["genomic"]["cnn"]["early_stopping_patience"] = 2
    c["genomic"]["cnn"]["batch_size"] = 16
    return c


# The canonical 5' splice-donor consensus. Six bases rather than two, because
# a 2-mer motif occurs by chance at the same position in 1/16 of the negative
# sequences, which caps achievable accuracy at ~94% and makes the "can it
# learn?" assertion flaky for reasons that have nothing to do with the model.
# At six bases the chance collision rate is 1/4096.
PLANTED_MOTIF = "GTAAGT"


def make_separable_data(n: int = 120, length: int = 60, seed: int = 0):
    """Synthetic DNA where the positive class carries a fixed central motif.

    Deliberately learnable, so that a failure to fit points at the training
    loop rather than at an impossible task.
    """
    rng = np.random.default_rng(seed)
    seqs, labels = [], []
    start = length // 2
    for i in range(n):
        s = list(rng.choice(list("ACGT"), size=length))
        label = i % 2
        if label == 1:
            s[start : start + len(PLANTED_MOTIF)] = list(PLANTED_MOTIF)
        seqs.append("".join(s))
        labels.append(label)
    return one_hot_batch(seqs, length), np.array(labels)


# ---------------------------------------------------------------------------
# architecture
# ---------------------------------------------------------------------------
def test_build_cnn_output_shape(cfg):
    model = build_cnn(cfg["genomic"]["cnn"], n_channels=4, seq_len=60)
    out = model(torch.randn(7, 4, 60))
    assert out.shape == (7, 2), "must emit 2 logits per sequence"


def test_cnn_first_layer_matches_config(cfg):
    c = cfg["genomic"]["cnn"]
    model = build_cnn(c, n_channels=4, seq_len=60)
    first = model[0]

    assert first.in_channels == 4, "4 input channels, one per DNA base"
    assert first.out_channels == c["conv_blocks"][0]["out_channels"]
    assert first.kernel_size[0] == c["conv_blocks"][0]["kernel_size"]


def test_cnn_handles_various_sequence_lengths(cfg):
    for length in (32, 60, 100):
        model = build_cnn(cfg["genomic"]["cnn"], n_channels=4, seq_len=length)
        out = model(torch.randn(3, 4, length))
        assert out.shape == (3, 2)


# ---------------------------------------------------------------------------
# training smoke test
# ---------------------------------------------------------------------------
def test_two_epoch_training_runs(tiny_cnn_cfg):
    X, y = make_separable_data()
    model, history, best_val = train_cnn_fold(
        X[:80], y[:80], X[80:], y[80:], tiny_cnn_cfg, device="cpu", seed=0
    )

    assert len(history) == 2, "max_epochs=2 must mean exactly 2 epochs"
    assert all(np.isfinite(h["train_loss"]) for h in history)
    assert all(np.isfinite(h["val_loss"]) for h in history)
    assert np.isfinite(best_val)


def test_training_actually_updates_weights(tiny_cnn_cfg):
    X, y = make_separable_data()
    before = build_cnn(tiny_cnn_cfg["genomic"]["cnn"], 4, X.shape[2])
    w0 = before[0].weight.detach().clone()

    model, _, _ = train_cnn_fold(X[:80], y[:80], X[80:], y[80:],
                                 tiny_cnn_cfg, device="cpu", seed=0)
    w1 = model[0].weight.detach()

    assert w0.shape == w1.shape
    assert not torch.allclose(w0, w1), "weights must change during training"


def test_predict_proba_is_a_distribution(tiny_cnn_cfg):
    X, y = make_separable_data()
    model, _, _ = train_cnn_fold(X[:80], y[:80], X[80:], y[80:],
                                 tiny_cnn_cfg, device="cpu", seed=0)
    proba = predict_proba_cnn(model, X[80:], device="cpu")

    assert proba.shape == (40, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_predict_is_batch_size_invariant(tiny_cnn_cfg):
    X, y = make_separable_data()
    model, _, _ = train_cnn_fold(X[:80], y[:80], X[80:], y[80:],
                                 tiny_cnn_cfg, device="cpu", seed=0)
    a = predict_proba_cnn(model, X[80:], device="cpu", batch_size=256)
    b = predict_proba_cnn(model, X[80:], device="cpu", batch_size=7)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_training_is_reproducible_with_same_seed(tiny_cnn_cfg):
    X, y = make_separable_data()
    outs = []
    for _ in range(2):
        model, _, _ = train_cnn_fold(X[:80], y[:80], X[80:], y[80:],
                                     tiny_cnn_cfg, device="cpu", seed=42)
        outs.append(predict_proba_cnn(model, X[80:], device="cpu"))
    np.testing.assert_allclose(outs[0], outs[1], rtol=1e-6, atol=1e-7)


def test_longer_training_learns_the_motif(cfg):
    """Sanity check that the model CAN fit a planted signal.

    Not a 2-epoch smoke test: this one asserts the pipeline is capable of
    learning, which is what makes a poor score on real data interpretable as a
    statement about the data rather than about a broken model.
    """
    import copy

    c = copy.deepcopy(cfg)
    c["genomic"]["cnn"]["max_epochs"] = 40
    c["genomic"]["cnn"]["early_stopping_patience"] = 40

    X, y = make_separable_data(n=400)
    model, _, _ = train_cnn_fold(X[:300], y[:300], X[300:], y[300:],
                                 c, device="cpu", seed=0)
    proba = predict_proba_cnn(model, X[300:], device="cpu")
    acc = (proba.argmax(1) == y[300:]).mean()
    assert acc > 0.85, f"planted motif should be learnable, got accuracy {acc:.3f}"


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def test_binary_metrics_perfect_prediction():
    y = np.array([0, 0, 1, 1])
    m = binary_metrics(y, y, np.array([0.1, 0.2, 0.8, 0.9]))

    assert m["accuracy"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["mcc"] == pytest.approx(1.0)


def test_mcc_exposes_majority_class_collapse():
    """A model predicting only the majority class scores 0 MCC, not 0.7 accuracy.

    This is why MCC is reported: accuracy alone would hide the failure.
    """
    y = np.array([0] * 7 + [1] * 3)
    always_zero = np.zeros(10, dtype=int)
    m = binary_metrics(y, always_zero, np.full(10, 0.3))

    assert m["accuracy"] == pytest.approx(0.7)
    assert m["mcc"] == pytest.approx(0.0)


def test_summarise_folds_mean_and_std():
    folds = [{"roc_auc": 0.8}, {"roc_auc": 0.9}, {"roc_auc": 1.0}]
    s = summarise_folds(folds)

    assert s["roc_auc"]["mean"] == pytest.approx(0.9)
    assert s["roc_auc"]["std"] == pytest.approx(0.1)   # ddof=1
    assert s["roc_auc"]["folds"] == [0.8, 0.9, 1.0]
