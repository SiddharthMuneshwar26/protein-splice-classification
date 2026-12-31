"""Task 2 -- binary regulatory-site classification with a 1D-CNN.

A PyTorch 1D-CNN over one-hot encoded 60 bp windows from the UCI
splice-junction dataset, against an engineered k-mer-frequency comparison arm,
under 5-fold stratified cross-validation.

Design notes that matter for reading the numbers:

* Early stopping needs a validation set that is **not** the fold's test split.
  An inner validation split is carved out of each training fold, so the fold's
  test data is touched exactly once, for scoring.  Early-stopping on the test
  fold is a common and badly under-reported leak; it inflates CV scores while
  looking entirely normal.
* Class rebalancing uses **loss class weights** rather than a weighted sampler.
  The imbalance here is mild (roughly 45/55), so reweighting the loss is
  sufficient and -- unlike oversampling -- it does not duplicate sequences,
  which keeps the de-duplication done in QC meaningful.
* Both arms see exactly the same folds, from the same seeded splitter.

Run::

    python -m src.genomic_cnn
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import ensure_dirs, get_device, load_config, set_global_seed
from src.datasets import class_balance, load_splice_dataset
from src.preprocess import kmer_matrix, one_hot_batch


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_cnn(cfg_cnn: dict, n_channels: int, seq_len: int):
    """Two conv blocks (conv -> BN -> ReLU -> maxpool -> dropout), dense head."""
    import torch
    import torch.nn as nn

    layers: list = []
    in_ch = n_channels
    length = seq_len
    for block in cfg_cnn["conv_blocks"]:
        layers += [
            nn.Conv1d(in_ch, block["out_channels"], kernel_size=block["kernel_size"],
                      padding=block["kernel_size"] // 2),
            nn.BatchNorm1d(block["out_channels"]),
            nn.ReLU(),
            nn.MaxPool1d(cfg_cnn["pool_size"]),
            nn.Dropout(cfg_cnn["dropout"]),
        ]
        in_ch = block["out_channels"]
        length = length // cfg_cnn["pool_size"]

    layers += [
        nn.Flatten(),
        nn.Linear(in_ch * length, cfg_cnn["dense_units"]),
        nn.ReLU(),
        nn.Dropout(cfg_cnn["dropout"]),
        nn.Linear(cfg_cnn["dense_units"], 2),
    ]
    return nn.Sequential(*layers)


def train_cnn_fold(Xtr, ytr, Xva, yva, cfg: dict, device: str, seed: int,
                   verbose: bool = False):
    """Train one fold with early stopping on the inner validation loss.

    Returns ``(model, history, best_val_loss)``.  The best weights are restored
    before returning, so the caller always scores the early-stopped model and
    not whatever the last epoch happened to produce.
    """
    import torch
    import torch.nn as nn

    c = cfg["genomic"]["cnn"]
    torch.manual_seed(seed)
    model = build_cnn(c, Xtr.shape[1], Xtr.shape[2]).to(device)

    # Class weights from the TRAINING fold only.
    counts = np.bincount(ytr, minlength=2).astype(np.float64)
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
    if c["rebalance"] == "class_weights":
        loss_fn = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device)
        )
    else:
        loss_fn = nn.CrossEntropyLoss()

    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"],
                            weight_decay=c["weight_decay"])

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.long, device=device)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=device)
    yva_t = torch.tensor(yva, dtype=torch.long, device=device)

    best_val = float("inf")
    best_state = None
    patience = 0
    history: list[dict] = []

    for epoch in range(c["max_epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr_t), device=device)
        run_loss = 0.0
        for s in range(0, len(Xtr_t), c["batch_size"]):
            b = perm[s : s + c["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[b]), ytr_t[b])
            loss.backward()
            opt.step()
            run_loss += float(loss.item()) * len(b)
        run_loss /= len(Xtr_t)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xva_t), yva_t).item())
        history.append({"epoch": epoch, "train_loss": run_loss, "val_loss": val_loss})

        if val_loss < best_val - 1e-5:
            best_val, patience = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= c["early_stopping_patience"]:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    if verbose:
        print(f"        {len(history)} epochs, best inner-val loss {best_val:.4f}")
    return model, history, best_val


def predict_proba_cnn(model, X, device: str, batch_size: int = 256) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            xb = torch.tensor(X[s : s + batch_size], dtype=torch.float32, device=device)
            out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def binary_metrics(y_true, y_pred, y_score) -> dict:
    """Metric set for an imbalanced binary task.

    MCC and average precision are included alongside ROC-AUC because accuracy
    and ROC-AUC both flatter a model on imbalanced data; MCC is the one that
    actually moves when a model collapses onto the majority class.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def summarise_folds(fold_metrics: list[dict]) -> dict:
    """mean +/- sample standard deviation across folds, per metric."""
    keys = fold_metrics[0].keys()
    out = {}
    for k in keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=np.float64)
        out[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)),
            "folds": [float(v) for v in vals],
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(cfg: dict) -> dict:
    ensure_dirs(cfg)
    set_global_seed(cfg["seed"])
    device = get_device()
    reports_dir = Path(cfg["paths"]["reports"])

    print("=" * 74)
    print("TASK 2 -- binary regulatory-site classification (splice junctions)")
    print("=" * 74)

    frame, qc = load_splice_dataset(cfg)
    print("\nQC report:\n")
    print(qc.to_markdown())
    (reports_dir / "genomic_qc_report.md").write_text(qc.to_markdown(), encoding="utf-8")

    sequences = frame["sequence"].tolist()
    y = frame["y"].to_numpy()
    seq_len = cfg["genomic"]["sequence_length"]
    balance = class_balance(y)
    print(f"\n{len(frame)} sequences, class balance {balance}, device={device}")

    X_onehot = one_hot_batch(sequences, seq_len, cfg["genomic"]["qc"]["allowed_bases"])
    print(f"one-hot tensor: {X_onehot.shape}  (channels-first for Conv1d)")

    results: dict = {
        "n_sequences": len(frame),
        "class_balance": balance,
        "device": device,
        "seed": cfg["seed"],
        "qc": qc.as_dict(),
        "rebalance": cfg["genomic"]["cnn"]["rebalance"],
        "sequence_length": seq_len,
    }

    n_splits = cfg["genomic"]["cv"]["n_splits"]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg["seed"])

    cnn_folds: list[dict] = []
    kmer_folds: list[dict] = []
    logreg_folds: list[dict] = []
    histories: list[list[dict]] = []
    fold_class_balance: list[dict] = []
    first_layer_weights = None

    kb = cfg["genomic"]["kmer_arm"]

    print(f"\n{n_splits}-fold stratified cross-validation")
    for fold, (train_idx, test_idx) in enumerate(skf.split(X_onehot, y)):
        print(f"  fold {fold + 1}/{n_splits}  "
              f"train={len(train_idx)} test={len(test_idx)}")
        fold_class_balance.append({
            "train": class_balance(y[train_idx]),
            "test": class_balance(y[test_idx]),
        })

        # Inner validation split for early stopping -- carved from TRAIN only.
        inner_tr, inner_va = train_test_split(
            train_idx,
            test_size=cfg["genomic"]["cv"]["inner_val_size"],
            stratify=y[train_idx],
            random_state=cfg["seed"] + fold,
        )

        # --- CNN arm ------------------------------------------------------
        model, history, _ = train_cnn_fold(
            X_onehot[inner_tr], y[inner_tr], X_onehot[inner_va], y[inner_va],
            cfg, device, seed=cfg["seed"] + fold, verbose=True,
        )
        histories.append(history)
        proba = predict_proba_cnn(model, X_onehot[test_idx], device)
        m = binary_metrics(y[test_idx], proba.argmax(1), proba[:, 1])
        m["epochs"] = len(history)
        cnn_folds.append(m)
        print(f"        CNN            ROC-AUC {m['roc_auc']:.4f}  "
              f"F1 {m['f1']:.4f}  MCC {m['mcc']:.4f}")

        if fold == 0:
            first_layer_weights = (
                model[0].weight.detach().cpu().numpy().copy()
            )

        # --- k-mer comparison arm ----------------------------------------
        # Vectoriser fitted on the training fold only.
        Ktr, vec = kmer_matrix([sequences[i] for i in train_idx], kb["k"],
                               use_tfidf=False)
        Kte, _ = kmer_matrix([sequences[i] for i in test_idx], kb["k"],
                             fitted_vectorizer=vec)

        gb = GradientBoostingClassifier(random_state=cfg["seed"] + fold)
        gb.fit(Ktr.toarray(), y[train_idx])
        gp = gb.predict_proba(Kte.toarray())
        m = binary_metrics(y[test_idx], gp.argmax(1), gp[:, 1])
        kmer_folds.append(m)
        print(f"        k-mer+GBM      ROC-AUC {m['roc_auc']:.4f}  "
              f"F1 {m['f1']:.4f}  MCC {m['mcc']:.4f}")

        # A linear model on the same features, as a floor.
        klr = LogisticRegression(max_iter=3000, class_weight="balanced",
                                 random_state=cfg["seed"] + fold)
        klr.fit(Ktr, y[train_idx])
        lp = klr.predict_proba(Kte)
        m = binary_metrics(y[test_idx], lp.argmax(1), lp[:, 1])
        logreg_folds.append(m)
        print(f"        k-mer+LogReg   ROC-AUC {m['roc_auc']:.4f}  "
              f"F1 {m['f1']:.4f}  MCC {m['mcc']:.4f}")

    results["cnn"] = summarise_folds(cnn_folds)
    results[f"kmer_k{kb['k']}_gbm"] = summarise_folds(kmer_folds)
    results[f"kmer_k{kb['k']}_logreg"] = summarise_folds(logreg_folds)
    results["fold_class_balance"] = fold_class_balance
    results["kmer_k"] = kb["k"]

    # --- figures -----------------------------------------------------------
    print("\nfigures")
    from src.viz import plot_cv_scores, plot_filter_pwms, plot_training_curves

    plot_cv_scores(
        {
            "1D-CNN": [m["roc_auc"] for m in cnn_folds],
            f"k-mer(k={kb['k']}) + GBM": [m["roc_auc"] for m in kmer_folds],
            f"k-mer(k={kb['k']}) + LogReg": [m["roc_auc"] for m in logreg_folds],
        },
        cfg, metric="ROC-AUC",
    )
    plot_training_curves(histories, cfg)
    if first_layer_weights is not None:
        plot_filter_pwms(first_layer_weights, cfg)
        results["n_first_layer_filters"] = int(first_layer_weights.shape[0])
        results["first_layer_kernel_size"] = int(first_layer_weights.shape[2])

    out = reports_dir / "genomic_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # --- summary -----------------------------------------------------------
    print("\n" + "=" * 74)
    print(f"SUMMARY -- {n_splits}-fold CV, mean +/- SD across folds")
    print("=" * 74)
    print(f"{'model':<26}{'ROC-AUC':>18}{'F1':>18}{'MCC':>18}")
    for key, label in [("cnn", "1D-CNN (one-hot)"),
                       (f"kmer_k{kb['k']}_gbm", f"k-mer(k={kb['k']}) + GBM"),
                       (f"kmer_k{kb['k']}_logreg", f"k-mer(k={kb['k']}) + LogReg")]:
        r = results[key]
        print(f"{label:<26}"
              f"{r['roc_auc']['mean']:>11.4f} ±{r['roc_auc']['std']:<6.4f}"
              f"{r['f1']['mean']:>11.4f} ±{r['f1']['std']:<6.4f}"
              f"{r['mcc']['mean']:>11.4f} ±{r['mcc']['std']:<6.4f}")
    print(f"\nresults -> {out}")
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Genomic 1D-CNN.")
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)
    run(load_config(args.config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
