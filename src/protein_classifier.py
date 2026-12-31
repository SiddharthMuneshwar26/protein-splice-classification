"""Task 1 -- protein-family classification from raw sequence.

Three model arms, all on the same split:

1. ESM-2 embeddings -> scikit-learn logistic regression
2. ESM-2 embeddings -> small PyTorch MLP (dropout, early stopping on val)
3. k-mer counts + TF-IDF -> logistic regression   (the baseline)

...and each arm is evaluated under **two split regimes**:

* ``random``  -- ordinary stratified random split.
* ``homology`` -- stratified split in which no sequence-identity cluster spans
  train and test (see :mod:`src.splits` for why this is necessary).

Reporting only the random-split numbers would be misleading; reporting only the
homology-aware ones would hide the size of the effect.  Both are reported, and
the gap between them is the single most informative number in this project.

Run::

    python -m src.protein_classifier
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.config import ensure_dirs, get_device, load_config, set_global_seed
from src.datasets import load_protein_dataset
from src.embeddings import ESM2Embedder
from src.preprocess import kmer_matrix
from src.splits import homology_aware_split, leakage_report


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def stratified_three_way(
    n: int, y: np.ndarray, test_size: float, val_size: float, seed: int
):
    """Index arrays for a stratified train/val/test split.

    Two successive stratified splits: hold out test, then carve val out of the
    remainder.  ``val_size`` is a fraction *of the remaining pool*.
    """
    idx = np.arange(n)
    train_pool, test_idx = train_test_split(
        idx, test_size=test_size, stratify=y, random_state=seed
    )
    train_idx, val_idx = train_test_split(
        train_pool, test_size=val_size, stratify=y[train_pool], random_state=seed
    )
    return train_idx, val_idx, test_idx


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray,
             class_names: list[str]) -> dict:
    """macro-F1, accuracy, and one-vs-rest ROC-AUC per class."""
    per_family_auc = {}
    for i, name in enumerate(class_names):
        binary_true = (y_true == i).astype(int)
        if binary_true.sum() in (0, len(binary_true)):
            per_family_auc[name] = float("nan")
        else:
            per_family_auc[name] = float(roc_auc_score(binary_true, y_proba[:, i]))

    finite = [v for v in per_family_auc.values() if np.isfinite(v)]
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_roc_auc_ovr": float(np.mean(finite)) if finite else float("nan"),
        "per_family_roc_auc": per_family_auc,
    }


# ---------------------------------------------------------------------------
# MLP head
# ---------------------------------------------------------------------------
class MLPHead:
    """Small PyTorch MLP over frozen embeddings, with early stopping.

    A plain class rather than a skorch/sklearn wrapper so that the training
    loop -- and specifically *which* loss early stopping watches, and that the
    best (not the last) weights are restored -- is visible rather than buried.
    """

    def __init__(self, input_dim: int, n_classes: int, cfg_mlp: dict,
                 device: str, seed: int):
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        layers: list = []
        prev = input_dim
        for h in cfg_mlp["hidden_sizes"]:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(cfg_mlp["dropout"])]
            prev = h
        layers.append(nn.Linear(prev, n_classes))

        self.model = nn.Sequential(*layers).to(device)
        self.device = device
        self.cfg = cfg_mlp
        self.history: list[dict] = []
        self.best_val_loss = float("inf")
        self.epochs_run = 0

    def fit(self, X_tr, y_tr, X_val, y_val, verbose: bool = True):
        import torch
        import torch.nn as nn

        c = self.cfg
        opt = torch.optim.AdamW(self.model.parameters(), lr=c["lr"],
                                weight_decay=c["weight_decay"])
        loss_fn = nn.CrossEntropyLoss()

        Xtr = torch.tensor(X_tr, dtype=torch.float32, device=self.device)
        ytr = torch.tensor(y_tr, dtype=torch.long, device=self.device)
        Xva = torch.tensor(X_val, dtype=torch.float32, device=self.device)
        yva = torch.tensor(y_val, dtype=torch.long, device=self.device)

        best_val = float("inf")
        best_state = None
        patience = 0

        for epoch in range(c["max_epochs"]):
            self.model.train()
            perm = torch.randperm(len(Xtr), device=self.device)
            epoch_loss = 0.0
            for s in range(0, len(Xtr), c["batch_size"]):
                b = perm[s : s + c["batch_size"]]
                opt.zero_grad()
                loss = loss_fn(self.model(Xtr[b]), ytr[b])
                loss.backward()
                opt.step()
                epoch_loss += float(loss.item()) * len(b)
            epoch_loss /= len(Xtr)

            self.model.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(self.model(Xva), yva).item())
            self.history.append({"epoch": epoch, "train_loss": epoch_loss,
                                 "val_loss": val_loss})

            if val_loss < best_val - 1e-5:
                best_val, patience = val_loss, 0
                best_state = {k: v.detach().clone()
                              for k, v in self.model.state_dict().items()}
            else:
                patience += 1
                if patience >= c["early_stopping_patience"]:
                    if verbose:
                        print(f"        early stop at epoch {epoch} "
                              f"(best val loss {best_val:.4f})")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)   # restore the BEST, not the last
        self.best_val_loss = best_val
        self.epochs_run = len(self.history)
        return self

    def predict_proba(self, X) -> np.ndarray:
        import torch

        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(X, dtype=torch.float32,
                                             device=self.device))
            return torch.softmax(logits, dim=1).cpu().numpy()


# ---------------------------------------------------------------------------
# One split regime -> all three arms
# ---------------------------------------------------------------------------
def run_arms(X, sequences, y, class_names, tr, va, te, cfg, device,
             regime: str) -> dict:
    """Train and evaluate all three arms on one split. Returns a results dict."""
    out: dict = {"regime": regime,
                 "split": {"train": len(tr), "val": len(va), "test": len(te)}}

    # Scale on TRAIN only. Fitting the scaler on all data is a textbook leak.
    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva, Xte = (scaler.transform(X[tr]), scaler.transform(X[va]),
                     scaler.transform(X[te]))

    # arm 1 -- ESM-2 + logistic regression
    lr = LogisticRegression(max_iter=3000, random_state=cfg["seed"])
    lr.fit(Xtr, y[tr])
    pred_lr = lr.predict(Xte)
    out["esm2_logreg"] = evaluate(y[te], pred_lr, lr.predict_proba(Xte), class_names)
    out["confusion_matrix_esm2_logreg"] = confusion_matrix(y[te], pred_lr).tolist()
    out["_cm_lr"] = confusion_matrix(y[te], pred_lr)
    out["_report_lr"] = classification_report(
        y[te], pred_lr, target_names=class_names, digits=4, zero_division=0
    )
    print(f"      ESM-2 + LogReg   macro-F1 {out['esm2_logreg']['macro_f1']:.4f}  "
          f"acc {out['esm2_logreg']['accuracy']:.4f}  "
          f"AUC {out['esm2_logreg']['macro_roc_auc_ovr']:.4f}")

    # arm 2 -- ESM-2 + MLP
    mlp = MLPHead(X.shape[1], len(class_names), cfg["protein"]["mlp"],
                  device, cfg["seed"])
    mlp.fit(Xtr, y[tr], Xva, y[va])
    proba = mlp.predict_proba(Xte)
    m = evaluate(y[te], proba.argmax(1), proba, class_names)
    m["epochs_run"] = mlp.epochs_run
    m["best_val_loss"] = mlp.best_val_loss
    out["esm2_mlp"] = m
    out["confusion_matrix_esm2_mlp"] = confusion_matrix(y[te], proba.argmax(1)).tolist()
    out["_cm_mlp"] = confusion_matrix(y[te], proba.argmax(1))
    print(f"      ESM-2 + MLP      macro-F1 {m['macro_f1']:.4f}  "
          f"acc {m['accuracy']:.4f}  AUC {m['macro_roc_auc_ovr']:.4f}  "
          f"({mlp.epochs_run} epochs)")

    # arm 3 -- k-mer + TF-IDF baseline
    kb = cfg["protein"]["kmer_baseline"]
    Ktr, vec = kmer_matrix([sequences[i] for i in tr], kb["k"],
                           use_tfidf=kb["use_tfidf"],
                           max_features=kb["max_features"])
    Kte, _ = kmer_matrix([sequences[i] for i in te], kb["k"],
                         fitted_vectorizer=vec)
    kmer_lr = LogisticRegression(max_iter=3000, random_state=cfg["seed"])
    kmer_lr.fit(Ktr, y[tr])
    m = evaluate(y[te], kmer_lr.predict(Kte), kmer_lr.predict_proba(Kte), class_names)
    m["n_features"] = int(Ktr.shape[1])
    m["k"] = kb["k"]
    out["kmer_tfidf_logreg"] = m
    print(f"      k-mer + LogReg   macro-F1 {m['macro_f1']:.4f}  "
          f"acc {m['accuracy']:.4f}  AUC {m['macro_roc_auc_ovr']:.4f}  "
          f"({m['n_features']} features)")

    return out


# ---------------------------------------------------------------------------
# Low-data learning curve
# ---------------------------------------------------------------------------
def learning_curve(X, sequences, y, class_names, tr, te, cfg) -> dict:
    """ESM-2 vs k-mer baseline as the training set shrinks.

    This is the experiment that actually distinguishes the two representations.
    At several hundred examples per class both are near-perfect and the
    comparison is uninformative; a pretrained protein language model is
    supposed to earn its keep when labels are scarce, which is the realistic
    situation for a new target.

    For each training-set size we draw ``n_repeats`` independent class-balanced
    subsamples of the *training* indices and evaluate on the fixed test set, so
    the error bars reflect subsample variance rather than test-set variance.
    """
    import numpy as np

    rng = np.random.default_rng(cfg["seed"])
    lc_cfg = cfg["protein"]["learning_curve"]
    kb = cfg["protein"]["kmer_baseline"]

    by_class = {c: tr[y[tr] == c] for c in np.unique(y[tr])}
    min_avail = min(len(v) for v in by_class.values())
    sizes = [s for s in lc_cfg["train_sizes_per_class"] if s <= min_avail]

    out: dict = {"train_sizes_per_class": sizes, "n_repeats": lc_cfg["n_repeats"],
                 "esm2_logreg": {}, "kmer_tfidf_logreg": {}}

    for n_per_class in sizes:
        esm_scores, kmer_scores = [], []
        for rep in range(lc_cfg["n_repeats"]):
            sub = np.concatenate([
                rng.choice(by_class[c], size=n_per_class, replace=False)
                for c in sorted(by_class)
            ])

            # ESM-2 arm
            scaler = StandardScaler().fit(X[sub])
            lr = LogisticRegression(max_iter=5000, random_state=cfg["seed"] + rep)
            lr.fit(scaler.transform(X[sub]), y[sub])
            esm_scores.append(f1_score(y[te],
                                       lr.predict(scaler.transform(X[te])),
                                       average="macro"))

            # k-mer arm -- vectoriser refitted on each subsample, as it must be
            Ktr, vec = kmer_matrix([sequences[i] for i in sub], kb["k"],
                                   use_tfidf=kb["use_tfidf"],
                                   max_features=kb["max_features"])
            Kte, _ = kmer_matrix([sequences[i] for i in te], kb["k"],
                                 fitted_vectorizer=vec)
            klr = LogisticRegression(max_iter=5000, random_state=cfg["seed"] + rep)
            klr.fit(Ktr, y[sub])
            kmer_scores.append(f1_score(y[te], klr.predict(Kte), average="macro"))

        out["esm2_logreg"][n_per_class] = {
            "mean_macro_f1": float(np.mean(esm_scores)),
            "std_macro_f1": float(np.std(esm_scores)),
            "scores": [float(s) for s in esm_scores],
        }
        out["kmer_tfidf_logreg"][n_per_class] = {
            "mean_macro_f1": float(np.mean(kmer_scores)),
            "std_macro_f1": float(np.std(kmer_scores)),
            "scores": [float(s) for s in kmer_scores],
        }
        print(f"      n={n_per_class:>4}/class   "
              f"ESM-2 {np.mean(esm_scores):.4f}+/-{np.std(esm_scores):.4f}   "
              f"k-mer {np.mean(kmer_scores):.4f}+/-{np.std(kmer_scores):.4f}   "
              f"gap {np.mean(esm_scores)-np.mean(kmer_scores):+.4f}")

    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(cfg: dict, family_set: str | None = None,
        force_embeddings: bool = False) -> dict:
    ensure_dirs(cfg)
    set_global_seed(cfg["seed"])
    device = get_device()
    reports_dir = Path(cfg["paths"]["reports"])

    family_set = family_set or cfg["protein"]["default_family_set"]

    print("=" * 74)
    print(f"TASK 1 -- protein-family classification  [family set: {family_set}]")
    print("=" * 74)

    # --- data ------------------------------------------------------------
    frame, qc = load_protein_dataset(cfg, family_set=family_set)
    print("\nQC report:\n")
    print(qc.to_markdown())
    (reports_dir / f"protein_qc_report_{family_set}.md").write_text(
        qc.to_markdown(), encoding="utf-8")

    le = LabelEncoder()
    y = le.fit_transform(frame["label"].to_numpy())
    class_names = list(le.classes_)
    sequences = frame["sequence"].tolist()
    print(f"\n{len(frame)} sequences, {len(class_names)} families, device={device}")

    results: dict = {
        "family_set": family_set,
        "families": cfg["protein"]["family_sets"][family_set],
        "n_sequences": len(frame),
        "classes": class_names,
        "device": device,
        "seed": cfg["seed"],
        "qc": qc.as_dict(),
    }

    # --- embeddings -------------------------------------------------------
    print("\n[1/5] ESM-2 embeddings")
    emb_cfg = cfg["protein"]["esm"]
    embedder = ESM2Embedder(
        model_name=emb_cfg["model_name"], device=device,
        batch_size=emb_cfg["batch_size"], max_tokens=emb_cfg["max_tokens"],
    )
    cache = Path(emb_cfg["embedding_cache"])
    cache = cache.with_name(f"{cache.stem}_{family_set}{cache.suffix}")
    X = embedder.embed_cached(sequences, frame["id"].tolist(), cache,
                              force=force_embeddings)
    print(f"    embeddings: {X.shape}")
    results["esm_model"] = emb_cfg["model_name"]
    results["embedding_dim"] = int(X.shape[1])

    # --- regime A: ordinary stratified random split ------------------------
    print("\n[2/5] split regime: RANDOM (stratified)")
    tr, va, te = stratified_three_way(
        len(frame), y,
        cfg["protein"]["split"]["test_size"],
        cfg["protein"]["split"]["val_size"],
        cfg["seed"],
    )
    print(f"    train={len(tr)} val={len(va)} test={len(te)}")
    leak_random = leakage_report(sequences, tr, te, k=5)
    print(f"    leakage: {leak_random['frac_test_with_train_neighbour_above_0.5']*100:.1f}% "
          f"of test sequences have a >0.5-Jaccard neighbour in train "
          f"({leak_random['frac_test_with_train_neighbour_above_0.9']*100:.1f}% above 0.9)")
    res_random = run_arms(X, sequences, y, class_names, tr, va, te, cfg,
                          device, "random")
    res_random["leakage"] = leak_random

    # --- regime B: homology-aware split ------------------------------------
    print("\n[3/5] split regime: HOMOLOGY-AWARE (no identity cluster spans train/test)")
    htr, hva, hte, cluster_info = homology_aware_split(
        sequences, y,
        test_size=cfg["protein"]["split"]["test_size"],
        val_size=cfg["protein"]["split"]["val_size"],
        threshold=0.5, k=5, seed=cfg["seed"],
    )
    print(f"    {cluster_info['n_clusters']} identity clusters "
          f"(largest {cluster_info['largest_cluster']}, "
          f"{cluster_info['singleton_clusters']} singletons)")
    print(f"    train={len(htr)} val={len(hva)} test={len(hte)}")
    leak_homology = leakage_report(sequences, htr, hte, k=5)
    print(f"    leakage: {leak_homology['frac_test_with_train_neighbour_above_0.5']*100:.1f}% "
          f"of test sequences have a >0.5-Jaccard neighbour in train "
          f"({leak_homology['frac_test_with_train_neighbour_above_0.9']*100:.1f}% above 0.9)")
    res_homology = run_arms(X, sequences, y, class_names, htr, hva, hte, cfg,
                            device, "homology")
    res_homology["leakage"] = leak_homology
    res_homology["cluster_info"] = cluster_info

    # --- low-data learning curve -------------------------------------------
    print("\n[4/5] low-data learning curve (homology-aware split, fixed test set)")
    results["learning_curve"] = learning_curve(
        X, sequences, y, class_names, htr, hte, cfg
    )

    # --- figures -----------------------------------------------------------
    print("\n[5/5] figures")
    from src.viz import (plot_confusion_matrix, plot_embedding_projections,
                         plot_learning_curve)

    proj = plot_embedding_projections(X, frame["label"].to_numpy(), cfg,
                                      suffix=family_set)
    results["projection_stats"] = proj
    plot_confusion_matrix(res_random["_cm_lr"], class_names, cfg,
                          f"protein_confusion_random_esm2_logreg_{family_set}.png",
                          f"ESM-2 + LogReg, random split ({family_set})")
    plot_confusion_matrix(res_homology["_cm_lr"], class_names, cfg,
                          f"protein_confusion_homology_esm2_logreg_{family_set}.png",
                          f"ESM-2 + LogReg, homology-aware split ({family_set})")
    plot_confusion_matrix(res_homology["_cm_mlp"], class_names, cfg,
                          f"protein_confusion_homology_esm2_mlp_{family_set}.png",
                          f"ESM-2 + MLP, homology-aware split ({family_set})")
    plot_learning_curve(results["learning_curve"], cfg,
                        f"protein_learning_curve_{family_set}.png", family_set)

    (reports_dir / f"protein_classification_report_homology_{family_set}.txt").write_text(
        res_homology["_report_lr"], encoding="utf-8")
    (reports_dir / f"protein_classification_report_random_{family_set}.txt").write_text(
        res_random["_report_lr"], encoding="utf-8")

    for d in (res_random, res_homology):
        for key in [k for k in d if k.startswith("_")]:
            d.pop(key)
    results["random_split"] = res_random
    results["homology_split"] = res_homology

    out = reports_dir / f"protein_results_{family_set}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # --- summary -----------------------------------------------------------
    print("\n" + "=" * 74)
    print("SUMMARY -- test-set macro-F1 (and accuracy), by split regime")
    print("=" * 74)
    print(f"{'model':<24}{'random':>18}{'homology-aware':>20}{'drop':>10}")
    for key, label in [("esm2_logreg", "ESM-2 + LogReg"),
                       ("esm2_mlp", "ESM-2 + MLP"),
                       ("kmer_tfidf_logreg", f"k-mer TF-IDF + LogReg")]:
        a = res_random[key]["macro_f1"]
        b = res_homology[key]["macro_f1"]
        print(f"{label:<24}{a:>18.4f}{b:>20.4f}{a-b:>+10.4f}")
    print(f"\nresults -> {out}")
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Protein-family classification.")
    p.add_argument("--config", default=None)
    p.add_argument("--family-set", default=None,
                   help="One set name, or 'all' for every set in config.yaml")
    p.add_argument("--force-embeddings", action="store_true")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    sets = (list(cfg["protein"]["family_sets"])
            if args.family_set == "all" else [args.family_set])
    for s in sets:
        run(cfg, family_set=s, force_embeddings=args.force_embeddings)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
