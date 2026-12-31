"""Figures.  Every function writes a PNG under ``reports/figures/``.

Matplotlib is forced to the non-interactive Agg backend so that the end-to-end
script runs identically in a terminal and in CI.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = "tab10"


def _fig_path(cfg: dict, name: str) -> Path:
    p = Path(cfg["paths"]["figures"])
    p.mkdir(parents=True, exist_ok=True)
    return p / name


def plot_embedding_projections(X: np.ndarray, labels: np.ndarray, cfg: dict,
                               suffix: str = "") -> dict:
    """PCA and UMAP of the ESM-2 embeddings, coloured by family.

    Both are fitted on the full embedding matrix.  That is fine *because these
    are figures only* -- neither projection is ever fed to a classifier, so
    there is nothing to leak into. If a projection were used as model input it
    would have to be fitted on train alone.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    Xs = StandardScaler().fit_transform(X)
    tag = f"_{suffix}" if suffix else ""
    out: dict = {}

    # --- PCA --------------------------------------------------------------
    n_comp = cfg["dimreduce"]["pca_components"]
    pca_full = PCA(n_components=min(50, X.shape[1], X.shape[0]), random_state=cfg["seed"])
    P_full = pca_full.fit_transform(Xs)
    P = P_full[:, :n_comp]
    evr = pca_full.explained_variance_ratio_
    out["pca_explained_variance_first2"] = float(evr[:2].sum())
    out["pca_components_for_90pct"] = int(np.searchsorted(np.cumsum(evr), 0.90) + 1)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    for lab in sorted(set(labels)):
        m = labels == lab
        ax.scatter(P[m, 0], P[m, 1], s=11, alpha=0.65, label=lab)
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% variance)")
    ax.set_title(f"PCA of ESM-2 embeddings, coloured by Pfam family{(' — '+suffix) if suffix else ''}")
    ax.legend(fontsize=7, markerscale=2, loc="best", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(_fig_path(cfg, f"protein_pca{tag}.png"), dpi=150)
    plt.close(fig)

    # --- scree ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(np.arange(1, len(evr) + 1), np.cumsum(evr), marker="o", ms=3)
    ax.axhline(0.9, color="crimson", ls="--", lw=1, label="90% variance")
    ax.set_xlabel("principal components")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title("ESM-2 embedding variance is spread across many dimensions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(_fig_path(cfg, f"protein_pca_scree{tag}.png"), dpi=150)
    plt.close(fig)

    # --- UMAP -------------------------------------------------------------
    try:
        import umap

        u = cfg["dimreduce"]["umap"]
        reducer = umap.UMAP(
            n_neighbors=u["n_neighbors"], min_dist=u["min_dist"],
            n_components=u["n_components"], metric=u["metric"],
            random_state=cfg["seed"],
        )
        U = reducer.fit_transform(Xs)
        fig, ax = plt.subplots(figsize=(8, 6.5))
        for lab in sorted(set(labels)):
            m = labels == lab
            ax.scatter(U[m, 0], U[m, 1], s=11, alpha=0.65, label=lab)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_title(f"UMAP of ESM-2 embeddings, coloured by Pfam family{(' — '+suffix) if suffix else ''}")
        ax.legend(fontsize=7, markerscale=2, loc="best", framealpha=0.9)
        fig.tight_layout()
        fig.savefig(_fig_path(cfg, f"protein_umap{tag}.png"), dpi=150)
        plt.close(fig)
        out["umap"] = "ok"
    except Exception as exc:  # noqa: BLE001
        out["umap"] = f"skipped: {type(exc).__name__}: {exc}"
        print(f"    UMAP skipped: {exc}")

    print(f"    PCA: first 2 PCs explain {out['pca_explained_variance_first2']*100:.1f}% "
          f"of variance; {out['pca_components_for_90pct']} PCs needed for 90%")
    return out


def plot_learning_curve(lc: dict, cfg: dict, filename: str,
                        family_set: str = "") -> None:
    """ESM-2 vs k-mer baseline as a function of labelled examples per class.

    Log-scaled x axis, because the interesting behaviour is at the small end
    and a linear axis compresses it into the left margin.
    """
    sizes = lc["train_sizes_per_class"]
    fig, ax = plt.subplots(figsize=(7.6, 5))

    for key, label, colour in [
        ("esm2_logreg", "ESM-2 embeddings + LogReg", "tab:blue"),
        ("kmer_tfidf_logreg", "k-mer TF-IDF + LogReg", "tab:orange"),
    ]:
        means = np.array([lc[key][str(s)]["mean_macro_f1"]
                          if str(s) in lc[key] else lc[key][s]["mean_macro_f1"]
                          for s in sizes])
        stds = np.array([lc[key][str(s)]["std_macro_f1"]
                         if str(s) in lc[key] else lc[key][s]["std_macro_f1"]
                         for s in sizes])
        ax.plot(sizes, means, marker="o", color=colour, label=label, lw=1.8)
        ax.fill_between(sizes, means - stds, means + stds, color=colour, alpha=0.18)

    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("labelled training sequences per family (log scale)")
    ax.set_ylabel("macro-F1 on the held-out test set")
    title = "Where the protein language model actually helps: the low-data regime"
    if family_set:
        title += f"\n(family set: {family_set}; shaded band = ±1 SD over "
        title += f"{lc['n_repeats']} subsamples)"
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(_fig_path(cfg, filename), dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], cfg: dict,
                          filename: str, title: str) -> None:
    short = [c.split("_", 1)[-1][:22] for c in class_names]
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=short, yticklabels=short, ax=ax)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(_fig_path(cfg, filename), dpi=150)
    plt.close(fig)


def plot_cv_scores(fold_scores: dict[str, list[float]], cfg: dict,
                   filename: str = "genomic_cv_scores.png",
                   metric: str = "ROC-AUC") -> None:
    """Per-fold scores for each model: box plot plus the individual folds.

    With only 5 folds the individual points matter more than the box, so they
    are drawn on top -- a box plot of 5 numbers invites over-reading.
    """
    names = list(fold_scores)
    data = [fold_scores[n] for n in names]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.boxplot(data, tick_labels=names, widths=0.5,
               boxprops=dict(alpha=0.45), medianprops=dict(color="black"))
    for i, vals in enumerate(data, start=1):
        jitter = np.linspace(-0.08, 0.08, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=40, zorder=3, alpha=0.9)
    ax.set_ylabel(f"{metric} (per fold)")
    ax.set_title(f"5-fold stratified CV: {metric} by model (each point = one fold)")
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=9)
    fig.tight_layout()
    fig.savefig(_fig_path(cfg, filename), dpi=150)
    plt.close(fig)


def plot_training_curves(histories: list[list[dict]], cfg: dict,
                         filename: str = "genomic_training_curves.png") -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, h in enumerate(histories):
        ep = [x["epoch"] for x in h]
        ax.plot(ep, [x["train_loss"] for x in h], lw=1, alpha=0.55,
                label="train" if i == 0 else None, color="tab:blue")
        ax.plot(ep, [x["val_loss"] for x in h], lw=1.4,
                label="validation" if i == 0 else None, color="tab:red")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("1D-CNN training: one line pair per CV fold (early stopping on val loss)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(_fig_path(cfg, filename), dpi=150)
    plt.close(fig)


def plot_filter_pwms(weights: np.ndarray, cfg: dict, top_n: int = 8,
                     filename: str = "genomic_filter_pwms.png",
                     alphabet: str = "ACGT") -> None:
    """Visualise first-layer convolutional filters as position-weight heatmaps.

    ``weights`` has shape ``(n_filters, 4, kernel_size)``.  Filters are ranked
    by the L2 norm of their weights, which is a crude proxy for "how much this
    filter does"; it is NOT a claim that a high-norm filter has learned a real
    biological motif.  Reading motifs out of first-layer filters is suggestive
    at best -- a properly grounded version would use activation-maximising
    subsequences over the real input and compare to a JASPAR/HOCOMOCO motif
    database, which this project does not do.
    """
    order = np.argsort(-np.linalg.norm(weights.reshape(len(weights), -1), axis=1))
    sel = order[:top_n]
    ncols = 4
    nrows = int(np.ceil(len(sel) / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.1 * nrows))
    axes = np.atleast_1d(axes).ravel()
    vmax = float(np.abs(weights[sel]).max())

    for ax, fi in zip(axes, sel):
        w = weights[fi]
        sns.heatmap(w, cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax,
                    yticklabels=list(alphabet), xticklabels=False,
                    cbar=False, ax=ax)
        ax.set_title(f"filter {fi} (|w|={np.linalg.norm(w):.2f})", fontsize=8)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7)
    for ax in axes[len(sel):]:
        ax.axis("off")

    fig.suptitle("First-layer 1D-CNN filters as position-weight matrices "
                 "(red = positive weight)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(_fig_path(cfg, filename), dpi=150)
    plt.close(fig)
