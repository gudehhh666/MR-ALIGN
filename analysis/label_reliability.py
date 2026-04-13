
# -*- coding: utf-8 -*-
"""
Reasoning-label reliability (separability) analysis using REAL sentence embeddings.

What it does (single-level, multi-label; NO two-level heads):
1) Load JSONL with fields:
     - thinking_seg: [str, ...]
     - thinking_step: [[label,...], ...]   # one or two labels per segment are OK
2) Encode each segment with a sentence embedding model (sentence-transformers).
3) Prototype (centroid) analysis:
     - Multi-label prototype TOP-K (zero-training) micro/macro-F1
     - Prototype multi-label cosine margin stats
4) Linear probe (One-vs-Rest Logistic Regression) with K-fold CV:
     - micro/macro-F1, subset-accuracy, hamming-loss, LRAP
     - per-label F1
5) (Optional) Pairwise distributional separability via MMD (RBF kernel) with subsampling.

Usage:
    python reasoning_label_reliability.py --data path/to/global_space.jsonl --model BAAI/bge-m3 --cv 5 --out out_dir

Notes:
- This script does NOT do any "two-level" Align tactics; it treats your labels exactly as given.
- If some segments have two labels, all metrics are computed in a *multi-label* way.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
import itertools
import numpy as np
import pandas as pd

from sklearn.preprocessing import MultiLabelBinarizer, normalize
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import KFold
from sklearn.metrics import (
    f1_score, hamming_loss, accuracy_score, label_ranking_average_precision_score
)

# --------------------
# Embeddings
# --------------------
def build_embeddings(texts, model_name="BAAI/bge-m3", batch_size=64, device=None, normalize_out=True):
    """
    Encode a list of strings into dense vectors using sentence-transformers.
    """
    try:
        from sentence_transformers import SentenceTransformer
        import torch
    except Exception as e:
        raise RuntimeError(
            "sentence-transformers is required. Install: pip install -U sentence-transformers torch\n"
            f"Import error: {repr(e)}"
        )

    model = SentenceTransformer(model_name, device=device)
    # mean pooling is default; for long texts you can split; here we rely on internal truncation
    emb = model.encode(
        texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=normalize_out
    )
    return emb

# --------------------
# Prototype metrics
# --------------------
def prototype_metrics(X, Y, labels):
    """
    Multi-label prototype (centroid) TOP-K metrics and cosine margin stats.
    Returns metrics dict and (per-sample margins, predicted sets).
    """
    # class centroids
    C = {}
    for j, lab in enumerate(labels):
        idx = np.where(Y[:, j]==1)[0]
        if len(idx)==0:
            continue
        mu = X[idx].mean(axis=0)
        # L2 normalize centroid for cosine
        mu /= (np.linalg.norm(mu) + 1e-12)
        C[lab] = mu

    margins = []
    pred_sets = []
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    for i in range(Xn.shape[0]):
        sims = {lab: float(np.dot(Xn[i], mu)) for lab, mu in C.items()}
        true = set([labels[k] for k in np.where(Y[i]==1)[0]])
        if not true:
            margins.append(np.nan); pred_sets.append([]); continue
        pos = min(sims.get(l, -1.0) for l in true)
        neg = max([sims[l] for l in sims if l not in true] or [-1.0])
        margins.append(pos-neg)
        K = len(true)
        # Top-K by cosine
        topk = sorted(sims.items(), key=lambda kv: -kv[1])[:K]
        pred_sets.append([lab for lab,_ in topk])

    # Multi-label metrics
    mlb = MultiLabelBinarizer(classes=labels)
    Y_pred = mlb.fit_transform(pred_sets)

    metrics = {
        "proto_micro_f1": float(f1_score(Y, Y_pred, average="micro")),
        "proto_macro_f1": float(f1_score(Y, Y_pred, average="macro")),
        "proto_subset_acc": float(accuracy_score(Y, Y_pred)),
        "proto_hamming_loss": float(hamming_loss(Y, Y_pred)),
        "proto_pct_margin_pos": float(np.nanmean(np.array(margins) > 0)),
        "proto_margin_median": float(np.nanmedian(margins)),
        "proto_margin_p25": float(np.nanpercentile(margins, 25)),
        "proto_margin_p75": float(np.nanpercentile(margins, 75))
    }
    return metrics, margins, pred_sets

# --------------------
# Linear probe (OVR-LogReg) K-fold
# --------------------
def ovr_logreg_cv(X, Y, labels, cv=5, C=2.0, seed=42):
    kf = KFold(n_splits=cv, shuffle=True, random_state=seed)
    Y_true_list, Y_pred_list, Y_score_list = [], [], []

    for tr, te in kf.split(X):
        clf = OneVsRestClassifier(
            LogisticRegression(
                solver="saga", max_iter=2000, n_jobs=-1, C=C, class_weight="balanced"
            )
        )
        clf.fit(X[tr], Y[tr])

        # get probabilities
        try:
            scores_te = clf.predict_proba(X[te])
            scores_tr = clf.predict_proba(X[tr])
        except Exception:
            # fall back to decision_function
            raw_te = clf.decision_function(X[te]); scores_te = 1/(1+np.exp(-raw_te))
            raw_tr = clf.decision_function(X[tr]); scores_tr = 1/(1+np.exp(-raw_tr))

        # per-label threshold tuning (coarse)
        thresholds = np.full((Y.shape[1],), 0.5, dtype=float)
        candidates = np.linspace(0.2, 0.8, 13)
        for j in range(Y.shape[1]):
            ytr = Y[tr, j]
            s_tr = scores_tr[:, j]
            best, best_t = -1.0, 0.5
            for t in candidates:
                yhat = (s_tr >= t).astype(int)
                f1 = f1_score(ytr, yhat, zero_division=0)
                if f1 > best:
                    best, best_t = f1, t
            thresholds[j] = best_t

        yhat_te = (scores_te >= thresholds).astype(int)
        Y_true_list.append(Y[te])
        Y_pred_list.append(yhat_te)
        Y_score_list.append(scores_te)

    Y_true = np.vstack(Y_true_list)
    Y_pred = np.vstack(Y_pred_list)
    Y_score = np.vstack(Y_score_list)

    metrics = {
        "ovr_micro_f1": float(f1_score(Y_true, Y_pred, average="micro")),
        "ovr_macro_f1": float(f1_score(Y_true, Y_pred, average="macro")),
        "ovr_subset_acc": float(accuracy_score(Y_true, Y_pred)),
        "ovr_hamming_loss": float(hamming_loss(Y_true, Y_pred)),
        "ovr_lrap": float(label_ranking_average_precision_score(Y_true, Y_score))
    }

    # per-label F1
    per_label = []
    for j, lab in enumerate(labels):
        per_label.append({"label": lab, "f1": float(f1_score(Y_true[:, j], Y_pred[:, j], zero_division=0))})
    per_label_df = pd.DataFrame(per_label).sort_values("f1", ascending=False)

    return metrics, per_label_df

# --------------------
# MMD (optional)
# --------------------
def rbf_mmd2(Xa, Xb, sigma=None, max_n=400, seed=42):
    """
    Unbiased MMD^2 with RBF kernel on subsamples of two label sets.
    """
    rng = np.random.RandomState(seed)
    na = min(len(Xa), max_n); nb = min(len(Xb), max_n)
    Ia = rng.choice(len(Xa), na, replace=False)
    Ib = rng.choice(len(Xb), nb, replace=False)
    A = Xa[Ia]; B = Xb[Ib]

    # bandwidth: median heuristic on combined subset
    if sigma is None:
        Z = np.vstack([A, B])
        # compute pairwise squared distances on a small subset of pairs
        idx = rng.choice(len(Z), size=min(200, len(Z)), replace=False)
        Zs = Z[idx]
        d2 = ((Zs[:,None,:] - Zs[None,:,:])**2).sum(-1)
        med = np.median(d2[np.triu_indices_from(d2,1)])
        sigma = np.sqrt(0.5 * med + 1e-12)

    def k_rbf(U, V):
        d2 = ((U[:,None,:] - V[None,:,:])**2).sum(-1)
        return np.exp(-d2 / (2*sigma**2 + 1e-12))

    Kaa = k_rbf(A, A)
    Kbb = k_rbf(B, B)
    Kab = k_rbf(A, B)

    # unbiased estimator
    np.fill_diagonal(Kaa, 0.0)
    np.fill_diagonal(Kbb, 0.0)
    m = A.shape[0]; n = B.shape[0]
    mmd2 = Kaa.sum()/(m*(m-1)+1e-12) + Kbb.sum()/(n*(n-1)+1e-12) - 2*Kab.mean()
    return float(mmd2), sigma

# --------------------
# Main
# --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to global_space.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3", help="sentence-transformers model name")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--out", default="reliability_out")
    ap.add_argument("--do_mmd", action="store_true", help="Compute pairwise MMD between labels (slower)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # Load data
    rows = []
    with open(args.data, "r", encoding="utf-8") as f:
        for seq_id, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                try:
                    obj = eval(line, {}, {})
                except Exception:
                    continue
            segs = obj.get("thinking_seg", [])
            steps = obj.get("thinking_step", [])
            L = min(len(segs), len(steps))
            for i in range(L):
                text = segs[i]
                labels = steps[i]
                if not isinstance(labels, (list, tuple)):
                    labels = [labels]
                labels = sorted(set([str(l) for l in labels if isinstance(l, str) and l]))
                if not labels:
                    continue
                rows.append({"seq_id": seq_id, "seg_idx": i, "text": text, "labels": labels})

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No data parsed.")

    labels = sorted(set(itertools.chain.from_iterable(df["labels"])))
    mlb = MultiLabelBinarizer(classes=labels)
    Y = mlb.fit_transform(df["labels"])

    # Embeddings
    print(f"Encoding {len(df)} segments with model={args.model} ...")
    X = build_embeddings(df["text"].fillna("").tolist(), model_name=args.model, batch_size=args.batch_size, normalize_out=True)

    # 1) Prototype metrics
    proto_metrics, margins, pred_sets = prototype_metrics(X, Y, labels)
    pd.DataFrame([proto_metrics]).to_csv(os.path.join(args.out, "proto_metrics.csv"), index=False)
    pd.DataFrame({"margin": margins}).to_csv(os.path.join(args.out, "proto_margins.csv"), index=False)
    print("Prototype metrics:", proto_metrics)

    # 2) Linear probe (OVR-LogReg) CV
    ovr_metrics, per_label_df = ovr_logreg_cv(X, Y, labels, cv=args.cv)
    pd.DataFrame([ovr_metrics]).to_csv(os.path.join(args.out, "ovr_metrics.csv"), index=False)
    per_label_df.to_csv(os.path.join(args.out, "per_label_f1.csv"), index=False)
    print("OVR metrics:", ovr_metrics)

    # 3) Optional MMD between labels (distributional separability)
    if args.do_mmd:
        rows = []
        # collect vectors per label (note: multi-label samples will appear in multiple sets)
        label_to_idx = {lab: np.where(Y[:, j]==1)[0] for j, lab in enumerate(labels)}
        for i, a in enumerate(labels):
            for b in labels[i+1:]:
                Xa = X[label_to_idx[a]]
                Xb = X[label_to_idx[b]]
                if len(Xa) < 5 or len(Xb) < 5:
                    continue
                mmd2, sigma = rbf_mmd2(Xa, Xb, sigma=None, max_n=400)
                rows.append({"label_a": a, "label_b": b, "mmd2": mmd2, "sigma": sigma})
        mmd_df = pd.DataFrame(rows).sort_values("mmd2", ascending=False)
        mmd_df.to_csv(os.path.join(args.out, "pairwise_mmd.csv"), index=False)
        print(f"MMD computed for {len(rows)} label pairs.")

    # Save a small summary file
    summary = {
        "n_samples": int(len(df)),
        "n_labels": int(len(labels)),
        "pct_multilabel_segments": float((df['labels'].map(len)>1).mean()),
        **proto_metrics,
        **ovr_metrics
    }
    pd.DataFrame([summary]).to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print("Done. Outputs saved to:", args.out)

if __name__ == "__main__":
    main()

