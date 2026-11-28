"""Standalone evaluation of the saved GENERAL model on every dataset's TEST split.

مفيش أي تدريب ولا اختيار: بيستخدم fusion_general_cm.pkl + الـ cache اللي اتحفظ.
لازم يكون في نفس الفولدر: common.py, forensic_ensemble.py, copymove_boost.py
وملفات الموديلات best_rgb.pth, best_ela.pth, best_srm.pth

Usage:
    python evaluate_general.py
    python evaluate_general.py --out my_eval_folder
"""

import os
import argparse
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, matthews_corrcoef,
    cohen_kappa_score, log_loss, brier_score_loss, roc_curve, precision_recall_curve,
    classification_report,
)

import forensic_ensemble as fe
import copymove_boost as cb
from common import DATASET_DIR, STREAMS


def compute_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    TP = int(((pred == 1) & (y == 1)).sum()); TN = int(((pred == 0) & (y == 0)).sum())
    FP = int(((pred == 1) & (y == 0)).sum()); FN = int(((pred == 0) & (y == 1)).sum())
    d = lambda a, b: a / b if b else 0.0
    both = len(np.unique(y)) == 2
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "n": len(y), "n_forged": int(y.sum()), "n_authentic": int((1 - y).sum()),
        "accuracy": d(TP + TN, len(y)),
        "balanced_accuracy": (d(TP, TP + FN) + d(TN, TN + FP)) / 2,
        "precision": d(TP, TP + FP),
        "recall_TPR": d(TP, TP + FN),
        "specificity_TNR": d(TN, TN + FP),
        "NPV": d(TN, TN + FN),
        "FPR": d(FP, FP + TN),
        "FNR": d(FN, FN + TP),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred) if both else float("nan"),
        "cohen_kappa": cohen_kappa_score(y, pred) if both else float("nan"),
        "roc_auc": roc_auc_score(y, p) if both else float("nan"),
        "avg_precision": average_precision_score(y, p) if both else float("nan"),
        "log_loss": log_loss(y, pc, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
    }


def plots(y, p, thr, name, folder, neg_name, pos_name, m):
    pred = (p >= thr).astype(int)
    cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    labels = [neg_name, pos_name]

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"{name} | acc={m['accuracy']:.4f}")
    plt.tight_layout(); plt.savefig(os.path.join(folder, "confusion_matrix.png"), dpi=150); plt.close()

    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cmn, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"{name} | normalized")
    plt.tight_layout(); plt.savefig(os.path.join(folder, "confusion_matrix_normalized.png"), dpi=150)
    plt.close()

    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, p)
        plt.figure(figsize=(5, 4.5))
        plt.plot(fpr, tpr, lw=2, label=f"AUC={m['roc_auc']:.4f}")
        plt.plot([0, 1], [0, 1], "--", lw=1, color="gray")
        plt.scatter([m["FPR"]], [m["recall_TPR"]], color="red", zorder=3,
                    label=f"threshold={thr:.3f}")
        plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
        plt.title(f"{name} | ROC"); plt.legend(loc="lower right")
        plt.tight_layout(); plt.savefig(os.path.join(folder, "roc.png"), dpi=150); plt.close()

        prec, rec, _ = precision_recall_curve(y, p)
        plt.figure(figsize=(5, 4.5))
        plt.plot(rec, prec, lw=2, label=f"AP={m['avg_precision']:.4f}")
        plt.axhline(y.mean(), ls="--", lw=1, color="gray", label=f"baseline={y.mean():.3f}")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"{name} | Precision-Recall")
        plt.legend(loc="lower left")
        plt.tight_layout(); plt.savefig(os.path.join(folder, "precision_recall.png"), dpi=150)
        plt.close()

    plt.figure(figsize=(6, 4))
    bins = np.linspace(0, 1, 41)
    plt.hist(p[y == 0], bins=bins, alpha=0.6, label=neg_name)
    plt.hist(p[y == 1], bins=bins, alpha=0.6, label=pos_name)
    plt.axvline(thr, color="red", ls="--", label=f"threshold={thr:.3f}")
    plt.xlabel(f"score  (P({pos_name}))"); plt.ylabel("images")
    plt.title(f"{name} | score distribution"); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(folder, "score_histogram.png"), dpi=150); plt.close()


def main(out_dir):
    with open(cb.RULE_PATH, "rb") as f:
        rule = pickle.load(f)
    fe.CFG.update(arch=rule["arch"], img_size=rule["img_size"])
    cn, pos_idx = rule["class_names"], rule["pos_idx"]
    name, thr, model = rule["name"], rule["threshold"], rule["model"]
    pos_name, neg_name = cn[pos_idx], cn[1 - pos_idx]
    os.makedirs(out_dir, exist_ok=True)

    ds_names = fe.discover_datasets(DATASET_DIR)
    data = cb.cnn_probs(ds_names, cn, pos_idx)        # من الـ cache

    header = (f"GENERAL model evaluation (TEST split)\n"
              f"Fusion model : {cb.DISPLAY[name]}\n"
              f"Threshold    : {thr:.4f}   (chosen on validation only)\n"
              f"CNN backbone : {rule['arch']}  image={rule['img_size']}\n"
              f"Positive     : '{pos_name}'   Negative: '{neg_name}'\n")
    report = [header]
    rows, stream_rows, all_y, all_p = [], [], [], []

    for dn in ds_names:
        P, y, paths = data[dn]["test"]
        F = cb.features_for(paths, f"{dn}_test")
        X = cb.build_X(P, F)
        p = model.predict_proba(cb.cols_for(name, X))[:, 1]
        pred = (p >= thr).astype(int)
        m = compute_metrics(y, p, thr)
        rows.append({"dataset": dn, **m})
        all_y.append(y); all_p.append(p)

        folder = os.path.join(out_dir, dn)
        os.makedirs(folder, exist_ok=True)
        plots(y, p, thr, dn, folder, neg_name, pos_name, m)

        pred_df = pd.DataFrame({
            "image_path": paths,
            "true_label": np.where(y == 1, pos_name, neg_name),
            "pred_label": np.where(pred == 1, pos_name, neg_name),
            "score": p, "correct": (pred == y).astype(int),
            **{f"p_{s}": P[s] for s in STREAMS},
            **{c: F[:, i] for i, c in enumerate(cb.CM_COLS)},
        })
        pred_df.to_csv(os.path.join(folder, "predictions.csv"), index=False)
        wrong = pred_df[pred_df["correct"] == 0].copy()
        wrong["error_type"] = np.where(wrong["true_label"] == pos_name,
                                       "FN (missed forgery)", "FP (false alarm)")
        wrong.sort_values("score").to_csv(os.path.join(folder, "misclassified.csv"), index=False)

        # مقارنة: كل CNN لوحده (threshold 0.5) مقابل الموديل النهائي
        for s in STREAMS:
            ms = compute_metrics(y, P[s], 0.5)
            stream_rows.append({"dataset": dn, "system": s, "accuracy": ms["accuracy"],
                                "f1": ms["f1"], "roc_auc": ms["roc_auc"]})
        stream_rows.append({"dataset": dn, "system": "FINAL", "accuracy": m["accuracy"],
                            "f1": m["f1"], "roc_auc": m["roc_auc"]})

        report.append("=" * 70 + f"\nDataset: {dn}\n" + "=" * 70)
        report.append(f"images={m['n']}  forged={m['n_forged']}  authentic={m['n_authentic']}")
        report.append("\n".join(f"  {k:18s} {v:.4f}" for k, v in m.items()
                                if isinstance(v, float)))
        report.append(f"\n  Confusion matrix (rows=true, cols=pred)  [{neg_name}, {pos_name}]")
        report.append(f"    {neg_name:>12s}: TN={m['TN']:5d}  FP={m['FP']:5d}")
        report.append(f"    {pos_name:>12s}: FN={m['FN']:5d}  TP={m['TP']:5d}")
        report.append("\n" + classification_report(y, pred, labels=[0, 1],
                                                   target_names=[neg_name, pos_name],
                                                   digits=4, zero_division=0))

    ay, ap_ = np.concatenate(all_y), np.concatenate(all_p)
    mp = compute_metrics(ay, ap_, thr)
    folder = os.path.join(out_dir, "ALL_POOLED"); os.makedirs(folder, exist_ok=True)
    plots(ay, ap_, thr, "ALL_POOLED", folder, neg_name, pos_name, mp)
    rows.append({"dataset": "ALL_POOLED", **mp})

    df = pd.DataFrame(rows).set_index("dataset")
    df.loc["MEAN_OF_DATASETS"] = df.drop(index="ALL_POOLED").mean(numeric_only=True)
    df.round(6).to_csv(os.path.join(out_dir, "metrics_summary.csv"))

    sdf = pd.DataFrame(stream_rows)
    sdf.round(6).to_csv(os.path.join(out_dir, "streams_vs_final.csv"), index=False)

    # رسم مقارنة الدقة بين الـ datasets
    show = ["accuracy", "balanced_accuracy", "f1", "roc_auc"]
    ax = df.drop(index=["ALL_POOLED", "MEAN_OF_DATASETS"])[show].plot.bar(figsize=(9, 4.5), rot=0)
    ax.axhline(0.9, ls="--", color="gray", lw=1)
    ax.set_ylim(0, 1); ax.set_title("GENERAL model — TEST metrics per dataset")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "metrics_per_dataset.png"), dpi=150)
    plt.close()

    pv = sdf.pivot(index="dataset", columns="system", values="accuracy")[STREAMS + ["FINAL"]]
    ax = pv.plot.bar(figsize=(9, 4.5), rot=0)
    ax.set_ylim(0, 1); ax.set_title("TEST accuracy: each CNN alone vs FINAL")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "streams_vs_final.png"), dpi=150)
    plt.close()

    table_cols = ["n", "accuracy", "balanced_accuracy", "precision", "recall_TPR",
                  "specificity_TNR", "f1", "mcc", "roc_auc", "avg_precision"]
    summary_txt = df[table_cols].round(4).to_string()
    report.insert(1, "SUMMARY\n" + summary_txt + "\n")
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print(header)
    print(summary_txt)
    print(f"\nAccuracy — each CNN alone vs FINAL:\n{pv.round(4).to_string()}")
    print(f"\nEverything saved in: {out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval_general")
    main(ap.parse_args().out)
