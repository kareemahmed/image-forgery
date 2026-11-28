"""General-model boost (no CNN retraining).

الـ 3 موديلات (RGB / ELA / SRM) ضعاف في الـ copy-move (CoMoFoD, MICC-F220, MICC-F2000)
لأن الجزء المنسوخ من نفس الصورة → نفس الضغط ونفس الـ noise.
هنا بنضيف features كلاسيك للـ copy-move: SIFT keypoints بتتطابق مع نفسها جوّه الصورة
(g2NN) + RANSAC يشوف هل التطابقات ماشية مع تحويل هندسي واحد (منطقة منسوخة).

بعدين meta-model واحد عام (Gradient Boosting أو LR) على:
    [logit(p_rgb), logit(p_ela), logit(p_srm), copy-move features]
بيتدرّب على الـ validation بس، والـ threshold واحد لكل الصور (out-of-fold على الـ val).

Usage:
    python copymove_boost.py                       # يحسب features + يدرّب الـ meta + يقيّم test
    python copymove_boost.py --predict a.jpg b.png # صور جديدة
"""

import os
import argparse
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import forensic_ensemble as fe
from common import DATASET_DIR, BATCH_SIZE, NUM_WORKERS, STREAMS, SEED, make_transform

CACHE_DIR = "cache_copymove"
RULE_PATH = "fusion_general_cm.pkl"
CM_COLS = ["cm_kp", "cm_matches", "cm_match_ratio", "cm_inliers", "cm_inlier_ratio", "cm_shift"]
CANDIDATES = ["stack3", "lr_cm", "gbm_cm"]
DISPLAY = {"stack3": "STACK-LR(old 3 CNNs)", "lr_cm": "LR + copy-move",
           "gbm_cm": "GBM + copy-move", "chosen": "CHOSEN(on val)"}


# ---------------- COPY-MOVE FEATURES ----------------
def copymove_features(path, max_side=1024, ratio=0.6, min_dist=30):
    cv2.setNumThreads(0)
    try:
        img = np.asarray(Image.open(path).convert("L"))
    except Exception:
        return [0.0] * len(CM_COLS)
    h, w = img.shape
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    diag = float(np.hypot(*img.shape))

    kps, des = cv2.SIFT_create(nfeatures=4000).detectAndCompute(img, None)
    n_kp = len(kps)
    if des is None or n_kp < 10:
        return [n_kp, 0, 0, 0, 0, 0]

    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des, des, k=min(10, n_kp))
    src, dst, seen = [], [], set()
    for ms in knn:                      # ms[0] = النقطة نفسها
        for i in range(1, len(ms) - 1):  # g2NN: نقبل طول ما d_i / d_(i+1) < ratio
            if ms[i].distance >= ratio * ms[i + 1].distance:
                break
            a, b = ms[i].queryIdx, ms[i].trainIdx
            key = (min(a, b), max(a, b))
            if key in seen:
                continue
            p, q = np.array(kps[a].pt), np.array(kps[b].pt)
            if np.linalg.norm(p - q) < min_dist:
                continue
            seen.add(key)
            if (p[0], p[1]) > (q[0], q[1]):   # اتجاه ثابت عشان RANSAC
                p, q = q, p
            src.append(p); dst.append(q)

    n_m = len(src)
    n_inl, shift = 0, 0.0
    if n_m >= 4:
        src_a, dst_a = np.float32(src), np.float32(dst)
        M, inl = cv2.estimateAffinePartial2D(src_a, dst_a, method=cv2.RANSAC,
                                             ransacReprojThreshold=5.0)
        if inl is not None:
            mask = inl.ravel().astype(bool)
            n_inl = int(mask.sum())
            if n_inl:
                shift = float(np.median(np.linalg.norm(src_a[mask] - dst_a[mask], axis=1)) / diag)
    return [n_kp, n_m, n_m / n_kp, n_inl, n_inl / max(n_m, 1), shift]


def features_for(paths, tag):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{tag}.csv")
    if os.path.exists(cache):
        df = pd.read_csv(cache)
        if list(df["path"]) == list(paths):
            return df[CM_COLS].to_numpy(float)
    print(f"  copy-move features: {tag} ({len(paths)} images)")
    with Pool(max(1, NUM_WORKERS)) as pool:
        F = pool.map(copymove_features, paths, chunksize=8)
    df = pd.DataFrame(F, columns=CM_COLS); df.insert(0, "path", paths)
    df.to_csv(cache, index=False)
    return df[CM_COLS].to_numpy(float)


# ---------------- CNN PROBS (general models) ----------------
def cnn_probs(ds_names, class_names, pos_idx):
    tfs = {s: make_transform(s, False, fe.CFG["img_size"]) for s in STREAMS}
    models_dict = {s: fe.load_stream_model(s, None, len(class_names), general=True)[0]
                   for s in STREAMS}
    out = {}
    for dn in ds_names:
        out[dn] = {}
        for split in ("validation", "test"):
            cache = os.path.join(CACHE_DIR, f"cnn_{dn}_{split}.npz")
            ds = fe.MultiStreamDataset(os.path.join(DATASET_DIR, dn, split), tfs)
            paths = [p for p, _ in ds.samples]
            if os.path.exists(cache):
                z = np.load(cache, allow_pickle=True)
                if list(z["paths"]) == paths:
                    out[dn][split] = ({s: z[s] for s in STREAMS}, z["y"], paths)
                    continue
            print(f"  CNN inference: {dn}/{split}")
            loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, **fe._eval_dl_kwargs())
            P, y = fe.predict_multi(models_dict, loader, pos_idx)
            np.savez(cache, paths=np.array(paths, dtype=object), y=y, **P)
            out[dn][split] = (P, y, paths)
    return out


# ---------------- META MODEL ----------------
def build_X(P, F, use_cm=True):
    cols = [fe.logit(P[s]) for s in STREAMS]
    if use_cm:
        F = np.asarray(F, float)
        cols += [np.log1p(F[:, 0]), np.log1p(F[:, 1]), F[:, 2],
                 np.log1p(F[:, 3]), F[:, 4], F[:, 5]]
    return np.column_stack(cols)


def make_model(name):
    if name == "gbm_cm":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                              min_samples_leaf=20, l2_regularization=1.0,
                                              random_state=SEED)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))


def fit_model(name, X, y, w):
    m = make_model(name)
    if name == "gbm_cm":
        m.fit(X, y, sample_weight=w)
    else:
        m.fit(X, y, logisticregression__sample_weight=w)
    return m


def cols_for(name, X):
    return X[:, :len(STREAMS)] if name == "stack3" else X


def sample_weights(groups, y):
    """كل dataset نفس الوزن الكلّي، والكلاسات متوازنة جوّه كل dataset."""
    keys = list(zip(groups, y))
    cnt = pd.Series(keys).value_counts()
    w = np.array([1.0 / cnt[k] for k in keys])
    return w * len(w) / w.sum()


# ---------------- MAIN FLOW ----------------
def run():
    ds_names = fe.discover_datasets(DATASET_DIR)
    class_names = datasets.ImageFolder(os.path.join(DATASET_DIR, ds_names[0], "test")).classes
    pos_idx = fe.find_pos_idx(class_names)
    os.makedirs(CACHE_DIR, exist_ok=True)

    data = cnn_probs(ds_names, class_names, pos_idx)
    X, Y = {}, {}
    for dn in ds_names:
        for split in ("validation", "test"):
            P, y, paths = data[dn][split]
            F = features_for(paths, f"{dn}_{split}")
            X[(dn, split)], Y[(dn, split)] = build_X(P, F), y

    Xv = np.concatenate([X[(d, "validation")] for d in ds_names])
    yv = np.concatenate([Y[(d, "validation")] for d in ds_names])
    gv = np.concatenate([[d] * len(Y[(d, "validation")]) for d in ds_names])
    wv = sample_weights(gv, yv)
    strat = np.array([f"{g}|{t}" for g, t in zip(gv, yv)])

    # out-of-fold على الـ val → اختيار الموديل والـ threshold من غير ما نغش
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = {n: np.zeros(len(yv)) for n in CANDIDATES}
    for tr, te in skf.split(Xv, strat):
        for n in CANDIDATES:
            m = fit_model(n, cols_for(n, Xv[tr]), yv[tr], wv[tr])
            oof[n][te] = m.predict_proba(cols_for(n, Xv[te]))[:, 1]

    thr, vacc = {}, {}
    for n in CANDIDATES:
        ys = [yv[gv == d] for d in ds_names]
        ps = [oof[n][gv == d] for d in ds_names]
        thr[n], vacc[n] = fe.best_threshold_macro(ys, ps)
        print(f"  {DISPLAY[n]:22s} OOF macro val_acc={vacc[n]:.4f}  thr={thr[n]:.3f}")
    chosen = max(CANDIDATES, key=lambda n: vacc[n])
    print(f"\n→ chosen: {DISPLAY[chosen]}")

    final = {n: fit_model(n, cols_for(n, Xv), yv, wv) for n in CANDIDATES}

    rows = []
    for dn in ds_names:
        Xt, yt = X[(dn, "test")], Y[(dn, "test")]
        row = {"dataset": dn}
        for n in CANDIDATES:
            p = final[n].predict_proba(cols_for(n, Xt))[:, 1]
            row[DISPLAY[n]] = float(((p >= thr[n]).astype(int) == yt).mean())
        row[DISPLAY["chosen"]] = row[DISPLAY[chosen]]
        rows.append(row)
    res = pd.DataFrame(rows).set_index("dataset")
    print(f"\n{'='*70}\nTEST accuracy — GENERAL (one model, one threshold)\n{'='*70}")
    print(res.round(4).to_string())
    print("\nmean:", res.mean().round(4).to_dict())
    res.to_csv(os.path.join(fe.CSV_DIR, "summary_copymove_general.csv"))

    with open(RULE_PATH, "wb") as f:
        pickle.dump({"arch": fe.CFG["arch"], "img_size": fe.CFG["img_size"],
                     "class_names": class_names, "pos_idx": pos_idx, "name": chosen,
                     "model": final[chosen], "threshold": thr[chosen]}, f)
    print(f"Saved: {RULE_PATH}")


@torch.no_grad()
def predict(paths):
    with open(RULE_PATH, "rb") as f:
        rule = pickle.load(f)
    fe.CFG.update(arch=rule["arch"], img_size=rule["img_size"])
    cn, pos_idx = rule["class_names"], rule["pos_idx"]
    tfs = {s: make_transform(s, False, rule["img_size"]) for s in STREAMS}
    models_dict = {s: fe.load_stream_model(s, None, len(cn), general=True)[0] for s in STREAMS}
    rows = []
    for path in paths:
        img = Image.open(path).convert("RGB")
        P = {}
        for s in STREAMS:
            x = tfs[s](img).unsqueeze(0).to(fe.DEVICE)
            m = models_dict[s]
            with torch.amp.autocast("cuda", enabled=fe.USE_AMP):
                p = torch.softmax(m(x).float(), 1)
                p = (p + torch.softmax(m(torch.flip(x, dims=[3])).float(), 1)) / 2
            P[s] = p[:, pos_idx].cpu().numpy()
        Xi = build_X(P, [copymove_features(path)])
        score = float(rule["model"].predict_proba(cols_for(rule["name"], Xi))[0, 1])
        label = cn[pos_idx] if score >= rule["threshold"] else cn[1 - pos_idx]
        print(f"{path}  →  {label}  (score={score:.4f}, threshold={rule['threshold']:.3f})")
        rows.append({"image_path": path, "prediction": label, "score": score})
    pd.DataFrame(rows).to_csv(os.path.join(fe.CSV_DIR, "predict_results_cm.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default=fe.CFG["arch"])
    ap.add_argument("--img-size", type=int, default=fe.CFG["img_size"])
    ap.add_argument("--predict", nargs="+", default=None)
    args = ap.parse_args()
    fe.CFG.update(arch=args.arch, img_size=args.img_size)
    if args.predict:
        predict(args.predict)
    else:
        run()
