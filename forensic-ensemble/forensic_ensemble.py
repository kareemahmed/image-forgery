"""Image-forgery detection: 3 forensic streams (RGB / ELA / SRM-noise) + learned fusion.

التغييرات الأساسية عن النسخة القديمة:
- streams مختلفة في المعلومة نفسها (RGB + ELA + SRM) بدل نفس الـ RGB بـ 3 أحجام
- صور 384 (مفيش 32)، augmentations مش بتبوّظ آثار التلاعب
- sampler متوازن على (dataset × class) عشان CASIA ما يغطّيش على MICC-F220 و Columbia
- اختيار أحسن موديل على متوسط AUC لكل dataset (كل dataset ليها نفس الوزن)
- fine-tune اختياري لكل dataset لوحدها بعد التدريب المشترك
- الدمج: stacking (Logistic Regression) على احتمالات الـ val + threshold لكل dataset
  + اختيار تلقائي لأحسن طريقة لكل dataset على الـ val (الـ test مش بيتلمس في أي اختيار)
- TTA (horizontal flip) وقت الاختبار
"""

import os
import math
import time
import random
import argparse
import pickle
from collections import Counter

from PIL import Image

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, Dataset, WeightedRandomSampler
from torchvision import datasets
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score

from common import (
    DATASET_DIR, SEED, DEVICE, ARCH, BATCH_SIZE, NUM_WORKERS, IMG_SIZE,
    LR, HEAD_LR, WEIGHT_DECAY, STREAMS,
    StreamDataset, build_model, make_transform, param_groups,
)

CFG = dict(epochs=30, ft_epochs=10, eval_every=1, patience=8, warmup_epochs=1,
           sampler_alpha=0.75, arch=ARCH, img_size=IMG_SIZE)
USE_AMP = (DEVICE == "cuda")

DISPLAY = {"rgb": "RGB", "ela": "ELA", "srm": "SRM-noise",
           "mean": "MEAN", "stack": "STACK-LR", "maxconf": "MAXCONF(old)",
           "auto": "AUTO(best-on-val)"}

PLOT_DIR = "plots_forensic"
CSV_DIR  = "csv_results_forensic"
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(CSV_DIR,  exist_ok=True)

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ---------------- HELPERS ----------------
def discover_datasets(root):
    return [n for n in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, n))]


def find_pos_idx(classes):
    for i, c in enumerate(classes):
        if any(k in c.lower() for k in ("forg", "tamp", "fake", "manip", "splic")):
            return i
    return 1


def _train_dl_kwargs():
    kw = dict(num_workers=NUM_WORKERS, pin_memory=True)
    if NUM_WORKERS > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    return kw


def _eval_dl_kwargs():
    return dict(num_workers=max(1, NUM_WORKERS // 2), pin_memory=True)


def _append_csv(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", index=False, header=not os.path.exists(path))


def make_balanced_sampler(subsets, alpha):
    """
    الكلاسات متوازنة جوّه كل dataset، والـ datasets وزنها ∝ n_d^(1-alpha).
    alpha=1 → كل dataset نفس الوزن، alpha=0 → حسب حجمها (زي القديم).
    """
    keys = []
    for di, ds in enumerate(subsets):
        keys += [(di, t) for t in ds.targets]
    n_dc = Counter(keys)
    n_d  = Counter(k[0] for k in keys)
    w = [(n_d[k[0]] ** (1 - alpha)) / n_dc[k] for k in keys]
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double),
                                 num_samples=len(keys), replacement=True)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---------------- PREDICTION ----------------
@torch.no_grad()
def predict_pos(model, loader, pos_idx, tta=False):
    model.eval()
    probs, ys = [], []
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            p = torch.softmax(model(imgs).float(), 1)
            if tta:
                p = (p + torch.softmax(model(torch.flip(imgs, dims=[3])).float(), 1)) / 2
        probs.append(p[:, pos_idx].cpu().numpy())
        ys.append(labels.numpy())
    return np.concatenate(probs), (np.concatenate(ys) == pos_idx).astype(int)


def val_score(model, val_loaders, pos_idx):
    """متوسط (AUC) لكل dataset — كل dataset ليها نفس الوزن مهما كان حجمها."""
    per = {}
    for dn, loader in val_loaders.items():
        p, y = predict_pos(model, loader, pos_idx)
        acc = float(((p >= 0.5).astype(int) == y).mean())
        a = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
        per[dn] = {"acc": acc, "auc": float(a)}
    score = float(np.nanmean([v["auc"] for v in per.values()]))
    return score, per


# ---------------- TRAINING ----------------
def train_stream(stream, ds_names, num_classes, pos_idx, tag,
                 epochs, lr_mult=1.0, init_path=None, force=False):
    best_path, ckpt_path = f"best_{tag}.pth", f"checkpoint_{tag}.pth"
    log_csv = f"training_{tag}.csv"

    if force:
        for p in (best_path, ckpt_path, log_csv):
            if os.path.exists(p): os.remove(p)
        print(f"\n⚠ force retrain {tag} — removed old artifacts")
    elif os.path.exists(best_path) and not os.path.exists(ckpt_path):
        print(f"✓ {tag}: {best_path} موجود (مفيش checkpoint) — skip")
        return

    print(f"\n{'#'*70}\n#  TRAIN {tag}  ({DISPLAY[stream]})\n{'#'*70}")
    print(f"Device={DEVICE} Arch={CFG['arch']} Image={CFG['img_size']} "
          f"BS={BATCH_SIZE} epochs={epochs} lr_mult={lr_mult} AMP={USE_AMP}")

    train_tf = make_transform(stream, True,  CFG["img_size"])
    eval_tf  = make_transform(stream, False, CFG["img_size"])
    subsets, val_loaders = [], {}
    for dn in ds_names:
        tr = StreamDataset(os.path.join(DATASET_DIR, dn, "train"), train_tf)
        va = StreamDataset(os.path.join(DATASET_DIR, dn, "validation"), eval_tf)
        subsets.append(tr)
        val_loaders[dn] = DataLoader(va, batch_size=BATCH_SIZE, shuffle=False,
                                     **_eval_dl_kwargs())
        print(f"  {dn:20s} train={len(tr):5d}  val={len(va):4d}  "
              f"train_classes={dict(Counter(tr.targets))}")

    concat = ConcatDataset(subsets)
    train_loader = DataLoader(
        concat, batch_size=BATCH_SIZE,
        sampler=make_balanced_sampler(subsets, CFG["sampler_alpha"]),
        drop_last=len(concat) > 2 * BATCH_SIZE, **_train_dl_kwargs())

    model = build_model(num_classes, CFG["arch"], stream).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(param_groups(model, LR * lr_mult, HEAD_LR * lr_mult, WEIGHT_DECAY))

    spe   = max(1, len(train_loader))
    total = epochs * spe
    warm  = int(CFG["warmup_epochs"] * spe)

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        prog = min(1.0, (step - warm) / max(1, total - warm))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * prog))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    start_epoch, best, bad = 0, -1.0, 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        if USE_AMP and "scaler_state_dict" in ck:
            scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch, best, bad = ck["epoch"], ck["best"], ck.get("bad", 0)
        print(f"▶ resumed from epoch {start_epoch}, best_val_auc={best:.4f}")
        if ck.get("stopped") or start_epoch >= epochs:
            print(f"✓ {tag} already finished")
            return
    else:
        if os.path.exists(log_csv): os.remove(log_csv)
        if init_path:
            model.load_state_dict(torch.load(init_path, map_location=DEVICE))
            # نقطة البداية نفسها هي أول "best" → الـ fine-tune عمره ما يبقى أوحش على الـ val
            best, per = val_score(model, val_loaders, pos_idx)
            torch.save(model.state_dict(), best_path)
            print(f"▶ init from {init_path}: val_auc={best:.4f} "
                  + " ".join(f"[{d}] acc={v['acc']:.4f}" for d, v in per.items()))
        else:
            print("▶ fresh start")

    stopped = False
    for ep in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        tl = tc = tt = 0
        bar = tqdm(train_loader, ncols=100, leave=False, desc=f"[{tag}] ep {ep+1}")
        for imgs, labels in bar:
            imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                out = model(imgs)
                loss = criterion(out, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            n = labels.size(0)
            tl += loss.item() * n; tc += (out.argmax(1) == labels).sum().item(); tt += n
            bar.set_postfix(loss=f"{tl/tt:.4f}", acc=f"{tc/tt:.4f}")

        msg = (f"[{tag}] ep {ep+1}: train_loss={tl/tt:.4f} train_acc={tc/tt:.4f} "
               f"lr={optimizer.param_groups[0]['lr']:.2e}")
        do_eval = ((ep + 1) % CFG["eval_every"] == 0) or (ep + 1 == epochs)
        if do_eval:
            score, per = val_score(model, val_loaders, pos_idx)
            msg += f" | val_auc(macro)={score:.4f} time={time.time()-t0:.1f}s"
            print(msg)
            for dn, v in per.items():
                print(f"      [{dn}] val acc={v['acc']:.4f} auc={v['auc']:.4f}")
            row = {"epoch": ep + 1, "train_loss": tl / tt, "train_acc": tc / tt,
                   "val_auc_macro": score}
            for dn, v in per.items():
                row[f"{dn}_val_acc"], row[f"{dn}_val_auc"] = v["acc"], v["auc"]
            _append_csv(log_csv, row)

            if score > best:
                best, bad = score, 0
                torch.save(model.state_dict(), best_path)
                print(f"      ★ best {tag} saved (val_auc={best:.4f})")
            else:
                bad += 1
                if bad >= CFG["patience"]:
                    print(f"      ⏹ early stop ({bad} evals بدون تحسّن)")
                    stopped = True
        else:
            print(msg + " (eval skipped)")

        torch.save({"epoch": ep + 1, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best": best, "bad": bad, "stopped": stopped}, ckpt_path)
        if stopped:
            break


# ---------------- FUSION / EVALUATION ----------------
class MultiStreamDataset(Dataset):
    """الصورة بتتحمّل مرة واحدة وبترجع بالـ 3 streams."""
    def __init__(self, root, tfs):
        self.ds = datasets.ImageFolder(root)
        self.samples, self.classes = self.ds.samples, self.ds.classes
        self.tfs, self.order = tfs, list(tfs.keys())

    def __len__(self): return len(self.ds)

    def __getitem__(self, idx):
        img, label = self.ds[idx]
        return tuple(self.tfs[s](img) for s in self.order) + (label,)


@torch.no_grad()
def predict_multi(models_dict, loader, pos_idx):
    order = list(models_dict)
    P, ys = {s: [] for s in order}, []
    for batch in tqdm(loader, ncols=100, leave=False, desc="  inference"):
        *imgs_list, labels = batch
        for s, imgs in zip(order, imgs_list):
            imgs = imgs.to(DEVICE, non_blocking=True)
            m = models_dict[s]
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                p = torch.softmax(m(imgs).float(), 1)
                p = (p + torch.softmax(m(torch.flip(imgs, dims=[3])).float(), 1)) / 2
            P[s].append(p[:, pos_idx].cpu().numpy())
        ys.append(labels.numpy())
    return {s: np.concatenate(v) for s, v in P.items()}, (np.concatenate(ys) == pos_idx).astype(int)


def load_stream_model(stream, dn, num_classes, general=False):
    # general=True → الموديل المشترك دايماً (مش محتاجين نعرف الصورة من أنهي dataset)
    path = f"best_{stream}.pth" if general else f"best_{stream}__{dn}.pth"
    if not os.path.exists(path):
        path = f"best_{stream}.pth"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found — train first")
    m = build_model(num_classes, CFG["arch"], stream).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    m.eval()
    return m, path


def best_threshold(y, p):
    """أحسن threshold للـ accuracy على الـ val، ولو فيه تعادل ناخد الأقرب لـ 0.5."""
    cands = np.unique(np.concatenate([p, [0.5]]))
    accs = np.array([((p >= t).astype(int) == y).mean() for t in cands])
    top = np.flatnonzero(accs == accs.max())
    t = cands[top[np.argmin(np.abs(cands[top] - 0.5))]]
    return float(t), float(accs.max())


def best_threshold_macro(ys, ps):
    """threshold واحد لكل الـ datasets: بيعظّم متوسط الـ accuracy (كل dataset نفس الوزن)."""
    allp = np.concatenate(ps)
    cands = np.unique(np.concatenate([np.quantile(allp, np.linspace(0, 1, 401)), [0.5]]))
    accs = np.array([np.mean([((p >= t).astype(int) == y).mean() for y, p in zip(ys, ps)])
                     for t in cands])
    top = np.flatnonzero(accs == accs.max())
    t = cands[top[np.argmin(np.abs(cands[top] - 0.5))]]
    return float(t), float(accs.max())


def fused_candidates(P, meta):
    X = np.column_stack([logit(P[s]) for s in STREAMS])
    stacked = np.stack([P[s] for s in STREAMS])                # (S, N)
    pick = np.abs(stacked - 0.5).argmax(0)                     # الطريقة القديمة (للمقارنة)
    c = {"stack": meta.predict_proba(X)[:, 1],
         "mean": stacked.mean(0),
         "maxconf": stacked[pick, np.arange(stacked.shape[1])]}
    c.update({s: P[s] for s in STREAMS})
    return c


def report_system(name, y, p, thr, ds_name, neg_name, pos_name):
    pred = (p >= thr).astype(int)
    TP = int(((pred == 1) & (y == 1)).sum()); TN = int(((pred == 0) & (y == 0)).sum())
    FP = int(((pred == 1) & (y == 0)).sum()); FN = int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else 0.0
    ACC = div(TP + TN, len(y))
    TPR, TNR, PPV, NPV = div(TP, TP + FN), div(TN, TN + FP), div(TP, TP + FP), div(TN, TN + FN)
    both = len(np.unique(y)) == 2
    roc_auc = roc_auc_score(y, p) if both else float("nan")
    ap = average_precision_score(y, p) if both else float("nan")

    disp = DISPLAY[name]
    print(f"  {disp:18s} thr={thr:.3f}  ACC={ACC:.4f}  TPR={TPR:.4f}  TNR={TNR:.4f}  "
          f"AUC={roc_auc:.4f}  TP={TP} TN={TN} FP={FP} FN={FN}")

    prefix = os.path.join(PLOT_DIR, f"{ds_name}_{name}")
    plt.figure(figsize=(5, 4))
    sns.heatmap([[TN, FP], [FN, TP]], annot=True, fmt="d", cmap="Blues",
                xticklabels=[neg_name, pos_name], yticklabels=[neg_name, pos_name])
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.title(f"{ds_name} | {disp} acc={ACC:.4f}")
    plt.tight_layout(); plt.savefig(f"{prefix}_cm.png"); plt.close()
    if both:
        f, t, _ = roc_curve(y, p)
        plt.figure(); plt.plot(f, t, lw=2, label=f"AUC={roc_auc:.4f}")
        plt.plot([0, 1], [0, 1], "--", lw=1); plt.xlabel("FPR"); plt.ylabel("TPR")
        plt.title(f"{ds_name} | {disp} ROC"); plt.legend(loc="lower right")
        plt.savefig(f"{prefix}_roc.png"); plt.close()

    return dict(dataset=ds_name, system=name, threshold=thr, acc=ACC, tpr=TPR, tnr=TNR,
                ppv=PPV, npv=NPV, auc=roc_auc, ap=ap, tp=TP, tn=TN, fp=FP, fn=FN)


def test_ensemble(general=False):
    mode = "GENERAL (one model + one rule for all images)" if general else "PER-DATASET"
    print(f"\n{'#'*70}\n#  TEST: RGB + ELA + SRM  →  learned fusion  [{mode}]\n{'#'*70}")
    ds_names = discover_datasets(DATASET_DIR)
    class_names = datasets.ImageFolder(os.path.join(DATASET_DIR, ds_names[0], "test")).classes
    num_classes = len(class_names)
    assert num_classes == 2, "الكود ده للـ binary (authentic / forged)"
    pos_idx = find_pos_idx(class_names)
    pos_name, neg_name = class_names[pos_idx], class_names[1 - pos_idx]
    print(f"Classes: {class_names} | positive='{pos_name}'")

    tfs = {s: make_transform(s, False, CFG["img_size"]) for s in STREAMS}

    # 1) احتمالات كل stream على val و test لكل dataset
    data = {}
    for dn in ds_names:
        models_dict = {}
        for s in STREAMS:
            models_dict[s], path = load_stream_model(s, dn, num_classes, general)
            print(f"  [{dn}] {s}: {path}")
        data[dn] = {}
        for split in ("validation", "test"):
            ds = MultiStreamDataset(os.path.join(DATASET_DIR, dn, split), tfs)
            loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, **_eval_dl_kwargs())
            P, y = predict_multi(models_dict, loader, pos_idx)
            data[dn][split] = (P, y, [p for p, _ in ds.samples])
        del models_dict
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # 2) الـ meta-learner بيتدرّب على الـ validation بس (كل الـ datasets مع بعض)
    Xv = np.concatenate([np.column_stack([logit(data[d]["validation"][0][s]) for s in STREAMS])
                         for d in ds_names])
    yv = np.concatenate([data[d]["validation"][1] for d in ds_names])
    meta = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Xv, yv)
    print("Stacking weights:", dict(zip(STREAMS, np.round(meta.coef_[0], 3))),
          "bias:", round(float(meta.intercept_[0]), 3))

    order = ["stack", "mean"] + STREAMS          # في التعادل: stack ثم mean
    names_all = STREAMS + ["mean", "stack", "maxconf"]

    # 3-أ) الوضع العام: طريقة واحدة + threshold واحد لكل الصور، بيتختاروا على val كل الـ datasets
    g_thr, g_vacc = {}, {}
    if general:
        cvs = {dn: fused_candidates(data[dn]["validation"][0], meta) for dn in ds_names}
        yvs = [data[dn]["validation"][1] for dn in ds_names]
        for name in names_all:
            g_thr[name], g_vacc[name] = best_threshold_macro(yvs, [cvs[dn][name] for dn in ds_names])
        g_auto = max(order, key=lambda n: (g_vacc[n], -order.index(n)))
        rule = {"arch": CFG["arch"], "img_size": CFG["img_size"], "class_names": class_names,
                "pos_idx": pos_idx, "method": g_auto, "threshold": g_thr[g_auto], "meta": meta}
        with open("fusion_general.pkl", "wb") as f:
            pickle.dump(rule, f)
        print(f"\nGENERAL rule: method={DISPLAY[g_auto]} threshold={g_thr[g_auto]:.3f} "
              f"(macro val_acc={g_vacc[g_auto]:.4f}) → saved fusion_general.pkl")

    # 3-ب) التقييم على الـ test
    summary, choices = [], []
    for dn in ds_names:
        Pv, yv_d, _ = data[dn]["validation"]
        Pt, yt_d, paths = data[dn]["test"]
        cv, ct = fused_candidates(Pv, meta), fused_candidates(Pt, meta)

        if general:
            thr, vacc, auto = dict(g_thr), dict(g_vacc), g_auto
        else:
            thr, vacc = {}, {}
            for name in cv:
                thr[name], vacc[name] = best_threshold(yv_d, cv[name])
            auto = max(order, key=lambda n: (vacc[n], -order.index(n)))
        cv["auto"], ct["auto"] = cv[auto], ct[auto]
        thr["auto"], vacc["auto"] = thr[auto], vacc[auto]

        print(f"\n{'='*70}\nDataset: {dn}   (val={len(yv_d)}, test={len(yt_d)})\n"
              f"  AUTO picked: {DISPLAY[auto]} (val_acc={vacc[auto]:.4f}, thr={thr[auto]:.3f})\n{'='*70}")
        choices.append(dict(dataset=dn, method=auto, threshold=thr[auto], val_acc=vacc[auto]))
        for name in STREAMS + ["maxconf", "mean", "stack", "auto"]:
            r = report_system(name, yt_d, ct[name], thr[name], dn, neg_name, pos_name)
            r["val_acc"] = vacc[name]
            summary.append(r)

        pred_df = pd.DataFrame({"image_path": paths,
                                "true_label": [pos_name if v else neg_name for v in yt_d]})
        for name in STREAMS + ["mean", "stack"]:
            pred_df[f"p_{name}"] = ct[name]
        pred_df["auto_method"] = auto
        pred_df["auto_pred"] = np.where(ct["auto"] >= thr["auto"], pos_name, neg_name)
        pred_df["auto_correct"] = (pred_df["auto_pred"] == pred_df["true_label"]).astype(int)
        pred_df.to_csv(os.path.join(CSV_DIR, f"{dn}_predictions.csv"), index=False)

    sdf = pd.DataFrame(summary)
    sdf.to_csv(os.path.join(CSV_DIR, "summary.csv"), index=False)
    pd.DataFrame(choices).to_csv(os.path.join(CSV_DIR, "auto_choices.csv"), index=False)

    systems = STREAMS + ["maxconf", "mean", "stack", "auto"]
    for metric, title in [("acc", "TEST accuracy"), ("auc", "TEST ROC-AUC")]:
        print(f"\n{'='*70}\nFINAL — {title}\n{'='*70}")
        pv = sdf.pivot(index="dataset", columns="system", values=metric)[systems]
        pv.columns = [DISPLAY[s] for s in systems]
        print(pv.round(4).to_string())
    print(f"\nSaved: {CSV_DIR}/summary.csv , {CSV_DIR}/auto_choices.csv | Plots: {PLOT_DIR}/")


@torch.no_grad()
def predict_images(paths):
    """اختبار صور جديدة بالموديل العام — من غير ما نعرف هي من أنهي dataset."""
    if not os.path.exists("fusion_general.pkl"):
        raise FileNotFoundError("fusion_general.pkl not found — run: --mode test --general")
    with open("fusion_general.pkl", "rb") as f:
        rule = pickle.load(f)
    CFG.update(arch=rule["arch"], img_size=rule["img_size"])
    class_names, pos_idx = rule["class_names"], rule["pos_idx"]
    pos_name, neg_name = class_names[pos_idx], class_names[1 - pos_idx]

    models_dict = {s: load_stream_model(s, None, len(class_names), general=True)[0]
                   for s in STREAMS}
    tfs = {s: make_transform(s, False, CFG["img_size"]) for s in STREAMS}

    rows = []
    for path in paths:
        img = Image.open(path).convert("RGB")
        P = {}
        for s in STREAMS:
            x = tfs[s](img).unsqueeze(0).to(DEVICE)
            m = models_dict[s]
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                p = torch.softmax(m(x).float(), 1)
                p = (p + torch.softmax(m(torch.flip(x, dims=[3])).float(), 1)) / 2
            P[s] = p[:, pos_idx].cpu().numpy()
        score = float(fused_candidates(P, rule["meta"])[rule["method"]][0])
        label = pos_name if score >= rule["threshold"] else neg_name
        print(f"{path}  →  {label}   (score={score:.4f}, threshold={rule['threshold']:.3f})")
        rows.append({"image_path": path, "prediction": label, "score": score,
                     **{f"p_{s}": float(P[s][0]) for s in STREAMS}})
    out = os.path.join(CSV_DIR, "predict_results.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved: {out}")


# ---------------- MAIN ----------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "test", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--ft-epochs", type=int, default=CFG["ft_epochs"],
                    help="fine-tune لكل dataset بعد التدريب المشترك (0 = من غير)")
    ap.add_argument("--eval-every", type=int, default=CFG["eval_every"])
    ap.add_argument("--patience", type=int, default=CFG["patience"])
    ap.add_argument("--sampler-alpha", type=float, default=CFG["sampler_alpha"])
    ap.add_argument("--arch", default=CFG["arch"],
                    choices=["resnet18", "resnet50", "efficientnet_b0", "convnext_tiny"])
    ap.add_argument("--img-size", type=int, default=CFG["img_size"])
    ap.add_argument("--retrain", default="", help="e.g. 'rgb', 'ela,srm', 'all'")
    ap.add_argument("--only", default="", help="train only these streams, e.g. 'srm'")
    ap.add_argument("--general", action="store_true",
                    help="موديل عام واحد لكل الصور: من غير fine-tune لكل dataset، "
                         "وطريقة دمج + threshold واحد للكل")
    ap.add_argument("--predict", nargs="+", default=None,
                    help="اختبار صورة/صور جديدة بالموديل العام")
    args = ap.parse_args()

    if args.predict:
        predict_images(args.predict)
        raise SystemExit(0)
    if args.general:
        args.ft_epochs = 0

    CFG.update(epochs=args.epochs, ft_epochs=args.ft_epochs,
               eval_every=max(1, args.eval_every), patience=max(1, args.patience),
               sampler_alpha=args.sampler_alpha, arch=args.arch, img_size=args.img_size)

    def parse_set(txt, name):
        s = {x.strip() for x in txt.split(",") if x.strip()}
        if "all" in s: s = set(STREAMS)
        if s - set(STREAMS):
            ap.error(f"unknown stream(s) in {name}: {sorted(s - set(STREAMS))}; choose from {STREAMS}")
        return s

    only_set, retrain_set = parse_set(args.only, "--only"), parse_set(args.retrain, "--retrain")
    train_streams = [s for s in STREAMS if not only_set or s in only_set]

    ds_names = discover_datasets(DATASET_DIR)
    classes = datasets.ImageFolder(os.path.join(DATASET_DIR, ds_names[0], "train")).classes
    pos_idx = find_pos_idx(classes)
    print(f"Datasets: {ds_names}\nClasses: {classes} | positive='{classes[pos_idx]}'")

    if args.mode in ("train", "both"):
        for s in train_streams:
            force = s in retrain_set
            train_stream(s, ds_names, len(classes), pos_idx, tag=s,
                         epochs=CFG["epochs"], force=force)
            if CFG["ft_epochs"] > 0:
                for dn in ds_names:
                    train_stream(s, [dn], len(classes), pos_idx, tag=f"{s}__{dn}",
                                 epochs=CFG["ft_epochs"], lr_mult=0.3,
                                 init_path=f"best_{s}.pth", force=force)

    if args.mode in ("test", "both"):
        test_ensemble(general=args.general)

    print("\nDONE ✅")
