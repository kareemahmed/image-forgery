#!/usr/bin/env python3
"""
split_dataset.py — ياخد Authentic/Forged ويقسمهم 70/15/15 بدون leakage.

الاستخدام:
    python split_dataset.py                   # معاينة فقط
    python split_dataset.py --apply           # نسخ الملفات
    python split_dataset.py --apply --move    # نقل بدل نسخ
    python split_dataset.py --only CASIA2 --apply
"""

import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

ROOT   = Path(__file__).resolve().parent / "dataset"
SPLITS = ("train", "validation", "test")
RATIO  = (0.70, 0.15, 0.15)




def keys_casia2(name):
    m = re.match(r"^Au_([a-z]+)_(\d+)\.", name, re.I)
    if m:
        return {f"{m.group(1).lower()}_{m.group(2)}"}
    m = re.match(
        r"^Tp_[DS]_[A-Z]{3}_[A-Z]_[A-Z]_"
        r"([a-z]+)(\d+)_([a-z]+)(\d+)_\d+\.",
        name, re.I)
    if m:
        return {f"{m.group(1).lower()}_{m.group(2)}",
                f"{m.group(3).lower()}_{m.group(4)}"}
    return None


def keys_columbia(name):
    stem = Path(name).stem.upper()
    for p in ("AU_", "SP_"):
        if stem.startswith(p):
            return {stem[len(p):]}
    return None


def keys_comofod(name):
    m = re.match(r"^(\d+)_[OF]", Path(name).stem, re.I)
    return {m.group(1)} if m else None


def keys_micc(name):
    s = Path(name).stem.lower()
    s = re.sub(r"_scale$", "", s)
    s = re.sub(r"_?tamp\d+$", "", s)
    s = s.replace("_", "")
    return {s} if s else None


DATASETS = {
    "CASIA2":          keys_casia2,
    "columbia":        keys_columbia,
    "Comofod Dataset": keys_comofod,
    "MICC-f2000":      keys_micc,
    "MICC-F220":       keys_micc,
}


# ---------------------------------------------------------------------------

def split_dataset(ds_dir, key_fn, apply, move, seed=42):
    print(f"\n=== {ds_dir.name} ===")
    auth_dir = ds_dir / "Authentic"
    forg_dir = ds_dir / "Forged"

    if not auth_dir.is_dir() or not forg_dir.is_dir():
        print(f"  [skip] expected Authentic/ and Forged/ under {ds_dir}")
        return

    auth_files = [f for f in auth_dir.iterdir() if f.is_file()]
    forg_files = [f for f in forg_dir.iterdir() if f.is_file()]
    print(f"  input: Authentic={len(auth_files)}  Forged={len(forg_files)}")

    # parse keys
    parsed = []       # (Path, kind, set_of_keys)
    unparsed = []
    for f in auth_files:
        ks = key_fn(f.name)
        if ks:
            parsed.append((f, "Authentic", ks))
        else:
            unparsed.append((f, "Authentic"))
    for f in forg_files:
        ks = key_fn(f.name)
        if ks:
            parsed.append((f, "Forged", ks))
        else:
            unparsed.append((f, "Forged"))

    if unparsed:
        print(f"  [warn] {len(unparsed)} file(s) cannot be parsed → train")
        for f, k in unparsed[:3]:
            print(f"          [{k}] {f.name}")

    
    parent = {}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, _, ks in parsed:
        for k in ks:
            parent.setdefault(k, k)
    for _, _, ks in parsed:
        ks = list(ks)
        for k in ks[1:]:
            union(ks[0], k)

    
    components = defaultdict(list)      # root_key -> [(Path, kind)]
    for f, kind, ks in parsed:
        root = find(list(ks)[0])
        components[root].append((f, kind))
    comp_list = list(components.values())

    sizes = sorted((len(c) for c in comp_list), reverse=True)
    total = sum(sizes)
    if sizes and sizes[0] > 0.30 * total:
        print(f"  [warn] largest component = {sizes[0]} files "
              f"({100*sizes[0]/total:.0f}%) — split may not hit exactly "
              f"70/15/15 by file count")

    
    random.Random(seed).shuffle(comp_list)
    t_train = RATIO[0] * total
    t_val   = RATIO[1] * total

    assign = {}
    running = 0
    for i, comp in enumerate(comp_list):
        if running < t_train:
            assign[i] = "train"
        elif running < t_train + t_val:
            assign[i] = "validation"
        else:
            assign[i] = "test"
        running += len(comp)

    
    counts = {sp: {"Authentic": 0, "Forged": 0} for sp in SPLITS}
    for i, comp in enumerate(comp_list):
        for _, kind in comp:
            counts[assign[i]][kind] += 1
    for sp in SPLITS:
        a = counts[sp]["Authentic"]; f = counts[sp]["Forged"]
        tot = a + f
        pct = 100*tot/total if total else 0
        print(f"  {sp:10s}  authentic={a:5d}  forged={f:5d}  "
              f"total={tot:5d}  ({pct:.1f}%)")

    if not apply:
        print(f"  (dry run) run with --apply to create folders")
        return

    
    for sp in SPLITS:
        for kind in ("Authentic", "Forged"):
            (ds_dir / sp / kind).mkdir(parents=True, exist_ok=True)

    op = shutil.move if move else shutil.copy2
    n = 0
    for i, comp in enumerate(comp_list):
        sp = assign[i]
        for f, kind in comp:
            tgt = ds_dir / sp / kind / f.name
            if tgt.exists():
                continue
            op(str(f), str(tgt))
            n += 1
    for f, kind in unparsed:
        tgt = ds_dir / "train" / kind / f.name
        if not tgt.exists():
            op(str(f), str(tgt))
            n += 1

    verb = "moved" if move else "copied"
    print(f"  {verb} {n} file(s)")


def verify(ds_dir, key_fn):
    
    if not any((ds_dir/sp).is_dir() for sp in SPLITS):
        return
    key_splits = defaultdict(set)
    for sp in SPLITS:
        for kind in ("Authentic", "Forged"):
            d = ds_dir / sp / kind
            if not d.is_dir():
                continue
            for f in d.iterdir():
                ks = key_fn(f.name)
                if ks:
                    for k in ks:
                        key_splits[k].add(sp)
    leaks = {k: v for k, v in key_splits.items() if len(v) > 1}
    if leaks:
        print(f"  [verify] ⚠ {len(leaks)} key(s) span multiple splits:")
        for k, v in list(leaks.items())[:3]:
            print(f"           key={k!r} in {sorted(v)}")
    else:
        print(f"  [verify] ✓ no leakage — {len(key_splits)} unique source(s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",  default=str(ROOT))
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--move",  action="store_true")
    ap.add_argument("--only",  default=None)
    ap.add_argument("--seed",  type=int, default=42)
    ap.add_argument("--verify", action="store_true",
                    help="only check for leakage (no copying)")
    args = ap.parse_args()

    root = Path(args.root)
    todo = DATASETS if args.only is None else {args.only: DATASETS[args.only]}

    for ds, fn in todo.items():
        ds_dir = root / ds
        if not ds_dir.is_dir():
            print(f"[skip] {ds} not found under {root}")
            continue
        if args.verify:
            print(f"\n=== {ds_dir.name} (verify) ===")
            verify(ds_dir, fn)
        else:
            split_dataset(ds_dir, fn, args.apply, args.move, args.seed)


if __name__ == "__main__":
    main()