#!/usr/bin/env python3
"""
relabel.py — post-hoc test of the sentence-class reliability criterion on existing evidence-probe runs.

evidence   (as trained) a token counts for the class its own evidence points to; neutral if its margin is too small
sentence   a token with evidence counts for the class of its SENTENCE; neutral if its margin is too small

Cell label = majority, reliability = its share, over the training tokens of all layers. Class cells:
labelled with a class, reliability >= --threshold, support >= 20. Reported per criterion on dev:
class cells, share of tokens in them, precision (cell class = sentence class), sentences decided by
a strict-majority vote, vote accuracy. Nothing is retrained.

Usage:  python relabel.py 'runs/trec/*' --layers 5,10
"""
import argparse
import glob
import json
import os

import numpy as np


def cells(t, mode, K, threshold):
    C = len(t["som_labels"])
    cnt = np.zeros((C, K + 1))
    y = t["train_label"][t["train_sent"].astype(np.int64)]
    for i in range(len(t["layers"])):
        ev = t["train_ev"][i].astype(np.int64)
        np.add.at(cnt, (t["train_bmu"][i].astype(np.int64), ev if mode == "evidence" else np.where(ev < K, y, K)), 1)
    n = cnt.sum(1)
    lab, rel = cnt.argmax(1), cnt.max(1) / np.maximum(n, 1)
    return np.where((lab < K) & (rel >= threshold) & (n >= 20), lab, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--layers", default="5,10")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = []
    for pat in args.runs:
        for run in sorted(glob.glob(pat)):
            if not os.path.exists(os.path.join(run, "trajectory.npz")):
                continue
            t = np.load(os.path.join(run, "trajectory.npz"))
            K, layers = int(t["num_labels"]), [int(l) for l in t["layers"]]
            sent, ylab = t["dev_sent"].astype(np.int64), t["dev_label"]
            print(f"\n=== {os.path.basename(run.rstrip('/'))} ===")
            print("  criterion  class cells (per class)        layer | tokens%  precision  decided%  vote acc")
            for mode in ("evidence", "sentence"):
                cl = cells(t, mode, K, args.threshold)
                for l in (int(x) for x in args.layers.split(",")):
                    c = cl[t["dev_bmu"][layers.index(l)].astype(np.int64)]
                    sel = c >= 0
                    v = np.zeros((len(ylab), K)); np.add.at(v, (sent[sel], c[sel]), 1.0)
                    dec = v.max(1) > np.sort(v, 1)[:, -2]
                    row = {"run": os.path.basename(run.rstrip("/")), "criterion": mode, "layer": l, "class_cells": int((cl >= 0).sum()),
                           "tokens": 100 * float(sel.mean()), "precision": 100 * float((c == ylab[sent])[sel].mean()) if sel.any() else float("nan"),
                           "decided": 100 * float(dec.mean()), "vote": float((v.argmax(1) == ylab)[dec].mean()) if dec.any() else float("nan")}
                    out.append(row)
                    print(f"  {mode:<9}  {row['class_cells']:3d} {str(np.bincount(cl[cl >= 0], minlength=K).tolist()):<26} {l:5d} | {row['tokens']:6.1f}  {row['precision']:9.1f}  {row['decided']:8.1f}  {row['vote']:8.3f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
