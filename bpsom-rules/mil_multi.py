#!/usr/bin/env python3
"""
mil_multi.py — analysis of evidence-probe runs (bpsom_mil.py) for any number of classes.

Needs runs that saved the evidence vectors (train_z / dev_z in trajectory.npz) and probe.pt.
Per layer, on dev:

  probe acc        sentence accuracy of the probe (sum of token evidence + bias)
  evidence%        share of tokens marked as evidence: --group words (default: question words),
                   function words, all other tokens
  cell table       one evidence vector per cell (mean over its training tokens, layers pooled);
                   a sentence is classified from the cells of its tokens only:
                   accuracy, and agreement with the probe
  class cells      cells labelled with a class at reliability >= --threshold (support >= 20):
                   share of dev tokens in them, their precision (cell class = sentence label),
                   sentences with a strict-majority vote, accuracy of that vote
  top tokens       the same number of tokens with the largest evidence margin under the same probe,
                   class = argmax evidence: precision / sentences decided / vote accuracy

Usage:
    python mil_multi.py 'runs/trec/*' [--layers 2,5,8,10,12] [--json out.json]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from transformers import BertTokenizerFast

from mil_analysis import FUNC

QUESTION = ["what", "how", "who", "where", "when", "why", "which", "whom", "whose", "name"]


def vote(sel, cls, sent, ylab, K):
    v = np.zeros((len(ylab), K))
    np.add.at(v, (sent[sel], cls[sel]), 1.0)
    dec = v.max(1) > np.sort(v, 1)[:, -2]
    y = ylab[sent]
    return (100 * float((cls[sel] == y[sel]).mean()) if sel.any() else float("nan"), 100 * float(dec.mean()),
            float((v.argmax(1)[dec] == ylab[dec]).mean()) if dec.any() else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--layers", default="2,5,8,10,12")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--min-support", type=int, default=20)
    ap.add_argument("--group", default=",".join(QUESTION), help="Comma-separated wordpieces reported as their own group")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    grp = np.zeros(tok.vocab_size, bool); grp[tok.convert_tokens_to_ids(args.group.split(","))] = True
    func = np.zeros(tok.vocab_size, bool); func[tok.convert_tokens_to_ids(FUNC)] = True
    out = []
    for pat in args.runs:
        for run in sorted(glob.glob(pat)):
            if not os.path.exists(os.path.join(run, "probe.pt")):
                continue
            t = np.load(os.path.join(run, "trajectory.npz"))
            if "dev_z" not in t.files:
                continue
            K, layers = int(t["num_labels"]), [int(l) for l in t["layers"]]
            bias = torch.load(os.path.join(run, "probe.pt"), map_location="cpu")["state"]["bias"].numpy().astype(np.float64)
            lab, rel, n = t["som_labels"], t["som_reliability"], t["som_counts"].sum(1)
            R = (lab >= 0) & (lab < K) & (rel >= args.threshold) & (n >= args.min_support)
            # cell table: mean evidence vector of the training tokens in a cell, pooled over layers
            W, cnt = np.zeros((len(lab), K)), np.zeros(len(lab))
            for i in range(len(layers)):
                b = t["train_bmu"][i].astype(np.int64)
                np.add.at(W, b, t["train_z"][i].astype(np.float64)); np.add.at(cnt, b, 1)
            W /= np.maximum(cnt, 1)[:, None]
            sent, ylab, wp = t["dev_sent"].astype(np.int64), t["dev_label"], t["dev_token"].astype(np.int64)
            S = len(ylab)
            g, f = grp[wp], func[wp] & ~grp[wp]
            o = ~(g | f)
            print(f"\n=== {os.path.basename(run.rstrip('/'))} ===  classes {K}, dev majority {np.bincount(ylab).max() / S:.3f}, "
                  f"class cells per class {np.bincount(lab[R], minlength=K).tolist()}, neutral cells {int(((lab == K) & (rel >= args.threshold) & (n >= args.min_support)).sum())}, "
                  f"cells with |weight| > 0.5: {int((np.abs(W - W.mean(1, keepdims=True)).max(1) > 0.5).sum())}")
            print("  layer | probe acc | evidence%: group  func other | cell table acc (agree w. probe) | class cells: tokens%  prec  decided%  vote acc | top tokens: prec  decided%  vote acc")
            for l in (int(x) for x in args.layers.split(",")):
                i = layers.index(l)
                z, b, ev = t["dev_z"][i].astype(np.float64), t["dev_bmu"][i].astype(np.int64), t["dev_ev"][i] < K
                agg = np.zeros((S, K)); np.add.at(agg, sent, z)
                probe_pred = (agg + bias).argmax(1)
                agg = np.zeros((S, K)); np.add.at(agg, sent, W[b])
                cell_pred = (agg + bias).argmax(1)
                sel = R[b]
                cp, cc, ca = vote(sel, np.where(sel, lab[b], 0).astype(np.int64), sent, ylab, K)
                srt = np.sort(z, 1)
                top = np.zeros(len(sent), bool); top[np.argsort(-(srt[:, -1] - srt[:, -2]))[:int(sel.sum())]] = True
                tp, tc, ta = vote(top, z.argmax(1), sent, ylab, K)
                row = {"run": os.path.basename(run.rstrip("/")), "layer": l, "probe_acc": float((probe_pred == ylab).mean()),
                       "ev_group": 100 * float(ev[g].mean()) if g.any() else float("nan"), "ev_func": 100 * float(ev[f].mean()), "ev_other": 100 * float(ev[o].mean()),
                       "ev_all": 100 * float(ev.mean()), "cell_acc": float((cell_pred == ylab).mean()), "cell_agree": float((cell_pred == probe_pred).mean()),
                       "cells_tokens": 100 * float(sel.mean()), "cells_prec": cp, "cells_cov": cc, "cells_vote": ca, "top_prec": tp, "top_cov": tc, "top_vote": ta,
                       "class_cells": int(R.sum())}
                out.append(row)
                print(f"  {l:5d} | {row['probe_acc']:.3f}     | {row['ev_group']:16.1f} {row['ev_func']:5.1f} {row['ev_other']:5.1f} | {row['cell_acc']:.3f} ({row['cell_agree']:.3f})"
                      f"{'':17}| {row['cells_tokens']:20.1f} {cp:5.1f} {cc:9.1f} {ca:9.3f} | {tp:16.1f} {tc:9.1f} {ta:9.3f}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
