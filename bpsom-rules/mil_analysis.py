#!/usr/bin/env python3
"""
mil_analysis.py — what did the evidence-based probe (bpsom_mil.py) mark as evidence, and how
well does a purely cell-based model reproduce it?

Per run and layer (dev):
  evidence share by token group   synth tasks: A words / B words / other;  GLUE: function words / other
  cell model                      every cell gets one number, the mean signed evidence of its training
                                  tokens (all layers pooled); a sentence is classified by summing the
                                  numbers of its tokens' cells (+ a bias fitted on train). This is the
                                  map read as a rule table: accuracy and agreement with the probe.
  cell model, top-n cells         the same using only the n cells with the largest |weight|
For GLUE tasks it also lists the wordpieces most often marked as evidence per class.

Usage: python mil_analysis.py 'runs/synth/*' [--layers 2,5,10]
"""
import argparse, glob, os, re
import numpy as np
from transformers import BertTokenizerFast
import synth_tasks

FUNC = [".", ",", "the", "a", "an", "and", "of", "to", "is", "it", "in", "that", "'", "s", "-", "this", "with", "for", "as", "its"]


def fit_bias(score, y):
    cand = np.quantile(score, np.linspace(0, 1, 201))
    return cand[np.argmax([((score - c > 0) == y).mean() for c in cand])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--layers", default="0,2,5,8,10,12")
    ap.add_argument("--top-cells", type=int, default=20)
    args = ap.parse_args()
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    show = [int(x) for x in args.layers.split(",")]
    for pat in args.runs:
        for run in sorted(glob.glob(pat)):
            if not os.path.exists(os.path.join(run, "trajectory.npz")):
                continue
            t = np.load(os.path.join(run, "trajectory.npz"))
            layers = [int(l) for l in t["layers"]]
            K = int(t["num_labels"])
            task = re.search(r"\d+_\d+_(.+?)_a", os.path.basename(run)).group(1)
            if task in synth_tasks.RULES:
                groups = {"A": tok.convert_tokens_to_ids(synth_tasks.A_WORDS), "B": tok.convert_tokens_to_ids(synth_tasks.B_WORDS)}
            else:
                groups = {"func": tok.convert_tokens_to_ids(FUNC)}
            trb, dvb = t["train_bmu"].astype(np.int64), t["dev_bmu"].astype(np.int64)
            trm, dvm = t["train_margin"].astype(np.float64), t["dev_margin"].astype(np.float64)
            # one weight per cell: mean signed evidence of its training tokens, pooled over layers
            num = np.bincount(trb.ravel(), weights=trm.ravel(), minlength=400); den = np.bincount(trb.ravel(), minlength=400)
            w = num / np.maximum(den, 1)
            order = np.argsort(-np.abs(w) * (den >= 20))
            w_top = np.zeros(400); w_top[order[:args.top_cells]] = w[order[:args.top_cells]]
            print(f"\n=== {os.path.basename(run)} ===   cells with |weight| > 0.5: {int(((np.abs(w) > 0.5) & (den >= 20)).sum())}, near zero (< 0.1): {int(((np.abs(w) < 0.1) & (den >= 20)).sum())}")
            print("  layer | evidence%: " + " ".join(f"{g:>5}" for g in list(groups) + ["other"]) + f" | probe acc | cell model acc (agree w. probe) | top-{args.top_cells} cells acc")
            ytr, ydv = t["train_label"], t["dev_label"]
            for i, l in enumerate(layers):
                if l not in show:
                    continue
                ev = t["dev_ev"][i] < K
                wp = t["dev_token"]
                masks = [np.isin(wp, ids) for ids in groups.values()]
                masks.append(~np.any(masks, axis=0))
                def sent(sc, s, n): return np.bincount(s, weights=sc, minlength=n)
                p_tr, p_dv = sent(trm[i], t["train_sent"], len(ytr)), sent(dvm[i], t["dev_sent"], len(ydv))
                bp = fit_bias(p_tr, ytr); probe_pred = p_dv - bp > 0
                res = []
                for ww in (w, w_top):
                    c_tr, c_dv = sent(ww[trb[i]], t["train_sent"], len(ytr)), sent(ww[dvb[i]], t["dev_sent"], len(ydv))
                    b = fit_bias(c_tr, ytr); pred = c_dv - b > 0
                    res.append((float((pred == ydv).mean()), float((pred == probe_pred).mean())))
                print(f"  {l:5d} |            " + " ".join(f"{100 * ev[m].mean():5.1f}" for m in masks) +
                      f" | {float((probe_pred == ydv).mean()):.3f}     | {res[0][0]:.3f} ({res[0][1]:.3f})                  | {res[1][0]:.3f}")
            if task not in synth_tasks.RULES:
                i = layers.index(10) if 10 in layers else len(layers) - 1
                evc, wp = t["train_ev"][i], t["train_token"]
                n_all = np.bincount(wp, minlength=tok.vocab_size)
                for k in range(K):
                    n_k = np.bincount(wp[evc == k], minlength=tok.vocab_size)
                    top = np.argsort(-n_k)[:25]
                    print(f"  L{layers[i]} most frequent evidence wordpieces, class {k}: " + ", ".join(f"{tok.convert_ids_to_tokens(int(x))} {100 * n_k[x] / n_all[x]:.0f}%" for x in top))
                neg = tok.convert_tokens_to_ids(["not", "n", "no", "never", "but", "too", "very", "without"])
                print("  evidence rate (class 0 / class 1) at this layer: " + ", ".join(
                    f"{tok.convert_ids_to_tokens(x)} {100 * (evc[wp == x] == 0).mean():.0f}/{100 * (evc[wp == x] == 1).mean():.0f}" for x in neg))


if __name__ == "__main__":
    main()
