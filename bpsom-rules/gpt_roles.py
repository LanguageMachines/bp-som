#!/usr/bin/env python3
"""
gpt_roles.py — what the class cells hold in the GPT-2 agreement runs (bpsom_mil.py --task agree), on dev.

Per layer, for three kinds of tokens:

    subject      the first noun of the prompt
    attractor    a later noun, split by whether its number equals the subject's
    last token   the last token of the prompt (a noun), split by whether GPT-2's choice is the subject's
                 number (correct) or not (error)

Reported: the share of the tokens in a class cell (reliability >= --threshold, support >= 20), and for
those in a class cell how often the cell's class is the token's own number, the subject's number, and
GPT-2's choice for the prompt.

Usage:
    python gpt_roles.py 'runs/agree/*_agree_a*_s?' [--layers 0,5,10,12] [--json out.json]
"""
import argparse
import glob
import json
import os

import numpy as np

import gpt_tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--layers", default="0,5,10,12")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    tok = gpt_tasks.tokenizer()
    number = np.full(tok.vocab_size, -1)
    for pair in gpt_tasks.NOUNS:
        for num, w in enumerate(pair):
            ids = tok.encode(" " + w)
            if len(ids) == 1:
                number[ids[0]] = num
    out = []
    for pat in args.runs:
        for run in sorted(glob.glob(pat)):
            t = np.load(os.path.join(run, "trajectory.npz"))
            if "dev_gold" not in t.files:
                continue
            K, tl = int(t["num_labels"]), [int(l) for l in t["layers"]]
            wp, sent = t["dev_token"].astype(np.int64), t["dev_sent"].astype(np.int64)
            gold, choice = t["dev_gold"].astype(np.int64), t["dev_label"].astype(np.int64)
            S = len(gold)
            starts = np.searchsorted(sent, np.arange(S + 1))
            num = number[wp]
            noun = num >= 0
            first = np.zeros(len(wp), bool)
            first[[a + int(np.argmax(noun[a:b])) for a, b in zip(starts[:-1], starts[1:])]] = True
            last = np.zeros(len(wp), bool); last[starts[1:] - 1] = True
            assert noun[first].all() and noun[last].all() and (num[first] == gold).all()
            g, c = gold[sent], choice[sent]
            lab, rel, cnt = t["som_labels"], t["som_reliability"], t["som_counts"].sum(1)
            labR = np.where((lab >= 0) & (lab < K) & (rel >= args.threshold) & (cnt >= 20), lab, K)
            groups = [("subject noun", first), ("attractor, same number", noun & ~first & (num == g)), ("attractor, other number", noun & ~first & (num != g)),
                      ("last token, GPT-2 correct", last & (c == g)), ("last token, GPT-2 error", last & (c != g)),
                      ("last = attractor of other number, GPT-2 correct", last & ~first & (num != g) & (c == g))]
            base = os.path.basename(run.rstrip("/"))
            print(f"\n=== {base} ===  class cells {int((labR < K).sum())}, GPT-2 errors {int((choice != gold).sum())} of {S}")
            print("  layer  group                                             |     n | in a class cell % | cell class = own number % / = subject number % / = GPT-2's choice %")
            for l in (int(x) for x in args.layers.split(",")):
                L = labR[t["dev_bmu"][tl.index(l)].astype(np.int64)]
                for name, m in groups:
                    k = m & (L < K)
                    f = lambda x: 100 * float((L[k] == x[k]).mean()) if k.any() else float("nan")
                    row = {"run": base, "layer": l, "group": name, "n": int(m.sum()), "in_cell": 100 * float(k.sum() / max(m.sum(), 1)),
                           "own": f(num), "subject": f(g), "choice": f(c)}
                    out.append(row)
                    print(f"  {l:5d}  {name:<49} | {row['n']:5d} | {row['in_cell']:17.1f} | {row['own']:5.1f} / {row['subject']:5.1f} / {row['choice']:5.1f}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
