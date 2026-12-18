#!/usr/bin/env python3
"""
how_test.py — direct deletion test of the TREC case "how" + quantity word (evidence-probe runs with probe.pt).

Every "how" token in the training questions is put in one of two groups: followed directly by a
quantity word (--quant: many, much, long, ...) or not. For each, the INPUT is edited and BERT is run again:

    next      the token directly after "how" is deleted (in the first group: the quantity word)
    near      another neighbour is deleted (the token after next; the token before "how" if there is none)
    random    one random other token of the question is deleted

Per layer, for the "how" token: the class of its cell (class cells: reliability >= --threshold,
support >= 20; everything else neutral). Reported: the share of "how" tokens in the group's own class
(the most frequent class of the group without an edit at that layer) before and after each edit, and
the share that after the edit is in the own class of the OTHER group.

Usage:
    python how_test.py 'runs/trec/*_trec_a*_s?' [--layers 2,5,8,10] [--json out.json]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from transformers import BertModel, BertTokenizerFast

import extra_tasks
from common import pick_device
from mil_intervene import load_probe

QUANT = "many,much,long,old,far,tall,big,fast,large,often,high,deep,hot,heavy,fast,wide,cold,late,close"
EDITS = ("none", "next", "near", "random")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--layers", default="2,5,8,10")
    ap.add_argument("--quant", default=QUANT)
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    device = pick_device()
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased").to(device).eval()
    how = tok.convert_tokens_to_ids("how")
    quant = np.zeros(tok.vocab_size, bool); quant[tok.convert_tokens_to_ids(sorted(set(args.quant.split(","))))] = True
    layers = [int(x) for x in args.layers.split(",")]
    train, _, names, key = extra_tasks.load("trec")
    text_all = train[key]
    results = []
    for pat in args.runs:
        for run in sorted(glob.glob(pat)):
            if not os.path.exists(os.path.join(run, "probe.pt")):
                continue
            t = np.load(os.path.join(run, "trajectory.npz"))
            K = int(t["num_labels"])
            wp, sent, pos = t["train_token"].astype(np.int64), t["train_sent"].astype(np.int64), t["train_pos"].astype(np.int64)
            S = len(t["train_label"])
            starts = np.searchsorted(sent, np.arange(S + 1))
            lab, rel, cnt = t["som_labels"], t["som_reliability"], t["som_counts"].sum(1)
            labR = np.where((lab >= 0) & (lab < K) & (rel >= args.threshold) & (cnt >= 20), lab, K).astype(np.int64)
            probe, norm = load_probe(run, device)
            rng = np.random.default_rng(0)
            jobs, group = [], []
            for j in np.where(wp == how)[0]:
                s = sent[j]; lo, hi = starts[s], starts[s + 1]
                if j + 1 >= hi or hi - lo < 4:
                    continue
                q0 = tok(text_all[s], truncation=True, max_length=128)["input_ids"]
                assert q0[pos[j]] == how, "token alignment"
                near = j + 2 if j + 2 < hi else j - 1
                if near < lo:
                    continue
                free = np.setdiff1d(np.arange(lo, hi), [j, j + 1, near])
                for d in (None, j + 1, near, rng.choice(free)):
                    q, pj = list(q0), pos[j]
                    if d is not None:
                        del q[pos[d]]; pj -= int(d < j)
                    jobs.append((q, pj))
                group.append(bool(quant[wp[j + 1]]))
            cells = np.zeros((len(jobs), len(layers)), np.int64)
            with torch.no_grad():
                for i in range(0, len(jobs), 128):
                    chunk = jobs[i:i + 128]
                    L = max(len(q) for q, _ in chunk)
                    ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros((len(chunk), L), dtype=torch.long)
                    for r, (q, _) in enumerate(chunk):
                        ids[r, :len(q)] = torch.tensor(q); att[r, :len(q)] = 1
                    hs = bert(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=True).hidden_states
                    pj = torch.tensor([p for _, p in chunk])
                    for li, l in enumerate(layers):
                        x = hs[l][torch.arange(len(chunk)), pj]
                        _, h = probe((x - norm[l][0].reshape(-1)) / norm[l][1].reshape(-1))
                        cells[i:i + 128, li] = probe.som.bmu(h).cpu().numpy()
            L = labR[cells.reshape(-1, 4, len(layers))]                       # (how tokens, edit, layer)
            g = np.array(group)
            name = lambda c: names[c] if c < K else "neutral"
            base = os.path.basename(run.rstrip("/"))
            print(f"\n=== {base} ===  'how' + quantity word: {int(g.sum())}, other 'how': {int((~g).sum())}")
            print("  group        layer | own class | in own class %: no edit / next deleted / near deleted / random deleted | in the other group's class %: same order")
            for li, l in enumerate(layers):
                own = {gn: int(np.bincount(L[m, 0, li], minlength=K + 1).argmax()) for gn, m in (("quant", g), ("other", ~g))}
                for gn, m, on in (("quant", g, "other"), ("other", ~g, "quant")):
                    a = 100 * (L[m, :, li] == own[gn]).mean(0)
                    b = 100 * (L[m, :, li] == own[on]).mean(0) if own[on] != own[gn] else np.full(4, np.nan)
                    results.append({"run": base, "group": gn, "layer": l, "n": int(m.sum()), "own_class": name(own[gn]), "other_class": name(own[on]),
                                    **{f"own_{e}": float(a[k]) for k, e in enumerate(EDITS)}, **{f"other_{e}": float(b[k]) for k, e in enumerate(EDITS)}})
                    print(f"  {'how + quant' if gn == 'quant' else 'other how':<12} {l:5d} | {name(own[gn]):<9} | {' / '.join(f'{x:5.1f}' for x in a)} | {' / '.join(f'{x:5.1f}' for x in b)}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
