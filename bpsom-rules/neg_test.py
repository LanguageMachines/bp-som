#!/usr/bin/env python3
"""
neg_test.py — direct test of negation on the shared map (SST-2 evidence-probe runs with probe.pt).

Negators: tokens with a negator wordpiece (not, no, never, ... and the span n ' t). Negation cells:
cells in which at least --neg-share of the training tokens (layers pooled) are negator wordpieces.
A negator is "in a negation cell" if its cell at --trigger-layer is one.

For every negator and every token j up to --window positions after it (training sentences, at most
--instances pairs), three edits of the INPUT are made and BERT is run again:

    negator   the negator span is deleted
    near      the same number of tokens directly before the negator is deleted (after j if there are none)
    random    the same number of random other tokens of the sentence is deleted

Per layer, for token j: does its cell change, does the label of its cell change (class cells:
reliability >= --threshold, support >= 20; everything else neutral), and how far does its signed
evidence (class 1 minus class 0) move. For tokens j that are in a class cell before the edit:
how often they leave the class, and how often they land in a cell of the OPPOSITE class.
All of this split by whether the negator is in a negation cell.

Usage:
    python neg_test.py 'runs/sst2/*_sst2_a*_s?' [--layers 5,8,10,12] [--json out.json]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from datasets import load_dataset
from transformers import BertModel, BertTokenizerFast

from common import pick_device
from mil_intervene import load_probe

NEG = ["not", "no", "never", "nothing", "none", "nor", "neither", "without", "cannot", "nobody", "nowhere", "hardly", "barely"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--layers", default="5,8,10,12")
    ap.add_argument("--trigger-layer", type=int, default=10)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--instances", type=int, default=4000)
    ap.add_argument("--neg-share", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    device = pick_device()
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased").to(device).eval()
    n_id, ap_id, t_id = tok.convert_tokens_to_ids(["n", "'", "t"])
    negwp = np.zeros(tok.vocab_size, bool); negwp[tok.convert_tokens_to_ids(NEG)] = True
    layers = [int(x) for x in args.layers.split(",")]
    text_all = load_dataset("nyu-mll/glue", "sst2")["train"]["sentence"]
    results = []
    for pat in args.runs:
        for run in sorted(glob.glob(pat)):
            if not os.path.exists(os.path.join(run, "probe.pt")):
                continue
            t = np.load(os.path.join(run, "trajectory.npz"))
            K, tl = int(t["num_labels"]), [int(l) for l in t["layers"]]
            assert K == 2
            wp, sent, pos = t["train_token"].astype(np.int64), t["train_sent"].astype(np.int64), t["train_pos"].astype(np.int64)
            N, S = len(wp), len(t["train_label"])
            starts = np.searchsorted(sent, np.arange(S + 1))
            # negator spans: (first token, last token + 1); n ' t counts as one span, anchored on its last token
            nt = np.zeros(N, bool)
            nt[2:] = (wp[2:] == t_id) & (wp[1:-1] == ap_id) & (wp[:-2] == n_id) & (sent[2:] == sent[:-2])
            isneg = negwp[wp] | nt
            for k in (1, 2):                                          # the n and ' of n ' t belong to the negator
                isneg[:-k] |= nt[k:]
            lab, rel, cnt = t["som_labels"], t["som_reliability"], t["som_counts"].sum(1)
            labR = np.where((lab >= 0) & (lab < K) & (rel >= args.threshold) & (cnt >= 20), lab, K).astype(np.int64)
            tot, neg = np.zeros(len(lab)), np.zeros(len(lab))
            for i in range(len(tl)):
                b = t["train_bmu"][i].astype(np.int64)
                np.add.at(tot, b, 1); np.add.at(neg, b, isneg)
            negcell = (neg / np.maximum(tot, 1) >= args.neg_share) & (tot >= 50)
            trig_cell = t["train_bmu"][tl.index(args.trigger_layer)].astype(np.int64)
            # lexical polarity of a wordpiece: the class of the class cells that hold most of its tokens at the trigger layer
            pc = np.zeros((tok.vocab_size, K + 1)); np.add.at(pc, (wp, labR[trig_cell]), 1)
            polar = np.where((pc.sum(1) >= 20) & (pc[:, :K].max(1) >= 0.5 * pc.sum(1)), pc[:, :K].argmax(1), -1)
            anchors = np.where((negwp[wp] | nt))[0]
            rng = np.random.default_rng(0)
            pairs = []                                                # (span start, span end, target j, negator in negation cell)
            for e in anchors:
                a = e - 2 if nt[e] else e
                s = sent[e]
                for j in range(e + 1, min(e + 1 + args.window, starts[s + 1])):
                    if not isneg[j] and tok.convert_ids_to_tokens(int(wp[j])).isalpha():
                        pairs.append((a, e + 1, j, bool(negcell[trig_cell[e]])))
            pairs = [pairs[i] for i in rng.permutation(len(pairs))[:args.instances]]
            probe, norm = load_probe(run, device)
            seqs = {}

            def seq(s):
                if s not in seqs:
                    seqs[s] = tok(text_all[s], truncation=True, max_length=128)["input_ids"]
                    assert seqs[s][pos[starts[s]]] == wp[starts[s]], "token alignment"
                return seqs[s]

            jobs, keep = [], []
            for a, e, j, inc in pairs:
                s = sent[j]; lo, hi = starts[s], starts[s + 1]
                m = e - a
                near = np.arange(a - m, a) if a - m >= lo else np.arange(j + 1, j + 1 + m)
                free = np.setdiff1d(np.arange(lo, hi), np.r_[np.arange(a, e), j])
                if near.max(initial=-1) >= hi or len(free) < m:
                    continue
                keep.append((a, e, j, inc))
                for which in ([], np.arange(a, e), near, rng.choice(free, m, replace=False)):
                    q, pj = list(seq(s)), pos[j]
                    for d in sorted(which, reverse=True):
                        del q[pos[d]]; pj -= int(d < j)
                    jobs.append((q, pj))
            cells = np.zeros((len(jobs), len(layers)), np.int64); mar = np.zeros((len(jobs), len(layers)))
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
                        z, h = probe((x - norm[l][0].reshape(-1)) / norm[l][1].reshape(-1))
                        cells[i:i + 128, li] = probe.som.bmu(h).cpu().numpy(); mar[i:i + 128, li] = (z[:, 1] - z[:, 0]).cpu().numpy()
            cells, mar = cells.reshape(-1, 4, len(layers)), mar.reshape(-1, 4, len(layers))
            inc = np.array([k[3] for k in keep])
            pol = polar[wp[np.array([k[2] for k in keep])]]
            base = os.path.basename(run.rstrip("/"))
            top = lambda c: " ".join(tok.convert_ids_to_tokens(np.argsort(-np.bincount(np.concatenate([wp[t["train_bmu"][i] == c] for i in range(len(tl))]), minlength=tok.vocab_size))[:5].tolist()))
            print(f"\n=== {base} ===  negation cells {int(negcell.sum())}: " + "; ".join(f"{c}[{top(c)}] {'class ' + str(labR[c]) if labR[c] < K else 'neutral'}" for c in np.where(negcell)[0][:8]))
            print(f"  pairs (negator, token after it) {len(keep)}, negator in a negation cell at L{args.trigger_layer}: {100 * inc.mean():.0f}%")
            print("  group            layer |    n | cell changes: negator / near / random | |evidence shift|: same order | "
                  "in a class cell: n | leave the class: same order | land in the OPPOSITE class: same order")
            for gname, g in (("neg. cell", inc), ("other negator", ~inc), ("all", np.ones(len(inc), bool))):
                if g.sum() < 20:
                    continue
                for li, l in enumerate(layers):
                    c, m = cells[g, :, li], mar[g, :, li]
                    L0 = labR[c[:, 0]]
                    cls = L0 < K
                    row = {"run": base, "group": gname, "layer": l, "n": int(g.sum()), "n_class": int(cls.sum())}
                    for k, name in ((1, "negator"), (2, "near"), (3, "random")):
                        Lk = labR[c[:, k]]
                        row[f"cell_{name}"] = 100 * float((c[:, k] != c[:, 0]).mean())
                        row[f"shift_{name}"] = float(np.abs(m[:, k] - m[:, 0]).mean())
                        row[f"leave_{name}"] = 100 * float((Lk != L0)[cls].mean()) if cls.any() else float("nan")
                        row[f"opp_{name}"] = 100 * float((Lk == 1 - L0)[cls].mean()) if cls.any() else float("nan")
                    results.append(row)
                    f = lambda key, fmt: " / ".join(format(row[f"{key}_{n}"], fmt) for n in ("negator", "near", "random"))
                    print(f"  {gname:<15}  {l:5d} | {row['n']:4d} | {f('cell', '5.1f')} | {f('shift', '5.2f')} | {row['n_class']:4d} | {f('leave', '5.1f')} | {f('opp', '5.1f')}")
            g = pol >= 0
            if g.sum() >= 20:
                sign = np.where(pol[g] == 1, 1.0, -1.0)
                print(f"  polar words after a negator (wordpieces with >= 50% of their tokens in cells of one class at L{args.trigger_layer}): {int(g.sum())}"
                      f"   e.g. {' '.join(tok.convert_ids_to_tokens(np.unique(wp[np.array([k[2] for k in keep])][g])[:12].tolist()))}")
                print("  layer | in a cell of its OWN polarity %: with negator / negator deleted / near deleted / random deleted | in a cell of the OPPOSITE class %: same order | "
                      "evidence in the direction of its polarity: same order")
                for li, l in enumerate(layers):
                    Lc, m = labR[cells[g, :, li]], mar[g, :, li] * sign[:, None]
                    own, opp = 100 * (Lc == pol[g][:, None]).mean(0), 100 * (Lc == 1 - pol[g][:, None]).mean(0)
                    row = {"run": base, "group": "polar", "layer": l, "n": int(g.sum()), "own": own.tolist(), "opp": opp.tolist(), "evidence": m.mean(0).tolist()}
                    results.append(row)
                    print(f"  {l:5d} | {' / '.join(f'{x:5.1f}' for x in own)} | {' / '.join(f'{x:5.1f}' for x in opp)} | {' / '.join(f'{x:+5.2f}' for x in m.mean(0))}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
