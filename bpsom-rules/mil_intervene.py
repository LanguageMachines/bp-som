#!/usr/bin/env python3
"""
mil_intervene.py — are the tokens in class cells causally relevant to the probe's decision?

For a run of bpsom_mil.py with saved weights (probe.pt) and a second run on the same data
(default: the paired run with the other alpha, same task and seed, same directory), per layer:
in every dev sentence that has n >= 1 tokens in class cells, n tokens are masked ([MASK]) or
deleted from the INPUT, BERT is run again, and the probes re-read the sentence. Token choices:

    cells    the tokens in this run's class cells (reliability >= --threshold, support >= 20)
    own top  the n tokens of the sentence with the largest |evidence| under this run's probe
    oth top  the n tokens with the largest |evidence| under the other run's probe
    random   n random tokens of the sentence (mean over --draws draws)

Reported for this run's probe and for the other run's probe (transfer): how often the sentence
prediction flips, and the mean drop of the logit margin in favour of the original prediction.

Usage:
    python mil_intervene.py 'runs/sst2/*_sst2_a*_s?' [--layers 5,8,10] [--mode mask]
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import torch
from datasets import load_dataset
from transformers import BertModel, BertTokenizerFast

import extra_tasks
import synth_tasks
from bpsom_mil import MILProbe
from common import TASK_KEYS, pick_device


def load_probe(run, device):
    ck = torch.load(os.path.join(run, "probe.pt"), map_location="cpu")
    probe = MILProbe(ck["in_dim"], ck["hidden_dim"], ck["K"], 0.0, 1.0,
                     dict(grid=ck["grid"], reliability_threshold=ck["reliability_threshold"]))
    probe.load_state_dict(ck["state"])
    return probe.to(device).eval(), {int(l): (m.to(device), s.to(device)) for l, (m, s) in ck["norm"].items()}


@torch.no_grad()
def sentence_logits(bert, seqs, probes, layers, device, pad_id, batch=128):
    """seqs: list of input-id lists (with [CLS] ... [SEP]). Returns {name: array (len(layers), n_sent, K)}."""
    out = {name: [] for name in probes}
    for i in range(0, len(seqs), batch):
        chunk = seqs[i:i + batch]
        L = max(len(q) for q in chunk)
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        inner = torch.zeros((len(chunk), L), dtype=torch.bool)
        for r, q in enumerate(chunk):
            ids[r, :len(q)] = torch.tensor(q); att[r, :len(q)] = 1; inner[r, 1:len(q) - 1] = True
        hs = bert(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=True).hidden_states
        inner = inner.to(device)
        for name, (probe, norm) in probes.items():
            per_layer = []
            for l in layers:
                z, _ = probe((hs[l] - norm[l][0]) / norm[l][1])
                per_layer.append(((z * inner[..., None]).sum(1) + probe.bias).cpu().numpy())
            out[name].append(np.stack(per_layer))
    return {name: np.concatenate(v, 1) for name, v in out.items()}


def top_in_sentence(score, starts, n_take):
    """Boolean token mask: in each sentence the n_take[s] tokens with the highest score."""
    sel = np.zeros(len(score), bool)
    for s in np.where(n_take > 0)[0]:
        a, b = starts[s], starts[s + 1]
        sel[a + np.argsort(-score[a:b], kind="stable")[:n_take[s]]] = True
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--other", default=None, help="Second run (default: paired run with the other alpha)")
    ap.add_argument("--layers", default="5,8,10")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--min-support", type=int, default=20)
    ap.add_argument("--mode", default="mask", choices=["mask", "delete"])
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    device = pick_device()
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased").to(device).eval()
    results = []
    for pat in args.runs:
        for run in sorted(glob.glob(pat)):
            base = os.path.basename(run.rstrip("/"))
            m = re.match(r"\d+_\d+_(.+)_a([0-9.]+)_s(\d+)$", base)
            if not m or not os.path.exists(os.path.join(run, "probe.pt")):
                continue
            task, alpha, seed = m.group(1), float(m.group(2)), m.group(3)
            other = args.other
            if other is None:
                cand = [c for c in glob.glob(os.path.join(os.path.dirname(run.rstrip("/")), f"*_{task}_a*_s{seed}"))
                        if os.path.exists(os.path.join(c, "probe.pt")) and (float(re.search(r"_a([0-9.]+)_s", c).group(1)) == 0) != (alpha == 0)]
                if not cand:
                    continue
                other = sorted(cand)[-1]
            t, o = np.load(os.path.join(run, "trajectory.npz")), np.load(os.path.join(other, "trajectory.npz"))
            assert np.array_equal(t["dev_token"], o["dev_token"])
            K = int(t["num_labels"])
            S = len(t["dev_label"])
            if task in synth_tasks.RULES:
                text = [e["sentence"] for e in synth_tasks.build(task, len(t["train_label"]), S)[1]]
            elif task in extra_tasks.NAMES:
                text = extra_tasks.load(task)[1]["sentence"][:S]
            else:
                dev = load_dataset("nyu-mll/glue", task)["validation_matched" if task == "mnli" else "validation"]
                text = dev[TASK_KEYS[task][0]][:S]
            seqs = [tok(x, truncation=True, max_length=128)["input_ids"] for x in text]
            sent, pos, wp = t["dev_sent"].astype(np.int64), t["dev_pos"].astype(np.int64), t["dev_token"]
            assert all(seqs[s][p] == w for s, p, w in zip(sent[::97], pos[::97], wp[::97])), "token alignment"
            starts = np.searchsorted(sent, np.arange(S + 1))
            probes = {"own": load_probe(run, device), "oth": load_probe(other, device)}
            tl = [int(l) for l in t["layers"]]
            layers = [int(x) for x in args.layers.split(",")]
            ref = sentence_logits(bert, seqs, probes, layers, device, tok.pad_token_id)
            lab, rel, n = t["som_labels"], t["som_reliability"], t["som_counts"].sum(1)
            R = (lab >= 0) & (lab < K) & (rel >= args.threshold) & (n >= args.min_support)
            rng = np.random.default_rng(0)

            def edit(sel):
                new = [list(q) for q in seqs]
                for j in np.where(sel)[0][::-1]:                     # right to left keeps positions valid when deleting
                    if args.mode == "mask":
                        new[sent[j]][pos[j]] = tok.mask_token_id
                    else:
                        del new[sent[j]][pos[j]]
                return new

            print(f"\n=== {base}   (other: {os.path.basename(other.rstrip('/'))})   mode {args.mode}, class cells {int(R.sum())} ===")
            print("  layer  sentences  tokens/sent | flips own probe: cells / own top / oth top / random | margin drop own probe: same order | "
                  "flips oth probe: same order | margin drop oth probe: same order")
            for li, l in enumerate(layers):
                i = tl.index(l)
                in_cell = R[t["dev_bmu"][i].astype(np.int64)]
                n_take = np.bincount(sent[in_cell], minlength=S)
                n_take = np.minimum(n_take, np.maximum(starts[1:] - starts[:-1] - (args.mode == "delete"), 0))   # never delete a whole sentence
                hit = n_take > 0
                sets = {"cells": top_in_sentence(in_cell.astype(float), starts, n_take),
                        "own top": top_in_sentence(np.abs(t["dev_margin"][i].astype(np.float64)), starts, n_take),
                        "oth top": top_in_sentence(np.abs(o["dev_margin"][i].astype(np.float64)), starts, n_take)}
                for d in range(args.draws):
                    sets[f"random{d}"] = top_in_sentence(rng.random(len(sent)), starts, n_take)
                row = {"run": base, "layer": l, "mode": args.mode, "sentences": int(hit.sum()), "tokens_per_sentence": float(n_take[hit].mean()) if hit.any() else 0.0}
                stats = {}
                for name, sel in sets.items():
                    new = sentence_logits(bert, edit(sel), probes, [l], device, tok.pad_token_id)
                    for who in ("own", "oth"):
                        r0, r1 = ref[who][li], new[who][0]
                        p0 = r0.argmax(1)
                        other_best = lambda r: np.where(np.arange(K)[None, :] == p0[:, None], -np.inf, r).max(1)
                        mar0 = r0[np.arange(S), p0] - other_best(r0)
                        mar1 = r1[np.arange(S), p0] - other_best(r1)
                        stats.setdefault((who, name.rstrip("0123456789")), []).append(
                            (100 * float((r1.argmax(1) != p0)[hit].mean()), float((mar0 - mar1)[hit].mean())))
                for (who, name), v in stats.items():
                    row[f"{who}_flip_{name.replace(' ', '_')}"], row[f"{who}_drop_{name.replace(' ', '_')}"] = [float(x) for x in np.mean(v, 0)]
                results.append(row)
                f = lambda who, kind: " / ".join(f"{row[f'{who}_{kind}_{k}']:5.1f}" for k in ("cells", "own_top", "oth_top", "random"))
                print(f"  {l:5d}  {row['sentences']:9d}  {row['tokens_per_sentence']:11.2f} | {f('own', 'flip')} | {f('own', 'drop')} | {f('oth', 'flip')} | {f('oth', 'drop')}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
