#!/usr/bin/env python3
"""
gpt_intervene.py — are the tokens in class cells causally relevant to GPT-2's OWN next-token choice?

For an evidence-probe run on a gpt_tasks task (bpsom_mil.py --task agree) and the paired run with the
other alpha: per layer, in every dev prompt with n >= 1 tokens in class cells, n tokens are edited in
the INPUT and GPT-2 is run again. The effect is read from GPT-2's next-token distribution itself
(plural against singular verb), not from the probe. Token choices:

    cells    the tokens in this run's class cells (reliability >= --threshold, support >= 20)
    own top  the n tokens with the largest |evidence| under this run's probe
    oth top  the n tokens with the largest |evidence| under the other run's probe
    random   n random tokens of the prompt (mean over --draws draws)

--mode delete removes the tokens; --mode swap replaces a noun by its other number (singular <-> plural)
and deletes any other token. Reported: how often GPT-2's choice flips, and the mean drop of its
log-odds in favour of the original choice.

Usage:
    python gpt_intervene.py 'runs/agree/*_agree_a*_s?' [--layers 0,2,5,8,10,12] [--mode swap]
"""
import argparse
import glob
import json
import os
import re

import numpy as np

import gpt_tasks
from common import pick_device
from mil_intervene import top_in_sentence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--layers", default="0,2,5,8,10,12")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--min-support", type=int, default=20)
    ap.add_argument("--mode", default="swap", choices=["delete", "swap"])
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    device = pick_device()
    tok = gpt_tasks.tokenizer()
    model = gpt_tasks.load_model(device)
    other_number = {}
    for sg, pl in gpt_tasks.NOUNS:
        a, b = tok.encode(" " + sg), tok.encode(" " + pl)
        if len(a) == 1 and len(b) == 1:
            other_number[a[0]], other_number[b[0]] = b[0], a[0]
    results = []
    for pat in args.runs:
        for run in sorted(glob.glob(pat)):
            base = os.path.basename(run.rstrip("/"))
            m = re.match(r"\d+_\d+_(.+)_a([0-9.]+)_s(\d+)$", base)
            if not m or m.group(1) not in gpt_tasks.NAMES:
                continue
            alpha, seed = float(m.group(2)), m.group(3)
            cand = [c for c in glob.glob(os.path.join(os.path.dirname(run.rstrip("/")), f"*_{m.group(1)}_a*_s{seed}"))
                    if (float(re.search(r"_a([0-9.]+)_s", c).group(1)) == 0) != (alpha == 0)]
            if not cand:
                continue
            other = sorted(cand)[-1]
            t, o = np.load(os.path.join(run, "trajectory.npz")), np.load(os.path.join(other, "trajectory.npz"))
            assert np.array_equal(t["dev_token"], o["dev_token"])
            K, S = int(t["num_labels"]), len(t["dev_label"])
            sent, pos, wp = t["dev_sent"].astype(np.int64), t["dev_pos"].astype(np.int64), t["dev_token"].astype(np.int64)
            starts = np.searchsorted(sent, np.arange(S + 1))
            seqs = [[tok.bos_token_id] + wp[starts[s]:starts[s + 1]].tolist() for s in range(S)]
            ref, _ = gpt_tasks.run_model(model, tok, seqs, device)
            assert np.allclose(ref, t["dev_score"], atol=0.05), "the stored model scores are not reproduced"
            sign = np.where(ref > 0, 1.0, -1.0)
            lab, rel, n = t["som_labels"], t["som_reliability"], t["som_counts"].sum(1)
            R = (lab >= 0) & (lab < K) & (rel >= args.threshold) & (n >= args.min_support)
            tl = [int(l) for l in t["layers"]]
            rng = np.random.default_rng(0)

            def edit(sel):
                new = [list(q) for q in seqs]
                for j in np.where(sel)[0][::-1]:
                    if args.mode == "swap" and wp[j] in other_number:
                        new[sent[j]][pos[j]] = other_number[wp[j]]
                    else:
                        del new[sent[j]][pos[j]]
                return new

            print(f"\n=== {base}   (other: {os.path.basename(other.rstrip('/'))})   mode {args.mode}, class cells {int(R.sum())}, "
                  f"GPT-2 agrees with the gold subject number on {100 * ((ref > 0) == t['dev_gold']).mean():.1f}% of dev prompts ===")
            print("  layer  prompts  tokens/prompt  nouns among cell tokens% | GPT-2's choice flips: cells / own top / oth top / random | drop of its log-odds: same order")
            for l in (int(x) for x in args.layers.split(",")):
                i = tl.index(l)
                in_cell = R[t["dev_bmu"][i].astype(np.int64)]
                n_take = np.minimum(np.bincount(sent[in_cell], minlength=S), starts[1:] - starts[:-1] - 1)   # never empty a prompt
                hit = n_take > 0
                if not hit.any():
                    print(f"  {l:5d}  no dev tokens in class cells"); continue
                sets = {"cells": top_in_sentence(in_cell.astype(float), starts, n_take),
                        "own_top": top_in_sentence(np.abs(t["dev_margin"][i].astype(np.float64)), starts, n_take),
                        "oth_top": top_in_sentence(np.abs(o["dev_margin"][i].astype(np.float64)), starts, n_take)}
                for d in range(args.draws):
                    sets[f"random{d}"] = top_in_sentence(rng.random(len(sent)), starts, n_take)
                row = {"run": base, "layer": l, "mode": args.mode, "prompts": int(hit.sum()), "tokens_per_prompt": float(n_take[hit].mean()),
                       "cell_tokens_nouns_pct": 100 * float(np.isin(wp[sets["cells"]], list(other_number)).mean())}
                stats = {}
                for name, sel in sets.items():
                    new, _ = gpt_tasks.run_model(model, tok, edit(sel), device)
                    stats.setdefault(name.rstrip("0123456789"), []).append((100 * float(((new > 0) != (ref > 0))[hit].mean()), float((sign * (ref - new))[hit].mean())))
                for name, v in stats.items():
                    row[f"flip_{name}"], row[f"drop_{name}"] = [float(x) for x in np.mean(v, 0)]
                results.append(row)
                f = lambda kind: " / ".join(f"{row[f'{kind}_{k}']:5.1f}" for k in ("cells", "own_top", "oth_top", "random"))
                print(f"  {l:5d}  {row['prompts']:7d}  {row['tokens_per_prompt']:13.2f}  {row['cell_tokens_nouns_pct']:24.0f} | {f('flip')} | {f('drop')}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
