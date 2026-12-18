#!/usr/bin/env python3
"""
layer_rules.py — cross-layer rules on a shared map: what moves a token into a class cell?

Top level (elsewhere): sentence has class k IF one of its tokens is in a class-k cell at layer U.
This script learns the level below. For a lower layer L and an upper layer U, every token has

    own cell at L        a
    context at L         the cells of the other tokens of its sentence, split into BEFORE / AFTER it
    target at U          the label of its cell at U: class 0..K-1, or neutral

Per own cell a, a greedy rule list (rule_list.learn_rule_list) over the context features predicts
the target, so a learned rule reads

    token in cell a at L  AND  a token in cell b BEFORE it at L   =>   token is in a class-k cell at U

Three predictors of the target are compared on dev tokens:
    stay      the label of the token's own cell at L (no movement)
    own       the majority target of its own cell a (movement that does not depend on context)
    context   own + the context rule list of cell a
overall and on "movers" (tokens whose target differs from the label of their cell at L).
Printed rules are the context rules that change the prediction away from cell a's majority target.

Context features: single cells (cell b BEFORE / AFTER), and with --groups also cell groups
("some class-k cell BEFORE / AFTER": any reliable class cell of class k), which gives rules that
do not depend on how a word class happens to be spread over neighbouring cells.

--intervene n: causal check of the n printed rules (needs probe.pt). For up to --instances training
tokens where the rule holds, the context tokens named by the rule are replaced by [MASK] in the
input, BERT is run again, and the token's cell at the upper layer is recomputed. Reported: how
often the token leaves the class named by the rule, against masking the same number of random
other tokens of the sentence.

Usage:
    python layer_rules.py runs/trec/<run> --lower 2 --upper 8 [--show 15]
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy import sparse
from transformers import BertTokenizerFast

from rule_list import apply_rule_list, learn_rule_list

C = 400


def context_matrix(cell, sent, n_sent, group=None, G=0):
    """Sparse (tokens x 2C [+ 2G]): column b = cell b occurs before the token, C + b = after it (same sentence);
    with group (cell -> group id or -1): 2C + g = a cell of group g before the token, 2C + G + g = after it."""
    starts = np.searchsorted(sent, np.arange(n_sent + 1))
    rows, cols = [], []
    for s in range(n_sent):
        a, b = starts[s], min(starts[s + 1], starts[s] + 80)
        m = b - a
        if m < 2:
            continue
        i, j = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        off = i != j
        rows.append(a + i[off]); cols.append(cell[a + j[off]] + C * (j[off] > i[off]))
        if group is not None:
            g = group[cell[a + j[off]]]
            rows.append((a + i[off])[g >= 0]); cols.append((2 * C + g + G * (j[off] > i[off]))[g >= 0])
    X = sparse.csr_matrix((np.ones(sum(len(r) for r in rows), np.float32), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(cell), 2 * C + 2 * G))
    X.data[:] = 1.0
    return X


def analyse(run, lower, upper, args, tok):
    t = np.load(os.path.join(run, "trajectory.npz"))
    layers = [int(l) for l in t["layers"]]
    K = int(t["num_labels"])
    lab = np.where(t["som_labels"] < 0, K, t["som_labels"]).astype(np.int64)          # unlabelled cells count as neutral
    il, iu = layers.index(lower), layers.index(upper)
    group, G = None, 0
    if args.groups:
        R = (t["som_labels"] >= 0) & (t["som_labels"] < K) & (t["som_reliability"] >= args.threshold) & (t["som_counts"].sum(1) >= 20)
        group, G = np.where(R, t["som_labels"], -1).astype(np.int64), K
    D = {}
    for name in ("train", "dev"):
        cell = t[f"{name}_bmu"][il].astype(np.int64)
        sent = t[f"{name}_sent"].astype(np.int64)
        D[name] = {"cell": cell, "target": lab[t[f"{name}_bmu"][iu].astype(np.int64)],
                   "X": context_matrix(cell, sent, len(t[f"{name}_label"]), group, G), "wp": t[f"{name}_token"].astype(np.int64)}
    tr, dv = D["train"], D["dev"]
    top = sparse.csr_matrix((np.ones(len(tr["cell"])), (tr["cell"], tr["wp"])), shape=(C, tok.vocab_size))

    def describe(c):
        row = top.getrow(c)
        return f"cell{c}[{' '.join(tok.convert_ids_to_tokens(int(row.indices[j])) for j in np.argsort(-row.data)[:4])}]"

    name_of = lambda k: "neutral" if k == K else f"class-{k}"
    pred_own, pred_ctx = lab[dv["cell"]].copy(), lab[dv["cell"]].copy()
    shown, n_rules = [], 0
    for a in np.unique(tr["cell"]):
        mt, md = tr["cell"] == a, dv["cell"] == a
        y = tr["target"][mt]
        maj = int(np.bincount(y, minlength=K + 1).argmax())
        pred_own[md] = maj; pred_ctx[md] = maj
        if mt.sum() < args.min_tokens or (y == maj).mean() > args.pure:
            continue                                               # too small, or nothing left to explain
        rules, default = learn_rule_list(tr["X"][mt], y, K + 1, args.max_rules, args.min_support)
        rules = [r for r in rules if r["precision"] >= args.min_precision]
        n_rules += len(rules)
        if md.any():
            p, fired = apply_rule_list(dv["X"][md], rules, maj)
            pred_ctx[md] = np.where(fired, p, maj)
        for r in rules:
            if r["class"] != maj or args.all_rules:
                f = r["feature"]
                if f < 2 * C:
                    side, b = divmod(f, C); what = describe(b)
                else:
                    side, b = divmod(f - 2 * C, G); what = f"a class-{b} cell"
                shown.append((r["support"], f"IF token in {describe(a)} at L{lower} AND {what} {'AFTER' if side else 'BEFORE'} it "
                                            f"THEN {name_of(r['class'])} cell at L{upper}   (precision {r['precision']:.2f}, support {r['support']}; "
                                            f"without context: {name_of(maj)} {100 * (y == maj).mean():.0f}%)",
                              {"own": int(a), "feature": int(f), "class": int(r["class"])}))
    y, stay = dv["target"], lab[dv["cell"]]
    mov = y != stay
    res = {"run": os.path.basename(run.rstrip("/")), "lower": lower, "upper": upper, "movers_pct": 100 * float(mov.mean()), "context_rules": n_rules}
    for name, p in (("stay", stay), ("own", pred_own), ("context", pred_ctx)):
        res[f"acc_{name}"] = float((p == y).mean())
        res[f"movers_{name}"] = float((p[mov] == y[mov]).mean()) if mov.any() else float("nan")
        tgt = y < K                                                 # tokens that end up in a class cell
        res[f"class_{name}"] = float((p[tgt] == y[tgt]).mean()) if tgt.any() else float("nan")
    print(f"\n=== {res['run']}  L{lower} -> L{upper} ===  movers {res['movers_pct']:.1f}% of dev tokens, context rules {n_rules}")
    print("  predictor   all tokens   movers   tokens ending in a class cell")
    for name in ("stay", "own", "context"):
        print(f"  {name:<9}   {res[f'acc_{name}']:.3f}        {res[f'movers_{name}']:.3f}    {res[f'class_{name}']:.3f}")
    if args.own:
        shown = [x for x in shown if f" {args.own} " in x[1].split("]")[0].replace("[", " ") + " "]
    shown = sorted(shown, key=lambda x: -x[0])[:args.show]
    checks = intervene(run, t, tr, lab, group, G, lower, upper, [r for _, _, r in shown[:args.intervene]], args) if args.intervene else []
    for n, (_, txt, _) in enumerate(shown):
        print("    " + txt)
        if n < len(checks) and checks[n]:
            c = checks[n]
            print(f"        {args.mode} the context: {c['n']} tokens, in class {100 * c['base']:.0f}% without masking, leave the class: "
                  f"{100 * c['rule']:.0f}% for the rule's context, {100 * c['random']:.0f}% for random tokens")
    res["checks"] = checks
    return res


def intervene(run, t, tr, lab, group, G, lower, upper, rules, args):
    """Mask the context tokens of a rule in the input and recompute the token's cell at the upper layer."""
    import re
    import torch
    from transformers import BertModel
    import extra_tasks
    import synth_tasks
    from common import TASK_KEYS, pick_device
    from mil_intervene import load_probe
    task = re.match(r"\d+_\d+_(.+)_a[0-9.]+_s\d+$", os.path.basename(run.rstrip("/"))).group(1)
    n_train = len(t["train_label"])
    if task in synth_tasks.RULES:
        text = [e["sentence"] for e in synth_tasks.build(task, n_train, len(t["dev_label"]))[0]]
    elif task in extra_tasks.NAMES:
        text = extra_tasks.load(task)[0]["sentence"][:n_train]
    else:
        from datasets import load_dataset
        text = load_dataset("nyu-mll/glue", task)["train"][TASK_KEYS[task][0]][:n_train]
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    device = pick_device()
    bert = BertModel.from_pretrained("bert-base-uncased").to(device).eval()
    probe, norm = load_probe(run, device)
    sent, pos, cell = t["train_sent"].astype(np.int64), t["train_pos"].astype(np.int64), tr["cell"]
    starts = np.searchsorted(sent, np.arange(n_train + 1))
    seq_of = {}
    rng = np.random.default_rng(0)

    def seq(s):
        if s not in seq_of:
            seq_of[s] = tok(text[s], truncation=True, max_length=128)["input_ids"]
            assert seq_of[s][pos[starts[s]]] == t["train_token"][starts[s]], "token alignment"
        return seq_of[s]

    jobs = []                                                       # (rule index, kind, token ids, position of the target token)
    for ri, r in enumerate(rules):
        f = r["feature"]
        idx = np.where((cell == r["own"]) & (np.asarray(tr["X"][:, f].todense()).ravel() > 0) & (tr["target"] == r["class"]))[0]
        for j in rng.permutation(idx)[:args.instances]:
            s = sent[j]; a, b = starts[s], starts[s + 1]
            others = np.arange(a, b)
            if f < 2 * C:
                side, c = divmod(f, C); ctx = others[cell[a:b] == c]
            else:
                side, g = divmod(f - 2 * C, G); ctx = others[group[cell[a:b]] == g]
            ctx = ctx[ctx > j] if side else ctx[ctx < j]
            free = others[(others != j) & ~np.isin(others, ctx)]
            if len(ctx) == 0 or len(free) < len(ctx):
                continue
            for kind, which in (("base", []), ("rule", ctx), ("random", rng.choice(free, len(ctx), replace=False))):
                q, pj = list(seq(s)), pos[j]
                for m in sorted(which, reverse=True):
                    if args.mode == "mask":
                        q[pos[m]] = tok.mask_token_id
                    else:
                        del q[pos[m]]; pj -= int(m < j)
                jobs.append((ri, kind, q, pj))
    out = np.zeros(len(jobs), np.int64)
    with torch.no_grad():
        for i in range(0, len(jobs), 128):
            chunk = jobs[i:i + 128]
            L = max(len(j[2]) for j in chunk)
            ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros((len(chunk), L), dtype=torch.long)
            for r_, j in enumerate(chunk):
                ids[r_, :len(j[2])] = torch.tensor(j[2]); att[r_, :len(j[2])] = 1
            hs = bert(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=True).hidden_states[upper]
            x = hs[torch.arange(len(chunk)), torch.tensor([j[3] for j in chunk])]
            _, h = probe((x - norm[upper][0].reshape(-1)) / norm[upper][1].reshape(-1))
            out[i:i + 128] = probe.som.bmu(h).cpu().numpy()
    res = []
    for ri, r in enumerate(rules):
        v = {kind: np.array([lab[out[n]] == r["class"] for n, j in enumerate(jobs) if j[0] == ri and j[1] == kind]) for kind in ("base", "rule", "random")}
        if len(v["base"]) == 0:
            res.append(None); continue
        ok = v["base"]                                              # tokens whose recomputed cell is in the class without masking
        res.append({"n": int(len(ok)), "base": float(ok.mean()), "rule": float(1 - v["rule"][ok].mean()) if ok.any() else float("nan"),
                    "random": float(1 - v["random"][ok].mean()) if ok.any() else float("nan"), **r})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--lower", type=int, default=2)
    ap.add_argument("--upper", type=int, default=8)
    ap.add_argument("--min-tokens", type=int, default=50, help="Own cells with fewer training tokens at the lower layer get no context rules")
    ap.add_argument("--pure", type=float, default=0.98, help="Own cells whose majority target exceeds this share get no context rules")
    ap.add_argument("--max-rules", type=int, default=20)
    ap.add_argument("--min-support", type=int, default=10)
    ap.add_argument("--groups", action="store_true", help="Also use cell groups as context: some class-k cell before / after the token")
    ap.add_argument("--threshold", type=float, default=0.85, help="Reliability of the class cells that form a group")
    ap.add_argument("--intervene", type=int, default=0, help="Check the first n printed rules by masking their context tokens")
    ap.add_argument("--instances", type=int, default=200)
    ap.add_argument("--mode", default="mask", choices=["mask", "delete"], help="How the context tokens are removed in the check")
    ap.add_argument("--all-rules", action="store_true", help="Also print (and check) context rules that confirm the majority target of the own cell")
    ap.add_argument("--own", default=None, help="Only print rules whose own cell has this wordpiece among its top 4 (e.g. how)")
    ap.add_argument("--min-precision", type=float, default=0.8)
    ap.add_argument("--show", type=int, default=12)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    out = [analyse(run, args.lower, args.upper, args, tok) for pat in args.runs for run in sorted(glob.glob(pat))]
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
