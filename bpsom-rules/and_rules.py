#!/usr/bin/env python3
"""
and_rules.py — induce single, conjunctive, ordered and negated rules over SOM cells, post hoc.

A sentence at one layer is the sequence of SOM cells its tokens occupy (with --evidence-only,
for bpsom_mil.py runs: only tokens marked as evidence). Rule conditions:

    single    cell a is active
    and       cell a AND cell b are active                        (any order)
    before    a token in cell a comes BEFORE a token in cell b
    adjacent  a token in cell a is immediately followed by one in cell b
    not       cell a is active AND cell b is NOT                  (b restricted to cells that are
                                                                   active in >= --not-min-share of sentences)

Each feature set below is given to the same greedy covering learner (rule_list.learn_rule_list).
The same conditions over wordpieces form the lexical baseline.
Reported on dev: decision-list accuracy, share of sentences decided by a rule, accuracy on those.

Usage:
    python and_rules.py runs/trec/<run> [--layers 5,10] [--evidence-only] [--show 8]
"""
import argparse
import glob
import os

import numpy as np
from scipy import sparse
from transformers import BertTokenizerFast

from rule_list import apply_rule_list, learn_rule_list

FAMILIES = ("and", "before", "adjacent", "not")
SETS = [("single", ()), ("+ and", ("and",)), ("+ before, adjacent", ("before", "adjacent")),
        ("+ not", ("not",)), ("all", FAMILIES)]


def sequences(sent, feat, n_sent):
    """Feature sequence of every sentence (tokens are stored in sentence order)."""
    starts = np.searchsorted(sent, np.arange(n_sent + 1))
    return [feat[starts[s]:starts[s + 1]] for s in range(n_sent)]


def family_keys(seqs, n, frequent):
    """Per family: (sentence index, key) arrays; a key encodes (a, b) as a * n + b."""
    rows = {f: [] for f in FAMILIES}
    keys = {f: [] for f in FAMILIES}
    for s, q in enumerate(seqs):
        q = np.asarray(q[:80], dtype=np.int64)
        if len(q) == 0:
            continue
        u = np.unique(q)
        if len(u) > 1:
            a, b = np.triu_indices(len(u), 1)
            keys["and"].append(u[a] * n + u[b])
        if len(q) > 1:
            i, j = np.triu_indices(len(q), 1)
            k = np.unique(q[i] * n + q[j])
            keys["before"].append(k[k // n != k % n])
            k = np.unique(q[:-1] * n + q[1:])
            keys["adjacent"].append(k[k // n != k % n])
        absent = np.setdiff1d(frequent, u, assume_unique=True)
        if len(absent):
            keys["not"].append((u[:, None] * n + absent[None, :]).ravel())
        for f in FAMILIES:
            if len(keys[f]) > len(rows[f]):
                rows[f].append(np.full(len(keys[f][-1]), s))
    cat = lambda v: np.concatenate(v) if v else np.zeros(0, np.int64)
    return {f: (cat(rows[f]), cat(keys[f])) for f in FAMILIES}


def to_matrix(rows, cols, n_rows, n_cols):
    m = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_rows, n_cols))
    m.data[:] = 1.0
    return m


def build(seq_tr, seq_dv, n, min_support, not_min_share):
    """Single-feature matrices plus one (train, dev, keys) triple per family, keeping conditions seen >= min_support times."""
    S, D = len(seq_tr), len(seq_dv)
    one = lambda seqs: to_matrix(np.repeat(np.arange(len(seqs)), [len(q) for q in seqs]),
                                 np.concatenate(seqs).astype(np.int64) if len(seqs) else np.zeros(0, np.int64), len(seqs), n)
    Ftr, Fdv = one(seq_tr), one(seq_dv)
    share = np.asarray(Ftr.mean(0)).ravel()
    frequent = np.where(share >= not_min_share)[0]
    ktr, kdv = family_keys(seq_tr, n, frequent), family_keys(seq_dv, n, frequent)
    fam = {}
    for f in FAMILIES:
        (rt, kt), (rd, kd) = ktr[f], kdv[f]
        uniq, inv, cnt = np.unique(kt, return_inverse=True, return_counts=True)
        keep = cnt >= min_support
        col = np.cumsum(keep) - 1
        m = keep[inv]
        Mtr = to_matrix(rt[m], col[inv[m]], S, int(keep.sum()))
        if len(uniq):
            pos = np.minimum(np.searchsorted(uniq, kd), len(uniq) - 1)
            ok = (uniq[pos] == kd) & keep[pos]
            Mdv = to_matrix(rd[ok], col[pos[ok]], D, int(keep.sum()))
        else:
            Mdv = to_matrix(np.zeros(0, int), np.zeros(0, int), D, 0)
        fam[f] = (Mtr, Mdv, uniq[keep])
    return Ftr, Fdv, fam


TEMPLATE = {"and": "{a} AND {b}", "before": "{a} BEFORE {b}", "adjacent": "{a} THEN-NEXT {b}", "not": "{a} AND NOT {b}"}


def evaluate(label, Ftr, Fdv, fam, families, ytr, ydv, K, args, n, describe=None):
    Xtr = sparse.hstack([Ftr] + [fam[f][0] for f in families]).tocsr()
    Xdv = sparse.hstack([Fdv] + [fam[f][1] for f in families]).tocsr()
    bounds = np.cumsum([n] + [fam[f][0].shape[1] for f in families])
    cost = np.zeros(Xtr.shape[1], dtype=np.float32)
    cost[n:] = args.simplicity                                   # every two-part condition pays this much precision
    rules, default = learn_rule_list(Xtr, ytr, K, args.max_rules, args.min_support, cost=cost if args.simplicity > 0 else None)
    pred, fired = apply_rule_list(Xdv, rules, default)
    kinds = {}
    for r in rules:
        j = int(np.searchsorted(bounds, r["feature"], side="right"))
        r["kind"] = "single" if j == 0 else families[j - 1]
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    acc_cov = float((pred[fired] == ydv[fired]).mean()) if fired.any() else float("nan")
    print(f"    {label:<20} rules {len(rules):3d}  dev acc {float((pred == ydv).mean()):.3f}  decided {100 * fired.mean():5.1f}%  "
          f"acc on decided {acc_cov:.3f}   [{', '.join(f'{k} {v}' for k, v in kinds.items())}]")
    if describe and args.show and label == args.show_set:
        for r in rules[:args.show]:
            f = r["feature"]
            if r["kind"] == "single":
                txt = describe(f)
            else:
                j = families.index(r["kind"])
                a, b = divmod(int(fam[r["kind"]][2][f - bounds[j]]), n)
                txt = TEMPLATE[r["kind"]].format(a=describe(a), b=describe(b))
            print(f"        IF {txt} THEN {r['class']}   (train precision {r['precision']:.2f}, support {r['support']})")
    return float((pred == ydv).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--layers", default="5,10")
    ap.add_argument("--evidence-only", action="store_true")
    ap.add_argument("--max-rules", type=int, default=300)
    ap.add_argument("--min-support", type=int, default=5)
    ap.add_argument("--not-min-share", type=float, default=0.05)
    ap.add_argument("--simplicity", type=float, default=0.0,
                    help="Prefer a single condition unless a two-part one is more precise by more than this (0 = off)")
    ap.add_argument("--show", type=int, default=0, help="Print the first n rules of the --show-set cell rule list")
    ap.add_argument("--show-set", default="all")
    ap.add_argument("--no-lexical", action="store_true")
    args = ap.parse_args()
    tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
    V = tok.vocab_size
    for pat in args.runs:
        for run in sorted(glob.glob(pat)):
            t = np.load(os.path.join(run, "trajectory.npz"))
            layers = [int(l) for l in t["layers"]]
            ytr, ydv = t["train_label"], t["dev_label"]
            K = int(max(ytr.max(), ydv.max())) + 1
            wp_tr = t["train_token"].astype(np.int64)
            print(f"\n=== {os.path.basename(run)} ===  dev majority {max(np.bincount(ydv)) / len(ydv):.3f}")
            if not args.no_lexical:
                Ftr, Fdv, fam = build(sequences(t["train_sent"], wp_tr, len(ytr)),
                                      sequences(t["dev_sent"], t["dev_token"].astype(np.int64), len(ydv)), V, args.min_support, args.not_min_share)
                print("  wordpieces (same at every layer)")
                for label, families in SETS:
                    evaluate(label, Ftr, Fdv, fam, families, ytr, ydv, K, args, V)
            for l in (int(x) for x in args.layers.split(",")):
                i = layers.index(l)
                btr, bdv = t["train_bmu"][i].astype(np.int64), t["dev_bmu"][i].astype(np.int64)
                mtr, mdv = np.ones(len(btr), bool), np.ones(len(bdv), bool)
                if args.evidence_only and "train_ev" in t.files:
                    mtr, mdv = t["train_ev"][i] < K, t["dev_ev"][i] < K
                Ftr, Fdv, fam = build(sequences(t["train_sent"][mtr], btr[mtr], len(ytr)),
                                      sequences(t["dev_sent"][mdv], bdv[mdv], len(ydv)), 400, args.min_support, args.not_min_share)
                top = sparse.csr_matrix((np.ones(int(mtr.sum())), (btr[mtr], wp_tr[mtr])), shape=(400, V))

                def describe(c):
                    row = top.getrow(c)
                    return f"cell{c}[{' '.join(tok.convert_ids_to_tokens(int(row.indices[j])) for j in np.argsort(-row.data)[:4])}]"
                print(f"  layer {l}: cells{' of evidence tokens' if args.evidence_only else ''} ({Ftr.getnnz(1).mean():.1f} active cells per sentence)")
                for label, families in SETS:
                    evaluate(label, Ftr, Fdv, fam, families, ytr, ydv, K, args, 400, describe)


if __name__ == "__main__":
    main()
