#!/usr/bin/env python3
"""
synth_tasks.py — sentence classification tasks whose rules are known.

Carrier sentences are SST-2 training phrases (their sentiment label is ignored). Into each
one, independently and at a random word position, a word from set A (fruit) and/or a word
from set B (weekday) is inserted. The label is a known function of (has A, has B):

    synth-lex : label = has A                      one token decides; B is a distractor
    synth-and : label = has A and has B            two tokens must co-occur
    synth-xor : label = has A xor has B            no single token is predictive
    synth-not : label = has A and not has B        a second token cancels the first
    synth-order: label = A word precedes B word    both always present; only order decides

Insertion probabilities are chosen so that the classes are balanced.
"""
import numpy as np
from datasets import load_dataset

A_WORDS = ["apple", "banana", "cherry", "lemon"]
B_WORDS = ["monday", "tuesday", "friday", "sunday"]
RULES = {"synth-lex": (0.5, 0.5, lambda a, b, first: a),
         "synth-and": (0.5 ** 0.5, 0.5 ** 0.5, lambda a, b, first: a & b),
         "synth-xor": (0.5, 0.5, lambda a, b, first: a ^ b),
         # negation: an A word without a B word
         "synth-not": (0.5 ** 0.5, 1 - 0.5 ** 0.5, lambda a, b, first: a & (not b)),
         # order: both words are always present; only their order decides
         "synth-order": (1.0, 1.0, lambda a, b, first: first)}


def build(task, n_train=8000, n_dev=2000, seed=0):
    """Returns (train, dev) as lists of {"sentence", "label", "has_a", "has_b"}; the data depend on `seed` only."""
    pa, pb, rule = RULES[task]
    src = load_dataset("nyu-mll/glue", "sst2")["train"].shuffle(seed=0)
    banned = set(A_WORDS) | set(B_WORDS)
    rng = np.random.default_rng(seed)
    out = []
    for ex in src:
        words = ex["sentence"].split()
        if len(words) < 3 or banned & set(words):
            continue
        a, b = bool(rng.random() < pa), bool(rng.random() < pb)
        ins = ([str(rng.choice(A_WORDS))] if a else []) + ([str(rng.choice(B_WORDS))] if b else [])
        for w in ins:
            words.insert(int(rng.integers(0, len(words) + 1)), w)
        ia = min((i for i, w in enumerate(words) if w in A_WORDS), default=-1)
        ib = min((i for i, w in enumerate(words) if w in B_WORDS), default=-1)
        first = a and b and ia < ib                                   # the A word comes before the B word
        out.append({"sentence": " ".join(words), "label": int(rule(a, b, first)), "has_a": int(a), "has_b": int(b)})
        if len(out) == n_train + n_dev:
            break
    return out[:n_train], out[n_train:]


if __name__ == "__main__":
    for t in RULES:
        tr, dv = build(t)
        print(t, len(tr), len(dv), "positive share", np.mean([e["label"] for e in tr]).round(3), "|", tr[0]["sentence"], "->", tr[0]["label"])
