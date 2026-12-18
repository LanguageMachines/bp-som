#!/usr/bin/env python3
"""extra_tasks.py — tasks outside GLUE for the evidence probe. Each returns (train, dev, label names, text key).

trec   TREC question classification, 6 coarse classes. The official test set (500) is left untouched;
       dev is a fixed 10% hold-out of the training set.
"""
from datasets import load_dataset

NAMES = {"trec"}


def load(task):
    if task == "trec":
        d = load_dataset("CogComp/trec", revision="refs/convert/parquet")["train"]
        names = d.features["coarse_label"].names
        d = d.rename_columns({"text": "sentence", "coarse_label": "label"}).remove_columns(["fine_label"])
        parts = d.train_test_split(test_size=0.1, seed=0)
        return parts["train"], parts["test"], names, "sentence"
    raise ValueError(task)
