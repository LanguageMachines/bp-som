"""
rule_list.py — greedy covering learner for ordered rule lists ("if feature f is present, predict class k").
Used by and_rules.py and layer_rules.py. F is a sparse item x feature matrix.
"""
import numpy as np


def learn_rule_list(F, y, n_classes, max_rules=50, min_support=5, allowed=None, cost=None):
    """Greedy covering: repeatedly take the feature=>class rule with the best Laplace
    precision on the still-uncovered sentences, then remove the sentences it covers."""
    n = F.shape[0]
    Y = np.eye(n_classes, dtype=np.float32)[y]
    uncovered = np.ones(n, dtype=bool)
    rules = []
    for _ in range(max_rules):
        if uncovered.sum() < min_support:
            break
        counts = np.asarray(F[uncovered].T @ Y[uncovered])            # (n_feat, n_classes)
        support = counts.sum(1)
        prec = (counts + 1.0) / (support[:, None] + n_classes)
        prec[support < min_support] = 0.0
        if allowed is not None:
            prec[~allowed] = 0.0
        # cost (per feature): a feature is only chosen over a cheaper one if its precision is better by more than the cost difference
        f, k = np.unravel_index((prec if cost is None else prec - cost[:, None] * (prec > 0)).argmax(), prec.shape)
        base = Y[uncovered].mean(0).max()
        if prec[f, k] <= base:        # no rule better than the default on what is left
            break
        rules.append({"feature": int(f), "class": int(k), "precision": float(counts[f, k] / support[f]),
                      "support": int(support[f])})
        covered = np.asarray(F[:, f].todense()).ravel() > 0
        uncovered &= ~covered
    default = int(Y[uncovered].sum(0).argmax()) if uncovered.any() else int(Y.sum(0).argmax())
    return rules, default


def apply_rule_list(F, rules, default):
    pred = np.full(F.shape[0], default)
    decided = np.zeros(F.shape[0], dtype=bool)
    fired = np.zeros(F.shape[0], dtype=bool)
    for r in rules:
        hit = (np.asarray(F[:, r["feature"]].todense()).ravel() > 0) & ~decided
        pred[hit] = r["class"]
        decided |= hit
        fired |= hit
    return pred, fired
