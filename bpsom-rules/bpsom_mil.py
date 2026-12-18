#!/usr/bin/env python3
"""
bpsom_mil.py — trains a token-level BP-SOM probe on a frozen Transformer (BERT, or GPT-2 for task "agree").

One probe and one 20 x 20 SOM are shared by all layers (inputs standardised per layer), so a cell means
the same thing at every layer.
  * Each token emits an evidence vector z_t (K classes, no bias). The sentence logit is the SUM of its
    tokens' evidence plus a global bias; the loss is on sentences only (multiple-instance learning).
    An L1 penalty on the evidence pushes uninformative tokens to zero.
  * For the SOM, a token whose evidence margin exceeds --margin counts for the class of its sentence
    (--som-label sentence, the default and the criterion of the paper) or for the class its own evidence
    points to (--som-label evidence, see the appendix). Any other token counts for an extra "neutral"
    class (index K).
  * The BP-SOM signal pulls each token towards the nearest reliable cell of its own label.
    --alpha 0 is the control: the same probe, with a SOM that is fitted and labelled but silent.

Output: <out-root>/<timestamp>_<task>_a<alpha>_s<seed>/
    results.json      settings and development results per layer
    trajectory.npz    per token and layer: cell, evidence vector, evidence label; and the labelled map
    probe.pt          probe and map weights, with the standardisation per layer
"""
import argparse
import datetime
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import BertModel, BertTokenizerFast

import extra_tasks
import gpt_tasks
import synth_tasks
from common import PRIMARY_METRIC, TASK_KEYS, TokenSOM, compute_metrics, extract, make_loader, pick_device


class MILProbe(nn.Module):
    def __init__(self, in_dim, hidden_dim, K, alpha, beta, som_kwargs):
        super().__init__()
        self.down = nn.Linear(in_dim, hidden_dim)
        self.evidence = nn.Linear(hidden_dim, K, bias=False)
        self.bias = nn.Parameter(torch.zeros(K))
        self.K, self.alpha, self.beta = K, alpha, beta
        self.som = TokenSOM(hidden_dim, num_classes=K + 1, scale=1.0, **som_kwargs)

    def token_labels(self, z, margin, sent_y=None):
        """SOM label of a token: neutral below the margin; above it the class its evidence points to, or (sent_y given) the class of its sentence."""
        top = z.topk(2, dim=1).values
        return torch.where(top[:, 0] - top[:, 1] > margin, z.argmax(1) if sent_y is None else sent_y, torch.full_like(z[:, 0], self.K, dtype=torch.long))

    def forward(self, x, margin=None, epoch=0, max_epochs=1, sent_y=None):
        h = torch.sigmoid(self.down(x))
        z = self.evidence(h)
        if self.training and margin is not None:
            err, _ = self.som.train_step(h.detach(), self.token_labels(z.detach(), margin, sent_y), epoch, max_epochs)
            if self.alpha > 0:
                som_term, alpha = self.alpha * self.beta * err / h.size(0), self.alpha
                h.register_hook(lambda g: (1.0 - alpha) * g - som_term)
        return z, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="sst2", choices=sorted(TASK_KEYS) + sorted(synth_tasks.RULES) + sorted(extra_tasks.NAMES) + sorted(gpt_tasks.NAMES))
    ap.add_argument("--layers", default="0,1,2,3,4,5,6,7,8,9,10,11,12")
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=1.0, help="Evidence margin (logits) above which a token counts as class evidence")
    ap.add_argument("--som-label", default="sentence", choices=["evidence", "sentence"],
                    help="Class a token with evidence counts for on the map: the class its own evidence points to, or the class of its sentence")
    ap.add_argument("--l1", type=float, default=0.01, help="Weight of the L1 penalty on token evidence")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-sentences", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--init-std", type=float, default=0.1)
    ap.add_argument("--grid", type=int, default=20)
    ap.add_argument("--reliability-threshold", type=float, default=0.95)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-dev", type=int, default=None)
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"))
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    layers = [int(x) for x in args.layers.split(",")]
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out_root, f"{ts}_{args.task}_a{args.alpha:g}{'_shuf' if args.shuffle_labels else ''}_s{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output: {out_dir}\nDevice: {device}", flush=True)

    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    extra = {}
    if args.task in gpt_tasks.NAMES:                                 # frozen decoder; the class is the model's own next-token choice
        gtok = gpt_tasks.tokenizer()
        train, dev = gpt_tasks.build(args.max_train or 8000, args.max_dev or 2000, tok=gtok)
        gpt = gpt_tasks.load_model(device)
        Xtr, tr, etr_ = gpt_tasks.extract(gpt, gtok, train, device, layers)
        Xdev, dv, edv_ = gpt_tasks.extract(gpt, gtok, dev, device, layers)
        del gpt
        extra = {**{f"train_{k}": v for k, v in etr_.items()}, **{f"dev_{k}": v for k, v in edv_.items()}}
        K = 2
    elif args.task in synth_tasks.RULES:
        train, dev = synth_tasks.build(args.task, args.max_train or 8000, args.max_dev or 2000)
        K, keys = 2, ("sentence", None)
    elif args.task in extra_tasks.NAMES:
        train, dev, names, key = extra_tasks.load(args.task)
        if args.max_train:
            train = train.select(range(min(args.max_train, len(train))))
        K, keys = len(names), (key, None)
    else:
        ds = load_dataset("nyu-mll/glue", args.task)
        train, dev = ds["train"], ds["validation_matched" if args.task == "mnli" else "validation"]
        if args.max_train:
            train = train.shuffle(seed=0).select(range(min(args.max_train, len(train))))
        if args.max_dev:
            dev = dev.select(range(min(args.max_dev, len(dev))))
        K, keys = len(ds["train"].features["label"].names), TASK_KEYS[args.task]
    if args.task not in gpt_tasks.NAMES:
        bert = BertModel.from_pretrained("bert-base-uncased").to(device)
        Xtr, tr = extract(bert, make_loader(train, tokenizer, keys, 128, False), device, layers, tokenizer.cls_token_id, tokenizer.sep_token_id)
        Xdev, dv = extract(bert, make_loader(dev, tokenizer, keys, 128, False), device, layers, tokenizer.cls_token_id, tokenizer.sep_token_id)
        del bert
    if args.shuffle_labels:
        tr["label"] = tr["label"][np.random.default_rng(10_000 + args.seed).permutation(len(tr["label"]))]
    S = len(tr["label"])
    starts = np.searchsorted(tr["sent"], np.arange(S + 1))            # tokens of a sentence are contiguous
    print(f"Extracted {len(tr['token'])} train tokens / {len(dv['token'])} dev tokens", flush=True)

    som_kwargs = dict(grid=args.grid, reliability_threshold=args.reliability_threshold)
    probe = MILProbe(Xtr[layers[0]].shape[1], args.hidden_dim, K, args.alpha, args.beta, som_kwargs).to(device)
    nn.init.normal_(probe.down.weight, std=args.init_std); nn.init.zeros_(probe.down.bias)
    opt = torch.optim.Adam(probe.parameters(), lr=args.lr)
    norm = {}
    for l in layers:
        x = Xtr[l].astype(np.float32)
        norm[l] = (torch.from_numpy(x.mean(0)).to(device), torch.from_numpy(x.std(0) + 1e-6).to(device))
    prep = lambda x_np, l: (torch.from_numpy(x_np.astype(np.float32)).to(device) - norm[l][0]) / norm[l][1]
    ylab = torch.from_numpy(tr["label"]).long().to(device)

    @torch.no_grad()
    def run(X, l):
        probe.eval()
        zs, bmus, hs = [], [], []
        for i in range(0, len(X), 8192):
            z, h = probe(prep(X[i:i + 8192], l))
            zs.append(z.cpu().numpy()); bmus.append(probe.som.bmu(h).cpu().numpy()); hs.append(h.cpu().numpy().astype(np.float16))
        return np.concatenate(zs), np.concatenate(bmus).astype(np.int64), np.concatenate(hs)

    def tok_labels(z):
        srt = np.sort(z, 1)
        return np.where(srt[:, -1] - srt[:, -2] > args.margin, z.argmax(1), K)

    def sent_pred(z, sent, n):
        agg = np.zeros((n, K)); np.add.at(agg, sent, z)
        return (agg + probe.bias.detach().cpu().numpy()).argmax(1)

    for epoch in range(args.epochs):
        chunks = []
        for l in layers:
            perm = rng.permutation(S)
            chunks += [(l, perm[i:i + args.batch_sentences]) for i in range(0, S, args.batch_sentences)]
        tot = 0.0
        for j in rng.permutation(len(chunks)):
            l, sents = chunks[j]
            sents = np.sort(sents)
            idx = np.concatenate([np.arange(starts[s], starts[s + 1]) for s in sents])
            seg = torch.from_numpy(np.repeat(np.arange(len(sents)), starts[sents + 1] - starts[sents])).to(device)
            probe.train(); opt.zero_grad()
            sy = ylab[torch.from_numpy(sents).to(device)][seg] if args.som_label == "sentence" else None
            z, _ = probe(prep(Xtr[l][idx], l), args.margin, epoch, args.epochs, sy)
            logits = torch.zeros(len(sents), K, device=device).index_add_(0, seg, z) + probe.bias
            loss = nn.functional.cross_entropy(logits, ylab[torch.from_numpy(sents).to(device)]) \
                + args.l1 * (z - z.mean(1, keepdim=True)).abs().mean()
            loss.backward(); opt.step(); tot += loss.item()
        outs = {l: run(Xtr[l], l) for l in layers}
        cnt = np.zeros((args.grid ** 2, K + 1), dtype=np.int64)
        for l in layers:
            tl_ = tok_labels(outs[l][0])
            np.add.at(cnt, (outs[l][1], np.where(tl_ < K, tr["label"][tr["sent"]], K) if args.som_label == "sentence" else tl_), 1)
        probe.som.counts.copy_(torch.from_numpy(cnt).to(device)); probe.som.finalize_labels()
        ev = np.mean([(tok_labels(outs[l][0]) < K).mean() for l in layers])
        print(f"  epoch {epoch + 1}/{args.epochs}: loss {tot / len(chunks):.4f}  evidence tokens {100 * ev:.1f}%  "
              f"cells labelled {int((probe.som.labels >= 0).sum())}", flush=True)

    lab, rel = probe.som.labels.cpu().numpy(), probe.som.reliability.cpu().numpy()
    metric = PRIMARY_METRIC.get(args.task, "accuracy")
    per_layer, T = [], {k: [] for k in ("train_bmu", "dev_bmu", "train_ev", "dev_ev", "train_z", "dev_z", "train_margin", "dev_margin")}
    for l in layers:
        ztr, btr, htr = outs[l]
        zdv, bdv, _ = run(Xdev[l], l)
        etr, edv = tok_labels(ztr), tok_labels(zdv)
        ydv = dv["label"][dv["sent"]]
        h32 = htr.astype(np.float32)
        row = {"layer": l,
               "dev_sent_metric": compute_metrics(sent_pred(zdv, dv["sent"], len(dv["label"])), dv["label"], args.task)[metric],
               "train_sent_acc": float((sent_pred(ztr, tr["sent"], S) == tr["label"]).mean()),
               "dev_evidence_tokens_pct": 100 * float((edv < K).mean()),
               "dev_evidence_agrees_with_gold_pct": 100 * float((edv[edv < K] == ydv[edv < K]).mean()) if (edv < K).any() else float("nan"),
               "cells_used": int(len(np.unique(btr))), "units_binary_frac": float(((h32 < 0.1) | (h32 > 0.9)).mean())}
        for th in (0.95, 0.85):
            R = (lab >= 0) & (lab < K) & (rel >= th) & (cnt.sum(1) >= 20)
            sel = R[bdv]
            votes = np.zeros((len(dv["label"]), K)); np.add.at(votes, (dv["sent"][sel], lab[bdv[sel]]), 1.0)
            dec = votes.max(1) > np.sort(votes, 1)[:, -2]
            row[f"class_cells@{th}"] = int(R.sum())
            row[f"neutral_cells@{th}"] = int(((lab == K) & (rel >= th) & (cnt.sum(1) >= 20)).sum())
            row[f"dev_tokens_in_class_cells_pct@{th}"] = 100 * float(sel.mean())
            row[f"dev_class_cell_is_gold_pct@{th}"] = 100 * float((lab[bdv[sel]] == ydv[sel]).mean()) if sel.any() else float("nan")
            row[f"dev_sent_cov_pct@{th}"] = 100 * float(dec.mean())
            row[f"dev_cell_vote_acc@{th}"] = float((votes.argmax(1)[dec] == dv["label"][dec]).mean()) if dec.any() else float("nan")
        per_layer.append(row)
        srt_tr, srt_dv = np.sort(ztr, 1), np.sort(zdv, 1)
        for k, v in (("train_bmu", btr.astype(np.int16)), ("dev_bmu", bdv.astype(np.int16)), ("train_ev", etr.astype(np.int8)), ("dev_ev", edv.astype(np.int8)),
                     ("train_z", ztr.astype(np.float16)), ("dev_z", zdv.astype(np.float16)),
                     ("train_margin", ((srt_tr[:, -1] - srt_tr[:, -2]) * np.where(ztr.argmax(1) == K - 1, 1, -1)).astype(np.float16)),
                     ("dev_margin", ((srt_dv[:, -1] - srt_dv[:, -2]) * np.where(zdv.argmax(1) == K - 1, 1, -1)).astype(np.float16))):
            T[k].append(v)
        print(f"L{l:02d}  dev sent {row['dev_sent_metric']:.3f}  evidence tokens {row['dev_evidence_tokens_pct']:.1f}% "
              f"(agree with gold {row['dev_evidence_agrees_with_gold_pct']:.1f}%)  class/neutral cells@0.85 {row['class_cells@0.85']}/{row['neutral_cells@0.85']}  "
              f"tokens in class cells {row['dev_tokens_in_class_cells_pct@0.85']:.1f}% (gold {row['dev_class_cell_is_gold_pct@0.85']:.1f}%)  "
              f"sent cov {row['dev_sent_cov_pct@0.85']:.0f}%  cell vote {row['dev_cell_vote_acc@0.85']:.3f}  binary {row['units_binary_frac']:.2f}", flush=True)

    np.savez_compressed(os.path.join(out_dir, "trajectory.npz"), layers=np.array(layers), num_labels=np.array(K),
                        som_labels=lab, som_reliability=rel, som_counts=cnt,
                        train_token=tr["token"], dev_token=dv["token"], train_sent=tr["sent"], dev_sent=dv["sent"],
                        train_pos=tr["pos"], dev_pos=dv["pos"], train_label=tr["label"], dev_label=dv["label"],
                        **{k: np.stack(v) for k, v in T.items()}, **extra)
    torch.save({"state": {k: v.cpu() for k, v in probe.state_dict().items()},
                "norm": {l: (m.cpu(), sd.cpu()) for l, (m, sd) in norm.items()},
                "in_dim": Xtr[layers[0]].shape[1], "hidden_dim": args.hidden_dim, "K": K, "grid": args.grid,
                "reliability_threshold": args.reliability_threshold, "margin": args.margin}, os.path.join(out_dir, "probe.pt"))
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"task": args.task, "metric": metric, "args": vars(args), "layers": per_layer}, f, indent=2, default=str)
    print(f"Done: {out_dir}")


if __name__ == "__main__":
    main()
