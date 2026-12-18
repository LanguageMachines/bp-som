"""
common.py — the parts shared by the other scripts.

TokenSOM      the self-organising map: best-matching cell, map update, cell labels and reliability, and
              the BP-SOM error (towards the nearest reliable cell of a token's own label)
extract       token states of a frozen BERT at the requested layers
make_loader, compute_metrics, pick_device    data loading, evaluation and choice of device
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from torch.utils.data import DataLoader

TASK_KEYS = {
    "cola": ("sentence", None), "sst2": ("sentence", None),
    "mrpc": ("sentence1", "sentence2"), "qqp": ("question1", "question2"),
    "mnli": ("premise", "hypothesis"), "qnli": ("question", "sentence"),
    "rte": ("sentence1", "sentence2"), "wnli": ("sentence1", "sentence2"),
}
PRIMARY_METRIC = {"cola": "mcc", "mrpc": "f1", "qqp": "f1"}


def pick_device(name=None):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))


class TokenSOM(nn.Module):
    """G x G self-organising map over token-level hidden activations."""

    def __init__(self, dim, grid, num_classes, lr_max=0.20, lr_min=0.05,
                 ctx_max=2, ctx_min=0, reliability_threshold=0.95, scale=0.01):
        super().__init__()
        self.dim, self.grid, self.num_classes = dim, grid, num_classes
        self.lr_max, self.lr_min, self.ctx_max, self.ctx_min = lr_max, lr_min, ctx_max, ctx_min
        self.reliability_threshold, self.scale = reliability_threshold, scale
        C = grid * grid
        self.register_buffer("vectors", torch.rand(C, dim) * 0.5 + 0.5)
        self.register_buffer("counts", torch.zeros(C, num_classes, dtype=torch.long))
        self.register_buffer("labels", torch.full((C,), -1, dtype=torch.long))   # -1 = empty cell
        self.register_buffer("reliability", torch.zeros(C))
        xy = torch.stack(torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij"), -1).view(C, 2)
        cheb = (xy[:, None, :] - xy[None, :, :]).abs().max(-1).values                # (C, C)
        self.register_buffer("cheb", cheb.float())

    @torch.no_grad()
    def init_from_data(self, h):
        """Initialise prototypes from randomly drawn activations (avoids dead cells)."""
        idx = torch.randint(0, h.size(0), (self.vectors.size(0),), device=h.device)
        self.vectors.copy_(h[idx].to(self.vectors.dtype))
        self.initialised = True

    def schedule(self, epoch, max_epochs):
        progress = max(0.0, min(1.0, (max_epochs - epoch) / max_epochs)) if max_epochs > 0 else 0.0
        ctx = self.ctx_min + int((progress ** 4) * (self.ctx_max - self.ctx_min))
        lr = self.lr_min + progress * (self.lr_max - self.lr_min)
        return lr, ctx

    def distances(self, h):
        d = (h ** 2).sum(1, keepdim=True) + (self.vectors ** 2).sum(1)[None, :] - 2.0 * h @ self.vectors.t()
        return d.clamp_min(0.0)

    @torch.no_grad()
    def bmu(self, h):
        return self.distances(h).argmin(1)

    @torch.no_grad()
    def train_step(self, h, labels, epoch, max_epochs):
        """h: (N, D) detached activations; labels: (N,). Returns (errors (N, D), n_valid)."""
        if not getattr(self, "initialised", False) and h.size(0) >= 8:
            self.init_from_data(h)
        lr, ctx = self.schedule(epoch, max_epochs)
        d = self.distances(h)
        bmu = d.argmin(1)

        # Partial winner: nearest cell carrying the token's class label.
        mismatch = self.labels[None, :] != labels[:, None]
        cd = d.masked_fill(mismatch, float("inf"))
        cd_min, cbmu = cd.min(1)
        has_class = torch.isfinite(cd_min)
        rel = self.reliability[cbmu]
        valid = has_class & (rel >= self.reliability_threshold)
        err = self.scale * rel[:, None] * (self.vectors[cbmu] - h) * valid[:, None].float()
        err = torch.nan_to_num(err, nan=0.0, posinf=0.0, neginf=0.0)

        # Kohonen update, batch form: each cell moves toward the mean of the
        # activations in its neighbourhood, weighted by lr / 2^chebyshev.
        dist = self.cheb[bmu]                                    # (N, C)
        powers = (lr / (2.0 ** dist)) * (dist <= ctx).float()
        n = h.size(0)
        num = powers.t() @ h / n
        den = powers.sum(0)[:, None] / n
        self.vectors += num - self.vectors * den
        return err, int(valid.sum().item())

    @torch.no_grad()
    def reset_counts(self):
        self.counts.zero_()

    @torch.no_grad()
    def add_counts(self, h, labels):
        idx = self.bmu(h) * self.num_classes + labels
        add = torch.bincount(idx.cpu(), minlength=self.counts.numel()).view_as(self.counts)
        self.counts += add.to(self.counts.device)

    @torch.no_grad()
    def finalize_labels(self):
        total = self.counts.sum(1)
        mx, arg = self.counts.max(1)
        self.labels.copy_(torch.where(total > 0, arg, torch.full_like(arg, -1)))
        self.reliability.copy_(torch.where(total > 0, mx.float() / total.clamp_min(1).float(),
                                           torch.zeros_like(self.reliability)))


def compute_metrics(preds, labels, task):
    m = {"accuracy": float(accuracy_score(labels, preds))}
    if task == "cola":
        m["mcc"] = float(matthews_corrcoef(labels, preds))
    elif task in ("mrpc", "qqp"):
        m["f1"] = float(f1_score(labels, preds))
    return m


def make_loader(split, tokenizer, keys, batch_size, shuffle, max_len=128):
    k1, k2 = keys

    def collate(batch):
        a = [ex[k1] for ex in batch]
        b = [ex[k2] for ex in batch] if k2 else None
        enc = tokenizer(a, b, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor([ex["label"] for ex in batch])
        return dict(enc)

    return DataLoader(split, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def extract(model, loader, device, layers, cls_id, sep_id):
    """Returns per-layer float16 token vectors plus token bookkeeping, in dataset order."""
    model.eval()
    feats = {l: [] for l in layers}
    sent, pos, tok, labels = [], [], [], []
    offset = 0
    for batch in loader:
        batch = to_device(batch, device)
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    token_type_ids=batch["token_type_ids"], output_hidden_states=True)
        mask = batch["attention_mask"].bool() & (batch["input_ids"] != cls_id) & (batch["input_ids"] != sep_id)
        b_idx, p_idx = mask.nonzero(as_tuple=True)
        sent.append((b_idx + offset).cpu().numpy().astype(np.int32))
        pos.append(p_idx.cpu().numpy().astype(np.int16))
        tok.append(batch["input_ids"][mask].cpu().numpy().astype(np.int32))
        labels.append(batch["labels"].cpu().numpy())
        for l in layers:
            feats[l].append(out.hidden_states[l][mask].cpu().numpy().astype(np.float16))
        offset += batch["input_ids"].size(0)
    return ({l: np.concatenate(v) for l, v in feats.items()},
            {"sent": np.concatenate(sent), "pos": np.concatenate(pos), "token": np.concatenate(tok),
             "label": np.concatenate(labels)})
