#!/usr/bin/env python3
"""
make_figures.py — figures of the paper. Run from this directory, after train.sh and analyse.sh:

    python make_figures.py

Writes figures/{map_trec,maps_compare,how_layers,neg_layers,paths,layers,gpt_layers}.pdf.
The frozen models are run on the CPU for the two example sentences.
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
from transformers import BertModel, BertTokenizerFast

import extra_tasks
from mil_intervene import load_probe

OUT = "figures"
# categorical palette (validated: fixed order, colour-blind separation), neutral greys, text inks
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
NEUTRAL, EMPTY, INK, INK2 = "#e4e4e4", "#ffffff", "#1a1a1a", "#666666"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
TREC_RUN = glob.glob("runs/trec/*_trec_a0.25_s1")[0]
SST_RUN = glob.glob("runs/sst2/*_sst2_a0.25_s1")[0]
tok = BertTokenizerFast.from_pretrained("bert-base-uncased")


def class_labels(t, threshold=0.85):
    K = int(t["num_labels"])
    lab, rel, cnt = t["som_labels"], t["som_reliability"], t["som_counts"].sum(1)
    return np.where((lab >= 0) & (lab < K) & (rel >= threshold) & (cnt >= 20), lab, K), cnt, K


def fig_map():
    """The 20 x 20 map of one TREC run: class cells in the colour of their class, numbered; their most frequent wordpieces listed."""
    t = np.load(os.path.join(TREC_RUN, "trajectory.npz"))
    names = extra_tasks.load("trec")[2]
    labR, cnt, K = class_labels(t)
    G = int(round(len(labR) ** 0.5))
    tl = [int(l) for l in t["layers"]]
    wp = t["train_token"].astype(np.int64)
    bmu = np.concatenate([t["train_bmu"][tl.index(l)].astype(np.int64) for l in (5, 8, 10, 12)])
    wps = np.tile(wp, 4)
    order = [c for k in range(K) for c in np.where(labR == k)[0]]
    number = {c: i + 1 for i, c in enumerate(order)}
    fig = plt.figure(figsize=(5.5, 3.0))
    ax = fig.add_axes([0.0, 0.02, 0.52, 0.96]); ax.set_aspect("equal"); ax.axis("off")
    for c in range(G * G):
        r, q = divmod(c, G)
        col = PAL[labR[c]] if labR[c] < K else (NEUTRAL if cnt[c] > 0 else EMPTY)
        ax.add_patch(Rectangle((q + 0.06, G - 1 - r + 0.06), 0.88, 0.88, facecolor=col, edgecolor="#cfcfcf" if col == EMPTY else "none", linewidth=0.3))
        if c in number:
            ax.text(q + 0.5, G - 1 - r + 0.47, str(number[c]), ha="center", va="center", fontsize=5.5, color=INK, fontweight="bold")
    ax.set_xlim(0, G); ax.set_ylim(0, G)
    tx = fig.add_axes([0.54, 0.02, 0.46, 0.96]); tx.axis("off"); tx.set_xlim(0, 1); tx.set_ylim(0, 1)
    lines = len(order) + K + 1
    y, dy = 0.985, 0.97 / lines
    for k in range(K):
        cells = [c for c in order if labR[c] == k]
        if not cells:
            continue
        tx.add_patch(Rectangle((0.0, y - dy * 0.78), 0.035, dy * 0.7, facecolor=PAL[k], edgecolor="none"))
        tx.text(0.05, y - dy * 0.45, names[k], fontsize=6.5, fontweight="bold", color=INK, va="center")
        y -= dy
        for c in cells:
            bc = np.bincount(wps[bmu == c], minlength=tok.vocab_size)
            top = [i for i in np.argsort(-bc)[:4] if bc[i] > 0]
            words = ", ".join(tok.convert_ids_to_tokens(top))
            tx.text(0.05, y - dy * 0.45, f"{number[c]}", fontsize=6, color=INK, va="center", ha="right")
            tx.text(0.075, y - dy * 0.45, words, fontsize=6, color=INK, va="center", style="italic")
            y -= dy
    tx.add_patch(Rectangle((0.0, y - dy * 0.78), 0.035, dy * 0.7, facecolor=NEUTRAL, edgecolor="none"))
    tx.text(0.05, y - dy * 0.45, "other cells (neutral or not reliable); white: empty", fontsize=6, color=INK2, va="center")
    fig.savefig(os.path.join(OUT, "map_trec.pdf")); plt.close(fig)


def token_layers(run, bert, text, delete_word):
    """Class of the cell of every token at every layer, for the sentence and for the sentence with one word deleted."""
    t = np.load(os.path.join(run, "trajectory.npz"))
    labR, _, K = class_labels(t)
    layers = [int(l) for l in t["layers"]]
    probe, norm = load_probe(run, torch.device("cpu"))
    ids = tok(text)["input_ids"]
    toks = tok.convert_ids_to_tokens(ids)
    d = toks.index(delete_word)
    out = []
    for seq in (ids, ids[:d] + ids[d + 1:]):
        with torch.no_grad():
            hs = bert(input_ids=torch.tensor([seq]), output_hidden_states=True).hidden_states
            L = np.array([labR[probe.som.bmu(probe((hs[l][0] - norm[l][0]) / norm[l][1])[1]).numpy()] for l in layers])
        out.append(L[:, 1:-1])                                            # without [CLS] and [SEP]
    full = np.full(out[0].shape, -1); keep = [i for i in range(out[0].shape[1]) if i != d - 1]
    full[:, keep] = out[1]
    return toks[1:-1], layers, out[0], full, K


def fig_strips(name, run, bert, text, delete_word, class_names, colours, width):
    toks, layers, a, b, K = token_layers(run, bert, text, delete_word)
    n, m = len(layers), len(toks)
    fig, axes = plt.subplots(1, 2, figsize=(width, 0.42 + 0.135 * n + 0.3), sharey=True)
    for ax, L, title in zip(axes, (a, b), ("original input", f"“{delete_word}” deleted")):
        for i in range(n):
            for j in range(m):
                v = L[i, j]
                if v < 0:
                    ax.add_patch(Rectangle((j + 0.05, i + 0.08), 0.9, 0.84, facecolor="none", edgecolor="#bbbbbb", linewidth=0.4, hatch="////"))
                else:
                    ax.add_patch(Rectangle((j + 0.05, i + 0.08), 0.9, 0.84, facecolor=colours[v] if v < K else NEUTRAL, edgecolor="none"))
        ax.set_xlim(0, m); ax.set_ylim(0, n)
        ax.set_xticks(np.arange(m) + 0.5); ax.set_xticklabels(toks, fontsize=7, style="italic")
        ax.xaxis.tick_top(); ax.tick_params(length=0, pad=1)
        ax.set_yticks(np.arange(n) + 0.5); ax.set_yticklabels([str(l) for l in layers], fontsize=6.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel(title, fontsize=7.5, color=INK, labelpad=3)
    axes[0].set_ylabel("layer", fontsize=7.5)
    used = sorted({int(v) for L in (a, b) for v in L.ravel() if 0 <= v < K})
    handles = [Rectangle((0, 0), 1, 1, facecolor=colours[k]) for k in used] + [Rectangle((0, 0), 1, 1, facecolor=NEUTRAL)]
    fig.legend(handles, [f"{class_names[k]} cell" for k in used] + ["other cell"], loc="lower center", ncol=len(handles), fontsize=7, frameon=False,
               handlelength=1.0, handleheight=0.9, columnspacing=1.4, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.07, right=0.995, top=1 - 0.2 / fig.get_figheight(), bottom=0.52 / fig.get_figheight(), wspace=0.06)
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)


def fig_layers():
    """Share of development sentences decided by class cells, per layer; BP-SOM against the control, mean of three seeds (dots: seeds)."""
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.9), sharey=True)
    for ax, (title, path) in zip(axes, (("SST-2", "results/sst2_tables.json"), ("TREC", "results/trec_tables.json"))):
        rows = json.load(open(path))
        layers = sorted({r["layer"] for r in rows})
        ends = [np.mean([r["cells_cov"] for r in rows if key in r["run"] and r["layer"] == layers[-1]]) for key in ("_a0.25_", "_a0_")]
        nudge = max(0.0, 5.0 - abs(ends[0] - ends[1])) / 2 * (1 if ends[0] >= ends[1] else -1)   # keep the two end labels apart
        for label, key, col in (("BP-SOM", "_a0.25_", PAL[0]), ("control", "_a0_", PAL[1])):
            per = np.array([[r["cells_cov"] for r in rows if key in r["run"] and r["layer"] == l] for l in layers])
            off = nudge if label == "BP-SOM" else -nudge
            ax.plot(layers, per.mean(1), color=col, linewidth=1.6, label=label, zorder=3)
            for s in range(per.shape[1]):
                ax.plot(layers, per[:, s], "o", color=col, markersize=2.6, markeredgecolor="white", markeredgewidth=0.4, zorder=4)
            ax.text(layers[-1] + 0.25, per.mean(1)[-1] + off, label, fontsize=7, color=INK, va="center")
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.set_xticks(layers); ax.set_xlabel("layer", fontsize=7.5); ax.set_xlim(layers[0] - 0.5, layers[-1] + 3.2)
        ax.set_ylim(0, 75); ax.grid(axis="y", color="#e9e9e9", linewidth=0.6); ax.set_axisbelow(True)
        ax.tick_params(length=2, labelsize=7, color="#999999")
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#999999")
    axes[0].set_ylabel("sentences decided (%)", fontsize=7.5)
    axes[0].legend(loc="lower left", fontsize=7, frameon=False, handlelength=1.6)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.9, bottom=0.2, wspace=0.08)
    fig.savefig(os.path.join(OUT, "layers.pdf")); plt.close(fig)


def fig_gpt():
    """GPT-2 agreement: class of the cell of every token at every layer for a prompt GPT-2 gets right and one it gets wrong (control, seed 1; saved dev data)."""
    import gpt_tasks
    gtok = gpt_tasks.tokenizer()
    run = glob.glob("runs/agree/*_agree_a0_s1")[0]
    t = np.load(os.path.join(run, "trajectory.npz"))
    labR, _, K = class_labels(t)
    layers = [int(l) for l in t["layers"]]
    wp, sent = t["dev_token"].astype(np.int64), t["dev_sent"].astype(np.int64)
    gold, choice, attr = t["dev_gold"], t["dev_label"], t["dev_attr"]
    st = np.searchsorted(sent, np.arange(len(gold) + 1))
    L = labR[t["dev_bmu"].astype(np.int64)]
    err = 968                                                             # "The buildings near the cat": GPT-2 prefers a singular verb
    assert choice[err] != gold[err]
    ok = next(s for s in range(len(gold)) if choice[s] == gold[s] == gold[err] and attr[s] == attr[err] and st[s + 1] - st[s] == st[err + 1] - st[err])
    cols, names = [PAL[1], PAL[0]], ["singular", "plural"]
    n = len(layers)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 0.42 + 0.135 * n + 0.3), sharey=True)
    for ax, s, title in zip(axes, (ok, err), ("GPT-2 prefers a plural verb (correct)", "GPT-2 prefers a singular verb (error)")):
        a, b = st[s], st[s + 1]
        toks = [gtok.decode([w]).strip() for w in wp[a:b]]
        for i in range(n):
            for j in range(b - a):
                v = L[i, a + j]
                ax.add_patch(Rectangle((j + 0.05, i + 0.08), 0.9, 0.84, facecolor=cols[v] if v < K else NEUTRAL, edgecolor="none"))
        ax.set_xlim(0, b - a); ax.set_ylim(0, n)
        ax.set_xticks(np.arange(b - a) + 0.5); ax.set_xticklabels(toks, fontsize=7, style="italic")
        ax.xaxis.tick_top(); ax.tick_params(length=0, pad=1)
        ax.set_yticks(np.arange(n) + 0.5); ax.set_yticklabels([str(l) for l in layers], fontsize=6.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(title, fontsize=7.5, color=INK, labelpad=3)
    axes[0].set_ylabel("layer", fontsize=7.5)
    handles = [Rectangle((0, 0), 1, 1, facecolor=c) for c in cols] + [Rectangle((0, 0), 1, 1, facecolor=NEUTRAL)]
    fig.legend(handles, [f"{x} cell" for x in names] + ["other cell"], loc="lower center", ncol=3, fontsize=7, frameon=False,
               handlelength=1.0, handleheight=0.9, columnspacing=1.4, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.07, right=0.995, top=1 - 0.2 / fig.get_figheight(), bottom=0.52 / fig.get_figheight(), wspace=0.06)
    fig.savefig(os.path.join(OUT, "gpt_layers.pdf")); plt.close(fig)


def fig_maps():
    """BP-SOM and control maps of TREC side by side, three seeds: class cells, cells with a class majority that are not reliable, neutral, empty."""
    from matplotlib.colors import to_rgb
    names = extra_tasks.load("trec")[2]
    tint = lambda c: tuple(1 - 0.32 * (1 - x) for x in to_rgb(c))
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 4.05))
    for i, (alpha, rowname) in enumerate((("0.25", "BP-SOM"), ("0", "control"))):
        for j, seed in enumerate((1, 2, 3)):
            t = np.load(os.path.join(glob.glob(f"runs/trec/*_trec_a{alpha}_s{seed}")[0], "trajectory.npz"))
            labR, cnt, K = class_labels(t)
            maj = t["som_counts"].argmax(1)
            G = int(round(len(labR) ** 0.5))
            ax = axes[i, j]; ax.set_aspect("equal"); ax.set_xlim(0, G); ax.set_ylim(0, G)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            for c in range(G * G):
                r, q = divmod(c, G)
                if cnt[c] == 0:
                    col = EMPTY
                elif labR[c] < K:
                    col = PAL[labR[c]]
                elif maj[c] < K:
                    col = tint(PAL[maj[c]])
                else:
                    col = NEUTRAL
                ax.add_patch(Rectangle((q + 0.06, G - 1 - r + 0.06), 0.88, 0.88, facecolor=col, edgecolor="#cfcfcf" if col == EMPTY else "none", linewidth=0.3))
            n_cc, n_empty = int((labR < K).sum()), int((cnt == 0).sum())
            ax.set_xlabel(f"{n_cc} class cells, {n_empty} empty", fontsize=6.5, color=INK2, labelpad=2)
            if i == 0:
                ax.set_title(f"seed {seed}", fontsize=7.5, color=INK, pad=3)
            if j == 0:
                ax.set_ylabel(rowname, fontsize=8, color=INK, labelpad=4)
    handles = [Rectangle((0, 0), 1, 1, facecolor=PAL[k]) for k in range(len(names))]
    fig.legend(handles, list(names), loc="lower center", ncol=len(names), fontsize=6.5, frameon=False, handlelength=1.0, handleheight=0.9,
               columnspacing=1.2, bbox_to_anchor=(0.5, 0.045))
    h2 = [Rectangle((0, 0), 1, 1, facecolor=tint(PAL[0])), Rectangle((0, 0), 1, 1, facecolor=NEUTRAL), Rectangle((0, 0), 1, 1, facecolor=EMPTY, edgecolor="#cfcfcf", linewidth=0.5)]
    fig.legend(h2, ["paler shade of a class colour: class majority, not reliable", "neutral majority", "empty"], loc="lower center", ncol=3, fontsize=6.5, frameon=False,
               handlelength=1.0, handleheight=0.9, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.045, right=0.995, top=0.955, bottom=0.14, wspace=0.04, hspace=0.13)
    fig.savefig(os.path.join(OUT, "maps_compare.pdf")); plt.close(fig)


def token_cells(run, bert, text, delete_word, word):
    """Cell of one token at every layer, for the sentence and for the sentence with another word deleted."""
    t = np.load(os.path.join(run, "trajectory.npz"))
    labR, cnt, K = class_labels(t)
    layers = [int(l) for l in t["layers"]]
    probe, norm = load_probe(run, torch.device("cpu"))
    ids = tok(text)["input_ids"]
    toks = tok.convert_ids_to_tokens(ids)
    d, j = toks.index(delete_word), toks.index(word)
    out = []
    for seq, pos in ((ids, j), (ids[:d] + ids[d + 1:], j - int(j > d))):
        with torch.no_grad():
            hs = bert(input_ids=torch.tensor([seq]), output_hidden_states=True).hidden_states
            out.append([int(probe.som.bmu(probe((hs[l][0] - norm[l][0]) / norm[l][1])[1])[pos]) for l in layers])
    return layers, out[0], out[1], labR, cnt, K


def fig_paths(bert):
    """The path of one token over the map, layer by layer, with and without its context word. Part of the map is shown."""
    cases = [(TREC_RUN, "How many states have a lottery ?", "many", "how", PAL, (8, 6), "below"),
             (SST_RUN, "it 's not very interesting .", "not", "interesting", [PAL[1], PAL[0]], (0, 8), "right")]
    W = 7                                                                # cells shown per side
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.95))
    for ax, (run, text, dw, word, colours, (r0, q0), place_b) in zip(axes, cases):
        layers, A, B, labR, cnt, K = token_cells(run, bert, text, dw, word)
        G = int(round(len(labR) ** 0.5))
        assert all(r0 <= c // G < r0 + W and q0 <= c % G < q0 + W for c in A + B), "path outside the part shown"
        ax.set_aspect("equal"); ax.set_xlim(q0, q0 + W); ax.set_ylim(G - r0 - W, G - r0); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        for c in range(G * G):
            r, q = divmod(c, G)
            if not (r0 <= r < r0 + W and q0 <= q < q0 + W):
                continue
            col = colours[labR[c]] if labR[c] < K else (NEUTRAL if cnt[c] > 0 else EMPTY)
            ax.add_patch(Rectangle((q + 0.05, G - 1 - r + 0.05), 0.9, 0.9, facecolor=col, edgecolor="#cfcfcf" if col == EMPTY else "none", linewidth=0.3))
        for path, dx, ls, side, mk in ((A, -0.2, "-", "left", dict(markerfacecolor=INK)), (B, 0.2, (0, (2.2, 1.6)), place_b, dict(markerfacecolor="white"))):
            xy = lambda c: (c % G + 0.5 + dx, G - 1 - c // G + 0.5 - dx)
            stops = [c for i, c in enumerate(path) if i == 0 or c != path[i - 1]]
            for a, b in zip(stops[:-1], stops[1:]):
                ax.annotate("", xy=xy(b), xytext=xy(a), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, linestyle=ls, shrinkA=2.6, shrinkB=2.6, mutation_scale=6))
            for c in dict.fromkeys(path):
                ls_c = [l for l, cc in zip(layers, path) if cc == c]
                runs, cur = [], [ls_c[0]]
                for l in ls_c[1:]:
                    if layers.index(l) == layers.index(cur[-1]) + 1:
                        cur.append(l)
                    else:
                        runs.append(cur); cur = [l]
                runs.append(cur)
                txt = ", ".join(f"{u[0]}–{u[-1]}" if len(u) > 2 else ", ".join(map(str, u)) for u in runs)
                x, y = xy(c)
                ax.plot([x], [y], marker="o", markersize=3.6, markeredgecolor=INK, markeredgewidth=0.8, linestyle="none", zorder=5, **mk)
                ox, oy, ha, va = {"left": (-0.14, 0, "right", "center"), "right": (0.14, 0, "left", "center"), "below": (0, -0.13, "center", "top")}[side]
                ax.text(x + ox, y + oy, txt, fontsize=6, color=INK, ha=ha, va=va, zorder=6,
                        path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
        ax.set_title(f"“{word}” in “{text}”", fontsize=7.5, color=INK, pad=4)
        ax.plot([], [], color=INK, lw=0.9, marker="o", markersize=3.6, markerfacecolor=INK, markeredgecolor=INK, label="original input")
        ax.plot([], [], color=INK, lw=0.9, linestyle=(0, (2.2, 1.6)), marker="o", markersize=3.6, markerfacecolor="white", markeredgecolor=INK, label=f"“{dw}” deleted")
        names = extra_tasks.load("trec")[2] if run == TREC_RUN else ["negative", "positive"]
        shown = sorted({int(labR[c]) for c in range(G * G) if labR[c] < K and r0 <= c // G < r0 + W and q0 <= c % G < q0 + W})
        handles, labels = ax.get_legend_handles_labels()
        handles += [Rectangle((0, 0), 1, 1, facecolor=colours[k]) for k in shown]; labels += [f"{names[k]} cell" for k in shown]
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=6.5, frameon=False, handlelength=2.0, handleheight=0.8, columnspacing=1.2, labelspacing=0.25)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.2, wspace=0.05)
    fig.savefig(os.path.join(OUT, "paths.pdf")); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    fig_map()
    fig_maps()
    fig_layers()
    fig_gpt()
    bert = BertModel.from_pretrained("bert-base-uncased").eval()
    fig_paths(bert)
    names = extra_tasks.load("trec")[2]
    fig_strips("how_layers.pdf", TREC_RUN, bert, "How many states have a lottery ?", "many", names, PAL, 5.5)
    fig_strips("neg_layers.pdf", SST_RUN, bert, "it 's not very interesting .", "not", ["negative", "positive"], [PAL[1], PAL[0]], 5.5)


if __name__ == "__main__":
    main()
