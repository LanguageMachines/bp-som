#!/usr/bin/env python3
"""
gpt_tasks.py — next-token prediction in a frozen decoder (GPT-2 small) as a classification task.

Task "agree": subject-verb agreement. Prompts such as

    The old keys to the cabinet            (subject plural, attractor singular)

are fed to GPT-2 (with <|endoftext|> in front). The class of a prompt is GPT-2's OWN preference
for the next token: plural verb (are / were / have) against singular verb (is / was / has), from
its final next-token distribution. So the probe explains the model's choice, errors included.
The gold number of the subject and the number of the last noun (attractor) are kept alongside.

Token vectors are the residual-stream states of the prompt tokens (hidden_states 0..12; a token
only sees the tokens to its left). The <|endoftext|> position is not used as a token.
"""
import numpy as np
import torch

NAMES = {"agree"}
MODEL = "gpt2"
NOUNS = [("key", "keys"), ("cabinet", "cabinets"), ("teacher", "teachers"), ("student", "students"), ("doctor", "doctors"), ("book", "books"),
         ("car", "cars"), ("house", "houses"), ("dog", "dogs"), ("cat", "cats"), ("boy", "boys"), ("girl", "girls"), ("letter", "letters"),
         ("picture", "pictures"), ("window", "windows"), ("door", "doors"), ("table", "tables"), ("road", "roads"), ("river", "rivers"),
         ("building", "buildings"), ("author", "authors"), ("player", "players"), ("singer", "singers"), ("writer", "writers"),
         ("farmer", "farmers"), ("worker", "workers"), ("manager", "managers"), ("driver", "drivers"), ("report", "reports"),
         ("painting", "paintings"), ("garden", "gardens"), ("village", "villages"), ("ship", "ships"), ("train", "trains"),
         ("song", "songs"), ("friend", "friends"), ("neighbor", "neighbors"), ("lawyer", "lawyers"), ("artist", "artists"),
         ("pilot", "pilots"), ("officer", "officers"), ("customer", "customers"), ("machine", "machines"), ("bridge", "bridges"),
         ("label", "labels"), ("bottle", "bottles"), ("box", "boxes"), ("tree", "trees"), ("flower", "flowers"), ("horse", "horses"),
         ("president", "presidents"), ("king", "kings"), ("soldier", "soldiers"), ("scientist", "scientists"), ("engineer", "engineers"),
         ("document", "documents"), ("story", "stories"), ("message", "messages"), ("computer", "computers"), ("phone", "phones")]
PREPS = ["to", "near", "behind", "beside", "of", "for", "with", "from", "above", "next to", "in front of", "by"]
ADJS = ["old", "new", "small", "large", "red", "famous", "young", "quiet", "broken", "expensive", "local", "tall"]
PLURAL, SINGULAR = [" are", " were", " have"], [" is", " was", " has"]


def tokenizer():
    from transformers import GPT2TokenizerFast
    return GPT2TokenizerFast.from_pretrained(MODEL)


def build(n_train=8000, n_dev=2000, seed=0, tok=None):
    """Returns (train, dev): lists of {"sentence", "gold" (0 singular / 1 plural subject), "attr" (number of the last noun, -1 if none)}.
    Dev prompts use the same words in new combinations; exact prompts do not repeat."""
    tok = tok or tokenizer()
    nouns = [n for n in NOUNS if all(len(tok.encode(" " + w)) == 1 for w in n)]
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    np_ = lambda num: (f"{ADJS[rng.integers(len(ADJS))]} " if rng.random() < 0.4 else "") + nouns[rng.integers(len(nouns))][num]
    while len(out) < n_train + n_dev:
        gold = int(rng.integers(2))
        s, attr, r = "The " + np_(gold), -1, rng.random()
        for _ in range(0 if r < 0.2 else 1 if r < 0.8 else 2):
            attr = int(rng.integers(2))
            s += f" {PREPS[rng.integers(len(PREPS))]} the {np_(attr)}"
        if s not in seen:
            seen.add(s); out.append({"sentence": s, "gold": gold, "attr": attr})
    return out[:n_train], out[n_train:]


def load_model(device):
    from transformers import GPT2LMHeadModel
    return GPT2LMHeadModel.from_pretrained(MODEL).to(device).eval()


def encode(tok, sentences):
    return [[tok.bos_token_id] + tok.encode(s) for s in sentences]


@torch.no_grad()
def run_model(model, tok, seqs, device, layers=(), batch=256):
    """seqs: token-id lists starting with <|endoftext|>. Returns (score, states): score[i] = log P(plural verb) - log P(singular verb)
    at the last position; states[l] = list of (len_i - 1, 768) arrays for the non-BOS positions (only for the requested layers)."""
    pl, sg = [tok.encode(w)[0] for w in PLURAL], [tok.encode(w)[0] for w in SINGULAR]
    score, states = [], {l: [] for l in layers}
    for i in range(0, len(seqs), batch):
        chunk = seqs[i:i + batch]
        L = max(len(q) for q in chunk)
        ids = torch.full((len(chunk), L), tok.eos_token_id, dtype=torch.long); att = torch.zeros((len(chunk), L), dtype=torch.long)
        for r, q in enumerate(chunk):
            ids[r, :len(q)] = torch.tensor(q); att[r, :len(q)] = 1          # right padding: causal attention never looks at it
        out = model(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=bool(layers))
        last = torch.tensor([len(q) - 1 for q in chunk], device=device)
        lp = torch.log_softmax(out.logits[torch.arange(len(chunk), device=device), last].float(), -1)
        score.append((torch.logsumexp(lp[:, pl], 1) - torch.logsumexp(lp[:, sg], 1)).cpu().numpy())
        for l in layers:
            h = out.hidden_states[l].cpu().numpy()
            states[l] += [h[r, 1:len(q)] for r, q in enumerate(chunk)]
    return np.concatenate(score), states


def extract(model, tok, data, device, layers):
    """Same output as common.extract, with the model's own choice as label; plus {"gold", "attr", "score"} per prompt."""
    seqs = encode(tok, [e["sentence"] for e in data])
    score, states = run_model(model, tok, seqs, device, layers)
    n = np.array([len(q) - 1 for q in seqs])
    info = {"sent": np.repeat(np.arange(len(seqs)), n).astype(np.int32), "pos": np.concatenate([np.arange(1, m + 1) for m in n]).astype(np.int16),
            "token": np.concatenate([q[1:] for q in seqs]).astype(np.int32), "label": (score > 0).astype(np.int64)}
    extra = {"gold": np.array([e["gold"] for e in data]), "attr": np.array([e["attr"] for e in data]), "score": score.astype(np.float32)}
    return {l: np.concatenate(states[l]).astype(np.float16) for l in layers}, info, extra
