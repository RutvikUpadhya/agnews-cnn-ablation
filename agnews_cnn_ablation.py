# %% [markdown]
# # AG News: Multi-kernel 1D CNN vs. mean-pooled embedding baseline
# **Extension (student-designed):** character-word feature fusion for robustness to spelling errors.
#
# Models compared (this is also the ablation):
# 1. **MeanPool** - average word embeddings -> linear (baseline)
# 2. **WordCNN k=3** - single kernel size (ablates "multi-kernel")
# 3. **WordCNN k=2,3,4,5** - the required multi-kernel 1D CNN
# 4. **CharCNN only** - the extension's character branch alone
# 5. **Word+Char fusion** - multi-kernel word CNN + character CNN, features concatenated (the extension)
#
# All models are evaluated on the clean test set and on test sets with synthetic spelling errors
# (0%, 5%, 10%, 20%, 30% of words corrupted). Several seeds give mean +- std.

# %% [markdown]
# ## 1. Setup and configuration

# %%
import os, re, glob, time, random, copy
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F

CFG = dict(
    max_words=64,        # words kept per article (title + description)
    max_chars=320,       # characters kept per article for the char branch
    min_freq=2, max_vocab=50000,
    emb_dim=128, n_filters=100,              # word branch
    char_emb=32, char_filters=100,           # char branch
    dropout=0.5, lr=1e-3, batch=128, epochs=6,
    seeds=[0, 1, 2],                         # use [0] for a quick run
    noise_levels=[0.0, 0.05, 0.1, 0.2, 0.3], # fraction of words with a typo at test time
    val_frac=0.05,
    subsample=None,                          # e.g. 20000 for a quick debug run
)

# %% [markdown]
# ## 2. Load AG News
# Add the Kaggle dataset **"AG News Classification Dataset"** (by amananandrai) via *Add Input*.
# It contains `train.csv` (120,000 rows) and `test.csv` (7,600 rows) with columns Class Index (1-4), Title, Description.

# %%
def find_csv(name):
    for root in ["/kaggle/input", "."]:
        hits = glob.glob(f"{root}/**/{name}", recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} not found - did you add the AG News dataset via 'Add Input'?")

def load_split(path):
    df = pd.read_csv(path, header=None)
    df = df[pd.to_numeric(df[0], errors="coerce").notna()]      # drops a header row if present
    labels = pd.to_numeric(df[0]).astype(int).values - 1        # 0..3
    texts = (df[1].fillna("").astype(str) + ". " + df[2].fillna("").astype(str)).tolist()
    texts = [t.replace("\\", " ") for t in texts]
    return texts, labels

train_texts, train_labels = load_split(find_csv("train.csv"))
test_texts, test_labels = load_split(find_csv("test.csv"))
CLASSES = ["World", "Sports", "Business", "Sci/Tech"]

if CFG["subsample"]:
    rs = np.random.RandomState(0)
    keep = rs.permutation(len(train_texts))[: CFG["subsample"]]
    train_texts = [train_texts[i] for i in keep]
    train_labels = train_labels[keep]

print(len(train_texts), "train /", len(test_texts), "test")
print(CLASSES[train_labels[0]], "->", train_texts[0][:150])

# %% [markdown]
# ## 3. Text processing: tokenizer, vocabulary, spelling-error noise, encoders

# %%
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def build_vocab(texts):
    counts = Counter(w for t in texts for w in tokenize(t))
    words = [w for w, n in counts.most_common(CFG["max_vocab"]) if n >= CFG["min_freq"]]
    return {w: i + 2 for i, w in enumerate(words)}               # 0 = PAD, 1 = UNK

def encode_words(texts, vocab):
    L = CFG["max_words"]
    out = np.zeros((len(texts), L), dtype=np.int32)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in tokenize(t)][:L]
        out[i, : len(ids)] = ids
    return out

CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:!?'\"-()$%&/"
char2id = {c: i + 2 for i, c in enumerate(CHARS)}                # 0 = PAD, 1 = UNK
N_CHARS = len(CHARS) + 2

def encode_chars(texts):
    L = CFG["max_chars"]
    out = np.zeros((len(texts), L), dtype=np.uint8)
    for i, t in enumerate(texts):
        ids = [char2id.get(c, 1) for c in t.lower()[:L]]
        out[i, : len(ids)] = ids
    return out

# ---- synthetic spelling errors (applied to TEST text only) ----
LETTERS = "abcdefghijklmnopqrstuvwxyz"

def typo(word, rng):
    i = rng.integers(len(word) - 1)                              # 0 .. len-2
    op = rng.integers(4)
    if op == 0:                                                  # swap two adjacent letters
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == 1:                                                  # delete a letter
        return word[:i] + word[i + 1:]
    if op == 2:                                                  # substitute a letter
        return word[:i] + LETTERS[rng.integers(26)] + word[i + 1:]
    return word[: i + 1] + word[i:]                              # duplicate a letter

def add_noise(texts, p, seed=123):
    """Corrupt each word (length >= 4) with probability p."""
    if p == 0:
        return list(texts)
    rng = np.random.default_rng(seed)
    pat = re.compile(r"[A-Za-z]{4,}")
    sub = lambda m: typo(m.group(), rng) if rng.random() < p else m.group()
    return [pat.sub(sub, t) for t in texts]

# ---- build vocab on the training split only, then split train/val ----
perm = np.random.RandomState(0).permutation(len(train_texts))
n_val = int(CFG["val_frac"] * len(perm))
val_idx, tr_idx = perm[:n_val], perm[n_val:]
tr_texts = [train_texts[i] for i in tr_idx]
va_texts = [train_texts[i] for i in val_idx]
ytr_np, yva_np = train_labels[tr_idx], train_labels[val_idx]

vocab = build_vocab(tr_texts)
V = len(vocab) + 2
print("vocab size:", V)

ex = test_texts[3]
print("\nclean :", ex[:130])
print("noisy :", add_noise([ex], 0.2)[0][:130])

# %% [markdown]
# ## 4. Tensors on the GPU

# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

def to_dev(texts):
    return (torch.from_numpy(encode_words(texts, vocab)).to(device),
            torch.from_numpy(encode_chars(texts)).to(device))

Xw_tr, Xc_tr = to_dev(tr_texts)
Xw_va, Xc_va = to_dev(va_texts)
y_tr = torch.from_numpy(ytr_np).long().to(device)
y_va = torch.from_numpy(yva_np).long().to(device)
y_te = torch.from_numpy(test_labels).long().to(device)

test_sets = {}                                                   # noise level -> (words, chars)
for lvl in CFG["noise_levels"]:
    test_sets[lvl] = to_dev(add_noise(test_texts, lvl))
print("train", tuple(Xw_tr.shape), "| val", tuple(Xw_va.shape), "| test levels", list(test_sets))

# %% [markdown]
# ## 5. Models

# %%
class MeanPool(nn.Module):
    """Baseline: mean of word embeddings (ignoring padding) -> linear classifier."""
    def __init__(self, V, n_cls=4):
        super().__init__()
        self.emb = nn.Embedding(V, CFG["emb_dim"], padding_idx=0)
        self.drop = nn.Dropout(CFG["dropout"])
        self.fc = nn.Linear(CFG["emb_dim"], n_cls)

    def forward(self, w, c=None):
        mask = (w != 0).unsqueeze(-1).float()
        pooled = (self.emb(w) * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(self.drop(pooled))


class TextCNN(nn.Module):
    """
    Word branch : embedding -> parallel Conv1d (one per kernel size) -> ReLU -> global max-pool
    Char branch : char embedding -> parallel Conv1d (kernels 3,5,7) -> ReLU -> global max-pool
    Fusion      : concatenate all pooled features -> dropout -> linear
    """
    def __init__(self, V, kernels=(2, 3, 4, 5), use_word=True, use_char=False,
                 char_kernels=(3, 5, 7), n_cls=4):
        super().__init__()
        self.use_word, self.use_char = use_word, use_char
        dim = 0
        if use_word:
            self.emb = nn.Embedding(V, CFG["emb_dim"], padding_idx=0)
            self.convs = nn.ModuleList(
                [nn.Conv1d(CFG["emb_dim"], CFG["n_filters"], k) for k in kernels])
            dim += CFG["n_filters"] * len(kernels)
        if use_char:
            self.cemb = nn.Embedding(N_CHARS, CFG["char_emb"], padding_idx=0)
            self.cconvs = nn.ModuleList(
                [nn.Conv1d(CFG["char_emb"], CFG["char_filters"], k) for k in char_kernels])
            dim += CFG["char_filters"] * len(char_kernels)
        self.drop = nn.Dropout(CFG["dropout"])
        self.fc = nn.Linear(dim, n_cls)

    def forward(self, w, c):
        feats = []
        if self.use_word:
            x = self.emb(w).transpose(1, 2)                      # (B, emb, T)
            feats += [F.relu(conv(x)).max(dim=2).values for conv in self.convs]
        if self.use_char:
            x = self.cemb(c).transpose(1, 2)                     # (B, char_emb, Tc)
            feats += [F.relu(conv(x)).max(dim=2).values for conv in self.cconvs]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


MODELS = {
    "MeanPool (baseline)":              lambda: MeanPool(V),
    "WordCNN k=3 (single kernel)":      lambda: TextCNN(V, kernels=(3,)),
    "WordCNN k=2,3,4,5 (multi-kernel)": lambda: TextCNN(V, kernels=(2, 3, 4, 5)),
    "CharCNN only":                     lambda: TextCNN(V, use_word=False, use_char=True),
    "Word+Char fusion (extension)":     lambda: TextCNN(V, kernels=(2, 3, 4, 5), use_word=True, use_char=True),
}
for name, make in MODELS.items():
    print(f"{name:<36} params: {sum(p.numel() for p in make().parameters()):,}")

# %% [markdown]
# ## 6. Training and evaluation

# %%
def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

@torch.no_grad()
def accuracy(model, Xw, Xc, y, bs=1024):
    model.eval()
    correct = 0
    for i in range(0, len(y), bs):
        out = model(Xw[i:i + bs].long(), Xc[i:i + bs].long())
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(y)

def run(name, make, seed, verbose=False):
    set_seed(seed)
    model = make().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    best_val, best_state = -1.0, None
    n = len(y_tr)
    for ep in range(1, CFG["epochs"] + 1):
        model.train()
        t0, tot = time.time(), torch.zeros((), device=device)
        order = torch.randperm(n, device=device)
        for i in range(0, n, CFG["batch"]):
            b = order[i:i + CFG["batch"]]
            loss = F.cross_entropy(model(Xw_tr[b].long(), Xc_tr[b].long()), y_tr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.detach() * len(b)
        va = accuracy(model, Xw_va, Xc_va, y_va)
        if va > best_val:
            best_val, best_state = va, copy.deepcopy(model.state_dict())
        if verbose:
            print(f"  epoch {ep} | loss {tot.item() / n:.4f} | val acc {va:.4f} | {time.time() - t0:.1f}s")
    model.load_state_dict(best_state)                            # best-validation weights
    params = sum(p.numel() for p in model.parameters())
    return [dict(model=name, seed=seed, noise=lvl, acc=accuracy(model, Xw, Xc, y_te), params=params)
            for lvl, (Xw, Xc) in test_sets.items()]

# %% [markdown]
# ## 7. Run all experiments

# %%
rows = []
for name, make in MODELS.items():
    for seed in CFG["seeds"]:
        print(f"{name} | seed {seed}")
        res = run(name, make, seed, verbose=(seed == CFG["seeds"][0]))
        rows += res
        print(f"  -> clean test acc {res[0]['acc']:.4f}")
results = pd.DataFrame(rows)
results.to_csv("results.csv", index=False)

# %% [markdown]
# ## 8. Results table and ablation

# %%
order = list(MODELS)
g = results.groupby(["model", "noise"])["acc"].agg(["mean", "std"]).reset_index()
params = results.groupby("model")["params"].first()

def fmt(model, lvl):
    r = g[(g.model == model) & (np.isclose(g.noise, lvl))].iloc[0]
    return f"{100 * r['mean']:.2f} +- {100 * (0 if np.isnan(r['std']) else r['std']):.2f}"

lv = [l for l in (0.0, 0.1, 0.3) if l in CFG["noise_levels"]]
table = pd.DataFrame({"params": [f"{params[m]:,}" for m in order]}, index=order)
for l in lv:
    table[f"acc @ {int(round(l * 100))}% typos"] = [fmt(m, l) for m in order]
print(table.to_string())

# ---- the ablation: what does each component contribute? ----
def mean_acc(model, lvl):
    return g[(g.model == model) & (np.isclose(g.noise, lvl))]["mean"].iloc[0]

print("\nAblation (change in accuracy, percentage points):")
pairs = [
    ("Multi-kernel vs single kernel",  "WordCNN k=2,3,4,5 (multi-kernel)", "WordCNN k=3 (single kernel)"),
    ("CNN vs mean-pool baseline",      "WordCNN k=2,3,4,5 (multi-kernel)", "MeanPool (baseline)"),
    ("+ char branch (extension)",      "Word+Char fusion (extension)",     "WordCNN k=2,3,4,5 (multi-kernel)"),
    ("+ word branch to CharCNN",       "Word+Char fusion (extension)",     "CharCNN only"),
]
abl = pd.DataFrame({desc: [100 * (mean_acc(a, l) - mean_acc(b, l)) for l in CFG["noise_levels"]]
                    for desc, a, b in pairs},
                   index=[f"{int(round(l * 100))}% typos" for l in CFG["noise_levels"]]).T
print(abl.round(2).to_string())

# ---- robustness plot ----
plt.figure(figsize=(7.5, 4.8))
for m in order:
    sub = g[g.model == m].sort_values("noise")
    plt.errorbar(100 * sub.noise, 100 * sub["mean"], yerr=100 * sub["std"].fillna(0),
                 marker="o", capsize=3, label=m)
plt.xlabel("% of words with a spelling error (test time)")
plt.ylabel("test accuracy (%)")
plt.title("AG News: robustness to spelling errors")
plt.grid(alpha=0.3)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("robustness.png", dpi=140)
plt.show()

# %% [markdown]
# ## 9. How to read the results
# - **Baseline vs CNN:** does using word order / n-gram features beat a bag of averaged embeddings?
# - **Multi-kernel vs single kernel:** does combining several n-gram widths help?
# - **Extension (fusion) vs multi-kernel word CNN:** compare at 0% typos (does it hurt/help on clean text?)
#   and at 10-30% typos (does it degrade more slowly?). Differences smaller than the std across seeds are noise.
# - **CharCNN only vs fusion:** shows the word branch still matters, i.e. the two branches are complementary.
