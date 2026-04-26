"""
Produces:
  fig1_composite_trajectories.pdf  — main result: syntax vs semantics composite
  fig2_individual_signals.pdf      — 2x2 grid of all 8 individual signals
  fig3_syntax_lead.pdf             — syntax − semantics difference over time
"""

import spacy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.ndimage import gaussian_filter1d
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import json
import warnings
warnings.filterwarnings("ignore")
import os
os.getcwd()

DATA_PATH = "data/genie"
OUTPUT_PATH = "outputs"

with open(f"{DATA_PATH}/seqs.json", "r") as f:
    sequences = json.load(f)

print(f"{len(sequences)} sequences found")

# ── Shared style ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    # "font.family":      "serif",
    "font.size":        10,
    "axes.linewidth":   0.8,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "xtick.direction":  "out",
    "ytick.direction":  "out",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon":   False,
    "legend.fontsize":  9,
    "figure.dpi":       150,
})

SYN_COLOR = "#2166AC"   # blue
SEM_COLOR = "#D6604D"   # red
SIGMA     = 0.8

def smooth(y): return gaussian_filter1d(np.array(y, dtype=float), sigma=SIGMA)

# ── Signal functions (same as denoising_analysis.py) ─────────────────────────
COMMON_BIGRAMS = {
    ("DET","NOUN"),("DET","ADJ"),("ADJ","NOUN"),("NOUN","VERB"),
    ("VERB","NOUN"),("VERB","DET"),("VERB","ADP"),("ADP","NOUN"),
    ("ADP","DET"),("PROPN","VERB"),("PROPN","NOUN"),("NOUN","ADP"),
    ("VERB","ADV"),("ADV","VERB"),("NOUN","PUNCT"),("VERB","PUNCT"),
}
CONTENT_POS = {"NOUN","VERB","ADJ","ADV","PROPN"}

def pos_entropy(doc):
    tags = [t.pos_ for t in doc if not t.is_space]
    if not tags: return 1.0
    counts = Counter(tags)
    total = sum(counts.values())
    probs = [c/total for c in counts.values()]
    H = -sum(p*np.log2(p+1e-9) for p in probs)
    max_H = np.log2(len(counts)) if len(counts) > 1 else 1.0
    return H / max_H

def dep_arc_ratio(doc):
    trivial = {"","ROOT","punct","dep"}
    tokens = [t for t in doc if not t.is_space]
    if not tokens: return 0.0
    return sum(1 for t in tokens if t.dep_ not in trivial) / len(tokens)

def tree_depth(doc):
    def depth(tok):
        return 1 + max((depth(c) for c in tok.children), default=0)
    roots = [t for t in doc if t.dep_ == "ROOT"]
    if not roots: return 0.0
    n = len([t for t in doc if not t.is_space])
    return max(depth(r) for r in roots) / max(n, 1)

def bigram_coherence(doc):
    tokens = [t for t in doc if not t.is_space]
    if len(tokens) < 2: return 0.0
    pairs = [(tokens[i].pos_, tokens[i+1].pos_) for i in range(len(tokens)-1)]
    return sum(1 for p in pairs if p in COMMON_BIGRAMS) / len(pairs)

def entity_density(doc):
    tokens = [t for t in doc if not t.is_space]
    if not tokens: return 0.0
    return sum(1 for t in tokens if t.ent_type_) / len(tokens)

def lexical_specificity(doc):
    tokens = [t for t in doc if not t.is_space]
    if not tokens: return 0.0
    return sum(1 for t in tokens if t.pos_ in CONTENT_POS) / len(tokens)

def type_token_ratio(doc):
    tokens = [t.lower_ for t in doc if not t.is_space and not t.is_punct]
    if not tokens: return 0.0
    return len(set(tokens)) / len(tokens)

def build_tfidf_sim(all_texts, ref):
    vec = TfidfVectorizer().fit(all_texts)
    ref_v = vec.transform([ref])
    return lambda t: float(cosine_similarity(vec.transform([t]), ref_v)[0,0])

# ── Run analysis ───────────────────────────────────────────────────────────────
print("Loading spaCy model...")
nlp = spacy.load("en_core_web_sm")
print("Analysing sequences...")

def analyse(seq):
    timesteps, texts = zip(*seq)
    timesteps, texts = list(timesteps), list(texts)
    tfidf_sim = build_tfidf_sim(texts, texts[0])
    out = {k: [] for k in [
        "pos_entropy_inv","dep_arc_ratio","tree_depth","bigram_coherence",
        "entity_density","lexical_specificity","tfidf_similarity","type_token_ratio",
    ]}
    out["timesteps"] = timesteps
    for text in texts:
        doc = nlp(text)
        out["pos_entropy_inv"].append(1.0 - pos_entropy(doc))
        out["dep_arc_ratio"].append(dep_arc_ratio(doc))
        out["tree_depth"].append(tree_depth(doc))
        out["bigram_coherence"].append(bigram_coherence(doc))
        out["entity_density"].append(entity_density(doc))
        out["lexical_specificity"].append(lexical_specificity(doc))
        out["tfidf_similarity"].append(tfidf_sim(text))
        out["type_token_ratio"].append(type_token_ratio(doc))
    return out

all_records = [analyse(seq) for seq in sequences]

ts_raw = np.array(all_records[0]["timesteps"])
# Display order: noisy (left, high t) → clean (right, low t)
# We'll plot with x = noise level = t, and invert the x-axis so clean is on right
ts = ts_raw   # keep original values; we'll invert the axis

def avg(key):
    return np.mean([r[key] for r in all_records], axis=0)

syntax_signals = {
    # "POS entropy (inv.)":   avg("pos_entropy_inv"),
    "Parse tree depth":     avg("tree_depth"),
    "Bigram POS coherence": avg("bigram_coherence"),
    "Dependency arc ratio": avg("dep_arc_ratio"),
}
semantic_signals = {
    # "Named entity density": avg("entity_density"),
    "Lexical specificity":  avg("lexical_specificity"),
    "TF-IDF sim. to output":avg("tfidf_similarity"),
    "Type-token ratio":     avg("type_token_ratio"),
}

syn_composite  = np.mean(list(syntax_signals.values()),  axis=0)
sem_composite  = np.mean(list(semantic_signals.values()), axis=0)

# Normalise composites to [0,1] for comparability
def norm01(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + 1e-9)

syn_n = norm01(syn_composite)
sem_n = norm01(sem_composite)

xlabel = "Diffusion timestep  (noisy $\\rightarrow$ clean)"

# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — Composite trajectories (main result)
# ─────────────────────────────────────────────────────────────────────────────
fig1, ax = plt.subplots(figsize=(5.5, 3.2))

ax.plot(ts, smooth(syn_n), color=SYN_COLOR, lw=1.8, label="Syntax (composite)")
ax.plot(ts, smooth(sem_n), color=SEM_COLOR, lw=1.8, label="Semantics (composite)",
        linestyle="--")

ax.set_xlabel(xlabel)
ax.set_ylabel("Normalised signal strength")
ax.set_xlim(ts.max(), ts.min())   # invert: noisy on left, clean on right
xticks = np.linspace(0, 2000, 6)
ax.set_xticks(xticks, [int(2000 - x) for x in xticks])
ax.set_ylim(-0.05, 1.15)
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.25))
ax.legend(loc="upper left")
ax.set_title("Syntax vs. Semantics: Signal Emergence During Denoising",
             fontsize=10, pad=6)
ax.grid(True, alpha=0.3)

fig1.tight_layout()
fig1.savefig(f"{OUTPUT_PATH}/fig1_composite_trajectories.png", bbox_inches="tight", dpi=200)
print("Saved fig1_composite_trajectories.pdf/.png")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Individual signals (2×3 grid, syntax top, semantics bottom)
# ─────────────────────────────────────────────────────────────────────────────
fig2, axes = plt.subplots(2, 3, figsize=(8, 4.5), sharey=False, sharex=True)

for col, (label, sig) in enumerate(syntax_signals.items()):
    ax = axes[1, col]
    ax.plot(ts, smooth(np.array(sig)), color=SYN_COLOR, lw=1.5)
    ax.set_title(label, fontsize=11)
    ax.set_xlim(ts.max(), ts.min())
    xticks = np.linspace(0, 2000, 5)
    ax.set_xticks(xticks, [int(2000 - x) for x in xticks])
    ax.set_xlabel("Timestep", fontsize=9)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(4, prune="both"))
    if col == 0:
        ax.set_ylabel("Signal value", fontsize=11)
    ax.grid(True, alpha=0.3)

for col, (label, sig) in enumerate(semantic_signals.items()):
    ax = axes[0, col]
    ax.plot(ts, smooth(np.array(sig)), color=SEM_COLOR, lw=1.5, linestyle="--")
    ax.set_title(label, fontsize=11)
    ax.set_xlim(ts.max(), ts.min())
    xticks = np.linspace(0, 2000, 5)
    ax.set_xticks(xticks, [int(2000 - x) for x in xticks])
    ax.set_xlabel("Timestep", fontsize=9)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(4, prune="both"))
    if col == 0:
        ax.set_ylabel("Signal value", fontsize=9)
    ax.grid(True, alpha=0.3)

# Row labels
for row, (label, color) in enumerate([("Semantic signals",  SEM_COLOR),
                                      ("Syntactic signals", SYN_COLOR)]):
    fig2.text(-0.01, 0.75 - row * 0.5, label, va="center", ha="left",
              fontsize=12, color=color, fontweight="bold", rotation=90)

fig2.suptitle("Individual Signal Trajectories During Denoising", fontsize=14, y=1.01)
fig2.subplots_adjust(left=0.8)
fig2.tight_layout()
fig2.savefig(f"{OUTPUT_PATH}/fig2_individual_signals.png", bbox_inches="tight", dpi=200)
print("Saved fig2_individual_signals.pdf/.png")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 2b
# ─────────────────────────────────────────────────────────────────────────────

# Build a matrix per signal: shape (n_sequences, n_timesteps)
def signal_matrix(key):
    return np.array([r[key] for r in all_records])
 
syntax_panels = [
    # ("POS entropy (inv.)",   "pos_entropy_inv",   SYN_COLOR),
    ("Dep. arc ratio",       "dep_arc_ratio",      SYN_COLOR),
    ("Parse tree depth",     "tree_depth",         SYN_COLOR),
    ("Bigram POS coherence", "bigram_coherence",   SYN_COLOR),
]
semantic_panels = [
    # ("Named entity density",   "entity_density",    SEM_COLOR),
    ("Lexical specificity",    "lexical_specificity",SEM_COLOR),
    ("TF-IDF sim. to output",  "tfidf_similarity",  SEM_COLOR),
    ("Type-token ratio",       "type_token_ratio",  SEM_COLOR),
]
 
# ── Plot ──────────────────────────────────────────────────────────────────────

SYN_COLOR  = "#2166AC"
SEM_COLOR  = "#D6604D"
SEQ_ALPHA  = 0.15       # opacity of individual sequence lines
SEQ_LW     = 0.9        # linewidth of individual sequence lines
MEAN_LW    = 2.0
SIGMA      = 0.8

fig, axes = plt.subplots(2, 4, figsize=(11, 4.8), sharex=True)
 
all_panels = [syntax_panels, semantic_panels]

def norm01_row(row):
    """Normalise a single sequence to [0, 1] using its own min/max."""
    lo, hi = np.nanmin(row), np.nanmax(row)
    if hi - lo < 1e-9:
        return np.zeros_like(row)
    return (row - lo) / (hi - lo)
 
def anchor_to_endpoint(row):
    """Shift a sequence so its clean-end value (index 0) is at 0.
    Preserves the shape and scale of the trajectory."""
    return np.array(row) - row[0]


for row_idx, panels in enumerate(all_panels):
    for col_idx, (title, key, color) in enumerate(panels):
        ax = axes[row_idx, col_idx]
        mat = signal_matrix(key)
 
        # Shift each sequence so its clean endpoint lands at 0
        anchored_mat = np.array([anchor_to_endpoint(row) for row in mat])
 
        # Individual sequence lines
        for seq_vals in anchored_mat:
            ax.plot(ts, smooth(seq_vals),
                    color=color, alpha=SEQ_ALPHA, linewidth=SEQ_LW,
                    zorder=1)
 
        # Mean of the anchored sequences
        mean_curve = np.nanmean(anchored_mat, axis=0)
        ax.plot(ts, smooth(mean_curve),
                color=color, linewidth=MEAN_LW,
                label="Mean", zorder=2)
 
        ax.set_title(title, fontsize=9)
        ax.set_xlim(ts.max(), ts.min())   # noisy on left, clean on right
        ax.yaxis.set_major_locator(ticker.MaxNLocator(4, prune="both"))
 
        if col_idx == 0:
            ax.set_ylabel("Signal value", fontsize=8)
        if row_idx == 1:
            ax.set_xlabel("Diffusion timestep\n(noisy → clean)", fontsize=8)
 
# Row labels on the left
fig.text(0.005, 0.74, "Syntactic", va="center", ha="left",
         fontsize=9, color=SYN_COLOR, fontweight="bold", rotation=90)
fig.text(0.005, 0.27, "Semantic", va="center", ha="left",
         fontsize=9, color=SEM_COLOR, fontweight="bold", rotation=90)
 
# Single legend entry for the mean line
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color="gray", linewidth=MEAN_LW, label="Mean"),
    Line2D([0], [0], color="gray", linewidth=SEQ_LW,
           alpha=0.4, label="Individual sequences"),
]
fig.legend(handles=legend_elements, loc="upper center",
           ncol=2, fontsize=9, frameon=False,
           bbox_to_anchor=(0.5, 1.02))
 
fig.suptitle("Individual Signal Trajectories During Denoising",
             fontsize=11, y=1.06)
fig.tight_layout()
fig.savefig(f"{OUTPUT_PATH}/fig2b_individual_signals.png", bbox_inches="tight", dpi=200)
print("Saved fig2b_individual_signals.pdf/.png")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Syntax lead: (syntax − semantics) over time
# ─────────────────────────────────────────────────────────────────────────────
fig3, ax = plt.subplots(figsize=(5.5, 3.0))

diff = smooth(syn_n - sem_n)
ax.axhline(0, color="black", lw=0.7, linestyle=":")
ax.fill_between(ts, diff, 0, where=(diff >= 0),
                color=SYN_COLOR, alpha=0.25, label="Syntax leads")
ax.fill_between(ts, diff, 0, where=(diff < 0),
                color=SEM_COLOR, alpha=0.25, label="Semantics leads")
ax.plot(ts, diff, color="black", lw=1.2)

ax.set_xlabel(xlabel)
ax.set_ylabel("Syntax − Semantics")
ax.set_xlim(ts.max(), ts.min())
ax.legend(loc="lower left")
ax.set_title("Syntax Lead over Semantics During Denoising", fontsize=10, pad=6)

fig3.tight_layout()
fig3.savefig(f"{OUTPUT_PATH}/fig3_syntax_lead.png", bbox_inches="tight", dpi=200)
print("Saved fig3_syntax_lead.pdf/.png")

# ─────────────────────────────────────────────────────────────────────────────
# Print emergence midpoints
# ─────────────────────────────────────────────────────────────────────────────
def midpoint(sig, ts):
    lo, hi = sig.min(), sig.max()
    mid = (lo + hi) / 2
    idx = np.where(sig >= mid)[0]
    return ts[idx[0]] if len(idx) else None

# Note: ts is in original order (0=clean, 1999=noisy), so higher ts = noisier.
# A signal reaching its midpoint at a *higher* timestep = emerges *earlier* in denoising.
syn_mid = midpoint(syn_composite, ts)
sem_mid = midpoint(sem_composite, ts)
print(f"\nSyntax  50%-emergence at t={syn_mid}  (higher t = earlier in denoising)")
print(f"Semantic 50%-emergence at t={sem_mid}")
if syn_mid is not None and sem_mid is not None:
    if syn_mid > sem_mid:
        print("→ Syntax emerges earlier. Hypothesis SUPPORTED.")
    else:
        print("→ Semantics emerges earlier (or equal). Hypothesis NOT supported.")