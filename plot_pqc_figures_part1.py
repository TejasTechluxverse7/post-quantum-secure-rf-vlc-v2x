"""
PQC Publication-Quality Plots — Part 1 (Figures 1–15)
Run after generating Final_Dataset_with_PQC.csv
"""
import warnings, os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.stats import gaussian_kde

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ── Output directory ──────────────────────────────────────────────────────────
OUT = "PQC_Figures"
os.makedirs(OUT, exist_ok=True)

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {name}")

# ── Load dataset ──────────────────────────────────────────────────────────────
CSV = "Final_Dataset_with_PQC.csv"
print(f"Loading {CSV} …")
df = pd.read_csv(CSV)
print(f"  Shape: {df.shape}")

# ── Scheme definitions ────────────────────────────────────────────────────────
SNAMES = [
    "PQC_MLKEM_MLDSA",
    "ECC_ECDSA",
    "RSA2048",
    "PQC_KYBER_FALCON",
    "PQC_KYBER_SPHINCS",
]
LABELS = {
    "PQC_MLKEM_MLDSA":   "ML-KEM+ML-DSA\n(Proposed)",
    "ECC_ECDSA":         "ECC+ECDSA",
    "RSA2048":           "RSA-2048",
    "PQC_KYBER_FALCON":  "Kyber+Falcon",
    "PQC_KYBER_SPHINCS": "Kyber+SPHINCS+",
}
SHORT = {s: l.replace("\n", " ") for s, l in LABELS.items()}
PALETTE = ["#2E86AB", "#E84855", "#F4A261", "#6A994E", "#9B5DE5"]
COLORS  = {s: PALETTE[i] for i, s in enumerate(SNAMES)}

def col(scheme, metric):
    return f"{scheme}_{metric}"

def scheme_series(metric):
    return {s: df[col(s, metric)].values for s in SNAMES}

def scheme_mean(metric):
    return {s: df[col(s, metric)].mean() for s in SNAMES}

def add_value_labels(ax, bars, fmt="{:.3f}", offset=0.002, fontsize=9, rotation=0):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + offset, fmt.format(h),
                ha="center", va="bottom", fontsize=fontsize, rotation=rotation)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — Grouped Bar: Total Crypto Time, Secure Delay, Secure Throughput
# ─────────────────────────────────────────────────────────────────────────────
print("\nFigure 1 …")
metrics1 = {
    "Avg Total Crypto Time (ms)":     {s: df[col(s,"T_crypto_ms")].mean()        for s in SNAMES},
    "Avg Secure Delay (ms)":          {s: df[col(s,"SecureDelay_ms")].mean()      for s in SNAMES},
    "Avg Secure Throughput (Mbps)":   {s: df[col(s,"SecureThroughput_bps")].mean()/1e6 for s in SNAMES},
}
sds1 = {
    "Avg Total Crypto Time (ms)":     {s: df[col(s,"T_crypto_ms")].std()          for s in SNAMES},
    "Avg Secure Delay (ms)":          {s: df[col(s,"SecureDelay_ms")].std()        for s in SNAMES},
    "Avg Secure Throughput (Mbps)":   {s: df[col(s,"SecureThroughput_bps")].std()/1e6 for s in SNAMES},
}
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Figure 1: Performance Metrics Comparison Across Cryptographic Schemes",
             fontsize=15, fontweight="bold", y=1.02)
for ax, (ylabel, vals) in zip(axes, metrics1.items()):
    sdevs = sds1[ylabel]
    x = np.arange(len(SNAMES))
    bars = ax.bar(x, [vals[s] for s in SNAMES],
                  yerr=[sdevs[s] for s in SNAMES],
                  color=PALETTE, width=0.6, capsize=4, edgecolor="black", linewidth=0.6,
                  error_kw={"elinewidth": 1.2})
    ax.set_xticks(x); ax.set_xticklabels([LABELS[s] for s in SNAMES], fontsize=9)
    ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=0.3)
    ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig01_Performance_Metrics")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — Grouped Bar: Security Score & Crypto Utility
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 2 …")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Figure 2: Security Score and Crypto Utility", fontsize=15, fontweight="bold")
for ax, metric, ylabel in zip(axes,
        ["SecurityScore", "CryptoUtility"],
        ["Mean Security Score", "Mean Crypto Utility"]):
    means = [df[col(s, metric)].mean() for s in SNAMES]
    errs  = [df[col(s, metric)].std()  for s in SNAMES]
    x = np.arange(len(SNAMES))
    bars = ax.bar(x, means, yerr=errs, color=PALETTE, width=0.6, capsize=4,
                  edgecolor="black", linewidth=0.6, error_kw={"elinewidth": 1.2})
    ax.set_xticks(x); ax.set_xticklabels([LABELS[s] for s in SNAMES], fontsize=9)
    ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=0.3)
    ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig02_Security_Utility")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — Grouped Bar: Overhead Metrics
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 3 …")
overhead_metrics = {
    "Crypto Overhead":     "CryptoOverhead",
    "Memory Overhead":     "MemoryOverhead",
    "Bandwidth Overhead":  "BandwidthOverhead",
    "Time Overhead":       "TimeOverhead",
}
fig, axes = plt.subplots(1, 4, figsize=(22, 6))
fig.suptitle("Figure 3: Overhead Metrics Across Cryptographic Schemes", fontsize=15, fontweight="bold")
for ax, (label, metric) in zip(axes, overhead_metrics.items()):
    means = []
    for s in SNAMES:
        c = col(s, metric)
        if c in df.columns:
            means.append(df[c].mean())
        else:
            means.append(0.0)
    x = np.arange(len(SNAMES))
    ax.bar(x, means, color=PALETTE, width=0.6, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels([LABELS[s] for s in SNAMES], fontsize=8)
    ax.set_ylabel(label); ax.grid(axis="y", alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig03_Overhead_Metrics")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 — Grouped Bar: Energy Consumption
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 4 …")
fig, ax = plt.subplots(figsize=(12, 6))
means = [df[col(s, "E_total_uJ")].mean() for s in SNAMES]
errs  = [df[col(s, "E_total_uJ")].std()  for s in SNAMES]
x = np.arange(len(SNAMES))
bars = ax.bar(x, means, yerr=errs, color=PALETTE, width=0.6, capsize=5,
              edgecolor="black", linewidth=0.7, error_kw={"elinewidth": 1.5})
ax.set_xticks(x); ax.set_xticklabels([LABELS[s] for s in SNAMES])
ax.set_ylabel("Average Energy Consumption (μJ)")
ax.set_title("Figure 4: Energy Consumption per Cryptographic Scheme", fontweight="bold")
ax.grid(axis="y", alpha=0.3); ax.set_facecolor("white")
for bar, m in zip(bars, means):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(means)*0.01,
            f"{m:.2f}", ha="center", fontsize=9)
plt.tight_layout()
save(fig, "Fig04_Energy_Consumption")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5 — Grouped Bar: CPU Utilization & Memory Used
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 5 …")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Figure 5: CPU Utilization and Memory Usage", fontsize=15, fontweight="bold")
for ax, metric, ylabel in zip(axes,
        ["CPUUtilization", "MemoryUsed_B"],
        ["Mean CPU Utilization (%)", "Mean Memory Used (B)"]):
    means = [df[col(s, metric)].mean() for s in SNAMES]
    errs  = [df[col(s, metric)].std()  for s in SNAMES]
    x = np.arange(len(SNAMES))
    ax.bar(x, means, yerr=errs, color=PALETTE, width=0.6, capsize=4,
           edgecolor="black", linewidth=0.6, error_kw={"elinewidth": 1.2})
    ax.set_xticks(x); ax.set_xticklabels([LABELS[s] for s in SNAMES], fontsize=9)
    ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig05_CPU_Memory")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 6 — Grouped Bar: Security Submetric Scores
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 6 …")
submetrics = {
    "Authentication":     "AuthenticationScore",
    "Confidentiality":    "ConfidentialityScore",
    "Integrity":          "IntegrityScore",
    "Replay Resistance":  "ReplayResistanceScore",
    "Physical Security":  "PhysicalSecurityScore",
    "Key Security":       "KeySecurityScore",
}
x = np.arange(len(SNAMES))
width = 0.13
fig, ax = plt.subplots(figsize=(18, 7))
sm_colors = plt.cm.tab10(np.linspace(0, 0.9, len(submetrics)))
for i, (label, metric) in enumerate(submetrics.items()):
    means = [df[col(s, metric)].mean() for s in SNAMES]
    offset = (i - len(submetrics)/2 + 0.5) * width
    ax.bar(x + offset, means, width=width*0.9, color=sm_colors[i],
           label=label, edgecolor="black", linewidth=0.5)
ax.set_xticks(x); ax.set_xticklabels([LABELS[s] for s in SNAMES])
ax.set_ylabel("Mean Score"); ax.set_ylim(0, 1.15)
ax.set_title("Figure 6: Security Submetric Scores Across Cryptographic Schemes", fontweight="bold")
ax.legend(loc="upper right", ncol=3); ax.grid(axis="y", alpha=0.3)
ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig06_Security_Submetrics")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 7 — Horizontal Bar: Crypto Utility Ranking
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 7 …")
utility_means = {s: df[col(s,"CryptoUtility")].mean() for s in SNAMES}
sorted_schemes = sorted(utility_means, key=utility_means.get)
fig, ax = plt.subplots(figsize=(12, 6))
y = np.arange(len(sorted_schemes))
vals = [utility_means[s] for s in sorted_schemes]
colors_sorted = [COLORS[s] for s in sorted_schemes]
bars = ax.barh(y, vals, color=colors_sorted, edgecolor="black", linewidth=0.7, height=0.6)
ax.set_yticks(y); ax.set_yticklabels([SHORT[s] for s in sorted_schemes])
ax.set_xlabel("Average Crypto Utility")
ax.set_title("Figure 7: Cryptographic Schemes Ranked by Utility (Highest on Top)", fontweight="bold")
for bar, v in zip(bars, vals):
    ax.text(v + 0.001, bar.get_y()+bar.get_height()/2, f"{v:.4f}",
            va="center", fontsize=10)
ax.grid(axis="x", alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig07_Utility_Ranking")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 8 — Box Plot: Total Crypto Time
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 8 …")
fig, ax = plt.subplots(figsize=(13, 7))
data_box = [df[col(s,"T_crypto_ms")].values for s in SNAMES]
bp = ax.boxplot(data_box, patch_artist=True, notch=False,
                medianprops={"color":"black","linewidth":2},
                flierprops={"marker":"o","markersize":3,"alpha":0.4},
                whiskerprops={"linewidth":1.2},
                capprops={"linewidth":1.2})
for patch, color in zip(bp["boxes"], PALETTE):
    patch.set_facecolor(color); patch.set_alpha(0.8)
ax.set_xticks(range(1, len(SNAMES)+1))
ax.set_xticklabels([LABELS[s] for s in SNAMES])
ax.set_ylabel("Total Crypto Time (ms)")
ax.set_title("Figure 8: Distribution of Total Crypto Time per Scheme", fontweight="bold")
ax.grid(axis="y", alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig08_BoxPlot_CryptoTime")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 9 — Box Plot: Secure Delay
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 9 …")
fig, ax = plt.subplots(figsize=(13, 7))
data_box = [df[col(s,"SecureDelay_ms")].values for s in SNAMES]
bp = ax.boxplot(data_box, patch_artist=True, notch=False,
                medianprops={"color":"black","linewidth":2},
                flierprops={"marker":"o","markersize":3,"alpha":0.4})
for patch, color in zip(bp["boxes"], PALETTE):
    patch.set_facecolor(color); patch.set_alpha(0.8)
ax.set_xticks(range(1, len(SNAMES)+1))
ax.set_xticklabels([LABELS[s] for s in SNAMES])
ax.set_ylabel("Secure Delay (ms)")
ax.set_title("Figure 9: Distribution of Secure Delay per Scheme", fontweight="bold")
ax.grid(axis="y", alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig09_BoxPlot_SecureDelay")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 10 — Box Plot: Secure Throughput
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 10 …")
fig, ax = plt.subplots(figsize=(13, 7))
data_box = [df[col(s,"SecureThroughput_bps")].values/1e6 for s in SNAMES]
bp = ax.boxplot(data_box, patch_artist=True, notch=False,
                medianprops={"color":"black","linewidth":2},
                flierprops={"marker":"o","markersize":3,"alpha":0.4})
for patch, color in zip(bp["boxes"], PALETTE):
    patch.set_facecolor(color); patch.set_alpha(0.8)
ax.set_xticks(range(1, len(SNAMES)+1))
ax.set_xticklabels([LABELS[s] for s in SNAMES])
ax.set_ylabel("Secure Throughput (Mbps)")
ax.set_title("Figure 10: Distribution of Secure Throughput per Scheme", fontweight="bold")
ax.grid(axis="y", alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig10_BoxPlot_SecureThroughput")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 11 — Violin Plot: Security Score
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 11 …")
fig, ax = plt.subplots(figsize=(13, 7))
parts = ax.violinplot([df[col(s,"SecurityScore")].values for s in SNAMES],
                      positions=range(1, len(SNAMES)+1),
                      showmeans=True, showmedians=True, showextrema=True)
for i, (pc, color) in enumerate(zip(parts["bodies"], PALETTE)):
    pc.set_facecolor(color); pc.set_alpha(0.75)
for key in ["cmeans","cmedians","cbars","cmins","cmaxes"]:
    if key in parts:
        parts[key].set_color("black"); parts[key].set_linewidth(1.5)
ax.set_xticks(range(1, len(SNAMES)+1))
ax.set_xticklabels([LABELS[s] for s in SNAMES])
ax.set_ylabel("Security Score")
ax.set_title("Figure 11: Distribution of Security Score (Violin Plot)", fontweight="bold")
ax.grid(axis="y", alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig11_Violin_SecurityScore")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 12 — Violin Plot: Crypto Overhead
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 12 …")
fig, ax = plt.subplots(figsize=(13, 7))
parts = ax.violinplot([df[col(s,"CryptoOverhead")].values for s in SNAMES],
                      positions=range(1, len(SNAMES)+1),
                      showmeans=True, showmedians=True, showextrema=True)
for pc, color in zip(parts["bodies"], PALETTE):
    pc.set_facecolor(color); pc.set_alpha(0.75)
for key in ["cmeans","cmedians","cbars","cmins","cmaxes"]:
    if key in parts:
        parts[key].set_color("black"); parts[key].set_linewidth(1.5)
ax.set_xticks(range(1, len(SNAMES)+1))
ax.set_xticklabels([LABELS[s] for s in SNAMES])
ax.set_ylabel("Crypto Overhead")
ax.set_title("Figure 12: Distribution of Crypto Overhead (Violin Plot)", fontweight="bold")
ax.grid(axis="y", alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig12_Violin_CryptoOverhead")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 13 — Scatter: Crypto Overhead vs Security Score + trend
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 13 …")
fig, ax = plt.subplots(figsize=(12, 7))
handles = []
all_x, all_y = [], []
SAMPLE = 500
for s in SNAMES:
    xv = df[col(s,"CryptoOverhead")].values
    yv = df[col(s,"SecurityScore")].values
    idx = np.random.choice(len(xv), min(SAMPLE,len(xv)), replace=False)
    ax.scatter(xv[idx], yv[idx], color=COLORS[s], alpha=0.4, s=15, label=SHORT[s])
    all_x.extend(xv); all_y.extend(yv)
    handles.append(mpatches.Patch(color=COLORS[s], label=SHORT[s]))
all_x = np.array(all_x); all_y = np.array(all_y)
m, b, r, p, se = stats.linregress(all_x, all_y)
xfit = np.linspace(all_x.min(), all_x.max(), 200)
ax.plot(xfit, m*xfit+b, "k--", linewidth=2, label=f"Trend (R²={r**2:.3f})")
ax.set_xlabel("Crypto Overhead"); ax.set_ylabel("Security Score")
ax.set_title("Figure 13: Crypto Overhead vs Security Score", fontweight="bold")
ax.legend(handles=handles+[plt.Line2D([0],[0],color="k",ls="--",label=f"Trend R²={r**2:.3f}")],
          fontsize=9)
ax.grid(alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig13_Scatter_Overhead_Security")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 14 — Scatter: Secure Delay vs Secure Throughput
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 14 …")
fig, ax = plt.subplots(figsize=(12, 7))
for s in SNAMES:
    xv = df[col(s,"SecureDelay_ms")].values
    yv = df[col(s,"SecureThroughput_bps")].values/1e6
    idx = np.random.choice(len(xv), min(SAMPLE,len(xv)), replace=False)
    ax.scatter(xv[idx], yv[idx], color=COLORS[s], alpha=0.4, s=15, label=SHORT[s])
ax.set_xlabel("Secure Delay (ms)"); ax.set_ylabel("Secure Throughput (Mbps)")
ax.set_title("Figure 14: Secure Delay vs Secure Throughput", fontweight="bold")
ax.legend(fontsize=9); ax.grid(alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig14_Scatter_Delay_Throughput")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 15 — Scatter: Energy Consumption vs Crypto Utility
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 15 …")
fig, ax = plt.subplots(figsize=(12, 7))
for s in SNAMES:
    xv = df[col(s,"E_total_uJ")].values
    yv = df[col(s,"CryptoUtility")].values
    idx = np.random.choice(len(xv), min(SAMPLE,len(xv)), replace=False)
    ax.scatter(xv[idx], yv[idx], color=COLORS[s], alpha=0.4, s=15, label=SHORT[s])
ax.set_xlabel("Energy Consumption (μJ)"); ax.set_ylabel("Crypto Utility")
ax.set_title("Figure 15: Energy Consumption vs Crypto Utility", fontweight="bold")
ax.legend(fontsize=9); ax.grid(alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig15_Scatter_Energy_Utility")

print("\n✓ Part 1 complete — Figures 1–15 saved to", OUT)
