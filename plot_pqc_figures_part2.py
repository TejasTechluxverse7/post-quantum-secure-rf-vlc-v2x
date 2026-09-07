"""
PQC Publication-Quality Plots — Part 2 (Figures 16–30)
Run after generating Final_Dataset_with_PQC.csv
"""
import warnings, os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from math import pi

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OUT = "PQC_Figures"
os.makedirs(OUT, exist_ok=True)

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {name}")

CSV = "Final_Dataset_with_PQC.csv"
print(f"Loading {CSV} …")
df = pd.read_csv(CSV)
print(f"  Shape: {df.shape}")

SNAMES = ["PQC_MLKEM_MLDSA","ECC_ECDSA","RSA2048","PQC_KYBER_FALCON","PQC_KYBER_SPHINCS"]
LABELS = {
    "PQC_MLKEM_MLDSA":   "ML-KEM+ML-DSA\n(Proposed)",
    "ECC_ECDSA":         "ECC+ECDSA",
    "RSA2048":           "RSA-2048",
    "PQC_KYBER_FALCON":  "Kyber+Falcon",
    "PQC_KYBER_SPHINCS": "Kyber+SPHINCS+",
}
SHORT = {s: l.replace("\n"," ") for s,l in LABELS.items()}
PALETTE = ["#2E86AB","#E84855","#F4A261","#6A994E","#9B5DE5"]
COLORS  = {s: PALETTE[i] for i,s in enumerate(SNAMES)}

def col(s, m): return f"{s}_{m}"

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 16 — Correlation Heatmap
# ─────────────────────────────────────────────────────────────────────────────
print("\nFigure 16 …")
corr_metrics = {
    "SecurityScore":   "PQC_MLKEM_MLDSA_SecurityScore",
    "CryptoUtility":   "PQC_MLKEM_MLDSA_CryptoUtility",
    "TimeOverhead":    "PQC_MLKEM_MLDSA_TimeOverhead",
    "MemoryOverhead":  "PQC_MLKEM_MLDSA_MemoryOverhead",
    "BandwidthOH":     "PQC_MLKEM_MLDSA_BandwidthOverhead",
    "SecureDelay":     "PQC_MLKEM_MLDSA_SecureDelay_ms",
    "SecureTput":      "PQC_MLKEM_MLDSA_SecureThroughput_bps",
    "CPUUtil":         "PQC_MLKEM_MLDSA_CPUUtilization",
    "Energy":          "PQC_MLKEM_MLDSA_E_total_uJ",
    "CryptoOverhead":  "PQC_MLKEM_MLDSA_CryptoOverhead",
}
corr_df = pd.DataFrame({k: df[v].values for k,v in corr_metrics.items()})
corr_mat = corr_df.corr(method="pearson")
fig, ax = plt.subplots(figsize=(12, 10))
mask = np.zeros_like(corr_mat, dtype=bool)
sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdYlGn", vmin=-1, vmax=1,
            ax=ax, linewidths=0.5, annot_kws={"size":10}, square=True)
ax.set_title("Figure 16: Pearson Correlation Heatmap of Key Metrics", fontweight="bold", pad=15)
plt.tight_layout()
save(fig, "Fig16_Correlation_Heatmap")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 17 — Radar (Spider) Chart
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 17 …")
radar_metrics = {
    "Security":    ("SecurityScore",         False),
    "Utility":     ("CryptoUtility",         False),
    "Energy":      ("E_total_uJ",            True),
    "Delay":       ("SecureDelay_ms",        True),
    "Throughput":  ("SecureThroughput_bps",  False),
    "Memory":      ("MemoryUsed_B",          True),
    "Overhead":    ("CryptoOverhead",        True),
}
cats = list(radar_metrics.keys())
N = len(cats)
angles = [n/float(N)*2*pi for n in range(N)]
angles += angles[:1]

raw = {}
for s in SNAMES:
    row = []
    for cat,(met,invert) in radar_metrics.items():
        v = df[col(s,met)].mean()
        row.append((v, invert))
    raw[s] = row

# Normalize per metric across schemes
norm_vals = {}
for i,(cat,(met,invert)) in enumerate(radar_metrics.items()):
    vals = np.array([raw[s][i][0] for s in SNAMES])
    mn, mx = vals.min(), vals.max()
    rng = mx - mn + 1e-12
    for s in SNAMES:
        nv = (raw[s][i][0] - mn) / rng
        if invert: nv = 1 - nv
        if s not in norm_vals: norm_vals[s] = []
        norm_vals[s].append(nv)

fig, ax = plt.subplots(figsize=(10,10), subplot_kw=dict(polar=True))
for s,color in zip(SNAMES, PALETTE):
    vals = norm_vals[s] + norm_vals[s][:1]
    ax.plot(angles, vals, color=color, linewidth=2, label=SHORT[s])
    ax.fill(angles, vals, color=color, alpha=0.12)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(cats, fontsize=12)
ax.set_ylim(0,1)
ax.set_title("Figure 17: Radar Chart — Normalized Performance Metrics", fontweight="bold", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35,1.15), fontsize=10)
ax.set_facecolor("white"); fig.patch.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig17_Radar_Chart")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 18 — Pie Chart: Selected_Crypto distribution
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 18 …")
crypto_map = {
    "PQC_MLKEM_MLDSA":   "ML-KEM+ML-DSA (Proposed)",
    "ECC_ECDSA":         "ECC+ECDSA",
    "RSA2048":           "RSA-2048",
    "PQC_KYBER_FALCON":  "Kyber+Falcon",
    "PQC_KYBER_SPHINCS": "Kyber+SPHINCS+",
}
counts = df["Selected_Crypto"].value_counts()
labels_pie = [crypto_map.get(k,k) for k in counts.index]
colors_pie  = [COLORS.get(k, "#999999") for k in counts.index]
fig, ax = plt.subplots(figsize=(10,8))
wedges, texts, autotexts = ax.pie(counts.values, labels=labels_pie, colors=colors_pie,
                                   autopct="%1.1f%%", startangle=140, pctdistance=0.8,
                                   wedgeprops={"edgecolor":"white","linewidth":1.5})
for at in autotexts: at.set_fontsize(11)
ax.set_title("Figure 18: Distribution of Selected Cryptographic Scheme", fontweight="bold")
fig.patch.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig18_Pie_SelectedCrypto")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 19 — Pie Chart: Selected_Link_Sec
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 19 …")
link_counts = df["Selected_Link_Sec"].value_counts()
link_colors = {"RF":"#2E86AB","VLC":"#E84855","Hybrid":"#F4A261"}
lc = [link_colors.get(k,"#999999") for k in link_counts.index]
fig, ax = plt.subplots(figsize=(9,7))
wedges, texts, autotexts = ax.pie(link_counts.values, labels=link_counts.index, colors=lc,
                                   autopct="%1.1f%%", startangle=90, pctdistance=0.8,
                                   wedgeprops={"edgecolor":"white","linewidth":1.5})
for at in autotexts: at.set_fontsize(12)
ax.set_title("Figure 19: Distribution of Selected Link (Security-Aware)", fontweight="bold")
fig.patch.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig19_Pie_SelectedLinkSec")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 20 — Count Plot: Selected_Link vs Selected_Link_Sec
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 20 …")
fig, axes = plt.subplots(1, 2, figsize=(14,6))
fig.suptitle("Figure 20: Link Selection — Before vs After PQC Integration", fontweight="bold")
for ax, col_name, title in zip(axes,
        ["Selected_Link","Selected_Link_Sec"],
        ["Original Link Selection","Secure Link Selection (PQC-Aware)"]):
    vc = df[col_name].value_counts()
    link_pal = [link_colors.get(k,"#999") for k in vc.index]
    bars = ax.bar(vc.index, vc.values, color=link_pal, edgecolor="black", linewidth=0.7, width=0.5)
    ax.set_title(title); ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.3); ax.set_facecolor("white")
    for bar, v in zip(bars, vc.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+10, str(v), ha="center", fontsize=10)
plt.tight_layout()
save(fig, "Fig20_CountPlot_LinkSelection")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 21 — Stacked Bar: Security Submetric Contributions
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 21 …")
sub_metrics = ["AuthenticationScore","IntegrityScore","ReplayResistanceScore",
               "ConfidentialityScore","KeySecurityScore","PhysicalSecurityScore"]
sub_labels  = ["Authentication","Integrity","Replay Resistance","Confidentiality","Key Security","Physical Security"]
sub_colors  = plt.cm.Set2(np.linspace(0,1,len(sub_metrics)))

fig, ax = plt.subplots(figsize=(14,7))
x = np.arange(len(SNAMES))
bottoms = np.zeros(len(SNAMES))
for sm, sl, sc in zip(sub_metrics, sub_labels, sub_colors):
    means = np.array([df[col(s,sm)].mean() for s in SNAMES])
    ax.bar(x, means, bottom=bottoms, color=sc, label=sl, edgecolor="white", linewidth=0.5, width=0.6)
    bottoms += means
ax.set_xticks(x); ax.set_xticklabels([LABELS[s] for s in SNAMES])
ax.set_ylabel("Cumulative Score")
ax.set_title("Figure 21: Stacked Security Submetric Contributions per Scheme", fontweight="bold")
ax.legend(loc="upper right", ncol=2); ax.grid(axis="y", alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig21_Stacked_Security")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 22-24 — CDF Plots
# ─────────────────────────────────────────────────────────────────────────────
def plot_cdf(metric, ylabel, fignum, fname, scale=1.0):
    print(f"Figure {fignum} …")
    fig, ax = plt.subplots(figsize=(12,7))
    for s, color in zip(SNAMES, PALETTE):
        data = np.sort(df[col(s,metric)].values) * scale
        cdf  = np.arange(1, len(data)+1) / len(data)
        ax.plot(data, cdf, color=color, linewidth=2, label=SHORT[s])
    ax.set_xlabel(ylabel); ax.set_ylabel("Cumulative Probability")
    ax.set_title(f"Figure {fignum}: CDF of {ylabel}", fontweight="bold")
    ax.legend(fontsize=9); ax.grid(alpha=0.3); ax.set_facecolor("white")
    plt.tight_layout()
    save(fig, fname)

plot_cdf("T_crypto_ms",        "Total Crypto Time (ms)",        22, "Fig22_CDF_CryptoTime")
plot_cdf("SecurityScore",      "Security Score",                 23, "Fig23_CDF_SecurityScore")
plot_cdf("SecureDelay_ms",     "Secure Delay (ms)",              24, "Fig24_CDF_SecureDelay")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 25 — Histogram + KDE: Security Score
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 25 …")
fig, axes = plt.subplots(2, 3, figsize=(18,10))
fig.suptitle("Figure 25: Security Score Distribution per Scheme (Histogram + KDE)", fontweight="bold")
axes = axes.flatten()
for ax, s, color in zip(axes, SNAMES, PALETTE):
    data = df[col(s,"SecurityScore")].values
    ax.hist(data, bins=40, color=color, alpha=0.5, density=True, edgecolor="white")
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(data)
    xr = np.linspace(data.min(), data.max(), 300)
    ax.plot(xr, kde(xr), color=color, linewidth=2.5)
    ax.axvline(data.mean(), color="black", ls="--", linewidth=1.5, label=f"μ={data.mean():.3f}")
    ax.set_title(SHORT[s], fontsize=11); ax.set_xlabel("Security Score"); ax.set_ylabel("Density")
    ax.legend(fontsize=9); ax.grid(alpha=0.3); ax.set_facecolor("white")
if len(SNAMES) < len(axes):
    for ax in axes[len(SNAMES):]: ax.set_visible(False)
plt.tight_layout()
save(fig, "Fig25_Hist_KDE_SecurityScore")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 26 — Histogram + KDE: Crypto Utility
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 26 …")
fig, axes = plt.subplots(2, 3, figsize=(18,10))
fig.suptitle("Figure 26: Crypto Utility Distribution per Scheme (Histogram + KDE)", fontweight="bold")
axes = axes.flatten()
for ax, s, color in zip(axes, SNAMES, PALETTE):
    from scipy.stats import gaussian_kde
    data = df[col(s,"CryptoUtility")].values
    ax.hist(data, bins=40, color=color, alpha=0.5, density=True, edgecolor="white")
    kde = gaussian_kde(data)
    xr = np.linspace(data.min(), data.max(), 300)
    ax.plot(xr, kde(xr), color=color, linewidth=2.5)
    ax.axvline(data.mean(), color="black", ls="--", linewidth=1.5, label=f"μ={data.mean():.4f}")
    ax.set_title(SHORT[s], fontsize=11); ax.set_xlabel("Crypto Utility"); ax.set_ylabel("Density")
    ax.legend(fontsize=9); ax.grid(alpha=0.3); ax.set_facecolor("white")
if len(SNAMES) < len(axes):
    for ax in axes[len(SNAMES):]: ax.set_visible(False)
plt.tight_layout()
save(fig, "Fig26_Hist_KDE_CryptoUtility")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 27 — Parallel Coordinates
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 27 …")
pc_metrics = {
    "Security":   "SecurityScore",
    "Delay":      "SecureDelay_ms",
    "Throughput": "SecureThroughput_bps",
    "Overhead":   "CryptoOverhead",
    "Memory":     "MemoryUsed_B",
    "Energy":     "E_total_uJ",
    "CPU":        "CPUUtilization",
}
pc_invert = {"Delay","Overhead","Memory","Energy"}
SAMPLE_PC = 200
fig, ax = plt.subplots(figsize=(16,7))
pc_cats = list(pc_metrics.keys())
n_axes = len(pc_cats)
x_pos = list(range(n_axes))

for s, color in zip(SNAMES, PALETTE):
    idx = np.random.choice(len(df), min(SAMPLE_PC, len(df)), replace=False)
    rows = []
    for cat, met in pc_metrics.items():
        vals_all = np.concatenate([df[col(ss,met)].values for ss in SNAMES])
        mn, mx = vals_all.min(), vals_all.max()
        nv = (df[col(s,met)].values[idx] - mn) / (mx - mn + 1e-12)
        if cat in pc_invert: nv = 1 - nv
        rows.append(nv)
    rows = np.array(rows)
    for j in range(rows.shape[1]):
        ax.plot(x_pos, rows[:,j], color=color, alpha=0.12, linewidth=0.8)
    mean_row = rows.mean(axis=1)
    ax.plot(x_pos, mean_row, color=color, linewidth=3, label=SHORT[s])

ax.set_xticks(x_pos); ax.set_xticklabels(pc_cats, fontsize=12)
ax.set_ylabel("Normalized Value (higher = better)")
ax.set_title("Figure 27: Parallel Coordinates — Multi-Metric Scheme Comparison", fontweight="bold")
ax.legend(loc="upper right", fontsize=9); ax.grid(axis="x", alpha=0.4)
ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig27_Parallel_Coordinates")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 28 — Pair Plot
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 28 …")
SAMPLE_PAIR = 300
pair_metrics = ["SecurityScore","CryptoUtility","SecureDelay_ms","SecureThroughput_bps","CryptoOverhead"]
pair_rename  = ["Security","Utility","Delay(ms)","Throughput(bps)","Overhead"]
frames = []
for s in SNAMES:
    idx = np.random.choice(len(df), min(SAMPLE_PAIR, len(df)), replace=False)
    sub = {pair_rename[i]: df[col(s,m)].values[idx] for i,m in enumerate(pair_metrics)}
    sub["Scheme"] = SHORT[s]
    frames.append(pd.DataFrame(sub))
pair_df = pd.concat(frames, ignore_index=True)
g = sns.pairplot(pair_df, hue="Scheme", palette={SHORT[s]:COLORS[s] for s in SNAMES},
                 plot_kws={"alpha":0.35, "s":10}, diag_kind="kde", corner=False)
g.fig.suptitle("Figure 28: Pair Plot of Key Metrics by Scheme", fontweight="bold", y=1.02)
g.fig.patch.set_facecolor("white")
save(g.fig, "Fig28_Pair_Plot")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 29 — Feature Importance (Random Forest)
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 29 …")
feature_cols = [c for c in df.columns if any(s+"_" in c for s in SNAMES)]
feature_cols = [c for c in feature_cols if df[c].dtype in [np.float64, np.float32, np.int64, np.int32]]
feature_cols = feature_cols[:80]

le = LabelEncoder()
y_rf = le.fit_transform(df["Selected_Crypto"].values)
X_rf = df[feature_cols].fillna(0).values

print(f"  Training RF on {X_rf.shape} …")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=8)
rf.fit(X_rf, y_rf)
importances = rf.feature_importances_
top20_idx = np.argsort(importances)[::-1][:20]
top20_names = [feature_cols[i].replace("PQC_MLKEM_MLDSA_","MLKEM.").replace("ECC_ECDSA_","ECC.")
                              .replace("RSA2048_","RSA.").replace("PQC_KYBER_FALCON_","KFalcon.")
                              .replace("PQC_KYBER_SPHINCS_","KSPH.") for i in top20_idx]
top20_vals  = importances[top20_idx]

fig, ax = plt.subplots(figsize=(13,9))
y_pos = np.arange(len(top20_names))[::-1]
bars = ax.barh(y_pos, top20_vals, color=plt.cm.viridis(np.linspace(0.2,0.9,20)),
               edgecolor="black", linewidth=0.5, height=0.7)
ax.set_yticks(y_pos); ax.set_yticklabels(top20_names, fontsize=9)
ax.set_xlabel("Feature Importance")
ax.set_title("Figure 29: Top 20 Feature Importances (Random Forest → Selected_Crypto)", fontweight="bold")
ax.grid(axis="x", alpha=0.3); ax.set_facecolor("white")
plt.tight_layout()
save(fig, "Fig29_Feature_Importance")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 30 — Summary Performance Dashboard
# ─────────────────────────────────────────────────────────────────────────────
print("Figure 30 …")
summary = {}
for s in SNAMES:
    summary[s] = {
        "Security Score":        df[col(s,"SecurityScore")].mean(),
        "Crypto Time (ms)":      df[col(s,"T_crypto_ms")].mean(),
        "Secure Delay (ms)":     df[col(s,"SecureDelay_ms")].mean(),
        "Throughput (Mbps)":     df[col(s,"SecureThroughput_bps")].mean()/1e6,
        "Crypto Overhead":       df[col(s,"CryptoOverhead")].mean(),
        "Energy (μJ)":           df[col(s,"E_total_uJ")].mean(),
        "Memory (KB)":           df[col(s,"MemoryUsed_B")].mean()/1024,
        "Crypto Utility":        df[col(s,"CryptoUtility")].mean(),
        "% Selected":            (df["Selected_Crypto"]==s).mean()*100,
    }

metrics_dashboard = list(list(summary.values())[0].keys())
higher_better = {"Security Score","Throughput (Mbps)","Crypto Utility","% Selected"}
lower_better  = {"Crypto Time (ms)","Secure Delay (ms)","Crypto Overhead","Energy (μJ)","Memory (KB)"}

fig = plt.figure(figsize=(20,12), facecolor="white")
fig.suptitle("Figure 30: Summary Performance Dashboard — PQC Scheme Comparison",
             fontsize=18, fontweight="bold", y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.4)
axes30 = [fig.add_subplot(gs[i//3, i%3]) for i in range(len(metrics_dashboard))]

for ax, metric in zip(axes30, metrics_dashboard):
    vals = {s: summary[s][metric] for s in SNAMES}
    bar_colors = list(PALETTE)
    if metric in higher_better:
        best_s = max(vals, key=vals.get)
    else:
        best_s = min(vals, key=vals.get)
    best_idx = SNAMES.index(best_s)
    bar_colors[best_idx] = "#2DC653"

    x = np.arange(len(SNAMES))
    bars = ax.bar(x, [vals[s] for s in SNAMES], color=bar_colors,
                  edgecolor="black", linewidth=0.5, width=0.65)
    ax.set_xticks(x); ax.set_xticklabels([LABELS[s].split("\n")[0] for s in SNAMES], fontsize=7, rotation=15)
    ax.set_title(metric, fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3); ax.set_facecolor("white")
    for bar, v in zip(bars, [vals[s] for s in SNAMES]):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(vals.values())*0.01,
                f"{v:.2f}", ha="center", fontsize=7)

# Overall best scheme by utility
best_overall = max(SNAMES, key=lambda s: summary[s]["Crypto Utility"])
conclusion = (f"Best Overall Scheme: {SHORT[best_overall]}\n"
              f"Utility={summary[best_overall]['Crypto Utility']:.4f} | "
              f"Security={summary[best_overall]['Security Score']:.4f} | "
              f"Delay={summary[best_overall]['Secure Delay (ms)']:.3f} ms | "
              f"Selected {summary[best_overall]['% Selected']:.1f}% of time")
fig.text(0.5, 0.01, conclusion, ha="center", fontsize=12, fontweight="bold",
         color="white", bbox=dict(boxstyle="round,pad=0.5", facecolor="#2DC653", edgecolor="#1a9e40"))

green_patch = mpatches.Patch(color="#2DC653", label="Best value in metric")
fig.legend(handles=[green_patch], loc="upper right", fontsize=10, framealpha=0.9)
save(fig, "Fig30_Summary_Dashboard")

print("\n✓ Part 2 complete — Figures 16–30 saved to", OUT)
