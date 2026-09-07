"""
plot_ieee_comparison.py
=========================
Publication-quality IEEE-style comparison figures for the CSF-enhanced
PQC / Classical-Crypto security evaluation dataset.

Generates 13 figures covering all requested metrics:
  A01 — Security Submetrics Grouped Bar (7 submetrics × 4 schemes)
  A02 — CSF Quantum-Resistance Visualization
  A03 — Pre-CSF vs Post-CSF Score Shift
  A04 — Performance: Crypto Time, Energy, CPU, Memory (2×2)
  A05 — Overhead Breakdown (Time, BW, Memory, Crypto Overhead)
  A06 — Secure Communication (Throughput, Delay, BW Overhead)
  A07 — Crypto Utility & Scheme Selection Distribution
  A08 — Security vs Performance Trade-off Scatter (Pareto)
  A09 — Box Plot Distributions (key metrics)
  A10 — CDF Analysis (Security Score, Crypto Time, Throughput)
  A11 — Radar Chart (all normalized dimensions)
  A12 — Scheme Selection by ApplicationType (stacked bar)
  A13 — Summary Dashboard (4-panel editorial overview)

Run:
    python plot_ieee_comparison.py

Output: PQC_Figures/FigA01_*.png + .pdf  (300 DPI, white background)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# IEEE style parameters
# ─────────────────────────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "font.family":        "Times New Roman",
    "font.size":          12,
    "axes.titlesize":     13,
    "axes.titleweight":   "bold",
    "axes.labelsize":     11,
    "legend.fontsize":    9,
    "xtick.labelsize":    10,
    "ytick.labelsize":    10,
    "figure.dpi":         150,       # preview; save at 300
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.35,
    "grid.linestyle":     "--",
    "grid.linewidth":     0.6,
})

OUT = "PQC_Figures"
os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{OUT}/{name}.pdf",            bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {name}")


# ─────────────────────────────────────────────────────────────────────────────
# Load dataset & define schemes
# ─────────────────────────────────────────────────────────────────────────────
CSV = "Final_Dataset_with_PQC.csv"
print(f"Loading {CSV} …")
df = pd.read_csv(CSV)
print(f"  Shape: {df.shape}")

SNAMES = ["PQC_MLKEM_MLDSA", "Hybrid_Kyber_ECC", "ECC_ECDSA", "RSA2048"]
LABELS = {
    "PQC_MLKEM_MLDSA":   "ML-KEM+ML-DSA\n(Proposed)",
    "Hybrid_Kyber_ECC":  "Hybrid\nKyber+ECC",
    "ECC_ECDSA":         "ECC+ECDSA",
    "RSA2048":           "RSA-2048",
}
SHORT = {s: l.replace("\n", " ") for s, l in LABELS.items()}

# Backward-compatibility: maps old CSV scheme prefixes to canonical new names.
# When add_pqc_layer.py is re-run the new names appear; until then, these
# fallbacks let the script plot from whichever names are present.
ALIASES = {
    "PQC_KYBER_SPHINCS": "Hybrid_Kyber_ECC",
    "PQC_KYBER_FALCON":  "Hybrid_Kyber_ECC",
}
ALIAS_INV = {v: k for k, v in ALIASES.items()}   # canonical → old prefix


def _col_name(sn, metric):
    """Return the actual column name for (scheme, metric).
    Tries canonical first; falls back to the old alias if present."""
    canonical = f"{sn}_{metric}"
    if canonical in df.columns:
        return canonical
    old_prefix = ALIAS_INV.get(sn)
    if old_prefix:
        fallback = f"{old_prefix}_{metric}"
        if fallback in df.columns:
            return fallback
    return canonical   # not found; callers check _present() first


def _present(sn, metric):
    return _col_name(sn, metric) in df.columns


# IEEE-friendly colorblind-safe palette
PALETTE = {
    "PQC_MLKEM_MLDSA":   "#1565C0",
    "PQC_MLKEM_SPHINCS": "#2E7D32",
    "ECC_ECDSA":         "#C62828",
    "RSA2048":           "#E65100",
}
HATCH = {
    "PQC_MLKEM_MLDSA":   "",
    "PQC_MLKEM_SPHINCS": "//",
    "ECC_ECDSA":         "\\\\",
    "RSA2048":           "xx",
}


def mean(s, m):
    k = _col_name(s, m)
    return df[k].mean() if k in df.columns else np.nan


def std(s, m):
    k = _col_name(s, m)
    return df[k].std() if k in df.columns else np.nan


def series(s, m):
    k = _col_name(s, m)
    return df[k].values if k in df.columns else np.full(len(df), np.nan)


def legend_patches():
    return [mpatches.Patch(facecolor=PALETTE[s], hatch=HATCH[s],
                            edgecolor="black", label=SHORT[s])
            for s in SNAMES]


def annotate_bars(ax, bars, fmt="{:.3f}", fontsize=8.5, rotation=90, pad=0.003):
    for bar in bars:
        h = bar.get_height()
        if np.isfinite(h) and h >= 0:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    h + pad, fmt.format(h),
                    ha="center", va="bottom",
                    fontsize=fontsize, rotation=rotation,
                    color=bar.get_facecolor(), fontweight="bold")


# ─────────────────────────────────────────────────────────────────────────────
# FIG A01 — Security Submetrics Grouped Bar
# ─────────────────────────────────────────────────────────────────────────────
print("\nFigure A01 …")
submetrics = [
    ("SecurityScore",         "Security\nScore"),
    ("ConfidentialityScore",  "Confid-\nentiality"),
    ("AuthenticationScore",   "Authen-\ntication"),
    ("KeySecurityScore",      "Key\nSecurity"),
    ("IntegrityScore",        "Integrity"),
    ("ReplayResistanceScore", "Replay\nResistance"),
    ("PhysicalSecurityScore", "Physical\nSecurity"),
]
n_sm = len(submetrics)
x = np.arange(n_sm)
bw = 0.18
offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * bw

fig, ax = plt.subplots(figsize=(14, 6))
for i, sn in enumerate(SNAMES):
    vals  = [mean(sn, m) for m, _ in submetrics]
    errs  = [std(sn, m)  for m, _ in submetrics]
    bars = ax.bar(x + offsets[i], vals, bw,
                  color=PALETTE[sn], hatch=HATCH[sn],
                  edgecolor="black", linewidth=0.6,
                  alpha=0.88, label=SHORT[sn],
                  yerr=errs, error_kw=dict(elinewidth=0.9, capsize=2.5,
                                            ecolor="black", capthick=0.9))

ax.set_xticks(x)
ax.set_xticklabels([lbl for _, lbl in submetrics], fontsize=10)
ax.set_ylabel("Score [0 – 1]", fontsize=11)
ax.set_ylim(0, 1.22)
ax.set_title("Figure A01: Security Submetrics Comparison Across Cryptographic Schemes\n"
             "(Post-CSF blended scores — includes NIST quantum-resistance weighting)",
             fontsize=12, fontweight="bold")
ax.legend(handles=legend_patches(), loc="upper right", ncol=2, fontsize=9,
          framealpha=0.9, edgecolor="gray")
ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
# Annotate CSF advantage gap on Confidentiality bar
ax.annotate("CSF quantum\npenalty visible here",
            xy=(x[1] + offsets[2] + bw/2, mean("ECC_ECDSA", "ConfidentialityScore") + 0.01),
            xytext=(x[1] + 0.6, 0.72),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
            fontsize=8, ha="center", color="#333333")
plt.tight_layout()
save(fig, "FigA01_Security_Submetrics")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A02 — Quantum Resistance: CSF Values
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A02 …")
fig, axes = plt.subplots(1, 3, figsize=(13, 5))
fig.suptitle("Figure A02: Cryptographic Strength Factor (CSF) — Quantum Resistance Quantification\n"
             "CSF = 0.40 × σ_classical + 0.60 × σ_quantum   |   Source: NIST FIPS 203/204/205 + SP 800-57",
             fontsize=11, fontweight="bold")

csf_data = {
    "CSF_KEM":   "CSF – KEM\n(Key Encapsulation)",
    "CSF_Sig":   "CSF – Signature\n(Digital Signature)",
}
security_bits = {
    "Classical\nKEM (bits)": ("ClassicalSecBits_KEM", True),
    "Quantum\nKEM (bits)":   ("QuantumSecBits_KEM",   True),
}

# Panel 1 & 2: CSF_KEM and CSF_Sig bar charts
for ax_i, (csf_m, csf_lbl) in zip(axes[:2], csf_data.items()):
    vals = [mean(sn, csf_m) for sn in SNAMES]
    bars = ax_i.bar(range(len(SNAMES)), vals,
                    color=[PALETTE[s] for s in SNAMES],
                    hatch=[HATCH[s] for s in SNAMES],
                    edgecolor="black", linewidth=0.7, alpha=0.88)
    annotate_bars(ax_i, bars, fmt="{:.3f}", rotation=0, fontsize=9, pad=0.005)
    ax_i.set_xticks(range(len(SNAMES)))
    ax_i.set_xticklabels([LABELS[s] for s in SNAMES], fontsize=8.5)
    ax_i.set_ylabel("CSF [0 – 1]", fontsize=10)
    ax_i.set_ylim(0, 1.25)
    ax_i.set_title(csf_lbl, fontsize=11)
    # Threshold lines
    ax_i.axhline(0.90, color="#1565C0", linestyle="--", linewidth=1.0,
                 label="PQC target (0.90)")
    ax_i.axhline(0.30, color="#C62828", linestyle=":",  linewidth=1.0,
                 label="Shor limit (~0.26)")
    ax_i.legend(fontsize=7.5, loc="upper right")

# Panel 3: Security bits comparison (grouped bars)
ax3 = axes[2]
sec_metrics = [
    ("ClassicalSecBits_KEM", "Classical\nSecurity\nBits (KEM)"),
    ("QuantumSecBits_KEM",   "Quantum\nSecurity\nBits (KEM)"),
]
x3 = np.arange(len(sec_metrics))
bw3 = 0.18
for i, sn in enumerate(SNAMES):
    vals3 = [mean(sn, m) for m, _ in sec_metrics]
    ax3.bar(x3 + (i - 1.5) * bw3, vals3, bw3,
            color=PALETTE[sn], hatch=HATCH[sn],
            edgecolor="black", linewidth=0.6, alpha=0.88, label=SHORT[sn])
ax3.set_xticks(x3)
ax3.set_xticklabels([lbl for _, lbl in sec_metrics], fontsize=10)
ax3.set_ylabel("Security Bits", fontsize=10)
ax3.set_title("NIST Security Level\nClassical vs Quantum", fontsize=11)
ax3.axhline(178, color="#1565C0", linestyle="--", linewidth=0.9, label="Cat.3 (178b)")
ax3.axhline(128, color="#888888", linestyle=":",  linewidth=0.9, label="Cat.1 (128b)")
ax3.legend(fontsize=7.5, ncol=2)
plt.tight_layout()
save(fig, "FigA02_CSF_Quantum_Resistance")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A03 — Pre-CSF vs Post-CSF Submetric Shift
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A03 …")
pre_post_pairs = [
    ("C_s_channel", "ConfidentialityScore", "Confidentiality"),
    ("A_s_channel", "AuthenticationScore",  "Authentication"),
    ("K_s_channel", "KeySecurityScore",     "Key Security"),
    ("I_s_channel", "IntegrityScore",       "Integrity"),
]
fig, axes = plt.subplots(1, 4, figsize=(16, 5.5), sharey=False)
fig.suptitle("Figure A03: Pre-CSF (Channel-Only) vs Post-CSF (Quantum-Hardness Blended) Submetric Scores\n"
             "Demonstrates that PQC quantum resistance, not BER alone, drives the security advantage",
             fontsize=11, fontweight="bold")

for ax, (pre_m, post_m, title) in zip(axes, pre_post_pairs):
    x4 = np.arange(len(SNAMES))
    pre_vals  = [mean(sn, pre_m)  for sn in SNAMES]
    post_vals = [mean(sn, post_m) for sn in SNAMES]
    bw4 = 0.34
    b1 = ax.bar(x4 - bw4/2, pre_vals,  bw4, label="Pre-CSF (channel)",
                color=[PALETTE[s] for s in SNAMES], alpha=0.40,
                edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x4 + bw4/2, post_vals, bw4, label="Post-CSF (final)",
                color=[PALETTE[s] for s in SNAMES], alpha=0.88,
                hatch=[HATCH[s] for s in SNAMES],
                edgecolor="black", linewidth=0.6)
    # Arrows showing shift
    for xi, (pre_v, post_v) in enumerate(zip(pre_vals, post_vals)):
        if np.isfinite(pre_v) and np.isfinite(post_v):
            ax.annotate("", xy=(xi + bw4/2, post_v), xytext=(xi - bw4/2, pre_v),
                        arrowprops=dict(arrowstyle="->" if post_v >= pre_v else "<-",
                                        color="black", lw=0.8))
    ax.set_xticks(x4)
    ax.set_xticklabels([LABELS[s] for s in SNAMES], fontsize=7.5)
    ax.set_ylim(0, 1.15)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("Score [0–1]", fontsize=9)
    if ax == axes[0]:
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.85)
plt.tight_layout()
save(fig, "FigA03_PrePost_CSF_Comparison")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A04 — Performance: Crypto Time, Energy, CPU, Memory (2×2 grid)
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A04 …")
perf_panels = [
    ("T_crypto_ms",    "Total Crypto Time (ms)",         False, "{:.2f}"),
    ("E_total_uJ",     "Energy Consumption (μJ)",        False, "{:.1f}"),
    ("CPUUtilization", "CPU Utilization (%)",            False, "{:.2f}"),
    ("MemoryUsed_B",   "Memory Footprint (Bytes)",       False, "{:.0f}"),
]
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Figure A04: Computational Performance Metrics Across Cryptographic Schemes",
             fontsize=13, fontweight="bold", y=1.01)
axes = axes.flatten()
for ax, (m, ylabel, hb, fmt) in zip(axes, perf_panels):
    vals  = [mean(sn, m) for sn in SNAMES]
    errs  = [std(sn, m)  for sn in SNAMES]
    bars  = ax.bar(range(len(SNAMES)), vals,
                   color=[PALETTE[s] for s in SNAMES],
                   hatch=[HATCH[s] for s in SNAMES],
                   edgecolor="black", linewidth=0.7, alpha=0.88,
                   yerr=errs, error_kw=dict(elinewidth=0.9, capsize=3,
                                             ecolor="black", capthick=0.9))
    annotate_bars(ax, bars, fmt=fmt, rotation=0, fontsize=8.5, pad=max(vals)*0.01)
    ax.set_xticks(range(len(SNAMES)))
    ax.set_xticklabels([LABELS[s] for s in SNAMES], fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(ylabel, fontsize=11)
    # Mark proposed with bold border
    ax.patches[0].set_linewidth(2.2)
plt.tight_layout()
save(fig, "FigA04_Performance_Metrics")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A05 — Overhead Breakdown
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A05 …")
oh_panels = [
    ("TimeOverhead",      "Time Overhead [0–1]",       "{:.4f}"),
    ("BandwidthOverhead", "Bandwidth Overhead [0–1]",  "{:.4f}"),
    ("MemoryOverhead",    "Memory Overhead [0–1]",     "{:.4f}"),
    ("CryptoOverhead",    "Crypto Overhead [0–1]",     "{:.4f}"),
]
fig, axes = plt.subplots(1, 4, figsize=(15, 5.5))
fig.suptitle("Figure A05: Cryptographic Overhead Breakdown — Time, Bandwidth, Memory, Composite\n"
             "(Entropy-weighted composite; normalized across all schemes globally)",
             fontsize=11, fontweight="bold")
for ax, (m, ylabel, fmt) in zip(axes, oh_panels):
    vals = [mean(sn, m) for sn in SNAMES]
    bars = ax.bar(range(len(SNAMES)), vals,
                  color=[PALETTE[s] for s in SNAMES],
                  hatch=[HATCH[s] for s in SNAMES],
                  edgecolor="black", linewidth=0.7, alpha=0.88)
    annotate_bars(ax, bars, fmt=fmt, rotation=90, fontsize=8, pad=max(v for v in vals if np.isfinite(v))*0.03)
    ax.set_xticks(range(len(SNAMES)))
    ax.set_xticklabels([LABELS[s] for s in SNAMES], fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(ylabel.split("[")[0].strip(), fontsize=10)
plt.tight_layout()
save(fig, "FigA05_Overhead_Breakdown")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A06 — Secure Communication Metrics
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A06 …")
fig, axes = plt.subplots(1, 3, figsize=(14, 5.5))
fig.suptitle("Figure A06: Secure Communication Metrics — Throughput, Delay, Bandwidth Overhead",
             fontsize=12, fontweight="bold")

comm_panels = [
    ("SecureThroughput_bps", "Secure Throughput (Mbps)",   1e6,  True,  "{:.1f}"),
    ("SecureDelay_ms",       "Secure Delay (ms)",           1.0,  False, "{:.2f}"),
    ("BandwidthOverhead",    "Bandwidth Overhead [0–1]",    1.0,  False, "{:.4f}"),
]
for ax, (m, ylabel, scale, hb, fmt) in zip(axes, comm_panels):
    vals = [mean(sn, m) / scale for sn in SNAMES]
    errs = [std(sn, m)  / scale for sn in SNAMES]
    bars = ax.bar(range(len(SNAMES)), vals,
                  color=[PALETTE[s] for s in SNAMES],
                  hatch=[HATCH[s] for s in SNAMES],
                  edgecolor="black", linewidth=0.7, alpha=0.88,
                  yerr=errs, error_kw=dict(elinewidth=0.9, capsize=3,
                                            ecolor="black", capthick=0.9))
    annotate_bars(ax, bars, fmt=fmt, rotation=0, fontsize=8.5,
                  pad=max(v for v in vals if np.isfinite(v))*0.01)
    ax.set_xticks(range(len(SNAMES)))
    ax.set_xticklabels([LABELS[s] for s in SNAMES], fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(ylabel.split(" (")[0].split("[")[0].strip(), fontsize=11)
plt.tight_layout()
save(fig, "FigA06_Secure_Communication")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A07 — Crypto Utility & Scheme Selection
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A07 …")
fig, (ax_util, ax_sel, ax_link) = plt.subplots(1, 3, figsize=(15, 6))
fig.suptitle("Figure A07: Crypto Utility, Scheme Selection, and Link Selection Distribution",
             fontsize=12, fontweight="bold")

# Utility bar
util_vals = [mean(sn, "CryptoUtility") for sn in SNAMES]
util_errs = [std(sn,  "CryptoUtility") for sn in SNAMES]
bars_util = ax_util.bar(range(len(SNAMES)), util_vals,
                        color=[PALETTE[s] for s in SNAMES],
                        hatch=[HATCH[s] for s in SNAMES],
                        edgecolor="black", linewidth=0.7, alpha=0.88,
                        yerr=util_errs,
                        error_kw=dict(elinewidth=0.9, capsize=3, ecolor="black"))
ax_util.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax_util.set_xticks(range(len(SNAMES)))
ax_util.set_xticklabels([LABELS[s] for s in SNAMES], fontsize=8.5)
ax_util.set_ylabel("Crypto Utility (AHP-weighted)", fontsize=10)
ax_util.set_title("Crypto Utility", fontsize=11)
annotate_bars(ax_util, bars_util, fmt="{:.3f}", rotation=0, fontsize=8.5,
              pad=0.005)

# Scheme selection pie
if "Selected_Crypto" in df.columns:
    vc = df["Selected_Crypto"].value_counts()
    labels_pie = [SHORT.get(k, k) for k in vc.index]
    colors_pie  = [PALETTE.get(k, "#888888") for k in vc.index]
    wedges, texts, autotexts = ax_sel.pie(
        vc.values, labels=labels_pie,
        colors=colors_pie,
        autopct="%1.1f%%", startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
        textprops=dict(fontsize=8.5))
    for at in autotexts:
        at.set_fontsize(8)
    ax_sel.set_title("Selected_Crypto Distribution", fontsize=11)

# Link selection comparison (original vs PQC-aware)
link_cats = ["RF", "VLC", "Hybrid"]
orig_pct = [df["Selected_Link"].value_counts(normalize=True).get(k, 0)*100
            for k in link_cats] if "Selected_Link" in df.columns else [0]*3
sec_pct  = [df["Selected_Link_Sec"].value_counts(normalize=True).get(k, 0)*100
            for k in link_cats] if "Selected_Link_Sec" in df.columns else [0]*3
x7 = np.arange(len(link_cats))
ax_link.bar(x7 - 0.18, orig_pct, 0.34, label="Original Link",
            color="#607D8B", edgecolor="black", linewidth=0.7, alpha=0.88)
ax_link.bar(x7 + 0.18, sec_pct, 0.34, label="PQC-Aware Link",
            color="#1565C0", hatch="//", edgecolor="black", linewidth=0.7, alpha=0.88)
ax_link.set_xticks(x7)
ax_link.set_xticklabels(link_cats, fontsize=10)
ax_link.set_ylabel("Selection Share (%)", fontsize=10)
ax_link.set_title("Link Selection: Original vs PQC-Aware", fontsize=11)
ax_link.legend(fontsize=9)
plt.tight_layout()
save(fig, "FigA07_Utility_Selection")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A08 — Security vs Performance Trade-off (Pareto scatter)
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A08 …")
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
fig.suptitle("Figure A08: Security–Performance Trade-off Pareto Analysis\n"
             "Points closer to top-left are Pareto-dominant (high security, low overhead)",
             fontsize=11, fontweight="bold")

scatter_pairs = [
    ("CryptoOverhead",    "SecurityScore",       "Crypto Overhead [0–1]",   "Security Score"),
    ("T_crypto_ms",       "SecurityScore",       "Crypto Time (ms)",         "Security Score"),
    ("E_total_uJ",        "SecurityScore",       "Energy (μJ)",              "Security Score"),
]
for ax, (x_m, y_m, x_lbl, y_lbl) in zip(axes, scatter_pairs):
    for sn in SNAMES:
        x_s = series(sn, x_m)
        y_s = series(sn, y_m)
        valid = np.isfinite(x_s) & np.isfinite(y_s)
        if valid.sum() == 0:
            continue
        # Plot density scatter with fixed per-scheme color
        ax.scatter(x_s[valid], y_s[valid],
                   s=4, alpha=0.18, color=PALETTE[sn], rasterized=True)
        # Plot mean with large marker
        ax.scatter(x_s[valid].mean(), y_s[valid].mean(),
                   s=180, color=PALETTE[sn], marker="D",
                   edgecolors="black", linewidths=1.2, zorder=10,
                   label=SHORT[sn])
        # Annotate mean
        ax.annotate(SHORT[sn].split(" (")[0].split("+")[0],
                    (x_s[valid].mean(), y_s[valid].mean()),
                    textcoords="offset points", xytext=(5, 5),
                    fontsize=7, color=PALETTE[sn], fontweight="bold")
    ax.set_xlabel(x_lbl, fontsize=10)
    ax.set_ylabel(y_lbl, fontsize=10)
    ax.set_title(f"{y_lbl.split(' ')[0]} vs {x_lbl.split(' ')[0]}", fontsize=11)

axes[0].legend(handles=[
    Line2D([0],[0], marker="D", color="w", markerfacecolor=PALETTE[s],
           markeredgecolor="black", markersize=9, label=SHORT[s])
    for s in SNAMES], fontsize=8, loc="lower right")
plt.tight_layout()
save(fig, "FigA08_Pareto_Tradeoff")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A09 — Box Plot Distributions
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A09 …")
box_metrics = [
    ("SecurityScore",       "Security Score"),
    ("T_crypto_ms",         "Crypto Time (ms)"),
    ("E_total_uJ",          "Energy (μJ)"),
    ("CPUUtilization",      "CPU Util. (%)"),
    ("ConfidentialityScore","Confidentiality"),
    ("KeySecurityScore",    "Key Security"),
]
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Figure A09: Distributional Analysis — Box Plots Across Cryptographic Schemes",
             fontsize=13, fontweight="bold")
axes = axes.flatten()
for ax, (m, title) in zip(axes, box_metrics):
    data = [series(sn, m) for sn in SNAMES]
    data = [d[np.isfinite(d)] for d in data]
    bp = ax.boxplot(data, patch_artist=True, notch=False, vert=True,
                    widths=0.5, showfliers=True,
                    flierprops=dict(marker="o", markersize=1.5, alpha=0.3),
                    medianprops=dict(color="white", linewidth=2.0),
                    whiskerprops=dict(linewidth=1.0),
                    capprops=dict(linewidth=1.0))
    for patch, sn in zip(bp["boxes"], SNAMES):
        patch.set_facecolor(PALETTE[sn])
        patch.set_alpha(0.82)
        patch.set_hatch(HATCH[sn])
    ax.set_xticks(range(1, len(SNAMES)+1))
    ax.set_xticklabels([LABELS[s] for s in SNAMES], fontsize=8)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(title, fontsize=9)
plt.tight_layout()
save(fig, "FigA09_BoxPlot_Distributions")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A10 — CDF Analysis
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A10 …")
cdf_metrics = [
    ("SecurityScore",       "Security Score [0–1]"),
    ("T_crypto_ms",         "Crypto Time (ms)"),
    ("ConfidentialityScore","Confidentiality Score [0–1]"),
]
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Figure A10: Cumulative Distribution Function (CDF) Comparison",
             fontsize=12, fontweight="bold")
for ax, (m, xlabel) in zip(axes, cdf_metrics):
    for sn in SNAMES:
        vals = series(sn, m)
        vals = np.sort(vals[np.isfinite(vals)])
        if len(vals) == 0:
            continue
        cdf  = np.arange(1, len(vals)+1) / len(vals)
        ax.plot(vals, cdf, color=PALETTE[sn], linewidth=1.8,
                label=SHORT[sn], alpha=0.9)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Cumulative Probability", fontsize=10)
    ax.set_title(xlabel.split(" [")[0].split(" (")[0], fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
save(fig, "FigA10_CDF_Analysis")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A11 — Radar Chart (all normalized dimensions)
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A11 …")
radar_axes = [
    ("SecurityScore",         False, "Security\nScore"),
    ("ConfidentialityScore",  False, "Confid."),
    ("AuthenticationScore",   False, "Auth."),
    ("KeySecurityScore",      False, "Key\nSecurity"),
    ("IntegrityScore",        False, "Integrity"),
    ("ReplayResistanceScore", False, "Replay\nResist."),
    ("PhysicalSecurityScore", False, "Physical\nSecurity"),
    ("CryptoUtility",         False, "Crypto\nUtility"),
    ("T_crypto_ms",           True,  "Crypto\nTime↓"),
    ("E_total_uJ",            True,  "Energy↓"),
    ("CPUUtilization",        True,  "CPU↓"),
    ("BandwidthOverhead",     True,  "BW\nOH↓"),
    ("CryptoOverhead",        True,  "Crypto\nOH↓"),
]
N = len(radar_axes)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]

# Normalize each axis to [0,1] globally across all schemes
radar_norm = {}
for m, invert, _ in radar_axes:
    all_vals = np.concatenate([series(sn, m) for sn in SNAMES])
    all_vals = all_vals[np.isfinite(all_vals)]
    mn, mx = all_vals.min(), all_vals.max()
    for sn in SNAMES:
        v = mean(sn, m)
        normed = (v - mn) / (mx - mn + 1e-12)
        if invert:
            normed = 1 - normed
        radar_norm.setdefault(sn, []).append(np.clip(normed, 0, 1))

fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(projection="polar"))
fig.suptitle("Figure A11: Normalized Multi-Dimensional Radar Chart\n"
             "All axes normalized to [0–1]; ↓ axes are inverted (lower is better → maps to 1)",
             fontsize=11, fontweight="bold", y=1.00)

for sn in SNAMES:
    vals_r = radar_norm[sn] + radar_norm[sn][:1]
    ax.plot(angles, vals_r, color=PALETTE[sn], linewidth=2.0,
            linestyle="-", alpha=0.9, label=SHORT[sn])
    ax.fill(angles, vals_r, color=PALETTE[sn], alpha=0.10)

ax.set_xticks(angles[:-1])
ax.set_xticklabels([lbl for _, _, lbl in radar_axes], fontsize=8.5)
ax.set_ylim(0, 1.05)
ax.set_yticks([0.25, 0.50, 0.75, 1.0])
ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7)
ax.legend(loc="upper right", bbox_to_anchor=(1.38, 1.12), fontsize=9)
plt.tight_layout()
save(fig, "FigA11_Radar_Chart")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A12 — Scheme Selection by ApplicationType (stacked bar)
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A12 …")
if "ApplicationType" in df.columns and "Selected_Crypto" in df.columns:
    ct = pd.crosstab(df["ApplicationType"], df["Selected_Crypto"], normalize="index") * 100
    app_types = ct.index.tolist()
    x12 = np.arange(len(app_types))
    fig, (ax_stk, ax_thr) = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Figure A12: Context-Aware Crypto Selection — ApplicationType Analysis",
                 fontsize=12, fontweight="bold")

    # Stacked bar
    bottom = np.zeros(len(app_types))
    for sn in SNAMES:
        vals12 = ct.get(sn, pd.Series([0]*len(app_types), index=app_types)).values
        ax_stk.bar(x12, vals12, 0.5, bottom=bottom,
                   color=PALETTE[sn], hatch=HATCH[sn],
                   edgecolor="white", linewidth=0.5,
                   label=SHORT[sn], alpha=0.88)
        bottom += vals12
    ax_stk.set_xticks(x12)
    ax_stk.set_xticklabels(app_types, fontsize=10)
    ax_stk.set_ylabel("Selection Share (%)", fontsize=10)
    ax_stk.set_title("Crypto Scheme Mix by Application Type", fontsize=11)
    ax_stk.legend(fontsize=8, loc="upper right")
    ax_stk.set_ylim(0, 115)

    # Security requirement distribution
    if "SecurityRequirement" in df.columns and "ApplicationType" in df.columns:
        for at in app_types:
            mask = df["ApplicationType"] == at
            vals_sr = df.loc[mask, "SecurityRequirement"].values
            ax_thr.hist(vals_sr, bins=30, alpha=0.55,
                        label=at, density=True)
        ax_thr.set_xlabel("Security Requirement Score [0–1]", fontsize=10)
        ax_thr.set_ylabel("Density", fontsize=10)
        ax_thr.set_title("Security Requirement by Application Type", fontsize=11)
        ax_thr.legend(fontsize=9)
    plt.tight_layout()
    save(fig, "FigA12_Context_Aware_Selection")

# ─────────────────────────────────────────────────────────────────────────────
# FIG A13 — Summary Dashboard (4-panel editorial)
# ─────────────────────────────────────────────────────────────────────────────
print("Figure A13 …")
fig = plt.figure(figsize=(18, 12))
fig.suptitle("Figure A13: Summary Dashboard — Post-Quantum Cryptography vs Classical Schemes\n"
             "Joint Communication-Security Evaluation for Hybrid RF-VLC Vehicular Networks",
             fontsize=14, fontweight="bold", y=1.00)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

# Panel A: Security Submetrics overview (top-left wide)
ax_a = fig.add_subplot(gs[0, :2])
key_sm = [
    ("SecurityScore",         "Security\nScore"),
    ("ConfidentialityScore",  "Confid."),
    ("AuthenticationScore",   "Auth."),
    ("KeySecurityScore",      "Key Sec."),
    ("PhysicalSecurityScore", "Phys. Sec."),
]
x_a = np.arange(len(key_sm))
bw_a = 0.19
for i, sn in enumerate(SNAMES):
    vals_a = [mean(sn, m) for m, _ in key_sm]
    ax_a.bar(x_a + (i-1.5)*bw_a, vals_a, bw_a,
             color=PALETTE[sn], hatch=HATCH[sn],
             edgecolor="black", linewidth=0.6,
             alpha=0.88, label=SHORT[sn])
ax_a.set_xticks(x_a)
ax_a.set_xticklabels([lbl for _, lbl in key_sm], fontsize=10)
ax_a.set_ylim(0, 1.2)
ax_a.set_ylabel("Score [0–1]", fontsize=10)
ax_a.set_title("(a) Security Metrics — CSF Quantum-Hardness Blended", fontsize=11)
ax_a.legend(handles=legend_patches(), ncol=2, fontsize=8, loc="upper right")
ax_a.axhline(1.0, color="gray", linestyle=":", linewidth=0.7)

# Panel B: CSF values (top-right)
ax_b = fig.add_subplot(gs[0, 2])
csf_k_vals = [mean(sn, "CSF_KEM") for sn in SNAMES]
bars_b = ax_b.barh(range(len(SNAMES)), csf_k_vals,
                   color=[PALETTE[s] for s in SNAMES],
                   hatch=[HATCH[s] for s in SNAMES],
                   edgecolor="black", linewidth=0.7, alpha=0.88)
for i, v in enumerate(csf_k_vals):
    if np.isfinite(v):
        ax_b.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")
ax_b.set_yticks(range(len(SNAMES)))
ax_b.set_yticklabels([LABELS[s] for s in SNAMES], fontsize=8.5)
ax_b.set_xlabel("CSF – KEM [0–1]", fontsize=10)
ax_b.set_title("(b) Quantum Resistance (CSF)", fontsize=11)
ax_b.axvline(0.90, color="#1565C0", linestyle="--", linewidth=1.0)
ax_b.axvline(0.30, color="#C62828", linestyle=":", linewidth=1.0)
ax_b.set_xlim(0, 1.15)

# Panel C: Performance (bottom-left) — Log scale
ax_c = fig.add_subplot(gs[1, 0])
perf_m = [
    ("T_crypto_ms", "Crypto Time\n(ms)"),
    ("E_total_uJ",  "Energy\n(μJ)"),
]
for j, (pm, plbl) in enumerate(perf_m):
    for i, sn in enumerate(SNAMES):
        v = mean(sn, pm)
        ax_c.bar(j * (len(SNAMES)+1) + i, v,
                 color=PALETTE[sn], hatch=HATCH[sn],
                 edgecolor="black", linewidth=0.6, alpha=0.88)
ax_c.set_yscale("log")
ax_c.set_xticks([j*(len(SNAMES)+1)+1.5 for j in range(len(perf_m))])
ax_c.set_xticklabels([lbl for _, lbl in perf_m], fontsize=10)
ax_c.set_ylabel("Value (log scale)", fontsize=10)
ax_c.set_title("(c) Performance (log scale)", fontsize=11)
ax_c.legend(handles=legend_patches(), fontsize=7.5, ncol=2, loc="upper left")

# Panel D: Scheme selection (bottom-center)
ax_d = fig.add_subplot(gs[1, 1])
if "Selected_Crypto" in df.columns:
    vc2 = df["Selected_Crypto"].value_counts()
    labels_d = [SHORT.get(k, k) for k in vc2.index]
    colors_d  = [PALETTE.get(k, "#888") for k in vc2.index]
    ax_d.pie(vc2.values, labels=labels_d, colors=colors_d,
             autopct="%1.1f%%", startangle=90,
             wedgeprops=dict(edgecolor="white", linewidth=1.5),
             textprops=dict(fontsize=8.5))
ax_d.set_title("(d) Scheme Selection", fontsize=11)

# Panel E: Overhead vs Security (bottom-right)
ax_e = fig.add_subplot(gs[1, 2])
for sn in SNAMES:
    x_e  = mean(sn, "CryptoOverhead")
    y_e  = mean(sn, "SecurityScore")
    ex_e = std(sn,  "CryptoOverhead")
    ey_e = std(sn,  "SecurityScore")
    ax_e.errorbar(x_e, y_e, xerr=ex_e, yerr=ey_e,
                  fmt="D", color=PALETTE[sn],
                  markersize=10, markeredgecolor="black",
                  linewidth=1.2, capsize=3, label=SHORT[sn])
    ax_e.annotate(SHORT[sn].split(" (")[0].split("+")[0],
                  (x_e, y_e), textcoords="offset points",
                  xytext=(6, 4), fontsize=7.5, color=PALETTE[sn],
                  fontweight="bold")
ax_e.set_xlabel("Crypto Overhead [0–1]", fontsize=10)
ax_e.set_ylabel("Security Score [0–1]", fontsize=10)
ax_e.set_title("(e) Security vs Overhead Trade-off", fontsize=11)
ax_e.legend(fontsize=7.5, loc="lower right")

plt.tight_layout()
save(fig, "FigA13_Summary_Dashboard")

print("\n" + "="*60)
print("[DONE] All 13 IEEE-style comparison figures saved to PQC_Figures/")
print("Files: FigA01 … FigA13  (PNG @ 300 DPI + PDF vector)")
print("="*60)
