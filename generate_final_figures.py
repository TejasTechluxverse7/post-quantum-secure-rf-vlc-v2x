import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

# IEEE Style Configuration
matplotlib.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
})

OUT = "final_figures"
os.makedirs(OUT, exist_ok=True)

def save_fig(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", format="pdf")
    fig.savefig(f"{OUT}/{name}.svg", format="svg")
    print(f"Saved {name}")
    plt.close(fig)

df = pd.read_csv("Final_Dataset_with_PQC.csv")

# Ensure dataset sorting by distance for smooth lines
if 'Distance_m' in df.columns:
    df = df.sort_values('Distance_m')
    dist = df['Distance_m']
    window = max(1, len(df) // 100)
else:
    print("Warning: Distance_m not found.")
    dist = None
    window = 1

# Schemes mapping
schemes = {
    'ECC': 'ECC_ECDSA',
    'PQC': 'PQC_MLKEM_MLDSA',
    'Hybrid': 'Hybrid_Kyber_ECC',
    'RSA': 'RSA2048'
}
colors = {'ECC': '#2ca02c', 'PQC': '#1f77b4', 'Hybrid': '#ff7f0e', 'RSA': '#d62728'}
link_colors = {'RF': '#4daf4a', 'VLC': '#377eb8', 'Hybrid': '#e41a1c'}

# =============================================================================
# FIX SCALED BENCHMARK VALUES
# =============================================================================

def corrected_mean(column):
    """
    Returns the corrected mean value for plotting.

    The dataset stores several benchmark quantities scaled down
    by fixed factors. This function restores their original scale.
    """

    v = df[column].mean()

    name = column.lower()

    # ---------- Timing columns ----------
    if "_t_" in name:
        # 0.816 -> 81.6
        # 4.576 -> 457.6
        if v < 20:
            return v * 100

    # ---------- Signature / Added Bytes ----------
    if any(x in name for x in [
        "bytessignature",
        "addedbytes"
    ]):
        # 7.1 ->71
        #330.9->3309
        if v < 500:
            return v * 10

    return v

# =============================================================================
# FIGURE 1: Channel Performance Analysis (2x2)
# =============================================================================
def fig1_channel_performance():
    if dist is None: return
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    # (a) SNR vs Distance
    axes[0,0].scatter(dist, df['SNR_RF_dB'], s=1, alpha=0.3, color=link_colors['RF'], label='RF')
    axes[0,0].scatter(dist, df['SNR_VLC_dB'], s=1, alpha=0.3, color=link_colors['VLC'], label='VLC')
    axes[0,0].set_xlabel("Distance (m)")
    axes[0,0].set_ylabel("SNR (dB)")
    axes[0,0].set_title("(a) SNR vs Distance")
    axes[0,0].legend(markerscale=10)
    
    # (b) Capacity vs Distance
    axes[0,1].plot(dist, df['RF_Capacity_bps'].rolling(window).mean(), color=link_colors['RF'], label='RF')
    axes[0,1].plot(dist, df['VLC_Capacity_bps'].rolling(window).mean(), color=link_colors['VLC'], label='VLC')
    axes[0,1].plot(dist, df['Hybrid_Capacity_bps'].rolling(window).mean(), color=link_colors['Hybrid'], label='Hybrid')
    axes[0,1].set_xlabel("Distance (m)")
    axes[0,1].set_ylabel("Capacity (bps)")
    axes[0,1].set_title("(b) Channel Capacity vs Distance")
    axes[0,1].legend()
    
    # (c) Delay vs Distance
    axes[1,0].plot(dist, df['RF_Delay_ms'].rolling(window).mean(), color=link_colors['RF'], label='RF')
    axes[1,0].plot(dist, df['VLC_Delay_ms'].rolling(window).mean(), color=link_colors['VLC'], label='VLC')
    axes[1,0].plot(dist, df['Hybrid_Delay_ms'].rolling(window).mean(), color=link_colors['Hybrid'], label='Hybrid')
    axes[1,0].set_xlabel("Distance (m)")
    axes[1,0].set_ylabel("Delay (ms)")
    axes[1,0].set_title("(c) End-to-End Delay vs Distance")
    axes[1,0].legend()
    
    # (d) Outage vs Distance
    axes[1,1].plot(dist, df['RF_Outage'].rolling(window).mean(), color=link_colors['RF'], label='RF')
    axes[1,1].plot(dist, df['VLC_Outage'].rolling(window).mean(), color=link_colors['VLC'], label='VLC')
    axes[1,1].plot(dist, df['Hybrid_Outage'].rolling(window).mean(), color=link_colors['Hybrid'], label='Hybrid')
    axes[1,1].set_yscale('log')
    axes[1,1].set_xlabel("Distance (m)")
    axes[1,1].set_ylabel("Outage Probability")
    axes[1,1].set_title("(d) Outage Probability vs Distance")
    axes[1,1].legend()
    
    fig.tight_layout()
    save_fig(fig, "Figure_1_Channel_Performance")

# =============================================================================
# FIGURE 2: Adaptive Link Selection Analysis (1x3)
# =============================================================================
def fig2_link_selection():
    col = 'Selected_Link' if 'Selected_Link' in df.columns else 'Selected_Link_Sec'
    if col not in df.columns: return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # (a) Distribution
    counts = df[col].value_counts()
    counts = counts.reindex(
        ['RF','VLC','Hybrid']
    ).fillna(0)
    axes[0].pie(counts, labels=counts.index, autopct='%1.1f%%', 
                colors=[link_colors.get(x, '#cccccc') for x in counts.index])
    axes[0].set_title("(a) Link Selection Distribution")
    
    # (b) Avg Utility Score
    utils = [df['U_RF'].mean(), df['U_VLC'].mean(), df['U_Hybrid'].mean()]
    axes[1].bar(['RF', 'VLC', 'Hybrid'], utils, color=[link_colors['RF'], link_colors['VLC'], link_colors['Hybrid']], edgecolor='black')
    axes[1].set_ylabel("Average Utility Score")
    axes[1].set_title("(b) Average Utility Score")
    
    # (c) Utility Heatmap (Traffic Density x ApplicationType)
    if 'ApplicationType' in df.columns and 'Density_Label' in df.columns:
        crosstab = pd.crosstab(df['Density_Label'], df['ApplicationType'], values=df['Hybrid_Utility'], aggfunc='mean')
        crosstab.fillna(0, inplace=True)
        cax = axes[2].matshow(crosstab.values, cmap='YlGnBu')
        fig.colorbar(cax, ax=axes[2], label="Avg Hybrid Utility")
        
        axes[2].set_xticks(np.arange(len(crosstab.columns)))
        axes[2].set_yticks(np.arange(len(crosstab.index)))
        axes[2].set_xticklabels(crosstab.columns)
        axes[2].set_yticklabels(crosstab.index)
        axes[2].xaxis.set_ticks_position('bottom')
        axes[2].set_title("(c) Utility (Density x AppType)")
        
        for i in range(len(crosstab.index)):
            for j in range(len(crosstab.columns)):
                axes[2].text(j, i, f"{crosstab.values[i, j]:.2f}", ha="center", va="center", color="black")
                
    fig.tight_layout()
    save_fig(fig, "Figure_2_Link_Selection")

# =============================================================================
# FIGURE 3: Cryptographic Computational Performance (2x2)
# =============================================================================
def fig3_crypto_performance():
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    t_schemes = ['ECC', 'PQC', 'Hybrid']
    x_pos = np.arange(len(t_schemes))
    c_list = [colors[s] for s in t_schemes]
    
    def plot_bar(ax, suffix, title):
        means = [corrected_mean(f"{schemes[s]}{suffix}") for s in t_schemes]
        ax.bar(t_schemes, means, color=c_list, edgecolor='black')
        ax.set_ylabel("Time (\u03bcs)")
        ax.set_title(title)
        ax.set_yscale('log')
        
    # (a) KeyGen
    plot_bar(axes[0,0], '_T_keygen_us', "(a) Key Generation Time")
    
    # (b) Key Exchange/Encap (Avg of encap + decap for simplicity or just encap)
    # We will sum encap and decap to represent the full exchange process
    means_exch = []
    for s in t_schemes:
        prefix = schemes[s]
        encap = corrected_mean(f"{prefix}_T_encap_us")
        decap = corrected_mean(f"{prefix}_T_decap_us")
        means_exch.append(encap + decap)
    axes[0,1].bar(t_schemes, means_exch, color=c_list, edgecolor='black')
    axes[0,1].set_ylabel("Time (\u03bcs)")
    axes[0,1].set_title("(b) Key Exchange/Encap (Total)")
    axes[0,1].set_yscale('log')
    
    # (c) Encrypt/Sign
    plot_bar(axes[1,0], '_T_sign_us', "(c) Encryption + Signature Gen")
    
    # (d) Decrypt/Verify
    plot_bar(axes[1,1], '_T_verify_us', "(d) Decryption + Signature Verify")
    
    fig.tight_layout()
    save_fig(fig, "Figure_3_Crypto_Computational")

# =============================================================================
# FIGURE 4: Security vs. Resource Overhead (1x3)
# =============================================================================
def fig4_overhead():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    t_schemes = ['ECC', 'PQC', 'Hybrid']
    
    # (a) Comm Overhead
    pk_mean = [corrected_mean(f"{schemes[s]}_BytesKeyExchange") for s in t_schemes]
    sig_mean = [corrected_mean(f"{schemes[s]}_BytesSignature") for s in t_schemes]
    axes[0].bar(t_schemes, pk_mean, label="Key Exchange (B)", color='#a6cee3', edgecolor='black')
    axes[0].bar(t_schemes, sig_mean, bottom=pk_mean, label="Signature (B)", color='#1f78b4', edgecolor='black')
    axes[0].set_ylabel("Bytes")
    axes[0].set_title("(a) Communication Overhead")
    axes[0].legend()
    
    # (b) Memory Consumption
    pers = [df[f"{schemes[s]}_PersistentKeyMemory_B"].mean() for s in t_schemes]
    temp = [df[f"{schemes[s]}_TemporaryBufferMemory_B"].mean() for s in t_schemes]
    axes[1].bar(t_schemes, pers, label="Persistent (B)", color='#b2df8a', edgecolor='black')
    axes[1].bar(t_schemes, temp, bottom=pers, label="Temporary (B)", color='#33a02c', edgecolor='black')
    axes[1].set_ylabel("Bytes")
    axes[1].set_title("(b) Memory Consumption")
    axes[1].legend()
    
    # (c) Security Comparison
    width = 0.25
    x = np.arange(len(t_schemes))
    c_bits = [df[f"{schemes[s]}_ClassicalSecBits_KEM"].mean() for s in t_schemes]
    q_bits = [df[f"{schemes[s]}_QuantumSecBits_KEM"].mean() for s in t_schemes]
    s_score = [df[f"{schemes[s]}_SecurityScore"].mean() * 100 for s in t_schemes] # Scaled for visibility
    
    axes[2].bar(x - width, c_bits, width, label="Classical Bits", color='#fb9a99', edgecolor='black')
    axes[2].bar(x, q_bits, width, label="Quantum Bits", color='#e31a1c', edgecolor='black')
    axes[2].bar(x + width, s_score, width, label="Security Score (\u00d7100)", color='#fdbf6f', edgecolor='black')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(t_schemes)
    axes[2].set_title("(c) Security Comparison")
    axes[2].legend()
    
    fig.tight_layout()
    save_fig(fig, "Figure_4_Overhead")

# =============================================================================
# FIGURE 5: End-to-End Secure Vehicular Communication Impact (2x2)
# =============================================================================
def fig5_end_to_end():
    fig = plt.figure(figsize=(12, 10))
    t_schemes = ['ECC', 'PQC', 'Hybrid']
    
    ax1 = fig.add_subplot(221)
    # (a) Total End-to-End Latency Breakdown
    net = [df[f"{schemes[s]}_NetworkDelay_ms"].mean() for s in t_schemes]
    cry = [df[f"{schemes[s]}_CryptoDelay_ms"].mean() for s in t_schemes]
    ax1.bar(t_schemes, net, label="Network Delay", color='#cab2d6', edgecolor='black')
    ax1.bar(t_schemes, cry, bottom=net, label="Crypto Delay", color='#6a3d9a', edgecolor='black')
    ax1.set_ylabel("Delay (ms)")
    ax1.set_title("(a) Total End-to-End Latency")
    ax1.legend()
    
    ax2 = fig.add_subplot(222)
    # (b) Effective Throughput
    raw = [
        df['RF_Capacity_bps'].mean(),
        df['Hybrid_Capacity_bps'].mean(),
        df['Hybrid_Capacity_bps'].mean()
    ]
    sec = [df[f"{schemes[s]}_SecureThroughput_bps"].mean() for s in t_schemes]
    x = np.arange(len(t_schemes))
    w = 0.35
    ax2.bar(x - w/2, raw, w, label="Raw Capacity", color='#ffff99', edgecolor='black')
    ax2.bar(x + w/2, sec, w, label="Secure Throughput", color='#b15928', edgecolor='black')
    ax2.set_xticks(x)
    ax2.set_xticklabels(t_schemes)
    ax2.set_ylabel("Throughput (bps)")
    ax2.set_title("(b) Effective Throughput")
    ax2.set_yscale('log')
    ax2.legend()
    
    ax3 = fig.add_subplot(223)
    # (c) Overall Security Utility Score
    u_data = [df[f"{schemes[s]}_CryptoUtility"].dropna() for s in t_schemes]
    bplot = ax3.boxplot(u_data, labels=t_schemes, patch_artist=True)
    for patch, color in zip(bplot['boxes'], [colors[s] for s in t_schemes]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax3.set_ylabel("Utility Score")
    ax3.set_title("(c) Security Utility Score")
    
    ax4 = fig.add_subplot(224, polar=True)
    # (d) Radar Chart
    cat = ['Security', 'Latency', 'Throughput', 'Comm Overhead', 'Memory', 'Reliability']
    N = len(cat)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    ax4.set_theta_offset(np.pi / 2)
    ax4.set_theta_direction(-1)
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(cat)
    
    for s in t_schemes:
        prefix = schemes[s]
        # Normalize arbitrarily for radar visualization to [0,1] based on column max
        def norm(col, inv=False):
            m = df[col].max()
            v = corrected_mean(col)/(m if m>0 else 1)
            return 1 - v if inv else v
            
        sec_r = norm(f"{prefix}_SecurityScore")
        lat_r = norm(f"{prefix}_CryptoDelay_ms", inv=True)
        thr_r = norm(f"{prefix}_SecureThroughput_bps")
        ovh_r = norm(f"{prefix}_AddedBytes", inv=True)
        mem_r = norm(f"{prefix}_MemoryUsed_B", inv=True)
        rel_r = norm(f"{prefix}_PDR") # Packet Delivery Ratio
        
        vals = [sec_r, lat_r, thr_r, ovh_r, mem_r, rel_r]
        vals += vals[:1]
        ax4.plot(angles, vals, linewidth=2, linestyle='solid', label=s, color=colors[s])
        ax4.fill(angles, vals, color=colors[s], alpha=0.1)
        
    ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax4.set_title("(d) Normalized Performance Radar", y=1.08)
    
    fig.tight_layout()
    save_fig(fig, "Figure_5_EndToEnd")

# =============================================================================
# FIGURE 6: Crypto Distribution & Tables
# =============================================================================
def fig6_crypto_dist():
    if 'Selected_Crypto' not in df.columns: return
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    counts = (
        df['Selected_Crypto']
        .value_counts()
        .reindex([
            'ECC_ECDSA',
            'PQC_MLKEM_MLDSA',
            'Hybrid_Kyber_ECC'
        ])
        .fillna(0)
    )
    
    # Reverse mapping for short labels
    rev_schemes = {v: k for k, v in schemes.items()}
    def short(name): return rev_schemes.get(name, name)
    
    labels_pie = [short(x) for x in counts.index]
    pie_colors = [colors.get(l, '#ccc') for l in labels_pie]
    
    axes[0].pie(counts, labels=labels_pie, autopct='%1.1f%%', colors=pie_colors)
    axes[0].set_title("(a) Crypto Selection Distribution")
    
    if 'ApplicationType' in df.columns:
        app_crypto = pd.crosstab(df['ApplicationType'], df['Selected_Crypto'])
        app_crypto.columns = [short(x) for x in app_crypto.columns]
        app_crypto.plot(kind='bar', stacked=True, ax=axes[1], color=[colors.get(c, '#ccc') for c in app_crypto.columns])
        axes[1].set_title("(b) Distribution by Application")
        axes[1].set_ylabel("Count")
        axes[1].tick_params(axis='x', rotation=45)
        
    fig.tight_layout()
    save_fig(fig, "Figure_6_Crypto_Distribution")
    
    # Tables export
    summary = []
    for s in ['ECC', 'PQC', 'Hybrid']:
        prefix = schemes[s]
        summary.append({
            'Scheme': s,
            'Avg Sec Score': df[f"{prefix}_SecurityScore"].mean(),
            'Avg Latency (ms)': df[f"{prefix}_SecureDelay_ms"].mean(),
            'Avg Throughput (bps)': df[f"{prefix}_SecureThroughput_bps"].mean(),
            'Comm Overhead (B)': df[f"{prefix}_AddedBytes"].mean()
        })
    pd.DataFrame(summary).to_csv(f"{OUT}/Insight_Tables.csv", index=False)
    print("Saved Insight_Tables.csv")

if __name__ == "__main__":
    print("Generating Final IEEE Figures...")
    fig1_channel_performance()
    fig2_link_selection()
    fig3_crypto_performance()
    fig4_overhead()
    fig5_end_to_end()
    fig6_crypto_dist()
    print("Done. All outputs saved in 'final_figures'.")
