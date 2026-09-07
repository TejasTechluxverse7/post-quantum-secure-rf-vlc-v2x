import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# Global IEEE style parameters (No Seaborn allowed)
matplotlib.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,  # Appropriate for 2-column IEEE standard
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 600,  # 600 DPI for publication
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3, # Light gridlines
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
})

OUT = "ieee_figures"
os.makedirs(OUT, exist_ok=True)

def save_fig(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.svg", format="svg", bbox_inches="tight")
    print(f"Saved {name}")
    plt.close(fig)

# Load dataset
df = pd.read_csv("Final_Dataset_with_PQC.csv")

# Scheme definitions
schemes = ["PQC_MLKEM_MLDSA", "Hybrid_Kyber_ECC", "ECC_ECDSA", "RSA2048"]
labels = ["PQC", "Hybrid", "ECC", "RSA"]
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

# -----------------------------------------------------------------------------
# 1. Communication Layer
# -----------------------------------------------------------------------------
def plot_comm_layer():
    # Insight: Hybrid link provides higher capacity and reliability by switching optimally.
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    links = ['RF', 'VLC', 'Hybrid']
    
    metrics = {
        'Capacity (bps)': ['RF_Capacity_bps', 'VLC_Capacity_bps', 'Hybrid_Capacity_bps'],
        'Delay (ms)': ['RF_Delay_ms', 'VLC_Delay_ms', 'Hybrid_Delay_ms'],
        'BER': ['RF_BER', 'VLC_BER', 'Hybrid_BER'],
        'Outage Probability': ['RF_Outage', 'VLC_Outage', 'Hybrid_Outage'],
        # Using Capacity as Throughput for physical link
        'Throughput (bps)': ['RF_Capacity_bps', 'VLC_Capacity_bps', 'Hybrid_Capacity_bps'] 
    }
    
    for i, (title, cols) in enumerate(metrics.items()):
        means = [df[c].mean() for c in cols]
        axes[i].bar(links, means, color=['#4daf4a', '#377eb8', '#e41a1c'], alpha=0.8, edgecolor='black')
        axes[i].set_title(title)
        axes[i].set_ylabel(title)
        if 'BER' in title or 'Outage' in title:
            axes[i].set_yscale('log')
            
    # SNR plot (RF and VLC only)
    axes[5].boxplot([df['SNR_RF_dB'].dropna(), df['SNR_VLC_dB'].dropna()], labels=['RF', 'VLC'], patch_artist=True,
                    boxprops=dict(facecolor='#984ea3', color='black'))
    axes[5].set_title('SNR Distribution')
    axes[5].set_ylabel('SNR (dB)')
    
    fig.tight_layout()
    save_fig(fig, "1_Communication_Layer")

# -----------------------------------------------------------------------------
# 2. Security Layer
# -----------------------------------------------------------------------------
def plot_security_layer():
    # Insight: Explains how communication conditions affect overall security.
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # 2.1 SecurityScore Distribution
    for s, l, c in zip(schemes, labels, colors):
        scores = df[f"{s}_SecurityScore"].dropna()
        axes[0,0].hist(scores, bins=30, alpha=0.5, label=l, color=c, density=True)
    axes[0,0].set_title("SecurityScore Distribution")
    axes[0,0].set_xlabel("Security Score")
    axes[0,0].legend()
    
    # 2.2 Boxplots by Crypto
    data = [df[f"{s}_SecurityScore"].dropna() for s in schemes]
    bplot = axes[0,1].boxplot(data, labels=labels, patch_artist=True)
    for patch, color in zip(bplot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0,1].set_title("SecurityScore by Scheme")
    axes[0,1].set_ylabel("Security Score")
    
    # 2.3 vs Security Requirement (using PQC as representative)
    if 'SecurityRequirement' in df.columns:
        reqs = df['SecurityRequirement'].unique()
        data_req = [df[df['SecurityRequirement']==r]['PQC_MLKEM_MLDSA_SecurityScore'].dropna() for r in reqs]
        axes[0,2].boxplot(data_req, labels=[str(r) for r in reqs])
        axes[0,2].set_title("PQC Security vs Requirement")
        axes[0,2].tick_params(axis='x', rotation=45)
    
    # 2.4 vs ApplicationType
    if 'ApplicationType' in df.columns:
        apps = df['ApplicationType'].unique()
        data_app = [df[df['ApplicationType']==a]['PQC_MLKEM_MLDSA_SecurityScore'].dropna() for a in apps]
        axes[1,0].boxplot(data_app, labels=[str(a) for a in apps])
        axes[1,0].set_title("PQC Security vs Application")
        axes[1,0].tick_params(axis='x', rotation=45)
    
    # 2.5 vs Weather
    if 'Weather' in df.columns:
        weathers = df['Weather'].unique()
        data_w = [df[df['Weather']==w]['PQC_MLKEM_MLDSA_SecurityScore'].dropna() for w in weathers]
        axes[1,1].boxplot(data_w, labels=[str(w) for w in weathers])
        axes[1,1].set_title("PQC Security vs Weather")
    
    # 2.6 vs LOS
    if 'LOS' in df.columns:
        los = df['LOS'].unique()
        data_los = [df[df['LOS']==l]['PQC_MLKEM_MLDSA_SecurityScore'].dropna() for l in los]
        axes[1,2].boxplot(data_los, labels=[str(l) for l in los])
        axes[1,2].set_title("PQC Security vs LOS")
    
    fig.tight_layout()
    save_fig(fig, "2_Security_Layer")

# -----------------------------------------------------------------------------
# 3. Cryptographic Benchmark
# -----------------------------------------------------------------------------
def plot_crypto_benchmark():
    # Insight: Show computational tradeoffs between PQC, Hybrid, and classical schemes.
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    metrics = {
        'Exec Time (ms)': '_T_crypto_ms',
        'CPU Time (\u03bcs)': '_CPUTime_us',
        'Memory (B)': '_MemoryUsed_B',
        'Energy (\u03bcJ)': '_E_total_uJ',
        'BW Overhead (B)': '_AddedBytes'
    }
    
    for i, (title, suffix) in enumerate(metrics.items()):
        means = [df[f"{s}{suffix}"].mean() for s in schemes]
        axes[i].bar(labels, means, color=colors, alpha=0.8, edgecolor='black')
        axes[i].set_title(title)
        axes[i].set_ylabel(title)
        if title != 'Exec Time (ms)':
            axes[i].set_yscale('log')
    
    fig.tight_layout()
    save_fig(fig, "3_Crypto_Benchmark")

# -----------------------------------------------------------------------------
# 4. Security Submetrics Radar
# -----------------------------------------------------------------------------
def plot_radar():
    # Insight: Explain why PQC has higher security across multiple dimensions.
    metrics = ['_ConfidentialityScore', '_AuthenticationScore', '_KeySecurityScore', 
               '_IntegrityScore', '_ReplayResistanceScore', '_PhysicalSecurityScore']
    cat = ['Confidentiality', 'Authentication', 'Key Sec', 'Integrity', 'Replay', 'Physical']
    N = len(cat)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(6,6), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    plt.xticks(angles[:-1], cat)
    
    for s, l, c in zip(schemes, labels, colors):
        values = [df[f"{s}{m}"].mean() for m in metrics]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=l, color=c)
        ax.fill(angles, values, color=c, alpha=0.1)
        
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.title("Security Submetrics Comparison", y=1.08)
    save_fig(fig, "4_Security_Radar")

# -----------------------------------------------------------------------------
# 5. Adaptive Framework
# -----------------------------------------------------------------------------
def plot_framework():
    # Insight: Explains the methodology logically.
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.axis('off')
    
    steps = ["Communication", "Security", "CRITIC Weights", "QoS Weights", 
             "Adaptive Weights", "Utility Computation", "Best Crypto/Link Selection"]
    
    for i, step in enumerate(steps):
        bbox = FancyBboxPatch((0.2, 0.85 - i*0.12), 0.6, 0.08, boxstyle="round,pad=0.02", 
                              ec="black", fc="#e0f3db", lw=1.5)
        ax.add_patch(bbox)
        ax.text(0.5, 0.89 - i*0.12, step, ha='center', va='center', fontsize=12, weight='bold')
        if i < len(steps)-1:
            ax.annotate('', xy=(0.5, 0.85 - i*0.12), xytext=(0.5, 0.85 - i*0.12 - 0.04),
                        arrowprops=dict(arrowstyle="<-", lw=1.5))
            
    save_fig(fig, "5_Adaptive_Framework")

# -----------------------------------------------------------------------------
# 6. QoS Analysis
# -----------------------------------------------------------------------------
def plot_qos():
    # Insight: Explain service-specific adaptation based on Application.
    if 'ApplicationType' not in df.columns:
        return
        
    apps = df['ApplicationType'].unique()
    metrics = ['PQC_MLKEM_MLDSA_Cn_norm', 'PQC_MLKEM_MLDSA_Dn_norm', 
               'PQC_MLKEM_MLDSA_On_norm', 'PQC_MLKEM_MLDSA_Sn_norm', 'PQC_MLKEM_MLDSA_Pout_norm']
    labels_q = ['Capacity', 'Delay', 'Overhead', 'Security', 'Outage']
    
    data = []
    for a in apps:
        data.append(df[df['ApplicationType'] == a][metrics].mean().values)
    
    data = np.array(data)
    fig, ax = plt.subplots(figsize=(6,4))
    cax = ax.matshow(data, cmap='Blues')
    fig.colorbar(cax)
    
    ax.set_xticks(np.arange(len(labels_q)))
    ax.set_yticks(np.arange(len(apps)))
    ax.set_xticklabels(labels_q)
    ax.set_yticklabels([str(a) for a in apps])
    ax.xaxis.set_ticks_position('bottom')
    plt.title("QoS Sub-Utility Heatmap by Application")
    
    for i in range(len(apps)):
        for j in range(len(labels_q)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", color="black")
            
    save_fig(fig, "6_QoS_Heatmap")

# -----------------------------------------------------------------------------
# 7. CRITIC Analysis
# -----------------------------------------------------------------------------
def plot_critic():
    # Insight: Explain objective importance of criteria via CRITIC method representation.
    metrics = ['PQC_MLKEM_MLDSA_Cn_norm', 'PQC_MLKEM_MLDSA_Dn_norm', 
               'PQC_MLKEM_MLDSA_On_norm', 'PQC_MLKEM_MLDSA_Sn_norm']
    labels_q = ['Capacity', 'Delay', 'Overhead', 'Security']
    
    df_m = df[metrics].dropna()
    std = df_m.std().values
    corr = df_m.corr().values
    c = std * np.sum(1 - corr, axis=1)
    w = c / np.sum(c)
    
    fig, ax = plt.subplots(figsize=(5,4))
    ax.bar(labels_q, w, color='#ff7f0e', edgecolor='black', alpha=0.8)
    ax.set_ylabel("CRITIC Objective Weight")
    ax.set_title("Derived CRITIC Weights for Objectives")
    
    save_fig(fig, "7_CRITIC_Weights")

# -----------------------------------------------------------------------------
# 8. Utility Analysis
# -----------------------------------------------------------------------------
def plot_utility():
    # Insight: Explain adaptive decision making utility distribution.
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    # Dist
    utilities = [f"{s}_CryptoUtility" for s in schemes]
    for s, l, c in zip(utilities, labels, colors):
        axes[0,0].hist(df[s].dropna(), bins=30, alpha=0.5, label=l, color=c, density=True)
    axes[0,0].set_title("Utility Distribution")
    axes[0,0].legend()
    
    # Violin
    data = [df[u].dropna() for u in utilities]
    axes[0,1].violinplot(data, showmeans=True)
    axes[0,1].set_xticks(np.arange(1, len(labels) + 1))
    axes[0,1].set_xticklabels(labels)
    axes[0,1].set_title("Utility Violin Plot")
    
    # By App
    if 'ApplicationType' in df.columns:
        apps = df['ApplicationType'].unique()
        app_data = [df[df['ApplicationType']==a]['PQC_MLKEM_MLDSA_CryptoUtility'].dropna() for a in apps]
        axes[1,0].boxplot(app_data, labels=[str(a) for a in apps])
        axes[1,0].set_title("PQC Utility by Application")
        
    # By Weather
    if 'Weather' in df.columns:
        ws = df['Weather'].unique()
        w_data = [df[df['Weather']==w]['PQC_MLKEM_MLDSA_CryptoUtility'].dropna() for w in ws]
        axes[1,1].boxplot(w_data, labels=[str(w) for w in ws])
        axes[1,1].set_title("PQC Utility by Weather")
        
    fig.tight_layout()
    save_fig(fig, "8_Utility_Analysis")

# -----------------------------------------------------------------------------
# 9. Crypto Selection Analysis
# -----------------------------------------------------------------------------
def plot_crypto_selection():
    # Insight: Demonstrate adaptive cryptographic selection.
    if 'Selected_Crypto' not in df.columns: return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    counts = df['Selected_Crypto'].value_counts()
    def get_label(x):
        for s, l in zip(schemes, labels):
            if s == x: return l
        return str(x)
        
    pie_labels = [get_label(x) for x in counts.index]
    axes[0].pie(counts, labels=pie_labels, autopct='%1.1f%%', colors=colors)
    axes[0].set_title("Selected Crypto Overall")
    
    axes[1].bar(pie_labels, counts.values, color=colors, edgecolor='black')
    axes[1].set_title("Selected Crypto Counts")
    
    if 'ApplicationType' in df.columns:
        app_crypto = pd.crosstab(df['ApplicationType'], df['Selected_Crypto'])
        app_crypto.columns = [get_label(x) for x in app_crypto.columns]
        app_crypto.plot(kind='bar', stacked=True, ax=axes[2], color=colors)
        axes[2].set_title("Crypto by Application")
        axes[2].set_ylabel("Count")
        
    fig.tight_layout()
    save_fig(fig, "9_Crypto_Selection")

# -----------------------------------------------------------------------------
# 10. Link Selection Analysis
# -----------------------------------------------------------------------------
def plot_link_selection():
    # Insight: Explain communication adaptation.
    col = None
    if 'Selected_Link' in df.columns: col = 'Selected_Link'
    elif 'Selected_Link_Sec' in df.columns: col = 'Selected_Link_Sec'
    
    if not col: return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors_l = ['#4daf4a', '#377eb8', '#e41a1c']
    
    if 'Weather' in df.columns:
        pd.crosstab(df['Weather'], df[col]).plot(kind='bar', ax=axes[0], color=colors_l)
        axes[0].set_title("Link by Weather")
        
    if 'LOS' in df.columns:
        pd.crosstab(df['LOS'], df[col]).plot(kind='bar', ax=axes[1], color=colors_l)
        axes[1].set_title("Link by LOS")
        
    if 'Distance_m' in df.columns:
        bins = pd.cut(df['Distance_m'], bins=5)
        pd.crosstab(bins, df[col]).plot(kind='bar', ax=axes[2], color=colors_l)
        axes[2].set_title("Link by Distance")
        axes[2].tick_params(axis='x', rotation=45)
        
    fig.tight_layout()
    save_fig(fig, "10_Link_Selection")

# -----------------------------------------------------------------------------
# 11. Correlation Analysis
# -----------------------------------------------------------------------------
def plot_correlation():
    # Insight: Explain feature relationships.
    cols = ['RF_Capacity_bps', 'VLC_Capacity_bps', 'PQC_MLKEM_MLDSA_SecurityScore', 
            'PQC_MLKEM_MLDSA_CryptoDelay_ms', 'PQC_MLKEM_MLDSA_CryptoUtility', 'Distance_m']
    cols = [c for c in cols if c in df.columns]
    
    corr = df[cols].corr()
    
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    fig.colorbar(cax)
    
    clean_labels = [c.replace('PQC_MLKEM_MLDSA_', '').replace('_', ' ') for c in cols]
    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(cols)))
    ax.set_xticklabels(clean_labels, rotation=45, ha='left')
    ax.set_yticklabels(clean_labels)
    ax.xaxis.set_ticks_position('bottom')
    plt.title("Metric Correlation Matrix", pad=20)
    save_fig(fig, "11_Correlation")

# -----------------------------------------------------------------------------
# 12. PCA Visualization
# -----------------------------------------------------------------------------
def plot_pca():
    # Insight: Show separation of cryptographic choices based on performance metrics.
    features = [f"{s}_CryptoUtility" for s in schemes] + [f"{s}_SecurityScore" for s in schemes]
    
    if 'Selected_Crypto' in df.columns and all(f in df.columns for f in features):
        X = df[features].dropna()
        y = df.loc[X.index, 'Selected_Crypto']
        
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)
        
        fig, ax = plt.subplots(figsize=(6, 5))
        for i, s in enumerate(schemes):
            mask = (y == s)
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], label=labels[i], color=colors[i], alpha=0.6, s=15)
            
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.set_title("PCA of Cryptographic Performance")
        ax.legend()
        save_fig(fig, "12_PCA")

# -----------------------------------------------------------------------------
# 13. Feature Importance
# -----------------------------------------------------------------------------
def plot_feature_importance():
    # Insight: Identify most influential features for Crypto Selection.
    if 'Selected_Crypto' not in df.columns: return
    
    features = ['Distance_m', 'SNR_RF_dB', 'SNR_VLC_dB', 'Speed_mps', 'PQC_MLKEM_MLDSA_SecurityScore']
    features = [f for f in features if f in df.columns]
    
    X = df[features].dropna()
    y = df.loc[X.index, 'Selected_Crypto']
    
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(X, y)
    
    fig, ax = plt.subplots(figsize=(6, 4))
    indices = np.argsort(rf.feature_importances_)
    ax.barh(range(len(indices)), rf.feature_importances_[indices], color='#1f77b4', edgecolor='black')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([features[i].replace('_', ' ') for i in indices])
    ax.set_xlabel("Gini Importance")
    ax.set_title("Feature Importance for Crypto Selection")
    save_fig(fig, "13_Feature_Importance")

# -----------------------------------------------------------------------------
# 14. Tradeoff Analysis
# -----------------------------------------------------------------------------
def plot_tradeoff():
    # Insight: Illustrate tradeoffs between Security and Performance.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Sec vs Throughput
    for s, l, c in zip(schemes, labels, colors):
        axes[0].scatter(df[f"{s}_SecureThroughput_bps"], df[f"{s}_SecurityScore"], 
                        label=l, color=c, alpha=0.3, s=10)
    axes[0].set_xlabel("Secure Throughput (bps)")
    axes[0].set_ylabel("Security Score")
    axes[0].set_title("Security vs Throughput")
    axes[0].set_xscale('log')
    
    # Sec vs Delay
    for s, l, c in zip(schemes, labels, colors):
        axes[1].scatter(df[f"{s}_CryptoDelay_ms"], df[f"{s}_SecurityScore"], 
                        label=l, color=c, alpha=0.3, s=10)
    axes[1].set_xlabel("Crypto Delay (ms)")
    axes[1].set_title("Security vs Delay")
    axes[1].set_xscale('log')
    
    # Sec vs Energy
    for s, l, c in zip(schemes, labels, colors):
        axes[2].scatter(df[f"{s}_E_total_uJ"], df[f"{s}_SecurityScore"], 
                        label=l, color=c, alpha=0.3, s=10)
    axes[2].set_xlabel("Energy (\u03bcJ)")
    axes[2].set_title("Security vs Energy")
    axes[2].set_xscale('log')
    axes[2].legend()
    
    fig.tight_layout()
    save_fig(fig, "14_Tradeoff")

# -----------------------------------------------------------------------------
# 15. Weather Analysis
# -----------------------------------------------------------------------------
def plot_weather():
    # Insight: Show communication robustness under varying weather.
    if 'Weather' not in df.columns: return
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    weathers = df['Weather'].unique()
    
    data_rf = [df[df['Weather']==w]['RF_Capacity_bps'].dropna() for w in weathers]
    data_vlc = [df[df['Weather']==w]['VLC_Capacity_bps'].dropna() for w in weathers]
    
    axes[0].boxplot(data_rf, labels=[str(w) for w in weathers])
    axes[0].set_title("RF Capacity by Weather")
    axes[0].set_ylabel("Capacity (bps)")
    
    axes[1].boxplot(data_vlc, labels=[str(w) for w in weathers])
    axes[1].set_title("VLC Capacity by Weather")
    
    fig.tight_layout()
    save_fig(fig, "15_Weather_Robustness")

# -----------------------------------------------------------------------------
# 16. Distance Analysis
# -----------------------------------------------------------------------------
def plot_distance():
    # Insight: Explain mobility effects on communication and security.
    if 'Distance_m' not in df.columns: return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Sort by distance for line plots
    df_s = df.sort_values('Distance_m')
    dist = df_s['Distance_m']
    
    # Rolling mean for smooth lines
    window = max(1, len(df_s)//50)
    
    axes[0].plot(dist, df_s['RF_Capacity_bps'].rolling(window).mean(), label='RF', color='#4daf4a')
    axes[0].plot(dist, df_s['VLC_Capacity_bps'].rolling(window).mean(), label='VLC', color='#377eb8')
    axes[0].set_xlabel("Distance (m)")
    axes[0].set_ylabel("Capacity (bps)")
    axes[0].set_title("Distance vs Capacity")
    axes[0].legend()
    
    axes[1].plot(dist, df_s['RF_BER'].rolling(window).mean(), label='RF', color='#4daf4a')
    axes[1].plot(dist, df_s['VLC_BER'].rolling(window).mean(), label='VLC', color='#377eb8')
    axes[1].set_yscale('log')
    axes[1].set_xlabel("Distance (m)")
    axes[1].set_ylabel("BER")
    axes[1].set_title("Distance vs BER")
    
    axes[2].plot(dist, df_s['PQC_MLKEM_MLDSA_SecurityScore'].rolling(window).mean(), label='PQC', color=colors[0])
    axes[2].set_xlabel("Distance (m)")
    axes[2].set_ylabel("Security Score")
    axes[2].set_title("Distance vs Security")
    
    fig.tight_layout()
    save_fig(fig, "16_Distance_Effects")

# -----------------------------------------------------------------------------
# 17. LOS Analysis
# -----------------------------------------------------------------------------
def plot_los():
    # Insight: Demonstrate the importance of VLC line-of-sight.
    if 'LOS' not in df.columns: return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    los_vals = df['LOS'].unique()
    
    data_c = [df[df['LOS']==l]['VLC_Capacity_bps'].dropna() for l in los_vals]
    axes[0].boxplot(data_c, labels=[str(l) for l in los_vals])
    axes[0].set_title("VLC Capacity vs LOS")
    axes[0].set_ylabel("Capacity (bps)")
    
    data_s = [df[df['LOS']==l]['PQC_MLKEM_MLDSA_SecurityScore'].dropna() for l in los_vals]
    axes[1].boxplot(data_s, labels=[str(l) for l in los_vals])
    axes[1].set_title("PQC Security vs LOS")
    
    data_u = [df[df['LOS']==l]['PQC_MLKEM_MLDSA_CryptoUtility'].dropna() for l in los_vals]
    axes[2].boxplot(data_u, labels=[str(l) for l in los_vals])
    axes[2].set_title("PQC Utility vs LOS")
    
    fig.tight_layout()
    save_fig(fig, "17_LOS_Analysis")

if __name__ == "__main__":
    print("Generating IEEE Figures...")
    plot_comm_layer()
    plot_security_layer()
    plot_crypto_benchmark()
    plot_radar()
    plot_framework()
    plot_qos()
    plot_critic()
    plot_utility()
    plot_crypto_selection()
    plot_link_selection()
    plot_correlation()
    plot_pca()
    plot_feature_importance()
    plot_tradeoff()
    plot_weather()
    plot_distance()
    plot_los()
    print("Done. All figures saved in 'ieee_figures' directory.")
