"""
compute_stats.py  --  Updated for CSF-enhanced PQC dataset
===========================================================
Reads Final_Dataset_with_PQC.csv and prints:
  1. Mean / Std / Min / Max for every metric across all 4 schemes
  2. New CSF (Cryptographic Strength Factor) values per scheme
  3. Pre-CSF vs Post-CSF submetric comparison
  4. Selected_Crypto and Selected_Link distributions
  5. Best/Worst scheme ranking per metric
  6. % Improvement: Proposed (ML-KEM+ML-DSA) vs best classical baseline
"""

import pandas as pd
import numpy as np
import sys

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv("Final_Dataset_with_PQC.csv")
print(f"ROWS: {len(df)}   COLS: {len(df.columns)}")

# ── Scheme definitions (must match add_pqc_layer.py SCHEME_CLASSES keys) ─────
SNAMES = ["PQC_MLKEM_MLDSA", "Hybrid_Kyber_ECC", "ECC_ECDSA", "RSA2048"]
SHORT  = {
    "PQC_MLKEM_MLDSA":   "ML-KEM+ML-DSA (Proposed)",
    "Hybrid_Kyber_ECC":  "Hybrid Kyber+ECC",
    "ECC_ECDSA":         "ECC+ECDSA",
    "RSA2048":           "RSA-2048",
}

def col(s, m):
    return f"{s}_{m}"

def _present(s, m):
    """Return True only when the column actually exists in the loaded CSV."""
    return col(s, m) in df.columns

def stat_row(s, m, label, width=30):
    if not _present(s, m):
        return f"  {label:{width}s}: [COLUMN NOT FOUND]"
    v = df[col(s, m)]
    return (f"  {label:{width}s}: mean={v.mean():.5f}  std={v.std():.5f}"
            f"  min={v.min():.5f}  max={v.max():.5f}")

# ─────────────────────────────────────────────────────────────────────────────
# 1. MEAN ± STD / MIN / MAX PER SCHEME  (all metrics)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*72)
print("SECTION 1 — MEAN ± STD PER SCHEME (all metrics)")
print("="*72)

ALL_METRICS = [
    # --- Performance / Overhead ---
    ("T_crypto_ms",            "Crypto Time (ms)            "),
    ("E_total_uJ",             "Energy (uJ)                 "),
    ("CPUUtilization",         "CPU Utilization (%)          "),
    ("MemoryUsed_B",           "Memory Used (B)              "),
    ("TimeOverhead",           "Time Overhead [0-1]          "),
    ("MemoryOverhead",         "Memory Overhead [0-1]        "),
    ("BandwidthOverhead",      "Bandwidth Overhead [0-1]     "),
    ("CryptoOverhead",         "Crypto Overhead [0-1]        "),
    # --- Secure communication ---
    ("SecureDelay_ms",         "Secure Delay (ms)            "),
    ("SecureThroughput_bps",   "Secure Throughput (bps)      "),
    ("SecureBER",              "Secure BER                   "),
    ("SecureOutage",           "Secure Outage Prob.          "),
    # --- Security score (post-CSF) ---
    ("SecurityScore",          "Security Score [0-1]         "),
    ("CryptoUtility",          "Crypto Utility               "),
    # --- Security submetrics (post-CSF) ---
    ("ConfidentialityScore",   "Confidentiality Score        "),
    ("AuthenticationScore",    "Authentication Score         "),
    ("KeySecurityScore",       "Key Security Score           "),
    ("IntegrityScore",         "Integrity Score              "),
    ("ReplayResistanceScore",  "Replay Resistance Score      "),
    ("PhysicalSecurityScore",  "Physical Security Score      "),
    # --- CSF provenance (new, Section 6.5) ---
    ("CSF_KEM",                "CSF – KEM [0-1]              "),
    ("CSF_Sig",                "CSF – Signature [0-1]        "),
    ("ClassicalSecBits_KEM",   "Classical Security Bits (KEM)"),
    ("QuantumSecBits_KEM",     "Quantum Security Bits (KEM)  "),
    # --- Channel-layer pre-CSF submetrics ---
    ("C_s_channel",            "C_s channel (pre-CSF)        "),
    ("A_s_channel",            "A_s channel (pre-CSF)        "),
    ("K_s_channel",            "K_s channel (pre-CSF)        "),
    ("I_s_channel",            "I_s channel (pre-CSF)        "),
]

for s in SNAMES:
    print(f"\n{'─'*72}")
    print(f"  {SHORT[s]}")
    print(f"{'─'*72}")
    for metric, label in ALL_METRICS:
        print(stat_row(s, metric, label))

# ─────────────────────────────────────────────────────────────────────────────
# 2. CSF VALUES SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*72)
print("SECTION 2 — CRYPTOGRAPHIC STRENGTH FACTOR (CSF) SUMMARY")
print("  (Section 6.5 of add_pqc_layer.py — NIST FIPS 203/204/205 grounded)")
print("="*72)

csf_cols = [
    ("CSF_KEM",               "CSF KEM (dual-threat)   "),
    ("CSF_Sig",               "CSF Sig (dual-threat)   "),
    ("ClassicalSecBits_KEM",  "Classical bits (KEM)    "),
    ("QuantumSecBits_KEM",    "Quantum bits (KEM)      "),
    ("ClassicalSecBits_Sig",  "Classical bits (Sig)    "),
    ("QuantumSecBits_Sig",    "Quantum bits (Sig)      "),
]

print(f"\n{'Scheme':<30} {'CSF_KEM':>10} {'CSF_Sig':>10} "
      f"{'cl_KEM':>8} {'q_KEM':>6} {'cl_Sig':>8} {'q_Sig':>6}")
print("-" * 80)
for s in SNAMES:
    vals = [df[col(s, m)].iloc[0] if _present(s, m) else float("nan")
            for m, _ in csf_cols]
    print(f"{SHORT[s]:<30} {vals[0]:>10.4f} {vals[1]:>10.4f} "
          f"{vals[2]:>8.0f} {vals[3]:>6.0f} {vals[4]:>8.0f} {vals[5]:>6.0f}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. PRE-CSF vs POST-CSF SUBMETRIC COMPARISON
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*72)
print("SECTION 3 — PRE-CSF vs POST-CSF SUBMETRIC COMPARISON")
print("  Shows how CSF blending shifts security scores from channel-only values")
print("="*72)

pre_post = [
    ("C_s_channel", "ConfidentialityScore", "Confidentiality"),
    ("A_s_channel", "AuthenticationScore",  "Authentication"),
    ("K_s_channel", "KeySecurityScore",     "Key Security"),
    ("I_s_channel", "IntegrityScore",       "Integrity"),
]

for s in SNAMES:
    print(f"\n  {SHORT[s]}:")
    print(f"  {'Metric':<18} {'Pre-CSF (channel)':>20} {'Post-CSF (final)':>20} {'Delta':>10}")
    print(f"  {'-'*70}")
    for pre_m, post_m, label in pre_post:
        if _present(s, pre_m) and _present(s, post_m):
            pre  = df[col(s, pre_m)].mean()
            post = df[col(s, post_m)].mean()
            delta = post - pre
            print(f"  {label:<18} {pre:>20.5f} {post:>20.5f} {delta:>+10.5f}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. SELECTION DISTRIBUTIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*72)
print("SECTION 4 — SELECTION DISTRIBUTIONS")
print("="*72)

if "Selected_Crypto" in df.columns:
    print("\n=== Selected_Crypto Distribution ===")
    vc = df["Selected_Crypto"].value_counts()
    for k, v in vc.items():
        print(f"  {SHORT.get(k, k):<35}: {v:6d}  ({v/len(df)*100:.2f}%)")

if "Selected_Link" in df.columns:
    print("\n=== Selected_Link (original) ===")
    for k, v in df["Selected_Link"].value_counts().items():
        print(f"  {k:<15}: {v:6d}  ({v/len(df)*100:.2f}%)")

if "Selected_Link_Sec" in df.columns:
    print("\n=== Selected_Link_Sec (PQC-aware) ===")
    for k, v in df["Selected_Link_Sec"].value_counts().items():
        print(f"  {k:<15}: {v:6d}  ({v/len(df)*100:.2f}%)")

if "ApplicationType" in df.columns and "Selected_Crypto" in df.columns:
    print("\n=== Selected_Crypto by ApplicationType ===")
    ct = pd.crosstab(df["ApplicationType"], df["Selected_Crypto"], normalize="index")
    print(ct.round(3).to_string())

# ─────────────────────────────────────────────────────────────────────────────
# 5. BEST / WORST SCHEME PER METRIC
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*72)
print("SECTION 5 — BEST / WORST SCHEME PER METRIC")
print("="*72)

# Filter to only schemes/columns present in the CSV
active = [s for s in SNAMES if _present(s, "SecurityScore")]

higher_better = [
    ("SecurityScore",          "Security Score (post-CSF) "),
    ("ConfidentialityScore",   "Confidentiality Score     "),
    ("AuthenticationScore",    "Authentication Score      "),
    ("KeySecurityScore",       "Key Security Score        "),
    ("IntegrityScore",         "Integrity Score           "),
    ("ReplayResistanceScore",  "Replay Resistance Score   "),
    ("PhysicalSecurityScore",  "Physical Security Score   "),
    ("CryptoUtility",          "Crypto Utility            "),
    ("SecureThroughput_bps",   "Secure Throughput (bps)   "),
    ("CSF_KEM",                "CSF – KEM                 "),
    ("CSF_Sig",                "CSF – Signature           "),
]
lower_better = [
    ("T_crypto_ms",       "Crypto Time (ms)          "),
    ("SecureDelay_ms",    "Secure Delay (ms)          "),
    ("CryptoOverhead",    "Crypto Overhead            "),
    ("E_total_uJ",        "Energy (uJ)                "),
    ("MemoryUsed_B",      "Memory Used (B)            "),
    ("CPUUtilization",    "CPU Utilization (%)        "),
    ("TimeOverhead",      "Time Overhead              "),
    ("BandwidthOverhead", "Bandwidth Overhead         "),
]

print(f"\n{'Metric':<30} {'BEST':>42} {'WORST':>42}")
print("-" * 120)
for metric, label in higher_better:
    if not any(_present(s, metric) for s in active): continue
    means = {s: df[col(s, metric)].mean() for s in active if _present(s, metric)}
    best  = max(means, key=means.get)
    worst = min(means, key=means.get)
    print(f"  {label:<28}: BEST={SHORT[best]:<28}({means[best]:.4f})  "
          f"WORST={SHORT[worst]:<28}({means[worst]:.4f})")

for metric, label in lower_better:
    if not any(_present(s, metric) for s in active): continue
    means = {s: df[col(s, metric)].mean() for s in active if _present(s, metric)}
    best  = min(means, key=means.get)
    worst = max(means, key=means.get)
    print(f"  {label:<28}: BEST={SHORT[best]:<28}({means[best]:.4f})  "
          f"WORST={SHORT[worst]:<28}({means[worst]:.4f})")

# ─────────────────────────────────────────────────────────────────────────────
# 6. PERCENTAGE IMPROVEMENT: PROPOSED vs CLASSICAL BASELINES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*72)
print("SECTION 6 — PERCENTAGE IMPROVEMENT: ML-KEM+ML-DSA vs Classical Baselines")
print("="*72)

improvement_metrics = [
    # (column, label,              higher_is_better)
    ("SecurityScore",         "Security Score (post-CSF)", True),
    ("ConfidentialityScore",  "Confidentiality Score",     True),
    ("AuthenticationScore",   "Authentication Score",      True),
    ("KeySecurityScore",      "Key Security Score",        True),
    ("PhysicalSecurityScore", "Physical Security Score",   True),
    ("CryptoUtility",         "Crypto Utility",            True),
    ("SecureThroughput_bps",  "Secure Throughput",         True),
    ("T_crypto_ms",           "Crypto Time",               False),
    ("CryptoOverhead",        "Crypto Overhead",           False),
    ("E_total_uJ",            "Energy",                    False),
    ("MemoryUsed_B",          "Memory Used",               False),
    ("CSF_KEM",               "CSF – KEM",                 True),
    ("CSF_Sig",               "CSF – Signature",           True),
]

classical = [s for s in ["ECC_ECDSA", "RSA2048"] if _present(s, "SecurityScore")]
proposed_key = "PQC_MLKEM_MLDSA"

print(f"\n{'Metric':<28} {'Proposed':>12} {'Best Classical':>30} {'Delta':>10}")
print("-" * 90)
for metric, label, hb in improvement_metrics:
    if not _present(proposed_key, metric): continue
    prop_val = df[col(proposed_key, metric)].mean()
    cl_vals  = {s: df[col(s, metric)].mean() for s in classical if _present(s, metric)}
    if not cl_vals: continue
    best_cl_val  = max(cl_vals.values()) if hb else min(cl_vals.values())
    best_cl_name = (max(cl_vals, key=cl_vals.get) if hb
                    else min(cl_vals, key=cl_vals.get))
    pct = (prop_val - best_cl_val) / abs(best_cl_val) * 100 if best_cl_val != 0 else float("nan")
    print(f"  {label:<26}: {prop_val:>12.4f}   "
          f"{SHORT[best_cl_name]:<22}({best_cl_val:.4f})   Delta={pct:>+7.2f}%")

print("\n[DONE] compute_stats.py complete.")
