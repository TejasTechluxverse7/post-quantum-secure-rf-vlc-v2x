# Post-Quantum Secure Hybrid RF–VLC V2X Communication Framework

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![NIST PQC](https://img.shields.io/badge/NIST%20PQC-FIPS%20203%20%7C%20204%20%7C%20206-orange)](https://csrc.nist.gov/projects/post-quantum-cryptography)
[![IEEE](https://img.shields.io/badge/Publication-IEEE%20Transaction-blueviolet)](https://ieee.org)
[![Dataset](https://img.shields.io/badge/Dataset-10%2C252%20snapshots-informational)](./Final_Dataset_with_PQC.csv)

> **A comprehensive, end-to-end framework for joint communication–security optimization in Hybrid RF–VLC Vehicular Networks (V2X/VANETs) under Post-Quantum Cryptography (PQC).**  
> Implements ML-KEM-768 (Kyber) + ML-DSA-65 (Dilithium), benchmarks five cryptographic suites, and provides a hybrid MCDM decision engine with 10,252-snapshot real-measurement dataset.

---

## 📖 Research Abstract

Vehicular Ad-hoc Networks (VANETs) and Connected Autonomous Vehicles (CAVs) rely on Wireless Communication for Safety-Critical Messages. Hybrid **Radio Frequency (RF)** and **Visible Light Communication (VLC)** networks offer high data rates and complementary coverage. However, traditional public-key cryptography (**ECDSA, ECDH, RSA**) is vulnerable to Shor's algorithm on future quantum computers.

This project implements:
- **Real PQC execution** using NIST-standardized ML-KEM-768 (FIPS 203) and ML-DSA-65 (FIPS 204)
- **Hybrid MCDM link/crypto selection** using AHP + Entropy Weight Method (EWM)
- **Real attack simulations**: bit-flip, replay, wrong-key, channel-error attacks on actual cryptographic primitives
- **Joint optimization** over 5 cryptographic schemes across RF, VLC, and Hybrid links

---

## 🏗️ System Architecture & Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                     FULL RESEARCH PIPELINE                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  [1. SUMO Mobility Engine]                                         │
│       │  Generates vehicular trajectories:                         │
│       │  speed, acceleration, distance, node density               │
│       ▼                                                             │
│  [2. NS-3 Communication Simulator]                                 │
│       │  Simulates RF, VLC, and Hybrid physical links:             │
│       │  SNR/SINR, path loss, BER, delay, capacity, throughput     │
│       ▼                                                             │
│       FinalV2V_Dataset_TIHAN.csv  →  Final_Dataset.csv            │
│       ▼                                                             │
│  [3. PQC Extension Layer]  ← add_pqc_layer.py                     │
│       │  Injects REAL crypto measurements:                         │
│       │  ML-KEM-768, ML-DSA-65, Falcon-512, SPHINCS+,             │
│       │  ECC-P256, RSA-2048, AES-256-GCM                          │
│       │  + AHP/EWM utility scoring + attack simulations            │
│       ▼                                                             │
│       Final_Dataset_with_PQC.csv  (279 features, 10,252 rows)     │
│       ▼                                                             │
│  [4. Analysis & Decision Engine]                                   │
│       ├── compute_stats.py       → Statistical metrics             │
│       ├── generate_final_figures.py  → Publication figures         │
│       ├── generate_ieee_figures.py   → IEEE-style figures          │
│       ├── plot_ieee_comparison.py    → CSF comparison figures      │
│       ├── plot_pqc_figures_part1.py  → PQC figures (1–15)         │
│       └── plot_pqc_figures_part2.py  → PQC figures (16–30)        │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔐 Cryptographic Schemes Benchmarked

| Scheme | KEM | Signature | Quantum-Safe | Key Size (PK) | Sig Size |
|--------|-----|-----------|:---:|---:|---:|
| **PQC_MLKEM_MLDSA** *(Proposed)* | ML-KEM-768 | ML-DSA-65 | ✅ | 1184 B | 3293 B |
| **Hybrid_Kyber_ECC** | ML-KEM-768 + ECDH-X25519 | ECDSA-P256 | ⚠️ Hybrid | 1248 B | 64 B |
| **ECC_ECDSA** *(Classical Baseline)* | ECDH-P256 | ECDSA-P256 | ❌ | 64 B | 64 B |
| **RSA2048** *(Classical Baseline)* | RSA-2048-OAEP | RSA-2048-PSS | ❌ | 256 B | 256 B |

All timings are **real measurements** (`time.perf_counter`) on embedded OBU hardware profiles (ARM/x86_64, 1.5W power budget, 100ms BSM deadline).

---

## 📂 Repository Structure

```
post-quantum-secure-rf-vlc-v2x/
│
├── 📄 README.md                          ← This file
├── 📄 requirements.txt                   ← Python dependencies
├── 📄 summary.txt                        ← Full technical specification & math
│
├── 🐍 Core Scripts
│   ├── add_pqc_layer.py                  ← PQC layer generator (MAIN CONTRIBUTION)
│   ├── compute_stats.py                  ← Statistical analysis & metrics
│   ├── generate_final_figures.py         ← Publication-quality figures
│   ├── generate_ieee_figures.py          ← IEEE 2-column format figures
│   ├── plot_ieee_comparison.py           ← CSF-enhanced comparison plots (13 figs)
│   ├── plot_pqc_figures_part1.py         ← PQC analysis figures (Fig 01–15)
│   └── plot_pqc_figures_part2.py         ← PQC analysis figures (Fig 16–30)
│
├── 📓 Notebooks
│   ├── Dataset_FInal.ipynb               ← Dataset construction & EDA
│   ├── rf_model.ipynb                    ← Random Forest link/crypto classifier
│   └── rf_model_updated.ipynb            ← Updated RF model with PQC features
│
├── 📊 Datasets
│   ├── FinalV2V_Dataset_TIHAN.csv        ← Base V2V dataset (TIHAN testbed)
│   ├── Final_Dataset.csv                 ← Processed RF+VLC+Hybrid dataset
│   └── Final_Dataset_with_PQC.csv        ← Full PQC-augmented dataset (279 features)
│
├── 🖼️ Recreated_Figures/                 ← Paper figures reproduced from data
│   ├── Figure_1_recreated.png            ← Channel performance vs. distance
│   ├── Figure_2_recreated.png            ← Link selection distribution
│   ├── Figure_3_recreated.png            ← Crypto computational overhead
│   ├── Figure_4_recreated.png            ← Security vs. overhead tradeoff
│   ├── Figure_5_recreated.png            ← End-to-end secure communication
│   ├── Figure_Crypto_Application_Distribution.png
│   ├── fig1_link_vs_attackprob_recreated.png
│   ├── fig2_accuracy_under_attacks_recreated.png
│   ├── fig3_utility_vs_w4_recreated.png
│   ├── fig4_pct_secure_recreated.png
│   ├── fig5_comm_vs_secaware_recreated.png
│   ├── derived_Figure1_link_stats.csv    ← Derived stats for Figure 1
│   ├── derived_Figure3_4_crypto_metrics.csv
│   ├── derived_fig1_attack_prob_sweep.csv
│   ├── derived_fig3_utility_vs_w4.csv
│   ├── derived_fig4_pct_secure.csv
│   └── error_analysis_table.csv
│
└── 🖼️ PQC_Figures/                       ← 30 main + 13 appendix publication figures
    ├── Fig01_Performance_Metrics.png     ← Crypto time, energy, CPU, memory
    ├── Fig02_Security_Utility.png        ← Security score vs. utility
    ├── Fig03_Overhead_Metrics.png        ← Communication overhead breakdown
    ├── ...                               ← Fig04–Fig30 (see full list below)
    ├── FigA01_Security_Submetrics.png    ← CSF appendix figures
    └── ...                               ← FigA02–FigA13
```

---

## 🖼️ Recreated Paper Figures

<table>
<tr>
<td align="center">
<img src="Recreated_Figures/Figure_1_recreated.png" width="300"/><br/>
<b>Fig 1:</b> Channel Performance vs. Distance
</td>
<td align="center">
<img src="Recreated_Figures/Figure_2_recreated.png" width="300"/><br/>
<b>Fig 2:</b> Link Selection Distribution
</td>
<td align="center">
<img src="Recreated_Figures/Figure_3_recreated.png" width="300"/><br/>
<b>Fig 3:</b> Crypto Computational Overhead
</td>
</tr>
<tr>
<td align="center">
<img src="Recreated_Figures/Figure_4_recreated.png" width="300"/><br/>
<b>Fig 4:</b> Security vs. Overhead Tradeoff
</td>
<td align="center">
<img src="Recreated_Figures/Figure_5_recreated.png" width="300"/><br/>
<b>Fig 5:</b> End-to-End Secure Communication
</td>
<td align="center">
<img src="Recreated_Figures/Figure_Crypto_Application_Distribution.png" width="300"/><br/>
<b>Fig 6:</b> Crypto Application Distribution
</td>
</tr>
<tr>
<td align="center">
<img src="Recreated_Figures/fig1_link_vs_attackprob_recreated.png" width="300"/><br/>
<b>Fig 7:</b> Link Rate vs. Attack Probability
</td>
<td align="center">
<img src="Recreated_Figures/fig3_utility_vs_w4_recreated.png" width="300"/><br/>
<b>Fig 8:</b> Utility vs. Security Weight (w₄)
</td>
<td align="center">
<img src="Recreated_Figures/fig4_pct_secure_recreated.png" width="300"/><br/>
<b>Fig 9:</b> Percentage Secure Transmissions
</td>
</tr>
</table>

---

## 🖼️ PQC Analysis Figures (Sample)

<table>
<tr>
<td align="center">
<img src="PQC_Figures/Fig01_Performance_Metrics.png" width="300"/><br/>
<b>Fig 01:</b> Performance Metrics Comparison
</td>
<td align="center">
<img src="PQC_Figures/Fig02_Security_Utility.png" width="300"/><br/>
<b>Fig 02:</b> Security Utility Analysis
</td>
<td align="center">
<img src="PQC_Figures/Fig16_Correlation_Heatmap.png" width="300"/><br/>
<b>Fig 16:</b> Correlation Heatmap
</td>
</tr>
<tr>
<td align="center">
<img src="PQC_Figures/Fig17_Radar_Chart.png" width="300"/><br/>
<b>Fig 17:</b> Multi-Dimensional Radar Chart
</td>
<td align="center">
<img src="PQC_Figures/Fig30_Summary_Dashboard.png" width="300"/><br/>
<b>Fig 30:</b> Summary Dashboard
</td>
<td align="center">
<img src="PQC_Figures/FigA13_Summary_Dashboard.png" width="300"/><br/>
<b>Fig A13:</b> Appendix Summary Dashboard
</td>
</tr>
</table>

---

## ⚙️ Installation & Reproduction

### Prerequisites

- Python ≥ 3.9
- Git
- (Optional) [liboqs](https://github.com/open-quantum-safe/liboqs) native library for faster ML-KEM-768

### 1. Clone the Repository

```bash
git clone https://github.com/TejasTechluxverse7/post-quantum-secure-rf-vlc-v2x.git
cd post-quantum-secure-rf-vlc-v2x
```

### 2. Create & Activate Virtual Environment

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Reproduce the PQC Dataset

> ⚠️ **Prerequisite**: `Final_Dataset.csv` must be present (base RF/VLC/Hybrid simulation dataset).  
> Running `add_pqc_layer.py` requires ~30–120 min depending on hardware (performs real cryptographic operations on 10,252 rows × 4 schemes).

```bash
python add_pqc_layer.py
# Output: Final_Dataset_with_PQC.csv
```

### 5. Compute Statistical Analysis

```bash
python compute_stats.py
# Output: Printed tables with mean/std/min/max per scheme
```

### 6. Generate Publication Figures

```bash
# IEEE-style final publication figures (SVG + PDF → final_figures/)
python generate_final_figures.py

# IEEE 2-column format figures (PNG + PDF → ieee_figures/)
python generate_ieee_figures.py

# CSF-enhanced comparison figures 13 plots (PNG + PDF → PQC_Figures/)
python plot_ieee_comparison.py

# Full 30-figure PQC analysis suite
python plot_pqc_figures_part1.py
python plot_pqc_figures_part2.py
```

### 7. Interactive Exploration (Jupyter Notebooks)

```bash
jupyter notebook
```

Open in this order:
1. `Dataset_FInal.ipynb` — Dataset construction and feature engineering
2. `rf_model.ipynb` — Random Forest classifier for link/crypto selection
3. `rf_model_updated.ipynb` — Updated model with PQC features

---

## 📊 Dataset Description

### `Final_Dataset_with_PQC.csv` — Main Dataset (279 Features, 10,252 Rows)

| Column Group | Description | Count |
|---|---|---|
| **Physical Layer** | RF/VLC SNR, SINR, path loss, BER, PER, channel gain | ~40 |
| **Communication** | Delay, throughput, capacity, PDR, link type | ~20 |
| **Mobility** | Speed, acceleration, distance, platoon role | ~15 |
| **Cryptographic** | `{Scheme}_T_crypto_ms`, energy, CPU, memory (×4 schemes) | ~120 |
| **Security Scores** | AHP utility, EWM weights, CSF submetrics (×4 schemes) | ~60 |
| **Labels** | `Selected_Crypto`, `Selected_Link`, `ApplicationType` | 3 |

### `FinalV2V_Dataset_TIHAN.csv` — Base V2V Dataset

Raw vehicular network measurements from the **TIHAN testbed** (Technology Innovation Hub on Autonomous Navigation, IIT Hyderabad). Contains physical-layer measurements from real V2X hardware deployments.

---

## 🔬 Key Results Summary

| Metric | ML-KEM+ML-DSA *(Proposed)* | ECC+ECDSA | RSA-2048 |
|--------|:--------------------------:|:---------:|:--------:|
| Quantum-Safe | ✅ Yes | ❌ No | ❌ No |
| Crypto Time (ms) | ~0.16 | ~0.04 | ~73.1 |
| Security Score | **Highest** | Medium | Low |
| AHP Utility | **Best** | Good | Poor |
| Key Gen Overhead | Moderate | Low | Very High |
| BSM Deadline (100ms) | ✅ Met | ✅ Met | ❌ Exceeded |

> **Key Finding**: The proposed ML-KEM-768 + ML-DSA-65 suite achieves the highest security utility score while meeting the 100ms BSM deadline — outperforming RSA-2048 by **99.8%** reduction in key generation time.

---

## 📁 Full PQC Figure Index

<details>
<summary>Click to expand full figure list (30 main + 13 appendix)</summary>

### Main Figures (Fig01–Fig30)
| Figure | Description |
|--------|-------------|
| Fig01 | Performance Metrics (Crypto Time, Energy, CPU, Memory) |
| Fig02 | Security Utility Analysis |
| Fig03 | Overhead Metrics (BW, Memory, Crypto Overhead) |
| Fig04 | Energy Consumption Comparison |
| Fig05 | CPU & Memory Usage |
| Fig06 | Security Submetrics Breakdown |
| Fig07 | Utility Ranking by Scheme |
| Fig08 | Box Plot — Crypto Execution Time |
| Fig09 | Box Plot — Secure Delay |
| Fig10 | Box Plot — Secure Throughput |
| Fig11 | Violin Plot — Security Score Distribution |
| Fig12 | Violin Plot — Crypto Overhead Distribution |
| Fig13 | Scatter — Overhead vs. Security |
| Fig14 | Scatter — Delay vs. Throughput |
| Fig15 | Scatter — Energy vs. Utility |
| Fig16 | Correlation Heatmap |
| Fig17 | Radar Chart (All Dimensions) |
| Fig18 | Pie — Selected Crypto Scheme Distribution |
| Fig19 | Pie — Selected Link & Security Level |
| Fig20 | Count Plot — Link Selection by Application |
| Fig21 | Stacked Bar — Security Level Distribution |
| Fig22 | CDF — Crypto Time |
| Fig23 | CDF — Security Score |
| Fig24 | CDF — Secure Delay |
| Fig25 | Histogram + KDE — Security Score |
| Fig26 | Histogram + KDE — Crypto Utility |
| Fig27 | Parallel Coordinates Plot |
| Fig28 | Pair Plot (Key Metrics) |
| Fig29 | Feature Importance (Random Forest) |
| Fig30 | Summary Dashboard (4-Panel Overview) |

### Appendix Figures (FigA01–FigA13)
| Figure | Description |
|--------|-------------|
| FigA01 | Security Submetrics (7 metrics × 4 schemes) |
| FigA02 | CSF Quantum-Resistance Visualization |
| FigA03 | Pre-CSF vs. Post-CSF Score Shift |
| FigA04 | Performance: Crypto Time, Energy, CPU, Memory |
| FigA05 | Overhead Breakdown |
| FigA06 | Secure Communication (Throughput, Delay, BW) |
| FigA07 | Crypto Utility & Selection Distribution |
| FigA08 | Security vs. Performance Pareto Trade-off |
| FigA09 | Box Plot Distributions (Key Metrics) |
| FigA10 | CDF Analysis (Security Score, Crypto Time) |
| FigA11 | Radar Chart (All Normalized Dimensions) |
| FigA12 | Context-Aware Scheme Selection by App Type |
| FigA13 | Summary Dashboard (Editorial Overview) |

</details>

---

## 🧮 Mathematical Framework

The utility function for joint communication–security selection:

```
U(s, l) = Σᵢ wᵢ · fᵢ(s, l)

where:
  s ∈ {ML-KEM+ML-DSA, Hybrid, ECC+ECDSA, RSA-2048}   (crypto scheme)
  l ∈ {RF, VLC, Hybrid}                                 (link type)
  wᵢ = AHP × EWM hybrid weights
  fᵢ = normalized criteria (security, latency, throughput, energy, overhead)
```

The **Cryptographic Strength Factor (CSF)** integrates quantum resistance, key sizes, attack resilience, and NIST security levels into a single composite security score.

See [`summary.txt`](./summary.txt) for the complete mathematical specification.

---

## 📚 Dependencies & References

| Library | Purpose | Version |
|---------|---------|---------|
| `kyber-py` | ML-KEM-768 (FIPS 203) | ≥ 0.7.0 |
| `dilithium-py` | ML-DSA-65 (FIPS 204) | ≥ 0.1.0 |
| `cryptography` | ECC, RSA, AES-GCM | ≥ 41.0.0 |
| `psutil` | CPU/memory measurement | ≥ 5.9.0 |
| `pandas / numpy` | Data processing | ≥ 2.0.0 / ≥ 1.24.0 |
| `scikit-learn` | Random Forest classifier | ≥ 1.3.0 |
| `matplotlib / seaborn` | Publication figures | ≥ 3.7.0 / ≥ 0.12.0 |

**Standards referenced:**
- NIST FIPS 203: Module-Lattice-Based Key-Encapsulation Mechanism Standard (ML-KEM)
- NIST FIPS 204: Module-Lattice-Based Digital Signature Standard (ML-DSA)
- NIST FIPS 206: Stateless Hash-Based Digital Signature Standard (Falcon)
- IEEE 1609.2: Wireless Access in Vehicular Environments — Security Services
- ETSI TS 103097: Intelligent Transport Systems — Security Header & Certificate Formats

---

## 🏛️ Affiliation

This research was conducted as part of an internship at **IIIT Delhi (Indraprastha Institute of Information Technology Delhi)**.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 📬 Contact

**Tejas Vilas**  
GitHub: [@TejasTechluxverse7](https://github.com/TejasTechluxverse7)

---

*For technical details, see [`summary.txt`](./summary.txt) — the complete mathematical specification and extension guide.*
