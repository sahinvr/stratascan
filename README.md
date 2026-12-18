# StrataScan

**Physics-informed near-surface seismic first-break picking, 1D layered refraction inversion, $V_{s30}$ estimation, and deterministic TBDY 2018 geotechnical reporting.**

[![CI](https://github.com/sahinvr/stratascan/actions/workflows/ci.yml/badge.svg)](https://github.com/sahinvr/stratascan/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/linter-ruff-d7ff64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Type Checked: Mypy Strict](https://img.shields.io/badge/mypy-strict-2563eb)](https://mypy-lang.org/)

---

![StrataScan Real Field SEG-2 Workstation](docs/assets/ui_real_field_seismogram.png)

> **Synthetic-to-Field (dev-ref) & Held-Out Shot 10 Evaluation (`refrapy_ex2_shot1.dat` & `shot10.dat`, 4000 Hz):** Trained exclusively on synthetic P & SH waveforms (zero real-field waveforms in training), StrataScan rejects loud `150–350 ms` Rayleigh ground roll cleanly. On bundled Refrapy Ex2 field shots (**45/45 healthy `.sgt` GT traces** after fixing unplugged-channel QC), production Causal-Bandpass Classical **`AIC+Physics`** leads at **2.50 ms combined MAE** (`1.79 ms` Shot 1, `3.30 ms` Shot 10; `42.0 ms` API latency via ML bypass), while **`Hybrid+Physics`** achieves **3.08 ms combined MAE** (`2.96 ms` Shot 1, `3.22 ms` Shot 10 recovering all 3 layers at `t0=0`) and dominates harsh noisy / ground-roll-contaminated synthetics (**0.89–1.69 ms MAE**).

---

## Why StrataScan?

Shallow seismic refraction and shear-wave (`SH`) surveys are foundational to site characterization and earthquake building codes (such as **TBDY 2018** in Türkiye). Yet field practitioners still face three persistent bottlenecks:

| Traditional / Naive Workflow | StrataScan Approach |
| :--- | :--- |
| Manual first-break picking on every shot gather is slow and subjective, while classic STA/LTA & AIC pickers jump onto loud surface waves (**10.2–21.9 ms MAE** under 8–16× synthetic ground roll + coda). | **Hybrid+Physics & `+Physics` Ablations (`picker_mode`):** Combines Causal-Bandpass Classical STA/LTA, wave-type-calibrated Maeda AIC, dedicated **836 KB P + 825 KB SH** (35-feature AIC-free) LightGBM models, and a min-slowness PAVA velocity-cone filter (**1.11 ms MAE** under ground roll + coda; **1.79–2.50 ms MAE** via production `aic_physics` on Refrapy real field shots). |
| Silent geophysical shortcuts (e.g., passing raw $V_p$ into $V_{s30}$) or black-box LLM summaries risk code-compliance errors on regulatory thresholds. | **Strict `P` vs. `SH` Geophysical Integrity (`SPEC 5.1`)** and **100% deterministic TBDY 2018 Table 16.1 classification** (zero LLM/RAG), paired with heuristic composite `[0, 1]` confidence scores and Human-in-the-Loop (HIL) trace inspection. |
| Disconnected scripts with static charts and no ready-to-deliver geotechnical output. | **Decoupled FastAPI v1 + Bilingual (EN/TR) Streamlit Workstation** exporting **TBDY 2018 JSON, Markdown, Excel/SeisImager CSV, 300 DPI PNG, and 2-page printable Unicode PDF reports**. |

---

## System Architecture

```mermaid
flowchart LR
    A["SEG-2 / SEG-Y Input<br/>(ObsPy + Pre-Trigger Trim)"] --> B["Signal Preprocessing<br/>(Quiet-Weighted 50/60 Hz Notch<br/>Dual-Phase Butterworth + QC)"]
    B --> C["Hybrid First-Break Engine<br/>(STA/LTA + Maeda AIC<br/>+ 35-Feat AIC-Free LightGBM)"]
    C --> D["Physics Spatial Filter<br/>(Velocity Cone + LOESS<br/>+ Isotonic Monotonicity)"]
    D --> E["FastAPI v1 Backend<br/>(GZip + Threadpool<br/>+ Pydantic v2 Strict)"]
    E --> F["1D Refraction Inversion<br/>(1–3 Layers · Slope-Intercept<br/>+ 1D Delay Diag · Harmonic Vs30)"]
    E --> G["Streamlit Workstation (EN/TR)<br/>(24ch QC Ribbon · Click-to-Inspect<br/>HIL Delta · XAI Diagnostics)"]
    F --> H["Engineering Deliverables<br/>(2-Page PDF · 300 DPI PNG<br/>JSON · Markdown · CSV)"]
```

---

## Interactive Workstation Showcase

### 1. Explainable AI (XAI) & Spectral Diagnostics
Raw vs. processed average FFT power spectra (50/60 Hz harmonic suppression) paired with a deterministic *"Why This Decision?"* rationale card and a 4-panel single-trace XAI inspector (waveform, STFT spectrogram, LightGBM $P(\text{first break})$, and classic STA/LTA/AIC curves).

![StrataScan Spectrum and XAI Diagnostics](docs/assets/ui_xai_spectrum.png)

### 2. SH Shear-Wave Inversion & TBDY 2018 Boundary Proximity Scale
Pure NumPy/SciPy 1–3 layer slope-intercept / crossover inversion (with a 1D delay diagnostic), 2D velocity-depth cross-section with a `30 m` $V_{s30}$ reference horizon, piecewise-scaled **TBDY 2018 Table 16.1 Boundary Proximity Gauge** (showing exact distance in `m/s` to the nearest class threshold), and special `ZF`/`ZE` geotechnical triggers.

![StrataScan SH Velocity Model and TBDY 2018 Gauge](docs/assets/ui_sh_tbdy_gauge.png)

### 3. Synthetic-to-Field (dev-ref) Verification vs. Human Expert GT & 2-Page PDF Export
Headless Matplotlib Agg high-resolution rendering with soft-clipped (`tanh`) display gain—keeping `0–70 ms` pre-arrival silence crisp while revealing the faint (`0.8–3.8%` peak) far-offset refracted head waves with overlaid **STA/LTA**, **Maeda AIC**, and confidence-coded **Hybrid+Physics** final picks (evaluated against Refrapy `.sgt` Human Expert GT on Shot 1: `AIC+Physics` **MAE = 1.79 ms**; `Hybrid+Physics` **MAE = 2.96 ms**). Both seismogram and 2D velocity-depth figures embed directly into a pure-Python `fpdf2` + `DejaVuSans` 2-page printable English/Turkish PDF engineering report.

![StrataScan Real-Field Processed Seismogram and Algorithm Overlays](docs/assets/seismogram_300dpi.png)

---

## Verified Benchmarks (Fair Causal Comparison & Zero Data Leakage)

All LightGBM training (`train_seed=100`) and validation (`val_seed=200`) data are strictly isolated from held-out benchmark suites (`test_seed=42, 43, 44, 45`, enforced programmatically by `RESERVED_BENCHMARK_SEEDS`) and all real-world field SEG-2 shots. Reproduce all benchmark suites and the bundled real-field comparison anytime with:

```bash
python benchmarks/run_benchmark.py --real-field
```

### 1. Held-Out P-Wave SNR Benchmark (`test_seed=42`, 805 traces, 2–20 dB SNR, All 6 Methods incl. `+Physics` Ablations)

| SNR Bucket | Method | Traces | MAE (ms) | RMSE (ms) | Within ±2 ms |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **2–5 dB** (Severe Noise) | STA/LTA (Causal) | 267 | 7.80 | 14.22 | 6.7% |
| | STA/LTA+Physics (Causal) | 267 | 4.65 | 5.27 | 5.6% |
| | Maeda AIC (Causal) | 267 | 7.16 | 13.54 | 14.6% |
| | AIC+Physics (Causal) | 267 | 3.92 | 4.61 | 18.7% |
| | LightGBM (35-feat, AIC-free) | 267 | 2.02 | 5.95 | 83.9% |
| | **Hybrid+Physics (Causal, P)** | **267** | **1.02** | **1.36** | **89.9%** |
| **5–10 dB** | STA/LTA (Causal) | 269 | 6.69 | 13.27 | 14.1% |
| | STA/LTA+Physics (Causal) | 269 | 3.50 | 3.98 | 16.4% |
| | Maeda AIC (Causal) | 269 | 4.11 | 7.54 | 26.0% |
| | AIC+Physics (Causal) | 269 | 2.97 | 3.44 | 26.4% |
| | LightGBM (35-feat, AIC-free) | 269 | 1.40 | 5.61 | 92.6% |
| | **Hybrid+Physics (Causal, P)** | **269** | **0.80** | **1.05** | **95.5%** |
| **10–20 dB** | STA/LTA (Causal) | 269 | 5.00 | 10.52 | 35.3% |
| | STA/LTA+Physics (Causal) | 269 | 2.45 | 2.69 | 38.7% |
| | Maeda AIC (Causal) | 269 | 2.51 | 4.10 | 46.8% |
| | AIC+Physics (Causal) | 269 | 2.12 | 2.28 | 48.7% |
| | LightGBM (35-feat, AIC-free) | 269 | 1.28 | 5.83 | 97.0% |
| | **Hybrid+Physics (Causal, P)** | **269** | **0.86** | **0.97** | **98.5%** |
| **Overall (2–20 dB)** | STA/LTA (Causal) | 805 | 6.49 | 12.77 | 18.8% |
| | STA/LTA+Physics (Causal) | 805 | 3.53 | 4.11 | 20.2% |
| | Maeda AIC (Causal) | 805 | 4.58 | 9.24 | 29.2% |
| | AIC+Physics (Causal) | 805 | 3.01 | 3.57 | 31.3% |
| | LightGBM (35-feat, AIC-free) | 805 | 1.57 | 5.80 | 91.2% |
| | **Hybrid+Physics (Causal, P)** | **805** | **0.89** | **1.14** | **94.7%** |

#### Causal (`zero_phase=False`) vs. Zero-Phase (`zero_phase=True`) Filter Ablation (`test_seed=42`, 805 traces)

| Filter Mode | Method | Signed Bias (ms) | MAE (ms) | RMSE (ms) | Within ±2 ms |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Causal (`zero_phase=False`) | STA/LTA | +0.42 | 6.49 | 12.77 | 18.8% |
| Zero-Phase (`zero_phase=True`) | STA/LTA | −4.66 | 10.18 | 24.63 | 53.5% |
| Causal (`zero_phase=False`) | Maeda AIC | +1.94 | 4.58 | 9.24 | 29.2% |
| Zero-Phase (`zero_phase=True`) | Maeda AIC | −4.03 | 10.07 | 25.03 | 63.9% |
| Dual-Phase (Causal + Zero-Phase) | LightGBM (P) | −0.55 | 1.57 | 5.80 | 91.2% |
| **Dual-Phase + Physics** | **Hybrid+Physics (P)** | **+0.76** | **0.89** | **1.14** | **94.7%** |

> Zero-phase (`sosfiltfilt`) filtering introduces acausal precursor ringing (negative bias up to `−4.66 ms`), whereas purely causal filtering adds group-delay lag (`+1.94 ms`). Extracting differential features across **both** phases lets LightGBM + Physics cancel both failure modes simultaneously.

### 2. Ground-Roll Stress Suite (`test_seed=43`, 263 healthy traces, 8–16× Rayleigh Surface Waves + Scattered Coda)

| Method | Traces | MAE (ms) | RMSE (ms) | Within ±2 ms | Pick Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| STA/LTA (Causal) | 263 | 10.20 | 39.24 | 6.1% | 99.6% |
| STA/LTA+Physics (Causal) | 263 | 4.04 | 4.47 | 5.7% | 99.6% |
| Maeda AIC (Causal) | 263 | 21.94 | 69.82 | 15.2% | 99.6% |
| AIC+Physics (Causal) | 263 | 10.89 | 34.82 | 14.4% | 99.6% |
| LightGBM (35-feat, AIC-free) | 263 | 2.72 | 18.50 | 90.9% | 99.6% |
| **Hybrid+Physics (Causal, P)** | **263** | **1.11** | **1.37** | **89.7%** | **99.6%** |

### 3. Hardened SH Shear-Wave (`seed=44`) & Deep-Contrast $V_{s30}$ Stress Subtest (`seed=45`)

#### Suite 3A (`test_seed=44`, 30 gathers: 15 2-Layer + 15 3-Layer, Dedicated SH Model)

| Method | Traces | MAE (ms) | RMSE (ms) | Within ±2 ms | Downstream $V_{s30}$ & TBDY 2018 Summary |
| :--- | ---: | ---: | ---: | ---: | :--- |
| STA/LTA (Causal, SH) | 666 | 12.74 | 47.51 | 17.1% | — |
| STA/LTA+Physics (SH) | 666 | 5.67 | 7.49 | 17.4% | — |
| Maeda AIC (SH window) | 666 | 17.63 | 59.18 | 11.0% | — |
| AIC+Physics (SH) | 666 | 5.45 | 7.59 | 11.9% | — |
| LightGBM (Dual-Phase, SH) | 666 | 3.79 | 19.93 | 78.2% | — |
| **Hybrid+Physics (SH)** | **666** | **1.69** | **3.05** | **76.0%** | **Overall $V_{s30}$ MAE = 9.2 m/s** (`max=42.5`, extrap `60.7%`) · **2L: 15.3 m/s** (`76.0%` extrap) · **3L: 3.2 m/s** (`45.4%` extrap) · **Class Acc = 96.7%** · **`ZE` Recall = 100.0% (8/8)** |

#### Suite 3B (`test_seed=45`, 20 gathers: True 30 m Profile w/ Unresolved Velocity Jump at 16–26 m)

- **Mean Resolved Refraction Depth:** `13.3 m` (`55.5%` extrapolated to `30 m` via bottom-layer constant continuation)
- **Extrapolated $V_{s30}$ MAE vs. True 30 m Profile:** **41.8 m/s** (`max = 92.9 m/s`) · **Soil Class Agreement:** **65.0%**
- **Engineering Takeaway:** Suite 3A assumes no unseen layer below resolved refraction depth (`9.2 m/s` MAE), whereas Suite 3B exposes the real geophysical cost of unresolved deeper bedrock (`41.8 m/s` MAE, `65.0%` class agreement)—which is why StrataScan flags `<25 m` extrapolations as preliminary screening only.

### 4. Multi-Shot Synthetic-to-Field (dev-ref) & Held-Out Shot Evaluation (`refrapy_ex2_shot1.dat` & `shot10.dat` vs. MIT `.sgt` Human GT)

Evaluated across both bundled MIT Refrapy Ex2 SEG-2 shots (`45` human `.sgt` picks: `24/24` on end-on dev-ref `shot1`, `21/24` on held-out split-spread `shot10`; zero real-field waveforms in training):

| Real-Field Scope | Method | Picked / GT | MAE (ms) | RMSE (ms) | Within ±2 ms | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Combined (Ex2 Shot 1 + Shot 10)** | STA/LTA (Causal) | 45 / 45 | 6.10 | 14.16 | 37.8% | 100.0% pick rate |
| | STA/LTA+Physics | 45 / 45 | 3.89 | 7.01 | 55.6% | Monotonic repair |
| | Maeda AIC (Causal) | 45 / 45 | 12.72 | 43.89 | 37.8% | Single far-trace miss spikes RMSE |
| | **AIC+Physics (Causal)** | **45 / 45** | **2.50** | **3.40** | **57.8%** | **Best real-field accuracy** (`1.79 ms` Shot 1 · `3.30 ms` Shot 10) |
| | LightGBM (Dual-Phase, P) | 45 / 45 | 6.06 | 13.02 | 40.0% | Domain gap on high-Q field wavelets |
| | Hybrid+Physics (Causal, P) | 45 / 45 | 3.08 | 4.37 | 55.6% | `2.96 ms` Shot 1 · `3.22 ms` Shot 10 |

#### Side-by-Side 1D Velocity Models vs. Human Expert GT (`refrapy_ex2_shot1.dat` & `shot10.dat`)

| Shot & Delay Mode | Source | Inverted Velocities (m/s) | Thicknesses (m) | Fit RMSE (ms) |
| :--- | :--- | :--- | :--- | ---: |
| **Shot 1** (`t0=0` fixed) | Human Expert GT (`.sgt`) | `[331.4, 1803.7, 3485.5]` | `[8.81, 12.69]` | 1.17 |
| **Shot 1** (`t0=0` fixed) | **AIC+Physics** | `[340.2, 2919.4]` | `[10.21]` | **2.43** |
| **Shot 1** (`t0=0` fixed) | Hybrid+Physics | `[317.2, 2325.1]` | `[8.93]` | 3.76 |
| **Shot 1** (`t0=auto`) | Human Expert GT (`.sgt`) | `[331.5, 1770.3, 3537.2]` | `[8.76, 12.99]` | 1.17 |
| **Shot 1** (`t0=auto`) | **AIC+Physics** | `[381.0, 2919.4]` | `[10.45]` | **2.14** |
| **Shot 10** (`t0=0` fixed) | Human Expert GT (`.sgt`) | `[364.5, 838.3, 1854.2]` | `[2.13, 10.40]` | 1.23 |
| **Shot 10** (`t0=0` fixed) | AIC+Physics | `[336.4, 840.3, 1471.1]` | `[2.10, 8.22]` | 1.71 |
| **Shot 10** (`t0=0` fixed) | Hybrid+Physics | `[326.2, 840.8, 1598.5]` | `[2.05, 9.62]` | 2.16 |
| **Shot 10** (`t0=auto`) | Human Expert GT (`.sgt`) | `[487.3, 838.3, 1854.2]` | `[2.06, 10.24]` | 1.04 |
| **Shot 10** (`t0=auto`) | Hybrid+Physics | `[792.2, 1598.5]` | `[9.99]` | 1.46 |

> **Transparent Finding:** On relatively clean real-field SEG-2 shots (`Ex2 Shot 1 & Shot 10`), production Causal-Bandpass Classical `AIC+Physics` (`2.50 ms` combined MAE, `42.0 ms` API latency via ML bypass) outperforms `Hybrid+Physics` (`3.08 ms`). On `Shot 10` split-spread, fixing `t0=0` lets both `AIC+Physics` and `Hybrid+Physics` recover all 3 layers accurately, whereas `t0=auto` collapses L1–L2 in `Hybrid+Physics` (`[792.2, 1598.5]`). Users can switch `picker_mode` (`hybrid`, `aic_physics`, `sta_lta_physics`) and `t0` directly in the workstation; when `median(|t_ml - t_aic|) > 4.0 ms`, the XAI card automatically recommends trying `aic_physics`.

#### Expanded 4-Site Real-Field Generalization Summary (20 Shots, 453 Human GT Traces, MIT Datasets)

Zero real-field waveforms were used in training; evaluated across 4 independent open-source MIT refraction sites (`Refrapy Ex1`, `graphSEG2 FG2019`, `Refrapy Ex2` all 9 shots, and `graphSEG2 Ex` 3 aligned shots; reproducible multi-site harness in `benchmarks/eval_real_field_4sites.py`):

| Site (Sampling / Shots) | GT Traces | `STA/LTA` | `AIC` | `LightGBM` | `AIC+Physics` | `Hybrid+Physics` | Best Mode |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Refrapy Ex1` (8 kHz · 5 shots) | 120 | 2.66 ms | 2.91 ms | 2.41 ms | 2.22 ms | **1.53 ms** (`76.7%` ≤2ms) | **Hybrid+Physics** |
| `graphSEG2 FG2019` (16 kHz · 3 shots) | 72 | 3.74 ms | 4.86 ms | 3.43 ms | 1.80 ms | **1.77 ms** (`70.8%` ≤2ms) | **Hybrid+Physics** |
| `Refrapy Ex2` (4 kHz · 9 shots) | 207 | 11.49 ms | 16.41 ms | 8.21 ms | **3.37 ms** | 3.89 ms | **AIC+Physics** |
| `graphSEG2 Ex` (8 kHz · 3 shots) | 54 | **1.33 ms** | 3.91 ms | 5.29 ms | 3.31 ms | 4.83 ms | Raw `STA/LTA` (`1.33 ms`; physics filter degraded `+1.82 ms`) |
| **Grand Total (4 Sites · 20 Shots)** | **453** | **6.69 ms** | **9.50 ms** | **5.57 ms** | **2.81 ms** (`85.8%` ≤5ms) | **3.04 ms** (`51.0%` ≤2ms) | **AIC+Physics / Hybrid+Physics** |

### 5. Measured FastAPI Latency & GZip Wire Size

Measured locally on v0.3.1 via FastAPI `TestClient` (15 iterations after 2 warmup runs — 8–10 iterations for heavy `4000×24` SEG-2 — with dedicated `P` & `SH` LightGBM models preloaded in `app.state` and `GZipMiddleware` active):

| Endpoint | Payload / Scenario | p50 Latency | p95 Latency | Wire Size (GZip) | Uncompressed |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `POST /api/v1/pick` | 24ch SEG-Y (`picker_mode=aic_physics`, ML bypassed) | **19.9 ms** | 22.9 ms | **1.9 KB** | 8.0 KB |
| `POST /api/v1/pick` | 24ch SEG-Y (`picker_mode=hybrid`, compact JSON) | **128.9 ms** | 132.8 ms | **1.9 KB** | 8.0 KB |
| `POST /api/v1/pick` | 24ch SEG-Y (`include_waveforms=true`) | **192.3 ms** | 217.1 ms | **67.8 KB** | 264.6 KB *(3.9×)* |
| `POST /api/v1/pick` | Real-Field SEG-2 (`4000×24`, `aic_physics`, ML bypassed) | **42.0 ms** | 43.5 ms | **1.9 KB** | 8.2 KB |
| `POST /api/v1/pick` | Real-Field SEG-2 (`4000×24`, `hybrid`, compact) | **759.8 ms** | 791.0 ms | **1.9 KB** | 8.2 KB |
| `POST /api/v1/pick` | Real-Field SEG-2 (`include_waveforms=true`) | **1,085.8 ms** | 1,152.9 ms | **754.9 KB** | 2,415.7 KB *(3.2×)* |
| `POST /api/v1/spectrum` | Average FFT + Single-Trace STFT | **13.0 ms** | 15.2 ms | — | 7.1 KB |
| `POST /api/v1/model` | 2-Layer SH Refraction + $V_{s30}$ | **8.0 ms** | 9.0 ms | **0.8 KB** | 1.9 KB |
| `POST /api/v1/report` | Deterministic TBDY 2018 JSON + Markdown | **1.3 ms** | 1.7 ms | **1.1 KB** | 2.8 KB |
| `POST /api/v1/report/pdf` | 2-Page EN/TR Unicode PDF + charts | **259.2 ms** | 304.9 ms | **154.5 KB** | 186.0 KB |

---

## Engineering & Geophysical Design Decisions

- **Deterministic TBDY 2018 Engine (Zero LLM/RAG):** Regulatory soil classification thresholds (`180 / 360 / 760 / 1500 m/s`) and mandatory `ZF`/`ZE` geotechnical triggers are implemented as pure, audited, unit-tested Python logic with strict Pydantic v2 contracts—eliminating hallucination risk in safety-critical engineering workflows.
- **Strict `P` vs. `SH` Geophysical Integrity (`SPEC 5.1`):** Raw P-wave (`Vp`) refraction models cannot silently flow into $V_{s30}$ or TBDY 2018 (`compute_vs30_from_refraction_model` raises `ValueError`). Empirical $V_p \to V_s$ conversion requires explicit opt-in, sets `is_empirical_estimate=True`, and stamps every JSON, Markdown, UI, and PDF output as preliminary / non-code-compliant.
- **Quiet-Weighted Harmonic 50/60 Hz Notch:** Standard unweighted Butler–Russell harmonic subtraction leaks fake 50 Hz sine waves into quiet pre-arrival windows whenever strong broadband ground roll is present. StrataScan weights samples via robust MAD attenuation and applies a narrowband spectral-prominence gate (`≥ +6 dB`) before subtracting mains hum.
- **Safe Native ML Serialization:** Instead of `pickle` or `joblib` (arbitrary code execution risk), wave-type-dedicated LightGBM boosters ship as lightweight native text models (**836 KB P** `models/first_break_lgbm_p.txt` and **825 KB SH** `models/first_break_lgbm_sh.txt`, 35 AIC-free features) embedded inside the Python wheel (`stratascan/assets/`) and paired with JSON feature manifests (`.meta.json`).
- **1D Single-Shot Modeling Transparency:** Every `RefractionModel` explicitly documents its 1D horizontal-layer assumption—noting that dipping bedrock interfaces produce apparent velocities and low-velocity inversions (hidden layers) require reciprocal shots or borehole control.
- **Zero-Native-Dep Bilingual PDF Reporting:** Built on pure-Python `fpdf2` + Matplotlib's bundled `DejaVuSans` TrueType fonts rather than `weasyprint` (no Cairo/Pango C libraries), preserving small Linux containers and flawless English/Turkish (`ş, ğ, ı, İ, ö, ü, ç`) typography.

---

## Quick Start

> 📖 **User Guide / Kullanım Kılavuzu:** Step-by-step UI, parameter, workflow & troubleshooting manual — [**English (`USER_GUIDE.md`)**](USER_GUIDE.md) · [**Türkçe (`USER_GUIDE.tr.md`)**](USER_GUIDE.tr.md).

### Option 1 — Local Python 3.11+

```bash
git clone https://github.com/sahinvr/stratascan.git
cd stratascan
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[ml,api,viz,ui,dev]"
```

Start the FastAPI backend and Streamlit workstation in two terminals:

```bash
# Terminal 1: FastAPI backend (http://127.0.0.1:8000/docs)
uvicorn stratascan.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Seismic Workstation (http://127.0.0.1:8501)
streamlit run src/stratascan/ui/app.py
```

Run quality checks and reproducible benchmarks:

```bash
ruff check .
mypy src/
pytest -v
python benchmarks/run_benchmark.py --real-field
```

### Option 2 — Docker Compose (API + UI)

```bash
docker compose up --build
```
- **FastAPI OpenAPI Docs:** `http://localhost:8000/docs`
- **Streamlit Workstation:** `http://localhost:8501`

### Option 3 — Single-Container Live Demo (Hugging Face Spaces / Render)

```bash
docker build -t stratascan-demo .
docker run --rm -p 7860:7860 stratascan-demo /app/scripts/start_demo.sh
```

---

## REST API Reference

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /health` | Service liveness & per-wave LightGBM readiness (`models_loaded`: `P` & `SH`) |
| `POST /api/v1/pick` | First-break picking (`picker_mode`: `hybrid`, `aic_physics`, `sta_lta_physics`) via SEG-2/SEG-Y upload (`multipart/form-data`) or JSON preset/synthetic request, with `manual_overrides_ms` & `muted_traces` |
| `POST /api/v1/pick/sh-polarity` | Dual-shot SH `+/-` polarity reversal stacking `(S+ - S-) / 2` with trigger-lag alignment to cancel common-mode P-wave leakage |
| `POST /api/v1/spectrum` | Raw vs. processed average FFT power spectra + single-trace STFT spectrogram |
| `POST /api/v1/model` | 1–3 layer refraction velocity-depth inversion + harmonic $V_{s30}$ (enforcing `P` vs. `SH` integrity) |
| `POST /api/v1/model/survey-line` | Multi-shot `SurveyLine` reciprocal traveltime QC (`t_AB ≈ t_BA`) + dipping-layer Hagedoorn Plus-Minus 2D refractor inversion |
| `POST /api/v1/report` | Deterministic TBDY 2018 Table 16.1 JSON (`TBDY2018Report`, supporting `Vs30`, `(N60)30`, `(cu)30`, `ZF`/`ZE`) + Markdown summary |
| `POST /api/v1/report/pdf` | Printable 1–2 page bilingual (EN/TR) engineering PDF (`application/pdf`) with optional `.stratascan.json` SHA-256 `audit_digest` footer |
| `POST /api/v1/interop/export-picks` | Export picked arrival times as PyGIMLi/Refrapy `.sgt` or SeisImager Pickwin/Plotrefa tabular format |
| `POST /api/v1/interop/import-vs-profile` | Import external Geopsy/MASW/borehole `Vs(z)` profiles directly into harmonic $V_{s30}$ & deterministic TBDY 2018 reporting |

Quick `curl` test against a running API:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/pick \
  -H "Content-Type: application/json" \
  -d '{"source":"sample","sample_name":"real_field_seg2","filters":{"zero_phase":false}}' | jq '{source_name, n_traces, sampling_rate_hz, first_3_picks: [.picks[0:3][] | {ch: .trace_index, off: .offset_m, pick_ms: .final_pick_ms, conf: .confidence_level}]}'
```

---

## Project Structure

```text
stratascan/
├── .github/workflows/ci.yml        # GitHub Actions CI (3.11/3.12, ruff, mypy, pytest >=80%, wheel isolation, docker-smoke)
├── .streamlit/config.toml          # Technical light seismic workstation theme
├── USER_GUIDE.md                   # Comprehensive English UI, parameter, workflow & troubleshooting manual
├── USER_GUIDE.tr.md                # Comprehensive Turkish UI, parameter, workflow & troubleshooting manual (Türkçe Kılavuz)
├── Dockerfile & docker-compose.yml # Multi-target (api/ui/demo) non-root python:3.11-slim + libgomp1 + HEALTHCHECK
├── scripts/start_demo.sh           # Single-container launcher for Spaces / Render
├── data/sample/                    # Bundled SEG-Y, Refrapy Ex2 Shot 1 & Shot 10 SEG-2 + .sgt (<900 KB) + ATTRIBUTION.md
├── models/                         # Dedicated LightGBM P (836 KB) & SH (825 KB) native .txt + .meta.json models
├── benchmarks/run_benchmark.py     # Leakage-free seed=42/43/44/45, causal ablation & --real-field suite
├── src/stratascan/
│   ├── io/                         # ObsPy SEG-2/SEG-Y reader, synthetic generator, .sgt/SeisImager/Geopsy interop, .stratascan.json audit trail
│   ├── preprocessing/              # Quiet-weighted 50/60 Hz notch, dual-phase BP, AGC, channel QC, SH +/- polarity stacking
│   ├── picking/                    # STA/LTA, Maeda AIC, 35-feat AIC-free LightGBM, LOESS physics filter, ensemble
│   ├── modeling/                   # 1–3 layer 1D refraction, multi-shot SurveyLine/Hagedoorn Plus-Minus dipping inversion & harmonic Vs30
│   ├── standards/                  # Deterministic TBDY 2018 Table 16.1 engine (Vs30, (N60)30, (cu)30, ZF/ZE) & Pydantic schema
│   ├── viz/                        # Plotly seismogram/XAI/t-x, Matplotlib 300 DPI PNG, fpdf2 PDF
│   ├── api/                        # Decoupled FastAPI v1 (GZip + threadpool + structlog)
│   └── ui/                         # Thin-client bilingual (EN/TR) Streamlit workstation
└── tests/                          # Unit & FastAPI integration test suite (pytest)
```

---

## Author

**Veysel Rojhat Şahin** — Department of Geophysical Engineering, Istanbul Technical University (ITU) · [GitHub (@sahinvr)](https://github.com/sahinvr)

---

## Data Attribution & License

- **Real Field SEG-2 Samples (`data/sample/refrapy_ex2_shot1.dat`, `refrapy_ex2_shot10.dat`, `refrapy_ex2_picks.sgt`):** Provided under the **MIT License** from the open-source **Refrapy** project ([viictorjs/Refrapy](https://github.com/viictorjs/Refrapy); Guedes et al., 2022, *Computers & Geosciences*, 159, 105020). See [`data/sample/ATTRIBUTION.md`](data/sample/ATTRIBUTION.md) for full details.
- **License:** Released under the [MIT License](LICENSE).
