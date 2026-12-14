# StrataScan

**Physics-informed near-surface seismic first-break picking, 1D layered refraction inversion, $V_{s30}$ estimation, and deterministic TBDY 2018 geotechnical reporting.**

[![CI](https://github.com/sahinvr/stratascan/actions/workflows/ci.yml/badge.svg)](https://github.com/sahinvr/stratascan/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/linter-ruff-d7ff64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Type Checked: Mypy Strict](https://img.shields.io/badge/mypy-strict-2563eb)](https://mypy-lang.org/)

---

![StrataScan Real Field SEG-2 Workstation](docs/assets/ui_real_field_seismogram.png)

> **Real-Field Synthetic-to-Field Evaluation (`refrapy_ex2_shot1.dat` & `shot10.dat`, 4000 Hz):** Trained exclusively on synthetic P & SH waveforms (zero real-field waveforms in training), StrataScan rejects loud `150–350 ms` Rayleigh ground roll cleanly. On bundled Refrapy Ex2 field shots (`44/45` healthy `.sgt` GT traces), purely causal **`AIC+Physics`** leads at **2.26 ms combined MAE** (**1.41 ms MAE / 1.97 ms RMSE** on Shot 1, recovering all 3 refractor layers `[335.7, 2002.3, 3831.7] m/s`), while **`Hybrid+Physics`** achieves **3.16 ms combined MAE** (`2.55 ms` Shot 1, `3.90 ms` Shot 10) and dominates harsh noisy / ground-roll-contaminated synthetics (**0.90–1.51 ms MAE**).

---

## Why StrataScan?

Shallow seismic refraction and shear-wave (`SH`) surveys are foundational to site characterization and earthquake building codes (such as **TBDY 2018** in Türkiye). Yet field practitioners still face three persistent bottlenecks:

| Traditional / Naive Workflow | StrataScan Approach |
| :--- | :--- |
| Manual first-break picking on every shot gather is slow and subjective, while classic STA/LTA & AIC pickers jump onto loud surface waves (**10.2–21.9 ms MAE** under 8–16× synthetic ground roll + coda). | **Hybrid+Physics & `+Physics` Ablations:** Combines strictly causal STA/LTA, Maeda AIC, dedicated **805 KB P + 841 KB SH** LightGBM models, and a min-slowness PAVA velocity-cone filter (**1.21 ms MAE** under ground roll + coda; **1.41–2.26 ms MAE** via `AIC+Physics` on Refrapy real field shots). |
| Silent geophysical shortcuts (e.g., passing raw $V_p$ into $V_{s30}$) or black-box LLM summaries risk code-compliance errors on regulatory thresholds. | **Strict `P` vs. `SH` Geophysical Integrity (`SPEC 5.1`)** and **100% deterministic TBDY 2018 Table 16.1 classification** (zero LLM/RAG), paired with calibrated `[0, 1]` confidence scores and Human-in-the-Loop (HIL) trace inspection. |
| Disconnected scripts with static charts and no ready-to-deliver geotechnical output. | **Decoupled FastAPI v1 + Bilingual (EN/TR) Streamlit Workstation** exporting **TBDY 2018 JSON, Markdown, Excel/SeisImager CSV, 300 DPI PNG, and 2-page printable Unicode PDF reports**. |

---

## System Architecture

```mermaid
flowchart LR
    A["SEG-2 / SEG-Y Input<br/>(ObsPy + Pre-Trigger Trim)"] --> B["Signal Preprocessing<br/>(Quiet-Weighted 50/60 Hz Notch<br/>Dual-Phase Butterworth + QC)"]
    B --> C["Hybrid First-Break Engine<br/>(STA/LTA + Maeda AIC<br/>+ 39-Feature LightGBM)"]
    C --> D["Physics Spatial Filter<br/>(Velocity Cone + LOESS<br/>+ Isotonic Monotonicity)"]
    D --> E["FastAPI v1 Backend<br/>(GZip + Threadpool<br/>+ Pydantic v2)"]
    E --> F["1D Refraction Inversion<br/>(1–3 Layers · Strict P vs SH)<br/>+ Harmonic Vs30 & TBDY 2018"]
    E --> G["Streamlit Workstation (EN/TR)<br/>(24ch QC Ribbon · Click-to-Inspect<br/>HIL Delta · XAI Diagnostics)"]
    F --> H["Engineering Deliverables<br/>(2-Page PDF · 300 DPI PNG<br/>JSON · Markdown · CSV)"]
```

---

## Interactive Workstation Showcase

### 1. Explainable AI (XAI) & Spectral Diagnostics
Raw vs. processed average FFT power spectra (50/60 Hz harmonic suppression) paired with a deterministic *"Why This Decision?"* rationale card and a 4-panel single-trace XAI inspector (waveform, STFT spectrogram, LightGBM $P(\text{first break})$, and classic STA/LTA/AIC curves).

![StrataScan Spectrum and XAI Diagnostics](docs/assets/ui_xai_spectrum.png)

### 2. SH Shear-Wave Inversion & TBDY 2018 Boundary Proximity Scale
Pure NumPy/SciPy 1–3 layer slope-intercept/crossover/time-term inversion, 2D velocity-depth cross-section with a `30 m` $V_{s30}$ reference horizon, piecewise-scaled **TBDY 2018 Table 16.1 Boundary Proximity Gauge** (showing exact distance in `m/s` to the nearest class threshold), and special `ZF`/`ZE` geotechnical triggers.

![StrataScan SH Velocity Model and TBDY 2018 Gauge](docs/assets/ui_sh_tbdy_gauge.png)

### 3. Real-Field First-Break Verification vs. Human Expert GT & 2-Page PDF Export
Headless Matplotlib Agg high-resolution rendering with soft-clipped (`tanh`) display gain—keeping `0–70 ms` pre-arrival silence crisp while revealing the faint (`0.8–3.8%` peak) far-offset refracted head waves alongside the **Refrapy Human Expert GT** curve (`AIC+Physics`: **MAE = 1.41 ms · RMSE = 1.97 ms**; `Hybrid+Physics`: **MAE = 2.55 ms · RMSE = 4.40 ms**). Both seismogram and 2D velocity-depth figures embed directly into a pure-Python `fpdf2` + `DejaVuSans` 2-page printable English/Turkish PDF engineering report.

![StrataScan Real Field Zero-Shot vs Human Expert GT](docs/assets/seismogram_300dpi.png)

---

## Verified Benchmarks (Fair Causal Comparison & Zero Data Leakage)

All LightGBM training (`train_seed=100`) and validation (`val_seed=200`) data are strictly isolated from held-out benchmark suites (`test_seed=42, 43, 44`, enforced programmatically by `RESERVED_BENCHMARK_SEEDS`) and all real-world field SEG-2 shots. Reproduce all benchmark suites and the bundled real-field comparison anytime with:

```bash
python benchmarks/run_benchmark.py --real-field --real-field
```

### 1. Held-Out P-Wave SNR Benchmark (`test_seed=42`, 805 traces, 2–20 dB SNR, All 6 Methods incl. `+Physics` Ablations)

| SNR Bucket | Method | Traces | MAE (ms) | RMSE (ms) | Within ±2 ms |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **2–5 dB** (Severe Noise) | STA/LTA (Causal) | 267 | 7.80 | 14.22 | 6.7% |
| | STA/LTA+Physics (Causal) | 267 | 4.60 | 5.22 | 6.7% |
| | Maeda AIC (Causal) | 267 | 7.16 | 13.54 | 14.6% |
| | AIC+Physics (Causal) | 267 | 3.96 | 4.63 | 18.4% |
| | LightGBM (Dual-Phase, P) | 267 | 3.07 | 11.14 | 79.4% |
| | **Hybrid+Physics (Causal, P)** | **267** | **1.08** | **1.39** | **86.9%** |
| **5–10 dB** | STA/LTA (Causal) | 269 | 6.69 | 13.27 | 14.1% |
| | STA/LTA+Physics (Causal) | 269 | 3.48 | 3.94 | 16.0% |
| | Maeda AIC (Causal) | 269 | 4.11 | 7.54 | 26.0% |
| | AIC+Physics (Causal) | 269 | 2.94 | 3.38 | 26.8% |
| | LightGBM (Dual-Phase, P) | 269 | 1.61 | 7.07 | 90.3% |
| | **Hybrid+Physics (Causal, P)** | **269** | **0.87** | **1.16** | **94.1%** |
| **10–20 dB** | STA/LTA (Causal) | 269 | 5.00 | 10.52 | 35.3% |
| | STA/LTA+Physics (Causal) | 269 | 2.45 | 2.69 | 39.0% |
| | Maeda AIC (Causal) | 269 | 2.51 | 4.10 | 46.8% |
| | AIC+Physics (Causal) | 269 | 2.14 | 2.31 | 48.7% |
| | LightGBM (Dual-Phase, P) | 269 | 0.98 | 5.19 | 97.8% |
| | **Hybrid+Physics (Causal, P)** | **269** | **0.77** | **0.89** | **98.5%** |
| **Overall (2–20 dB)** | STA/LTA (Causal) | 805 | 6.49 | 12.77 | 18.8% |
| | STA/LTA+Physics (Causal) | 805 | 3.51 | 4.08 | 20.6% |
| | Maeda AIC (Causal) | 805 | 4.58 | 9.24 | 29.2% |
| | AIC+Physics (Causal) | 805 | 3.01 | 3.57 | 31.3% |
| | LightGBM (Dual-Phase, P) | 805 | 1.89 | 8.18 | 89.2% |
| | **Hybrid+Physics (Causal, P)** | **805** | **0.90** | **1.16** | **93.2%** |

#### Causal (`zero_phase=False`) vs. Zero-Phase (`zero_phase=True`) Filter Ablation (`test_seed=42`, 805 traces)

| Filter Mode | Method | Signed Bias (ms) | MAE (ms) | RMSE (ms) | Within ±2 ms |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Causal (`zero_phase=False`) | STA/LTA | +0.42 | 6.49 | 12.77 | 18.8% |
| Zero-Phase (`zero_phase=True`) | STA/LTA | −4.66 | 10.18 | 24.63 | 53.5% |
| Causal (`zero_phase=False`) | Maeda AIC | +1.94 | 4.58 | 9.24 | 29.2% |
| Zero-Phase (`zero_phase=True`) | Maeda AIC | −4.03 | 10.07 | 25.03 | 63.9% |
| Dual-Phase (Causal + Zero-Phase) | LightGBM (P) | −0.07 | 1.89 | 8.18 | 89.2% |
| **Dual-Phase + Physics** | **Hybrid+Physics (P)** | **+0.74** | **0.90** | **1.16** | **93.2%** |

> Zero-phase (`sosfiltfilt`) filtering introduces acausal precursor ringing (negative bias up to `−4.66 ms`), whereas purely causal filtering adds group-delay lag (`+1.94 ms`). Extracting differential features across **both** phases lets LightGBM + Physics cancel both failure modes simultaneously.

### 2. Ground-Roll Stress Suite (`test_seed=43`, 264 traces, 8–16× Rayleigh Surface Waves + Scattered Coda)

| Method | Traces | MAE (ms) | RMSE (ms) | Within ±2 ms | Pick Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| STA/LTA (Causal) | 264 | 10.17 | 39.16 | 6.1% | 100.0% |
| STA/LTA+Physics (Causal) | 264 | 4.04 | 4.46 | 5.7% | 100.0% |
| Maeda AIC (Causal) | 264 | 21.87 | 69.69 | 15.2% | 100.0% |
| AIC+Physics (Causal) | 264 | 10.85 | 34.75 | 14.4% | 100.0% |
| LightGBM (Dual-Phase, P) | 264 | 3.85 | 25.74 | 87.5% | 100.0% |
| **Hybrid+Physics (Causal, P)** | **264** | **1.21** | **1.67** | **86.7%** | **100.0%** |

### 3. Hardened SH Shear-Wave & TBDY 2018 `ZE` Verification (`test_seed=44`, 30 gathers: 15 2-Layer + 15 3-Layer, Dedicated SH Model)

| Method | Traces | MAE (ms) | RMSE (ms) | Within ±2 ms | Downstream `Vs30` & TBDY 2018 Summary |
| :--- | ---: | ---: | ---: | ---: | :--- |
| STA/LTA (Causal, SH) | 666 | 12.74 | 47.51 | 17.1% | — |
| STA/LTA+Physics (SH) | 666 | 5.72 | 7.58 | 17.3% | — |
| Maeda AIC (Causal) | 666 | 21.77 | 64.17 | 13.2% | — |
| AIC+Physics (SH) | 666 | 5.06 | 7.34 | 15.3% | — |
| LightGBM (Dual-Phase, SH) | 666 | 2.78 | 14.66 | 78.1% | — |
| **Hybrid+Physics (SH)** | **666** | **1.51** | **2.58** | **78.8%** | **Overall `Vs30` MAE = 12.5 m/s** (`max=77.1`, extrap `60.9%`) · **2L: 21.7 m/s** (`77.2%` extrap) · **3L: 3.3 m/s** (`44.6%` extrap) · **Class Acc = 96.7%** · **`ZE` Recall = 100.0% (8/8)** |

### 4. Multi-Shot Synthetic-to-Field Evaluation (`refrapy_ex2_shot1.dat` & `shot10.dat` vs. MIT `.sgt` Human GT)

Evaluated across both bundled MIT Refrapy Ex2 SEG-2 shots (`45` human `.sgt` picks: `24/24` on end-on `shot1`, `21/24` on split-spread `shot10`; zero real-field waveforms in training):

| Real-Field Scope | Method | Picked / GT | MAE (ms) | RMSE (ms) | Within ±2 ms | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Combined (Ex2 Shot 1 + Shot 10)** | STA/LTA (Causal) | 44 / 45 | 6.23 | 14.32 | 36.4% | 97.8% pick rate |
| | STA/LTA+Physics | 44 / 45 | 3.96 | 7.09 | 54.5% | Monotonic repair |
| | Maeda AIC (Causal) | 44 / 45 | 12.96 | 44.39 | 38.6% | Single far-trace miss spikes RMSE |
| | **AIC+Physics (Causal)** | **44 / 45** | **2.26** | **3.32** | **63.6%** | **Best real-field accuracy** (`1.41 ms` Shot 1 · `3.29 ms` Shot 10) |
| | LightGBM (Dual-Phase, P) | 44 / 45 | 6.26 | 12.98 | 43.2% | Zero-shot domain gap on high-Q field wavelets |
| | Hybrid+Physics (Causal, P) | 44 / 45 | 3.16 | 5.01 | 54.5% | `2.55 ms` Shot 1 · `3.90 ms` Shot 10 |

#### Side-by-Side 1D Velocity Models vs. Human Expert GT (`refrapy_ex2_shot1.dat` & `shot10.dat`)

| Shot & Delay Mode | Source | Inverted Velocities (m/s) | Thicknesses (m) | Fit RMSE (ms) |
| :--- | :--- | :--- | :--- | ---: |
| **Shot 1** (`t0=0` fixed) | Human Expert GT (`.sgt`) | `[331.4, 1803.7, 3485.5]` | `[8.81, 12.69]` | 1.17 |
| **Shot 1** (`t0=0` fixed) | **AIC+Physics** | **`[335.7, 2002.3, 3831.7]`** | `[9.17, 14.04]` | **1.91** |
| **Shot 1** (`t0=0` fixed) | Hybrid+Physics | `[329.4, 2361.5]` | `[9.32]` | 3.69 |
| **Shot 1** (`t0=auto`) | Human Expert GT (`.sgt`) | `[331.5, 1770.1, 3537.0]` | `[8.76, 12.99]` | 1.17 |
| **Shot 1** (`t0=auto`) | **AIC+Physics** | **`[380.9, 1985.5, 3835.7]`** | `[9.41, 14.02]` | **1.54** |
| **Shot 10** (`t0=0` fixed) | Human Expert GT (`.sgt`) | `[364.5, 838.3, 1854.2]` | `[2.13, 10.40]` | 1.23 |
| **Shot 10** (`t0=0` fixed) | Hybrid+Physics | `[329.7, 853.5, 1397.2]` | `[2.15, 7.53]` | 2.49 |
| **Shot 10** (`t0=0` fixed) | AIC+Physics | `[482.6, 1386.8]` | `[6.45]` | 3.04 |

> **Transparent Finding:** On relatively clean real-field SEG-2 shots (`Ex2 Shot 1 & Shot 10`), classical causal `AIC+Physics` (`2.26 ms` combined MAE) outperforms `Hybrid+Physics` (`3.16 ms`) and recovers all 3 refracting layers on `Shot 1` cleanly against Human GT. Conversely, under heavy ground roll, scattered coda, and severe synthetic noise (`2–5 dB`), `Hybrid+Physics` leads decisively (`0.90–1.51 ms` vs `3.01–10.85 ms` for `AIC+Physics`). Users can inspect all three curves (`STA/LTA`, `AIC`, `Hybrid+Physics`) directly in the workstation.

### 5. Measured FastAPI Latency & GZip Wire Size

Measured locally on v0.2.0 via FastAPI `TestClient` (15 iterations after 2 warmup runs, dedicated `P` & `SH` LightGBM models preloaded in `app.state`, `GZipMiddleware` active):

| Endpoint | Payload / Scenario | p50 Latency | p95 Latency | Wire Size (GZip) | Uncompressed |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `POST /api/v1/pick` | 24ch SEG-Y (compact picks JSON) | **77.2 ms** | 90.4 ms | **1.9 KB** | 8.0 KB |
| `POST /api/v1/pick` | 24ch SEG-Y (`include_waveforms=true`) | **138.7 ms** | 140.2 ms | **67.9 KB** | 265.7 KB *(3.9×)* |
| `POST /api/v1/pick` | Real-Field SEG-2 (`4000 Hz × 4000`, compact) | **286.8 ms** | 299.8 ms | **1.9 KB** | 8.2 KB |
| `POST /api/v1/pick` | Real-Field SEG-2 (`include_waveforms=true`) | **613.0 ms** | 644.6 ms | **753.6 KB** | 2,351.3 KB *(3.1×)* |
| `POST /api/v1/model` | 3-Layer SH Refraction + $V_{s30}$ + TBDY 2018 | **7.1 ms** | 7.4 ms | **1.1 KB** | 2.8 KB |
| `POST /api/v1/report` | Deterministic TBDY 2018 JSON + Markdown | **1.4 ms** | 1.6 ms | **1.0 KB** | 2.4 KB |
| `POST /api/v1/report/pdf` | 2-Page EN/TR Unicode PDF | **43.9 ms** | 84.3 ms | **25.7 KB** | 28.7 KB |

---

## Engineering & Geophysical Design Decisions

- **Deterministic TBDY 2018 Engine (Zero LLM/RAG):** Regulatory soil classification thresholds (`180 / 360 / 760 / 1500 m/s`) and mandatory `ZF`/`ZE` geotechnical triggers are implemented as pure, audited, unit-tested Python logic with strict Pydantic v2 contracts—eliminating hallucination risk in safety-critical engineering workflows.
- **Strict `P` vs. `SH` Geophysical Integrity (`SPEC 5.1`):** Raw P-wave (`Vp`) refraction models cannot silently flow into $V_{s30}$ or TBDY 2018 (`compute_vs30_from_refraction_model` raises `ValueError`). Empirical $V_p \to V_s$ conversion requires explicit opt-in, sets `is_empirical_estimate=True`, and stamps every JSON, Markdown, UI, and PDF output as preliminary / non-code-compliant.
- **Quiet-Weighted Harmonic 50/60 Hz Notch:** Standard unweighted Butler–Russell harmonic subtraction leaks fake 50 Hz sine waves into quiet pre-arrival windows whenever strong broadband ground roll is present. StrataScan weights samples via robust MAD attenuation and applies a narrowband spectral-prominence gate (`≥ +6 dB`) before subtracting mains hum.
- **Safe Native ML Serialization:** Instead of `pickle` or `joblib` (arbitrary code execution risk), wave-type-dedicated LightGBM boosters ship as lightweight native text models (**805 KB P** `models/first_break_lgbm_p.txt` and **841 KB SH** `models/first_break_lgbm_sh.txt`) embedded inside the Python wheel (`stratascan/assets/`) and paired with JSON feature manifests (`.meta.json`).
- **1D Single-Shot Modeling Transparency:** Every `RefractionModel` explicitly documents its 1D horizontal-layer assumption—noting that dipping bedrock interfaces produce apparent velocities and low-velocity inversions (hidden layers) require reciprocal shots or borehole control.
- **Zero-Native-Dep Bilingual PDF Reporting:** Built on pure-Python `fpdf2` + Matplotlib's bundled `DejaVuSans` TrueType fonts rather than `weasyprint` (no Cairo/Pango C libraries), preserving small Linux containers and flawless English/Turkish (`ş, ğ, ı, İ, ö, ü, ç`) typography.

---

## Quick Start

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
| `GET /health` | Service liveness & LightGBM model readiness check |
| `POST /api/v1/pick` | Hybrid+Physics picking via SEG-2/SEG-Y upload (`multipart/form-data`) or JSON preset/synthetic request, with `manual_overrides_ms` & `muted_traces` |
| `POST /api/v1/spectrum` | Raw vs. processed average FFT power spectra + single-trace STFT spectrogram |
| `POST /api/v1/model` | 1–3 layer refraction velocity-depth inversion + harmonic $V_{s30}$ (enforcing `P` vs. `SH` integrity) |
| `POST /api/v1/report` | Deterministic TBDY 2018 JSON (`TBDY2018Report`) + Markdown summary |
| `POST /api/v1/report/pdf` | Printable 1–2 page bilingual (EN/TR) engineering PDF (`application/pdf`) |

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
├── Dockerfile & docker-compose.yml # Multi-stage non-root python:3.11-slim + libgomp1 + HEALTHCHECK
├── scripts/start_demo.sh           # Single-container launcher for Spaces / Render
├── data/sample/                    # Bundled SEG-Y, Refrapy Ex2 Shot 1 & Shot 10 SEG-2 + .sgt (<900 KB) + ATTRIBUTION.md
├── models/                         # Dedicated LightGBM P (805 KB) & SH (841 KB) native .txt + .meta.json models
├── benchmarks/run_benchmark.py     # Leakage-free seed=42/43/44, causal ablation & --real-field suite
├── src/stratascan/
│   ├── io/                         # ObsPy SEG-2/SEG-Y reader (pre-trigger trim) & synthetic generator
│   ├── preprocessing/              # Quiet-weighted 50/60 Hz notch, dual-phase BP, AGC, channel QC
│   ├── picking/                    # STA/LTA, Maeda AIC, 39-feat LightGBM, LOESS physics filter, ensemble
│   ├── modeling/                   # 1–3 layer refraction inversion & harmonic Vs30
│   ├── standards/                  # Deterministic TBDY 2018 Table 16.1 engine & Pydantic schema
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
