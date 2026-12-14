# StrataScan

**Physics-informed near-surface seismic first-break picking, 1D layered refraction inversion, $V_{s30}$ estimation, and deterministic TBDY 2018 geotechnical reporting.**

[![CI](https://github.com/sahinvr/stratascan/actions/workflows/ci.yml/badge.svg)](https://github.com/sahinvr/stratascan/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/linter-ruff-d7ff64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Type Checked: Mypy Strict](https://img.shields.io/badge/mypy-strict-2563eb)](https://mypy-lang.org/)

---

![StrataScan Real Field SEG-2 Workstation](docs/assets/ui_real_field_seismogram.png)

> **Real Field Synthetic-to-Field Result (`refrapy_ex2_shot1.dat`, 4000 Hz, 24 ch):** Trained exclusively on synthetic P & SH waveforms (zero real field waveforms in training), StrataScan's dual-phase **Hybrid+Physics** picker locks onto the `5–100 ms` refracted P-wave first breaks (**2.31 ms MAE · 2.93 ms RMSE**) while completely rejecting the 10–30× louder Rayleigh surface waves (ground roll) plunging across `150–350 ms`.

---

## Why StrataScan?

Shallow seismic refraction and shear-wave (`SH`) surveys are foundational to site characterization and earthquake building codes (such as **TBDY 2018** in Türkiye). Yet field practitioners still face three persistent bottlenecks:

| Traditional / Naive Workflow | StrataScan Approach |
| :--- | :--- |
| Manual first-break picking on every shot gather is slow and subjective, while classic STA/LTA & AIC pickers jump onto loud surface waves (**~94–98 ms MAE** under 8–16× synthetic ground roll). | **Hybrid+Physics Consensus** fuses STA/LTA, Maeda AIC, a lightweight **1.82 MB** dual-phase LightGBM classifier (P + SH trained), and a LOESS velocity-cone + isotonic monotonicity filter (**2.31 ms MAE** on bundled real SEG-2 field shot `refrapy_ex2_shot1.dat`). |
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
Headless Matplotlib Agg high-resolution rendering with soft-clipped (`tanh`) display gain—keeping `0–70 ms` pre-arrival silence crisp while revealing the faint (`0.8–3.8%` peak) far-offset refracted head waves alongside the **Refrapy Human Expert GT** curve (`MAE = 2.31 ms`, `RMSE = 2.93 ms`). Both seismogram and 2D velocity-depth figures embed directly into a pure-Python `fpdf2` + `DejaVuSans` 2-page printable English/Turkish PDF engineering report.

![StrataScan Real Field Zero-Shot vs Human Expert GT](docs/assets/seismogram_300dpi.png)

---

## Verified Benchmarks (Fair Causal Comparison & Zero Data Leakage)

All LightGBM training (`train_seed=100`) and validation (`val_seed=200`) data are strictly isolated from held-out benchmark suites (`test_seed=42, 43, 44`, enforced programmatically by `RESERVED_BENCHMARK_SEEDS`) and all real-world field SEG-2 shots. Reproduce all benchmark suites and the bundled real-field comparison anytime with:

```bash
python benchmarks/run_benchmark.py --real-field
```

### 1. Held-Out P-Wave SNR Benchmark (`test_seed=42`, 805 traces, 2–20 dB SNR, Causal Baseline vs. Hybrid)

| SNR Bucket | Method | Traces | MAE (ms) | RMSE (ms) | Within ±2 ms |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **2–5 dB** (Severe Noise) | STA/LTA (Causal) | 267 | 8.48 | 15.54 | 7.1% |
| | Maeda AIC (Causal) | 267 | 7.16 | 13.54 | 14.6% |
| | LightGBM (Dual-Phase) | 267 | 3.18 | 14.84 | 82.0% |
| | **Hybrid+Physics (Causal)** | **267** | **1.12** | **1.55** | **84.3%** |
| **5–10 dB** | STA/LTA (Causal) | 269 | 5.96 | 12.14 | 14.9% |
| | Maeda AIC (Causal) | 269 | 3.88 | 6.96 | 26.0% |
| | LightGBM (Dual-Phase) | 269 | 0.88 | 2.18 | 94.1% |
| | **Hybrid+Physics (Causal)** | **269** | **0.86** | **1.34** | **94.1%** |
| **10–20 dB** | STA/LTA (Causal) | 269 | 2.85 | 5.29 | 38.7% |
| | Maeda AIC (Causal) | 269 | 2.19 | 2.48 | 48.0% |
| | LightGBM (Dual-Phase) | 269 | 0.57 | 2.21 | 98.1% |
| | **Hybrid+Physics (Causal)** | **269** | **0.70** | **0.82** | **99.6%** |
| **Overall (2–20 dB)** | STA/LTA (Causal) | 805 | 5.76 | 11.78 | 20.2% |
| | Maeda AIC (Causal) | 805 | 4.40 | 8.89 | 29.6% |
| | LightGBM (Dual-Phase) | 805 | 1.54 | 8.73 | 91.4% |
| | **Hybrid+Physics (Causal)** | **805** | **0.89** | **1.27** | **92.7%** |

#### Causal (`zero_phase=False`) vs. Zero-Phase (`zero_phase=True`) Filter Ablation (`test_seed=42`, 805 traces)

| Filter Mode | Method | Signed Bias (ms) | MAE (ms) | RMSE (ms) | Within ±2 ms |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Causal (`zero_phase=False`) | STA/LTA | +1.04 | 5.76 | 11.78 | 20.2% |
| Zero-Phase (`zero_phase=True`) | STA/LTA | −7.82 | 11.96 | 26.46 | 58.3% |
| Causal (`zero_phase=False`) | Maeda AIC | +2.15 | 4.40 | 8.89 | 29.6% |
| Zero-Phase (`zero_phase=True`) | Maeda AIC | −1.83 | 7.97 | 23.22 | 69.7% |
| Dual-Phase (Causal + Zero-Phase) | LightGBM | +0.61 | 1.54 | 8.73 | 91.4% |
| **Dual-Phase + Physics** | **Hybrid+Physics** | **+0.70** | **0.89** | **1.27** | **92.7%** |

> Zero-phase (`sosfiltfilt`) filtering introduces acausal precursor ringing (negative bias up to `−7.82 ms`), whereas purely causal filtering adds group-delay lag (`+2.15 ms`). Extracting differential features across **both** phases lets LightGBM + Physics cancel both failure modes simultaneously.

### 2. Ground-Roll Stress Suite (`test_seed=43`, 270 traces, 8–16× Rayleigh Surface Waves)

| Method | Traces | MAE (ms) | RMSE (ms) | Within ±2 ms | Pick Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| STA/LTA (Causal) | 270 | 94.08 | 146.81 | 3.3% | 100.0% |
| Maeda AIC (Causal) | 270 | 97.82 | 151.63 | 11.5% | 100.0% |
| LightGBM (Dual-Phase) | 270 | 4.05 | 27.53 | 89.3% | 100.0% |
| **Hybrid+Physics (Causal)** | **270** | **1.07** | **1.68** | **90.0%** | **100.0%** |

### 3. SH Shear-Wave & TBDY 2018 `ZE` Verification (`test_seed=44`, 16 gathers, ±Polarity)

| Method | Traces | MAE (ms) | RMSE (ms) | Within ±2 ms | Downstream `Vs30` & TBDY 2018 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| STA/LTA (Causal, SH) | 384 | 12.78 | 54.05 | 16.4% | — |
| Maeda AIC (Causal) | 384 | 21.76 | 75.44 | 17.7% | — |
| LightGBM (Dual-Phase) | 384 | 7.63 | 36.27 | 78.1% | — |
| **Hybrid+Physics (SH)** | **384** | **1.39** | **1.99** | **80.2%** | **`Vs30` MAE = 10.9 m/s · Class Accuracy = 100.0% (16/16) · `ZE` Recall = 100.0% (8/8)** |

### 4. Synthetic-to-Field Evaluation (Zero Real Field Waveforms in Training; Architecture Hardened Against Ground Roll)

Evaluated directly on the bundled real-field SEG-2 shot against published human geophysicist `.sgt` picks (MIT Refrapy dataset):

| Bundled Real Field SEG-2 Shot | Method | Traces | MAE (ms) | RMSE (ms) | Within ±2 ms | Auto 1D Velocity Model vs. Human GT |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`data/sample/refrapy_ex2_shot1.dat`** *(24 ch, 4000 Hz, 2.5–117.5 m)* | STA/LTA (Causal) | 24 | 4.18 | 7.29 | 41.7% | — |
| | Maeda AIC (Causal) | 24 | 3.78 | 4.94 | 33.3% | — |
| | LightGBM (Dual-Phase) | 24 | 5.13 | 7.42 | 29.2% | — |
| | **Hybrid+Physics (Causal)** | **24** | **2.31** | **2.93** | **62.5%** | **V1=370.4 m/s → 3265.3 m/s (Fit RMSE: 3.06 ms)** |

### 3. Measured FastAPI Latency & GZip Wire Size

Measured locally via FastAPI `TestClient` (15 iterations after 2 warmup runs, LightGBM preloaded in `app.state`, `GZipMiddleware` active):

| Endpoint | Payload / Scenario | p50 Latency | p95 Latency | Wire Size (GZip) | Uncompressed |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `POST /api/v1/pick` | 24ch SEG-Y (2000 Hz, waveforms + probs) | **151.7 ms** | 159.9 ms | **68.6 KB** | 278.2 KB *(4.1×)* |
| `POST /api/v1/pick` | Real Field SEG-2 (4000 Hz × 4000 samples) | **670.0 ms** | 694.3 ms | **760.1 KB** | 2,436.2 KB *(3.2×)* |
| `POST /api/v1/model` | 3-Layer SH Refraction + $V_{s30}$ | **5.7 ms** | 6.1 ms | **1.0 KB** | 2.5 KB |
| `POST /api/v1/report` | Deterministic TBDY 2018 JSON + Markdown | **1.5 ms** | 1.7 ms | **1.1 KB** | 2.7 KB |
| `POST /api/v1/report/pdf` | 2-Page EN/TR Unicode PDF + 300 DPI Figures | **324.8 ms** | 338.6 ms | **521.0 KB** | 549.2 KB |

---

## Engineering & Geophysical Design Decisions

- **Deterministic TBDY 2018 Engine (Zero LLM/RAG):** Regulatory soil classification thresholds (`180 / 360 / 760 / 1500 m/s`) and mandatory `ZF`/`ZE` geotechnical triggers are implemented as pure, audited, unit-tested Python logic with strict Pydantic v2 contracts—eliminating hallucination risk in safety-critical engineering workflows.
- **Strict `P` vs. `SH` Geophysical Integrity (`SPEC 5.1`):** Raw P-wave (`Vp`) refraction models cannot silently flow into $V_{s30}$ or TBDY 2018 (`compute_vs30_from_refraction_model` raises `ValueError`). Empirical $V_p \to V_s$ conversion requires explicit opt-in, sets `is_empirical_estimate=True`, and stamps every JSON, Markdown, UI, and PDF output as preliminary / non-code-compliant.
- **Quiet-Weighted Harmonic 50/60 Hz Notch:** Standard unweighted Butler–Russell harmonic subtraction leaks fake 50 Hz sine waves into quiet pre-arrival windows whenever strong broadband ground roll is present. StrataScan weights samples via robust MAD attenuation and applies a narrowband spectral-prominence gate (`≥ +6 dB`) before subtracting mains hum.
- **Safe Native ML Serialization:** Instead of `pickle` or `joblib` (arbitrary code execution risk), the trained LightGBM booster ships as a **1.82 MB** native text model (`models/first_break_lgbm.txt`) embedded inside the Python wheel (`stratascan/assets/`) and paired with a JSON feature manifest (`models/first_break_lgbm.meta.json`).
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
python benchmarks/run_benchmark.py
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
├── .github/workflows/ci.yml        # GitHub Actions CI (ruff, mypy, pytest --cov, wheel, docker-smoke)
├── .streamlit/config.toml          # Technical light seismic workstation theme
├── Dockerfile & docker-compose.yml # Non-root python:3.11-slim + libgomp1 packaging
├── scripts/start_demo.sh           # Single-container launcher for Spaces / Render
├── data/sample/                    # Bundled SEG-Y & MIT real-field SEG-2 (<500 KB) + ATTRIBUTION.md
├── models/                         # Native LightGBM P+SH v2 model (1.82 MB .txt + .meta.json)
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

- **Real Field SEG-2 Sample (`data/sample/refrapy_ex2_shot1.dat`):** Provided under the **MIT License** from the open-source **Refrapy** project ([viictorjs/Refrapy](https://github.com/viictorjs/Refrapy); Guedes et al., 2022, *Computers & Geosciences*, 159, 105020). See [`data/sample/ATTRIBUTION.md`](data/sample/ATTRIBUTION.md) for full details.
- **License:** Released under the [MIT License](LICENSE).
