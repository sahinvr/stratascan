# StrataScan — Technical Specification & Engineering Rules (`SPEC.md`)

## 1. Project Overview & Goal
**StrataScan** is an open-source, production-grade near-surface seismic processing and geotechnical classification engine built in Python. It automates seismic **first-break picking** with physics-informed confidence scoring, supports **Human-in-the-Loop** correction for noisy traces, computes layered velocity models and **$V_{s30}$**, and outputs deterministic **TBDY 2018** soil classification reports.

### Core Objectives
1. **High Accuracy on Noisy Data:** Outperform classic STA/LTA and AIC baselines on noisy near-surface seismic records using an ensemble (STA/LTA + AIC + ML) combined with physics-informed spatial constraints.
2. **Geophysical Integrity:** Strictly separate P-wave refraction ($V_p$) from S-wave / MASW ($V_s$, $V_{s30}$) workflows so no physically invalid shortcuts are taken.
3. **Production Engineering Quality:** Decoupled FastAPI backend + interactive UI, lightweight Docker container, automated CI/CD, unit/integration tests, and reproducible SNR benchmarks.

---

## 2. Explicit Architectural Decisions (Trade-offs)
- **No RAG / LLM in Core MVP:** First-break picking and velocity inversion are numerical signal processing / ML problems, and TBDY 2018 soil classes (ZA–ZF) are deterministic thresholds. Using deterministic rules guarantees 100% reproducibility and zero hallucination.
- **Pure `pip` Lightweight Stack (No `pyGIMLi` / Conda in Core):** Core 1–3 layer refraction modeling (`slope-intercept / crossover with 1D delay diagnostic`) is implemented with `NumPy` + `SciPy`, paired with a multi-target `Dockerfile` (`api` headless target without Plotly/Streamlit/Pandas; `ui` target; default `demo` target `< 1.2 GB`) for fast CI and reliable free-tier deployment.
- **Decoupled API & UI:** All domain logic lives behind `FastAPI` + `Pydantic`. The initial UI uses `Streamlit` + `Plotly`, allowing a future React/TypeScript frontend or commercial reporting module to plug into the exact same API without refactoring.

---

## 3. Tech Stack
- **Language:** Python 3.11+
- **Seismic & Scientific:** `obspy`, `numpy`, `scipy`, `lightgbm`
- **Backend & Validation:** `fastapi`, `uvicorn`, `pydantic`, `structlog`
- **UI & Visualization:** `streamlit`, `plotly`
- **Testing & Quality:** `pytest`, `pytest-cov`, `httpx`, `ruff`, `mypy`
- **DevOps:** `Docker`, `docker-compose`, `GitHub Actions`

---

## 4. Repository Structure
```text
stratascan/
├── SPEC.md
├── README.md
├── LICENSE                     # MIT License (open-core friendly)
├── .gitignore
├── .env.example
├── pyproject.toml              # Dependencies, ruff, mypy, pytest configs
├── Dockerfile
├── docker-compose.yml
├── .github/workflows/ci.yml
├── data/
│   ├── sample/                 # 2-3 small open-source SEG-2/SEG-Y files (<2 MB total)
│   └── synthetic/              # Generated SNR-controlled benchmark datasets (gitignored if large)
├── models/                     # Lightweight trained ML artifact (<5 MB)
├── src/stratascan/
│   ├── __init__.py
│   ├── config.py               # Environment & settings via pydantic-settings
│   ├── logging.py              # Structured logging (structlog)
│   ├── io/
│   │   ├── reader.py           # ObsPy SEG-2 / SEG-Y loader & header validation
│   │   ├── synthetic.py        # Realistic synthetic gather generator (SNR, 50Hz noise, dead traces)
│   │   ├── interop.py          # PyGIMLi/Refrapy .sgt & SeisImager pick export + Geopsy/MASW Vs(z) import
│   │   └── session.py          # Tamper-evident .stratascan.json project audit manifest (SHA-256)
│   ├── preprocessing/
│   │   ├── filters.py          # Detrend, bandpass filter, AGC/peak normalization, dead-trace check
│   │   └── polarity.py         # SH +/- reverse-polarity stacking (S+ - S-)/2 for P-leakage cancellation
│   ├── picking/
│   │   ├── sta_lta.py          # Classic STA/LTA baseline
│   │   ├── aic.py              # Akaike Information Criterion baseline
│   │   ├── features.py         # Sliding-window feature extraction for ML
│   │   ├── ml_picker.py        # 35-feature AIC-free LightGBM picker
│   │   ├── physics_filter.py   # Offset-monotonicity & spatial coherence outlier filter
│   │   └── ensemble.py         # Consensus picker + confidence score (high / medium / low)
│   ├── modeling/
│   │   ├── refraction.py       # Pure NumPy/SciPy t-x slope-intercept / crossover (1D delay diagnostic) 1-3 layer model
│   │   ├── survey_line.py      # Multi-shot SurveyLine reciprocal QC (t_AB ~ t_BA) & Hagedoorn Plus-Minus dipping inversion
│   │   └── vs30.py             # Harmonic-mean Vs30 calculator & MASW dispersion interface
│   ├── standards/
│   │   └── tbdy2018.py         # Deterministic TBDY 2018 Table 16.1 (Vs30, (N60)30, (cu)30, ZF/ZE) & report schema
│   ├── api/
│   │   ├── main.py             # FastAPI app, /health, centralized error handlers
│   │   ├── routes.py           # /api/v1/pick, /pick/sh-polarity, /spectrum, /model, /model/survey-line, /report, /report/pdf, /interop/*
│   │   └── schemas.py          # Pydantic request/response contracts
│   ├── viz/
│   │   ├── spectral.py         # Average FFT power spectrum & single-trace STFT spectrogram
│   │   ├── static_plots.py     # Plotly-free headless 300 DPI PNG exporters (Matplotlib Agg)
│   │   ├── seismic_plots.py    # Plotly seismograms, XAI panels, t-x/velocity plots
│   │   └── pdf_report.py       # Pure-Python fpdf2 + DejaVuSans bilingual PDF generator
│   └── ui/
│       ├── app.py              # Streamlit + Plotly Human-in-the-Loop dashboard
│       ├── client.py           # Typed httpx API client (StrataScanAPIClient)
│       ├── components.py       # HTML badges, XAI cards, QC ribbon, HIL delta, CSV export
│       └── i18n.py             # Bilingual (EN/TR) translation catalog
├── benchmarks/
│   └── run_benchmark.py        # Evaluates STA/LTA vs AIC vs LightGBM vs Hybrid+Physics
└── tests/
    ├── unit/
    └── integration/
```

---

## 5. Domain & Scientific Engineering Rules

### 5.1 Geophysical Integrity (`P` vs. `SH` / MASW Separation)
- **Strict Wave-Type Separation:**
  - `wave_type="P"` refraction inversion produces **P-wave velocities ($V_p$) only** (`vs_m_s=None`, `is_measured_vs=False`, `is_empirical_estimate=False`).
  - `wave_type="SH"` refraction inversion (or MASW surface-wave inversion via `DispersionCurve`) produces **directly measured shear-wave velocities ($V_s$)** (`is_measured_vs=True`, `is_empirical_estimate=False`).
- **No Silent Shortcuts:** Raw $V_p$ models MUST NOT be fed directly into $V_{s30}$ or TBDY 2018 classification (`compute_vs30_from_refraction_model` raises `ValueError`). Any empirical $V_p \to V_s$ conversion requires explicit opt-in (`estimate_vs_from_vp()` + `allow_empirical_vs=True`), MUST be flagged with `is_empirical_estimate=True`, and MUST stamp resulting TBDY 2018 reports as preliminary/non-code-compliant.

### 5.2 Signal Preprocessing, Hybrid Picking & Confidence Scoring
- **Preprocessing & Channel QC:** Linear/DC detrending, quiet-weighted Butler–Russell harmonic (or IIR) 50/60 Hz mains-hum suppression, causal-default Butterworth bandpass (`zero_phase=False`, optional `zero_phase=True` only for diagnostic ML branch), peak/AGC normalization, and per-branch local/global dead, unplugged (`RMS < 3%` median), & corrupted channel detection (`detect_faulty_channels()`).
- **Dual-Phase ML & Physics Filter (AIC-Decoupled):** Feature extraction computes **35 scale-invariant multi-scale features** jointly from causal (`zero_phase=False`) and zero-phase (`zero_phase=True`) traces—deliberately decoupled from AIC (`0` AIC features in LightGBM) so ML remains independent under severe noise/ground roll. Causal STA/LTA (`Causal-Bandpass Classical`) and wave-type-calibrated causal Maeda AIC (`AICConfig.for_wave_type`) run alongside wave-type-dedicated native LightGBM boosters (`models/first_break_lgbm_p.txt` ~836 KB for P-wave; `models/first_break_lgbm_sh.txt` ~825 KB for SH-wave; <5 MB each) and filter through a velocity-cone consensus + local Theil-Sen + min-slowness weighted isotonic (PAVA) monotonicity filter. Users can switch `picker_mode` (`hybrid`, `aic_physics`, `sta_lta_physics`).
- **Heuristic Confidence & Human-in-the-Loop (HIL):** Every trace outputs a **heuristic composite `[0, 1]`** confidence score (combining SNR, inter-picker agreement, and physics residual—not a statistically calibrated probability) mapped to `high` / `medium` / `low` alongside an explicit `flagged_reason` (`dead_channel`, `corrupted_channel`, `physics_outlier_corrected`, `low_local_snr`, `picker_disagreement`, `low_ml_confidence`) and supports manual pick overrides.

### 5.3 $V_{s30}$ & Deterministic TBDY 2018 Classification
- **Harmonic Mean $V_{s30}$:** Exact $V_{s30} = 30 / \sum (h_i / V_{s,i})$ over the top 30 m with exact truncation at 30.0 m. If resolved depth is `< 30 m`, the deepest layer velocity is extrapolated constantly (`extrapolation_method="bottom_layer_constant"`), setting `extrapolated=True`, recording `extrapolated_thickness_m`, and emitting an explicit warning.
- **TBDY 2018 Table 16.1 Thresholds (100% Deterministic):**
  - `ZA`: $V_{s30} > 1500\text{ m/s}$
  - `ZB`: $760 < V_{s30} \le 1500\text{ m/s}$
  - `ZC`: $360 < V_{s30} \le 760\text{ m/s}$, $(N_{60})_{30} > 50$, or $(c_u)_{30} > 250\text{ kPa}$
  - `ZD`: $180 \le V_{s30} \le 360\text{ m/s}$, $15 \le (N_{60})_{30} \le 50$, or $70 \le (c_u)_{30} \le 250\text{ kPa}$
  - `ZE`: $V_{s30} < 180\text{ m/s}$, $(N_{60})_{30} < 15$, $(c_u)_{30} < 70\text{ kPa}$ (or >3 m soft clay with $PI > 20$, $w \ge 40\%$, $c_u < 25\text{ kPa}$)
  - `ZF`: Mandatory site-specific geotechnical study triggered by liquefaction potential, sensitive/collapsible clay, >3 m peat/organic clay, >8 m high-plasticity ($PI > 50$) clay, or >35 m soft-to-medium clay.
  - When borehole $(N_{60})_{30}$ and/or $(c_u)_{30}$ are supplied alongside $V_{s30}$, the conservative worst-case class (`ZE > ZD > ZC > ZB > ZA`, with `ZF` overriding all) governs and `governing_parameter` + divergence warnings are recorded.

### 5.4 Synthetic Benchmark & Data Leakage Prevention
- **Realistic Field Degradations:** 2–25 dB variable SNR, causal Ricker and minimum-phase (Berlage) wavelets, 50 Hz mains hum (with 3rd harmonic), random dead/corrupted channels, and far-offset geometric + anelastic attenuation, paired with exact analytical multi-layer refraction ground truth.
- **Strict Seed Isolation:** LightGBM training (`train_seed=100`, gather space `100_001..`) and validation (`val_seed=200`, gather space `200_001..`) MUST NEVER overlap any held-out benchmark suite (`RESERVED_BENCHMARK_SEEDS = {42, 43, 44, 45}`). `TrainingConfig` enforces this guard programmatically.

---

## 6. API, Visualization & DevOps Standards

- **Decoupled FastAPI v1 Backend (`src/stratascan/api/`):**
  - `GET /health`: Service & ML model readiness check.
  - `POST /api/v1/pick`: Accepts SEG-2/SEG-Y file upload (`multipart/form-data`) or JSON sample/synthetic request, filter settings, and optional manual pick overrides.
  - `POST /api/v1/pick/sh-polarity`: Combines dual-shot opposite-polarity SH blows (`file_pos`, `file_neg`) via `(S+ - S-)/2` with lag alignment and picks first breaks.
  - `POST /api/v1/spectrum`: Returns raw vs. processed average FFT power spectra and single-trace STFT spectrogram arrays.
  - `POST /api/v1/model`: Fits 1–3 layer refraction velocity-depth model and computes $V_{s30}$ (enforcing `P` vs. `SH` integrity).
  - `POST /api/v1/model/survey-line`: Runs multi-shot reciprocal QC (`t_AB ≈ t_BA`) and dipping-layer Hagedoorn Plus-Minus 2D inversion.
  - `POST /api/v1/report`: Produces deterministic TBDY 2018 Table 16.1 JSON (`TBDY2018Report`, supporting `Vs30`, `(N60)30`, `(cu)30`, `ZF`/`ZE`) and Markdown summary report.
  - `POST /api/v1/report/pdf`: Produces a printable 1–2 page bilingual (EN/TR) geotechnical & seismic PDF engineering report (`application/pdf`) via pure-Python `fpdf2` + bundled `DejaVuSans` Unicode typography with optional SHA-256 `audit_digest` footer.
  - `POST /api/v1/interop/export-picks` & `POST /api/v1/interop/import-vs-profile`: Export `.sgt`/SeisImager picks and import external Geopsy/MASW/borehole `Vs(z)` profiles into TBDY 2018.
  - Centralized JSON error schema (`400`, `404`, `413`, `422`, `500`, `503`), `MaxBodySizeMiddleware`, `GZipMiddleware` compression, non-blocking `run_in_threadpool` compute, and `structlog` request telemetry (`X-Request-ID`).
- **Seismic Visualization (`src/stratascan/viz/`):**
  - Standard geophysical orientation: **`t = 0` at top**, time increasing downward; depth increasing downward.
  - Interactive Plotly modes (Wiggle + Variable Area, p98-clipped Bipolar Seismic Density, Hybrid, confidence-coded pick overlays, single-trace XAI panel, $t$–$x$ + 2D velocity-depth cross-section with 30 m $V_{s30}$ reference line), headless 300 DPI Matplotlib PNG export, and printable bilingual engineering PDF export (`pdf_report.py`).
- **Docker & CI Requirements (v0.3):**
  - Multi-target lightweight Linux container (`python:3.11-slim` with `api`, `ui`, and default `demo` targets; default image `< 1.2 GB`, dependency layer cached, root-owned read-only `/app`, non-root `stratascan` user, per-target `HEALTHCHECK` on `:8000/health` or `:8501/_stcore/health`) MUST install **`libgomp1`** (`apt-get install -y --no-install-recommends libgomp1`) so LightGBM's OpenMP runtime loads cleanly on Linux.
  - Installed wheels MUST embed `stratascan/assets/first_break_lgbm_p.txt` (+ `.meta.json`), `first_break_lgbm_sh.txt` (+ `.meta.json`), and `stratascan/assets/samples/` (including `sample_refraction_24ch.sgy`, `refrapy_ex2_shot1.dat`, `refrapy_ex2_shot10.dat`, `refrapy_ex2_picks.sgt`) via `importlib.resources`.
  - GitHub Actions CI (`permissions: contents: read`) runs across Python `3.11` & `3.12` (`ruff check .`, `mypy src/`, `pytest -v --cov=stratascan --cov-fail-under=80`, wheel asset + clean-venv lazy-import isolation checks) plus a live `docker build` + `/health` + `/api/v1/pick` + `/api/v1/report/pdf` smoke test on every push and pull request.

---

## 7. GitHub, Security & Repository Hygiene Rules

1. **Zero Secrets in Git:** `.env`, private keys, and tokens MUST remain gitignored; commit only `.env.example` with safe non-secret defaults.
2. **Artifact & Data Size Hygiene:** Ignore `.venv/`, `__pycache__/`, tool caches, large raw/synthetic datasets, and checkpoints. Bundled sample seismic files under `data/sample/` MUST stay `< 2 MB` total. Trained ML artifacts under `models/` MUST stay `< 5 MB` and use safe native serialization (LightGBM `.txt` + `.meta.json`, **no `pickle`/`joblib`** deserialization risk).
3. **Upload & Input Safety:** Enforce `STRATASCAN_MAX_UPLOAD_MB` upload size limits, validate extensions/headers strictly via ObsPy/Pydantic, write temporary uploads safely with sanitized filenames, and never leak internal tracebacks in HTTP 500 responses.
4. **Code Quality & Commit Discipline:** Use Conventional Commits (`feat(...)`, `fix(...)`, `test(...)`, `docs(...)`). Every commit pushed to `main` MUST pass `ruff check .`, `mypy src/` (`strict = true`), and `pytest` (unit + integration).
