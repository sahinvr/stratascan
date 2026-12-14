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
- **Pure `pip` Lightweight Stack (No `pyGIMLi` / Conda in MVP):** Core 2–3 layer refraction modeling (slope-intercept / time-term) is implemented with `NumPy` + `SciPy` to keep the Docker image small (<500 MB), CI fast, and free-tier cloud deployment reliable.
- **Decoupled API & UI:** All domain logic lives behind `FastAPI` + `Pydantic`. The initial UI uses `Streamlit` + `Plotly`, allowing a future React/TypeScript frontend or commercial reporting module to plug into the exact same API without refactoring.

---

## 3. Tech Stack
- **Language:** Python 3.11+
- **Seismic & Scientific:** `obspy`, `numpy`, `scipy`, `swprocess` (optional/MASW module), `lightgbm`, `scikit-learn`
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
│   │   └── synthetic.py        # Realistic synthetic gather generator (SNR, 50Hz noise, dead traces)
│   ├── preprocessing/
│   │   └── filters.py          # Detrend, bandpass filter, AGC/peak normalization, dead-trace check
│   ├── picking/
│   │   ├── sta_lta.py          # Classic STA/LTA baseline
│   │   ├── aic.py              # Akaike Information Criterion baseline
│   │   ├── features.py         # Sliding-window feature extraction for ML
│   │   ├── ml_picker.py        # LightGBM (or lightweight 1D-CNN) picker
│   │   ├── physics_filter.py   # Offset-monotonicity & spatial coherence outlier filter
│   │   └── ensemble.py         # Consensus picker + confidence score (high / medium / low)
│   ├── modeling/
│   │   ├── refraction.py       # Pure NumPy/SciPy t-x slope-intercept / time-term 2-3 layer model
│   │   └── vs30.py             # Harmonic-mean Vs30 calculator & MASW dispersion interface
│   ├── standards/
│   │   └── tbdy2018.py         # Deterministic TBDY 2018 soil class (ZA-ZF) & structured report schema
│   ├── api/
│   │   ├── main.py             # FastAPI app, /health, centralized error handlers
│   │   ├── routes.py           # /pick, /model, /report endpoints
│   │   └── schemas.py          # Pydantic request/response contracts
│   └── ui/
│       └── app.py              # Streamlit + Plotly Human-in-the-Loop dashboard
├── benchmarks/
│   └── run_benchmark.py        # Evaluates STA/LTA vs AIC vs Hybrid/ML across SNR buckets
└── tests/
    ├── unit/
    └── integration/