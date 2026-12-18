# StrataScan User Guide (`v0.3.5`)

> 🌐 **Language / Dil:** **English (`USER_GUIDE.md`)** · [Türkçe (`USER_GUIDE.tr.md`)](USER_GUIDE.tr.md)

**StrataScan** is an open-source seismic workstation for near-surface **P-wave** and **SH-wave** refraction processing, automated first-break picking, Human-in-the-Loop (HIL) quality control, 1D/2D velocity-depth modeling, harmonic $V_{s30}$ calculation, and **100% deterministic TBDY 2018 Table 16.1** local site classification.

> This guide explains **every button, slider, tab, diagnostic badge, export format, and workflow** in the workstation. The UI supports live switching between **English (`EN`)** and **Turkish (`TR`)**; bilingual labels are noted where helpful.

---

## Table of Contents

1. [Core Principles & System Architecture](#1-core-principles--system-architecture)
2. [Installation, Startup & Environment Variables](#2-installation-startup--environment-variables)
3. [Interface Overview & Status Bar](#3-interface-overview--status-bar)
4. [Sidebar Controls Reference](#4-sidebar-controls-reference)
   - [4.1 Demo Scenarios (1-Click)](#41-demo-scenarios-1-click)
   - [4.2 Data Input & Wave Type (`P` / `SH`)](#42-data-input--wave-type-p--sh)
   - [4.3 Picker Engine](#43-picker-engine)
   - [4.4 Signal Preprocessing](#44-signal-preprocessing)
   - [4.5 Seismogram Display](#45-seismogram-display)
5. [Detailed Guide to All 5 Tabs](#5-detailed-guide-to-all-5-tabs)
   - [5.1 Tab 1: Seismogram & HIL](#51-tab-1-seismogram--hil)
   - [5.2 Tab 2: Spectrum & XAI](#52-tab-2-spectrum--xai)
   - [5.3 Tab 3: Velocity & TBDY 2018](#53-tab-3-velocity--tbdy-2018)
   - [5.4 Tab 4: Report & Export](#54-tab-4-report--export)
   - [5.5 Tab 5: Advanced & Interop (`B1` · `B2` · `B3`)](#55-tab-5-advanced--interop-b1--b2--b3)
6. [End-to-End Field Workflows (4 Practical Recipes)](#6-end-to-end-field-workflows-4-practical-recipes)
7. [REST API & Command-Line Reference](#7-rest-api--command-line-reference)
8. [FAQ & Troubleshooting](#8-faq--troubleshooting)

---

## 1. Core Principles & System Architecture

StrataScan is built around three non-negotiable engineering rules:

1. **Decoupled Architecture (`FastAPI` + `Streamlit`):**
   All signal processing, LightGBM inference, refraction inversion, and regulatory classification run inside the **FastAPI** backend (`:8000`). The **Streamlit** UI (`:8501`) is a thin client responsible solely for visualization and interactive Human-in-the-Loop (HIL) workflows.
2. **Geophysical Integrity (`SPEC 5.1` — Strict `P` vs. `SH` Separation):**
   - A `P`-wave refraction model produces $V_p$ layers only; passing raw $V_p$ directly into $V_{s30}$ or TBDY 2018 classification is programmatically blocked (`ValueError`).
   - Code-compliant $V_s$ and $V_{s30}$ require **SH-wave refraction** or an imported **Geopsy / MASW / borehole `Vs(z)`** profile.
   - An empirical $V_p \to V_s$ estimate can be enabled explicitly in Tab 3 for preliminary screening, in which case all JSON, Markdown, UI, and PDF outputs are stamped as **preliminary / non-code-compliant**.
3. **Deterministic TBDY 2018 Engine (Zero LLM / Zero Hallucination):**
   Soil classification (`ZA–ZF`), boundary thresholds, and special site triggers are pure, unit-tested deterministic Python rules. Identical inputs always yield identical classifications and an identical **SHA-256** audit digest.

---

## 2. Installation, Startup & Environment Variables

### Option A — Local Python `3.11+` (Recommended for Development)

1. Install dependencies:
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -e ".[ml,api,viz,ui,dev]"
   ```
2. Start the FastAPI backend and Streamlit UI in **two separate terminals**:
   ```bash
   # Terminal 1 — FastAPI Backend (:8000)
   uvicorn stratascan.api.main:app --host 127.0.0.1 --port 8000

   # Terminal 2 — Streamlit Seismic Workstation (:8501)
   streamlit run src/stratascan/ui/app.py
   ```
3. Open **`http://127.0.0.1:8501`** in your browser.
   *(Interactive Swagger / OpenAPI docs: **`http://127.0.0.1:8000/docs`**)*

### Option B — Docker Compose (API + UI Containers)

```bash
docker compose up --build
```
- Streamlit Workstation: `http://localhost:8501`
- FastAPI Swagger Docs: `http://localhost:8000/docs`

### Option C — Single-Container Demo (Hugging Face Spaces / Render)

```bash
docker build -t stratascan-demo .
docker run --rm -p 7860:7860 stratascan-demo /app/scripts/start_demo.sh
```

### Environment Variables (`.env.example`)

Copy `.env.example` to `.env` for local overrides (`.env` is gitignored):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `STRATASCAN_API_URL` | `http://127.0.0.1:8000` | FastAPI base URL used by the Streamlit client |
| `STRATASCAN_MAX_UPLOAD_MB` | `25` | Maximum allowed SEG-2 / SEG-Y upload size in MB (`1–500`) |
| `STRATASCAN_MAX_PDF_IMAGE_MB` | `5.0` | Maximum embedded PNG size for PDF generation (MB) |
| `STRATASCAN_MODELS_DIR` | `models` | Directory containing native `P` and `SH` LightGBM `.txt` models |
| `STRATASCAN_SAMPLE_DATA_DIR` | `data/sample` | Directory containing bundled sample SEG-2 / SEG-Y files |
| `STRATASCAN_LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `STRATASCAN_LOG_FORMAT` | `console` | Log format (`console` or `json`) |

---

## 3. Interface Overview & Status Bar

The workstation consists of a top **Command Header + Language Switcher**, a left **Control Sidebar**, and **5 Main Tabs**.

### Top Command Header

On the left, the header displays the active dataset summary:
`STRATASCAN · <source_name> · <n_traces> ch · <P-Wave / SH-Wave>`

On the right, a colored status indicator reports backend readiness:
- 🟢 **Green (`API & LightGBM Ready`):** FastAPI is online and both dedicated `P` and `SH` LightGBM models are loaded in `app.state`.
- 🟡 **Yellow (`API Ready (Model Missing)`):** FastAPI is online, but LightGBM model files were not found; classical `AIC + Physics Only` and `STA/LTA + Physics Only` modes still work.
- 🔴 **Red (`API Offline`):** Cannot reach FastAPI at `:8000`. Start `uvicorn stratascan.api.main:app --host 127.0.0.1 --port 8000` and refresh.

### Live Language Switcher (`EN | TR`)
The **`EN | TR`** toggle in the top-right corner switches all UI labels, deterministic XAI explanations, TBDY 2018 descriptions, **and the language of generated PDF reports** in Tab 4.

### Dynamic Tab Badges
Tab titles update live with concise status indicators:
1. `1. Seismogram & HIL (23/24)` → Valid picked traces / total traces.
2. `2. Spectrum & XAI (50 Hz ✓)` → Active power-line notch filter (`50 Hz ✓`, `60 Hz ✓`, or `Notch Off`).
3. `3. Velocity & TBDY (ZC)` → TBDY 2018 site class (`ZA–ZF`) when `SH` (or empirical $V_s$) is active; `Vp Only` for `P`-wave.
4. `4. Report & Export`
5. `5. Advanced & Interop`

---

## 4. Sidebar Controls Reference

Every change in the sidebar triggers cached API updates across all relevant tabs.

### 4.1 Demo Scenarios (1-Click)

Four built-in scenarios let you explore real-field and stress-test behavior without uploading external files:

| Button | Underlying Dataset & Physics | Best Used To Demonstrate |
| :--- | :--- | :--- |
| **Sample Field (24ch SEG-Y)** | Bundled 24-channel P-wave SEG-Y shot (`Ch 12` dead) | Quick sanity check, dead-channel QC, and baseline P-wave workflow |
| **Real Field SEG-2 — Ground Roll** | Open-source MIT Refrapy Ex2 field SEG-2 shot (`refrapy_ex2_shot1.dat`, `4000 Hz`, 24 channels) | Rejecting loud `150–350 ms` Rayleigh ground roll while recovering weak far-offset refractions + honest low-SNR flags |
| **Harsh Urban (3 dB + 50 Hz + 2 Dead)** | 24-channel synthetic (`3 dB` SNR, `60 Hz` minimum-phase wavelet, heavy `50 Hz` mains hum, far-offset attenuation, 2 dead channels `Ch 6` & `Ch 18`, `seed=303`) | Quiet-weighted 50 Hz harmonic notch + LightGBM + physics filtering under severe urban noise |
| **SH Shear-Wave (Full TBDY 2018)** | 24-channel SH synthetic (`14 dB` SNR, `45 Hz` minimum-phase, 3 layers `[180, 340, 620] m/s`, thicknesses `[5, 10] m`, `Ch 12` dead, `seed=404`) | Direct $V_s$ inversion, harmonic $V_{s30}$ (`~368 m/s`, near the `360 m/s` ZD/ZC boundary), and full TBDY 2018 JSON/PDF reporting |

### 4.2 Data Input & Wave Type (`P` / `SH`)

- **Data Input Modes:**
  - **Preset Scenario:** Uses the active 1-click scenario above.
  - **Upload SEG-2 / SEG-Y:** Upload `.sgy`, `.segy`, `.sg2`, `.seg2`, or `.dat` field files (default limit `25 MB`).
  - **Custom Synthetic:** Generates a 24-channel gather on demand with configurable:
    - `SNR (dB)` (`2.0–25.0`),
    - `Wavelet` (`minimum_phase` causal Berlage or `ricker` zero-phase),
    - `Seed` (deterministic random seed).
- **Dataset-Switch Reset:** Switching datasets automatically clears previous manual HIL edits, muted channels, empirical $V_s$ opt-in, and TBDY special site conditions so nothing leaks across projects.

- **Wave Type (`P` / `SH`):**
  Changing `Wave Type` updates **4 subsystems simultaneously**:
  1. **LightGBM Model:** Loads `first_break_lgbm_p.txt` (836 KB) for `P` or `first_break_lgbm_sh.txt` (825 KB) for `SH`.
  2. **Default Bandpass Range:** `15–180 Hz` for `P`, `8–120 Hz` for `SH`.
  3. **Physics Velocity Cone:** `150–6500 m/s` for `P`, `55–3500 m/s` for `SH`.
  4. **TBDY 2018 Access:** Locked (`Vp Only`) for `P` unless empirical conversion is explicitly opted in; fully enabled for `SH`.

### 4.3 Picker Engine

| Mode | Pipeline | When to Use |
| :--- | :--- | :--- |
| **Hybrid + Physics (`hybrid`)** | Causal STA/LTA + Maeda AIC + 35-feature AIC-free LightGBM + PAVA/velocity-cone physics filter | **Default.** Best overall robustness on noisy gathers and strong surface waves (ground roll). |
| **AIC + Physics Only (`aic_physics`)** | Bypasses ML (`~42 ms` latency on 24ch 4000 Hz SEG-2); wave-calibrated causal Maeda AIC + physics filter | Clean, high-Q real-field SEG-2 shots, or whenever the Tab 2 XAI card flags a `> 4.0 ms` ML-vs-AIC domain gap. |
| **STA/LTA + Physics Only (`sta_lta_physics`)** | Bypasses ML; classical causal energy-ratio STA/LTA + physics filter | Fast baseline comparison or classical energy-ratio verification. |

### 4.4 Signal Preprocessing

- **Bandpass (`4.0 – 300.0 Hz`):** 2nd-order Butterworth bandpass filter removing low-frequency surface roll/drift and high-frequency electronic/wind noise.
- **Mains Power-Line Notch (`Off / 50 Hz / 60 Hz`):**
  - Choose `50 Hz` (Europe/Türkiye/Asia) or `60 Hz` (Americas); targets both `1st` and `3rd` harmonics (e.g., `50 Hz` and `150 Hz`).
  - Uses **quiet-weighted Butler–Russell harmonic subtraction** gated by a `≥ +6 dB` spectral prominence check so broadband ground roll never leaks synthetic 50 Hz ringing into quiet pre-arrival windows.
- **Zero-Phase Filter (`sosfiltfilt`, default Off):**
  - By default StrataScan uses **causal** Butterworth filtering (`zero_phase=False`) because zero-phase forward-backward filtering creates acausal **precursor ringing** before sharp arrivals, shifting classical STA/LTA/AIC picks early (`-4.0` to `-4.7 ms` in ablation benchmarks). Enable only if you want zero-phase visual waveform inspection.
- **AGC Normalization (default Off):**
  - Default uses per-trace peak normalization (`normalization="peak"`). Enable AGC when far-offset traces are visually too faint to inspect.

### 4.5 Seismogram Display

- **Render Mode:** `Hybrid (Density + Wiggle)` (default), `Wiggle + Variable Area`, or `Bipolar Density (p98)`.
- **Display Gain (`0.4 – 3.0`):** Scales trace deflection visually (does not affect picking or inversion).
- **Contrast Clip Percentile (`95.0 – 99.5%`):** Soft-clips (`tanh`) dominant surface waves so weak far-offset head waves remain clearly visible.
- **Time Window (ms):** Controls the vertical time axis (`t = 0` at top, increasing downward per geophysical convention).
- **Overlay Checkboxes (`STA/LTA`, `AIC`, `Hybrid+Physics`):** Toggle individual picker markers and the final consensus curve on the seismogram.

---

## 5. Detailed Guide to All 5 Tabs

### 5.1 Tab 1: Seismogram & HIL

Inspect automated picks, identify low-confidence or faulty traces, and apply Human-in-the-Loop (HIL) edits.

#### 1. Channel QC Health Ribbon
Displays one color-coded tile per channel directly above the seismogram. Hover over any tile to inspect its channel index, offset (`m`), final pick (`ms`), local SNR (`dB`), and status reason:

| Color / Symbol | Meaning | Explanation |
| :--- | :--- | :--- |
| 🟩 **Green (`1, 2, ...`)** | High Confidence (`≥ 0.72`) | Strong local SNR, picker agreement, and low physics residual. |
| 🟨 **Yellow (`1, 2, ...`)** | Medium Confidence (`0.45 – 0.72`) | Moderate noise or minor picker spread; quick visual check recommended. |
| 🟥 **Red (`1, 2, ...`)** | Low Confidence (`< 0.45`) | Weak far-offset head wave, low local SNR, or picker disagreement. **This is intentional honesty—flagging uncertain traces for human review, not a software bug.** |
| ⬜ **Gray (`×`)** | Dead / Corrupted / Muted | Unplugged (`RMS < 3%` median), corrupted, or manually muted trace; excluded from velocity inversion. |
| 🟪 **Purple (`★`)** | Manual Override | Pick time explicitly overridden by the user. |
| **Dark Outline** | Active Selection | Currently loaded in the Quick Trace Inspector and Tab 2 XAI panel. |

#### 2. HIL Live Impact Banner & Reset
Whenever you override or mute a trace, a purple banner computes **Before → After** changes relative to the automatic baseline:
`Overrides: 1 · Muted: 0 | t-x RMSE: 2.43 → 1.65 ms | Vs30: 368.2 → 374.5 m/s | TBDY: ZC → ZC`
Click **`Reset All Edits`** to discard all manual overrides and mutes.

#### 3. Waveform View & Click-to-Inspect Seismogram
- Switch between **`Processed`**, **`Raw`**, and **`Side-by-Side`** views to verify how bandpass and notch filters clean up noise.
- Click any pick marker directly on the Plotly seismogram to load that channel into the inspector below.

#### 4. Quick Trace Inspector & HIL Correction
- **`Flagged / Low-Confidence Traces Only`:** Filters the trace selector to only yellow, red, or dead/muted channels.
- **`Prev` / Dropdown / `Next`:** Browse traces while viewing 5 live metrics: **Final Pick (`ms`)**, **STA/LTA (`ms`)**, **AIC (`ms`)**, **Confidence**, and **Local SNR (`dB`)**.
- **Manual Correction:**
  - Enter a new time in **`Manual Pick Override (ms)`** and/or check **`Mute Trace (Exclude from Model)`**, then click **`Apply & Recompute`**.
  - *(Unchecking `Mute Trace` without modifying the pick time restores that trace to automatic picking.)*

#### `flagged_reason` Reference
| Code | Description |
| :--- | :--- |
| `dead_channel` | Zero/flat trace or unplugged sensor (`RMS < 3%` of median) |
| `corrupted_channel` | Extreme electrical spike / corrupted trace waveform |
| `physics_outlier_corrected` | Raw consensus violated velocity cone or monotonicity and was repaired via PAVA |
| `low_local_snr` | Weak post-pick to pre-pick SNR around the arrival |
| `picker_disagreement` | STA/LTA, AIC, and LightGBM candidates diverged beyond agreement tolerance |
| `low_ml_confidence` | LightGBM probability peak remained weak |
| `manual_muted` | Explicitly muted by the engineer |

---

### 5.2 Tab 2: Spectrum & XAI

Provides transparent explainability for every preprocessing and picking decision.

1. **Why This Decision? (Deterministic XAI Card):**
   - Summarizes picked/total channels, high-confidence count, excluded (`dead`/`corrupted`/`muted`) channels, physics-repaired channels, and active HIL overrides.
   - **Automatic Domain-Gap Advisory:** If `median(|t_ml - t_aic|) > 4.0 ms` across valid traces, the card automatically suggests switching `Picker Engine` to **`AIC + Physics Only` (`aic_physics`)** for clean high-Q field data.
2. **Raw vs. Processed Average FFT Power Spectrum:**
   - Plots gather-averaged power (`dB` vs. `Hz`) before and after preprocessing so you can verify `50/60 Hz` (+ 3rd harmonic) suppression and bandpass attenuation.
3. **Single-Trace XAI Inspection (4 Panels for Selected `Ch N`):**
   - **Panel 1 — Waveform:** Raw vs. processed trace with STA/LTA, AIC, and Final Pick vertical lines.
   - **Panel 2 — STFT Spectrogram:** Time-frequency energy separation between broadband/high-frequency refraction onsets and low-frequency ground roll.
   - **Panel 3 — LightGBM $P(\text{first break})$:** Frame-level onset probability curve from the 35-feature AIC-free model.
   - **Panel 4 — Classical Curves:** STA/LTA characteristic ratio and Maeda AIC curve.

---

### 5.3 Tab 3: Velocity & TBDY 2018

Converts first-break arrival times into layered refraction velocities, depths, $V_{s30}$, and TBDY 2018 soil classes.

1. **Inversion Controls:**
   - **`Refraction Layers`:** `auto` (selects 1, 2, or 3 layers via BIC with a `0.5 ms` noise floor) or manually lock `1`, `2`, or `3` layers.
   - **`Shot Trigger Delay (t0)`:**
     - **`Fixed t0 = 0 ms (Field Default)`:** Default for uploaded files and `Real Field SEG-2`; prevents layer collapse on split-spread/zero-delay field shots.
     - **`Auto-estimate t0`:** Estimates static trigger delay from the direct-wave intercept.
2. **$t$–$x$ Traveltime Fit & 2D Velocity-Depth Cross-Section:**
   - Left panel: observed vs. modeled $t$–$x$ refraction lines and crossover distances.
   - Right panel: layered velocity-depth cross-section with a `30 m` $V_{s30}$ reference horizon.
3. **Modeled Subsurface Velocity Layers Table:**
   Shows `layer_index`, `wave_type`, `velocity_m_s`, `thickness_m` (`None` = basal half-space), `top_depth_m`, `bottom_depth_m`, `intercept_time_s`, `vp_m_s`, `vs_m_s`, `is_measured_vs`, and `is_empirical_estimate`.
4. **Geophysical Integrity Guard (`SPEC 5.1` — `P`-Wave Mode):**
   - Locks TBDY 2018 classification on `P`-wave gathers by default.
   - Checking **`Enable preliminary empirical Vp -> Vs estimate (non-code-compliant)`** reveals the **`Empirical Vp / Vs Ratio`** slider (`1.50 – 3.00`, default `2.00`) and marks all outputs as preliminary/non-compliant.
5. **TBDY 2018 Table 16.1 Boundary Proximity Scale & Class Badge:**
   - Piecewise gauge showing exact distance in `m/s` from the nearest classification threshold:

   | Soil Class | $V_{s30}$ (m/s) | $(N_{60})_{30}$ (blows/30 cm) | $(c_u)_{30}$ (kPa) |
   | :--- | :--- | :--- | :--- |
   | **ZA** | $> 1500$ | — | — |
   | **ZB** | $760 < V_{s30} \le 1500$ | — | — |
   | **ZC** | $360 < V_{s30} \le 760$ | $> 50$ | $> 250$ |
   | **ZD** | $180 \le V_{s30} \le 360$ | $15 \le (N_{60})_{30} \le 50$ | $70 \le (c_u)_{30} \le 250$ |
   | **ZE** | $< 180$ | $< 15$ | $< 70$ *(or $>3\text{ m}$ soft clay: $PI>20, w\ge 40\%, c_u<25$)* |
   | **ZF** | Site-specific study required | — | Overrides all classes when any ZF trigger is active |

6. **TBDY 2018 Special Site Conditions (`ZF / ZE Triggers`) & Borehole Inputs:**
   Expand to enter geotechnical/borehole evidence:
   - **`ZF` Triggers:** Liquefaction potential, collapsible/sensitive clay, `> 3 m` peat/organic clay, `> 8 m` high-plasticity ($PI > 50$) clay, or `> 35 m` soft-to-medium clay ($c_u < 50\text{ kPa}$).
   - **`ZE` Soft-Clay Trigger:** Soft clay thickness `> 3 m` with $PI > 20$, $w \ge 40\%$, and $c_u < 25\text{ kPa}$.
   - **Borehole `(N60)30` & `(cu)30`:** Evaluated alongside $V_{s30}$; the **conservative worst-case class** (`ZE > ZD > ZC > ZB > ZA`) governs and any parameter divergence is logged.

---

### 5.4 Tab 4: Report & Export

Generate reproducible engineering deliverables and tamper-evident audit manifests:

1. **Site ID:** Defaults to `SITE-01`; embedded into filenames, PDF headers, JSON, and audit records.
2. **`Generate 300 DPI PNG & PDF Report`:** Lazily renders the headless 300 DPI Matplotlib seismogram + 2D velocity-depth chart and compiles the printable PDF on demand (cached per parameter hash).
3. **6 Downloadable Deliverables:**
   - **`Download PDF Report` (`stratascan_<SITE>_report.pdf`):** 1–2 page bilingual (`EN`/`TR` matching the top toggle) PDF with `DejaVuSans` Unicode support, embedded 300 DPI charts, TBDY 2018 summary, XAI rationale, and **SHA-256 `Audit` digest footer**.
   - **`Download TBDY 2018 JSON` (`stratascan_tbdy2018_<SITE>.json`):** Full schema report (`SH` or opted-in empirical $V_s$).
   - **`Download Markdown Report` (`stratascan_tbdy2018_<SITE>.md`):** Ready-to-paste geotechnical summary.
   - **`Download 300 DPI PNG`:** Publication-grade Matplotlib seismogram image.
   - **`Download CSV Pick Table`:** Channel, offset, STA/LTA, AIC, final pick, confidence, status, manual override, and mute flags.
   - **`Audit Trail (.stratascan.json)`:** Tamper-evident JSON recording input file SHA-256, filter config, HIL edits, model summary, TBDY class, and a canonical **`audit_sha256` matching the PDF footer**.

Live **Markdown Report Preview** and **CSV Pick Table Preview** appear below the download buttons.

---

### 5.5 Tab 5: Advanced & Interop (`B1` · `B2` · `B3`)

#### B1 · Ecosystem Bridges (`.sgt` / SeisImager Export & Geopsy/MASW Import)
- **Left Column — Pick Export:** Export active picks as PyGIMLi/Refrapy **`.sgt`** (`#x y` + `#s g t` in seconds) or **SeisImager/Pickwin** tabular text (`ms`) via `Generate Export` → `Download`.
- **Right Column — External `Vs(z)` Import:** Paste a Geopsy/MASW/borehole profile and click **`Compute Vs30 & TBDY 2018`** (automatically incorporates any `(N60)30`, `(cu)30`, and special conditions set in Tab 3). Supported formats:
  1. **2-column (`thickness_m, vs_m_s`):** Last row `0`, `-`, `inf`, or `none` denotes basal half-space.
  2. **3-column (`top_depth_m, bottom_depth_m, vs_m_s`):** Explicit depth intervals.
  3. **4-column Geopsy (`thickness_m  vp_m_s  vs_m_s  density`):** Standard `gpdc` output (or headered `top, bottom, vp, vs` borehole table).

#### B2 · SH `+/-` Polarity Reversal Stacking (`(S+ - S-) / 2`)
Upload opposite-polarity shear-wave blows (**`Forward SH Shot (S+)`** and **`Reverse SH Shot (S-)`**) and click **`Stack & Pick SH`**:
- Estimates and corrects global trigger lag between `S+` and `S-`, computes `(S+ - S-) / 2` to cancel common-mode P-wave leakage while doubling SH amplitude, and picks first breaks using the SH pipeline.

#### B3 · Multi-Shot `SurveyLine`, Reciprocal QC & Hagedoorn Plus-Minus 2D
Paste a multi-shot `SurveyLine` JSON payload (at least one forward shot `S_FWD` and reverse shot `S_REV`) and click **`Run Reciprocal QC & Plus-Minus`**:
- **Reciprocal QC (`reciprocal_checks`):** Verifies $t_{AB} \approx t_{BA}$ within `reciprocal_tolerance_ms` (default `2.0 ms`).
- **Hagedoorn Plus-Minus 2D Inversion (`plus_minus`):** Computes $t^-$ and $t^+$, applies 3-iteration planar-dip ($\cos\theta$, $\arcsin$) refinement, and outputs `V1`, `V2_true`, apparent forward/reverse `V2`, `estimated_dip_deg`, and a per-geophone refractor **depth profile (`x_m`, `depth_m`)** (warns if $|\text{dip}| > 10^\circ$).

---

## 6. End-to-End Field Workflows (4 Practical Recipes)

### Recipe 1: Real-Field P-Wave SEG-2 / SEG-Y Picking & PyGIMLi Export
1. Select **`Upload SEG-2 / SEG-Y`** in the sidebar and load your `.dat` / `.sg2` / `.sgy` file (`Wave Type = P`).
2. Set `Mains Power-Line Notch` (`50 Hz` or `60 Hz`), `Bandpass = 15–180 Hz`, and leave `Zero-Phase Filter` unchecked.
3. Start with `Hybrid + Physics`; if Tab 2's XAI card detects a `> 4.0 ms` ML-vs-AIC discrepancy, switch to `AIC + Physics Only`.
4. In Tab 1, toggle **`Flagged / Low-Confidence Traces Only`** to review low-SNR/red channels and apply HIL overrides or mutes.
5. In Tab 3, verify `Vp` layers using **`Fixed t0 = 0 ms`**.
6. In Tab 5 → **B1**, export picks in **`.sgt`** or **`seisimager`** format.

### Recipe 2: Opposite-Polarity SH Shots to Code-Compliant TBDY 2018 PDF
1. If you have raw `S+` and `S-` shots, run `(S+ - S-) / 2` in Tab 5 → **B2** first; otherwise upload your SH gather in the sidebar and set **`Wave Type = SH`**.
2. Inspect and refine any noisy far-offset picks in Tab 1 (watch the live `Vs30` delta banner).
3. In Tab 3, check resolved depth vs. 30 m extrapolation warnings, review the TBDY 2018 boundary scale, and enter any borehole `(N60)30`, `(cu)30`, or `ZF/ZE` conditions.
4. Choose `EN` or `TR` in the top-right switcher, set `Site ID` in Tab 4, click **`Generate 300 DPI PNG & PDF Report`**, and download both the `.pdf` and `.stratascan.json` audit file.

### Recipe 3: Combining Geopsy / MASW `Vs(z)` with Borehole `(N60)30`
1. Enter `(N60)30`, `(cu)30`, or special clay/liquefaction flags inside Tab 3's **Special Site Conditions** expander.
2. Go to Tab 5 → **B1**, paste your 2-, 3-, or 4-column `Vs(z)` profile, and click **`Compute Vs30 & TBDY 2018`**.
3. StrataScan computes exact harmonic $V_{s30}$ and applies conservative governing TBDY 2018 rules across all parameters.

### Recipe 4: Two-Shot Reciprocal QC & Dipping Refractor Depth Profile
1. Export pick tables from your forward and reverse shots (Tab 4 CSV).
2. Populate `S_FWD` and `S_REV` inside Tab 5 → **B3**'s JSON editor and click **`Run Reciprocal QC & Plus-Minus`**.
3. Confirm reciprocal time agreement (`≤ 2.0 ms`) and read `V1`, `V2_true`, `Dip °`, and the per-geophone depth table.

---

## 7. REST API & Command-Line Reference

Interactive Swagger UI is available at **`http://127.0.0.1:8000/docs`** whenever FastAPI is running:

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /health` | Service liveness and per-wave (`P` & `SH`) LightGBM readiness |
| `POST /api/v1/pick` | First-break picking (`hybrid`, `aic_physics`, `sta_lta_physics`) via SEG-2/SEG-Y upload or JSON |
| `POST /api/v1/pick/sh-polarity` | Dual-shot (`file_pos`, `file_neg`) SH `+/-` polarity reversal stacking + picking |
| `POST /api/v1/spectrum` | Raw vs. processed average FFT power spectra + single-trace STFT spectrogram |
| `POST /api/v1/model` | 1–3 layer 1D refraction inversion + harmonic $V_{s30}$ (`SPEC 5.1` protected) |
| `POST /api/v1/model/survey-line` | Multi-shot reciprocal QC (`t_AB ≈ t_BA`) + Hagedoorn Plus-Minus 2D inversion |
| `POST /api/v1/report` | Deterministic TBDY 2018 Table 16.1 JSON + Markdown summary |
| `POST /api/v1/report/pdf` | Printable 1–2 page bilingual (`EN`/`TR`) PDF engineering report (`application/pdf`) |
| `POST /api/v1/interop/export-picks` | Export picks as `.sgt` (PyGIMLi/Refrapy) or SeisImager tabular text |
| `POST /api/v1/interop/import-vs-profile` | Import Geopsy/MASW/borehole `Vs(z)` profiles into $V_{s30}$ & TBDY 2018 |

**Quick `curl` Health Check:**
```bash
curl -s http://127.0.0.1:8000/health | jq
```

**Developer Quality & Reproducible Benchmark Commands:**
```bash
ruff check .
mypy src/
pytest -v --cov=stratascan
python benchmarks/run_benchmark.py --real-field
python benchmarks/eval_real_field_4sites.py
```

---

## 8. FAQ & Troubleshooting

**Q: Why are far-offset channels (`12–24`) colored red in the real-field SEG-2 shot?**
> At far offsets, refracted head-wave amplitudes drop to ~1–4% of peak surface-wave amplitude and local SNR falls. StrataScan intentionally flags low-SNR picks as `low` (red) so the engineer knows which traces merit visual HIL verification rather than hiding uncertainty.

**Q: When should I choose `AIC + Physics Only` instead of `Hybrid + Physics`?**
> `Hybrid + Physics` excels under heavy noise, urban 50 Hz interference, and synthetic ground-roll stress suites. On relatively clean, high-Q real-field P-wave SEG-2 gathers, `AIC + Physics Only` can achieve lower error and runs in `~42 ms` (bypassing ML). Tab 2's XAI card automatically advises switching if `median(|t_ml - t_aic|) > 4.0 ms`.

**Q: What happens if my refraction survey resolves less than `30 m` depth?**
> StrataScan extrapolates the deepest modeled layer velocity constantly down to `30.0 m` (`extrapolation_method="bottom_layer_constant"`), reports the extrapolated thickness, and flags profiles shallower than `25 m` (or `> 5 m` extrapolation on `≤ 760 m/s` layers) as **preliminary screening only**—recommending deep MASW/borehole `Vs(z)` import in Tab 5 → **B1**.

**Q: Why is the TBDY 2018 report locked on `P`-wave datasets?**
> Under `SPEC 5.1`, deriving code-compliant `Vs30` directly from `Vp` is physically invalid. Switch `Wave Type` to `SH`, import a `Vs(z)` profile in Tab 5, or opt into preliminary empirical `Vp -> Vs` estimation in Tab 3.

**Q: The UI shows `API Offline`.**
> Streamlit requires the FastAPI backend to be running on `:8000`. Start `uvicorn stratascan.api.main:app --host 127.0.0.1 --port 8000` in another terminal and reload the browser tab.

**Q: LightGBM fails to load on Linux with `libgomp.so.1` missing.**
> The project `Dockerfile` installs `libgomp1` automatically. On bare-metal Debian/Ubuntu hosts, run `sudo apt-get install -y libgomp1`.
