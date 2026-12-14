# Sample Seismic Datasets & Attribution

This directory contains lightweight (< 1 MB total) near-surface seismic datasets used for automated testing, benchmarking, and interactive demonstrations in StrataScan.

## 1. `sample_refraction_24ch.sgy`
- **Format:** SEG-Y (IEEE float, 24 channels, 2000 Hz, 0.25 s, ~60 KB)
- **Origin:** Generated synthetically by `stratascan.io.synthetic` (3-layer P-wave refraction profile with 15 dB SNR, 50 Hz mains hum, far-offset attenuation, and 1 dead channel at index 11).
- **License:** MIT (same as StrataScan).

## 2. `refrapy_ex2_shot1.dat`
- **Format:** SEG-2 (24 channels, 4000 Hz, 1.0 s, offsets 2.5–117.5 m, ~391 KB)
- **Origin:** Real near-surface seismic refraction field shot (`field_example_02`, shot 1 at `x = -2.5 m`) from the open-source **Refrapy** project by Victor Guedes (`viictorjs/Refrapy`):
  - Repository: https://github.com/viictorjs/Refrapy
  - Citation: Guedes, V. J. C. B., Maciel, S. T. R., & Rocha, M. P. (2022). *Refrapy: A Python program for seismic refraction data analysis*. Computers & Geosciences, 159, 105020. https://doi.org/10.1016/j.cageo.2021.105020
- **Characteristics:** Real shallow refraction record exhibiting strong, low-velocity Rayleigh surface waves (ground roll, 10–30× higher amplitude than first-break head waves) and early near-offset direct arrivals (~5 ms).
- **Data Leakage Policy:** Strictly excluded from LightGBM training (`train_seed=100`) and validation (`val_seed=200`); evaluated strictly zero-shot.
- **License:** MIT License (Copyright (c) Victor Guedes / Refrapy contributors).
