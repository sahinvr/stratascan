# Sample Seismic Datasets & Attribution

This directory contains lightweight (< 1 MB total) near-surface seismic datasets used for automated testing, benchmarking, and interactive demonstrations in StrataScan.

## 1. `sample_refraction_24ch.sgy`
- **Format:** SEG-Y (IEEE float, 24 channels, 2000 Hz, 0.25 s, ~56 KB)
- **Origin:** Generated synthetically by `stratascan.io.synthetic` (3-layer P-wave refraction profile with 15 dB SNR, 50 Hz mains hum, far-offset attenuation, and 1 dead channel at index 11).
- **License:** MIT (same as StrataScan).

## 2. `refrapy_ex2_shot1.dat`, `refrapy_ex2_shot10.dat` & `refrapy_ex2_picks.sgt`
- **Format:** SEG-2 (`shot1` end-on 24 ch, `shot10` asymmetric split-spread 24 ch: 21 live left-branch + 3 unplugged right-branch channels, 4000 Hz, 1.0 s, ~391 KB each) + Refrapy human expert `.sgt` pick file (~3.8 KB).
- **Origin:** Real near-surface seismic refraction field survey (`field_example_02`, shot 1 at `x = -2.5 m` and shot 10 at `x = 221.0 m`) from the open-source **Refrapy** project by Victor Guedes (`viictorjs/Refrapy`):
  - Repository: https://github.com/viictorjs/Refrapy
  - Citation: Guedes, V. J. C. B., Maciel, S. T. R., & Rocha, M. P. (2022). *Refrapy: A Python program for seismic refraction data analysis*. Computers & Geosciences, 159, 105020. https://doi.org/10.1016/j.cageo.2021.105020
- **Characteristics:** Real shallow refraction records exhibiting strong, low-velocity Rayleigh surface waves (ground roll, 10–30× higher amplitude than first-break head waves), early near-offset direct arrivals (~5 ms on shot 1), and 4.29 m of spread topography.
- **Data Leakage Policy:** Zero real field waveforms are included in LightGBM training (`train_seed=100`) or validation (`val_seed=200`). Note that `refrapy_ex2_shot1.dat` served as an engineering development reference (`dev-ref`) for ground-roll feature design (post-hoc **Synthetic-to-Field (dev-ref)** evaluation), whereas `refrapy_ex2_shot10.dat` provides a held-out split-spread comparison.
- **License:** MIT License (Copyright (c) Victor Guedes / Refrapy contributors).
