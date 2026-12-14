"""Realistic synthetic near-surface seismic gather generator with exact ground-truth first breaks.

Simulates layered P-wave refraction arrivals and realistic field degradations:
- Variable SNR across 2-25 dB
- Ricker and causal minimum-phase wavelets
- 50 Hz mains power-line hum (plus optional harmonics)
- Random dead (flat-zero) and corrupted (spiky/saturated) channels
- Far-offset geometric spreading and anelastic attenuation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from stratascan.io.reader import SeismicGather, TraceMetadata

WaveletType = Literal["ricker", "minimum_phase"]


@dataclass(frozen=True)
class LayerModel:
    """Horizontal multi-layer 1D velocity model for exact refraction traveltimes.

    Attributes:
        velocities_m_s: Strictly increasing P-wave layer velocities (m/s),
            e.g. `(450.0, 1200.0, 2600.0)`.
        thicknesses_m: Thicknesses (m) of the top `len(velocities_m_s) - 1` layers.
    """

    velocities_m_s: tuple[float, ...] = (450.0, 1200.0, 2600.0)
    thicknesses_m: tuple[float, ...] = (4.0, 10.0)

    def __post_init__(self) -> None:
        if len(self.velocities_m_s) == 0:
            raise ValueError("LayerModel requires at least one velocity layer.")
        if len(self.thicknesses_m) != len(self.velocities_m_s) - 1:
            raise ValueError(
                f"Expected {len(self.velocities_m_s) - 1} layer thicknesses for "
                f"{len(self.velocities_m_s)} velocities, got {len(self.thicknesses_m)}."
            )
        if any(v <= 0.0 for v in self.velocities_m_s):
            raise ValueError("All layer velocities must be strictly positive.")
        if any(h <= 0.0 for h in self.thicknesses_m):
            raise ValueError("All layer thicknesses must be strictly positive.")
        for i in range(1, len(self.velocities_m_s)):
            if self.velocities_m_s[i] <= self.velocities_m_s[i - 1]:
                raise ValueError(
                    "Layer velocities must be strictly increasing for head-wave refraction."
                )


@dataclass(frozen=True)
class SyntheticConfig:
    """Configuration for generating a realistic synthetic shot gather."""

    n_traces: int = 24
    near_offset_m: float = 2.0
    receiver_spacing_m: float = 2.0
    sampling_rate_hz: float = 2000.0
    record_length_s: float = 0.25

    layer_model: LayerModel = field(default_factory=LayerModel)
    wavelet_type: WaveletType = "ricker"
    dominant_freq_hz: float = 60.0
    polarity: Literal[1, -1] = 1

    # Target SNR in dB: fixed float or (min_db, max_db) range (SPEC 5.4: 2-25 dB)
    snr_db: float | tuple[float, float] = (2.0, 25.0)

    # 50 Hz mains power-line interference
    add_mains_hum: bool = True
    mains_freq_hz: float = 50.0
    mains_hum_ratio: float = 0.15  # Amplitude relative to reference signal peak

    # Far-offset attenuation: A(x) = (x_ref / max(x, x_ref))^gamma * exp(-alpha * (x - x_ref))
    apply_far_offset_attenuation: bool = True
    geometric_spreading_exp: float = 0.50
    anelastic_alpha_per_m: float = 0.008

    # Dead (flat zero) and corrupted (spike/noise burst) channel probabilities or explicit indices
    dead_trace_probability: float = 0.04
    corrupted_trace_probability: float = 0.04
    dead_trace_indices: tuple[int, ...] | None = None
    corrupted_trace_indices: tuple[int, ...] | None = None

    # Optional pre-trigger static offset (seconds) added to all arrival times
    trigger_delay_s: float = 0.015

    # Optional realistic dispersive Rayleigh surface wave (ground roll) arriving after P-wave
    add_ground_roll: bool = False
    ground_roll_velocity_m_s: float = 200.0
    ground_roll_freq_hz: float = 22.0
    ground_roll_amp_ratio: float = 8.0

    # Scattered seismic coda strictly after the initial half-cycle
    add_coda: bool = False
    coda_amp_ratio: float = 0.20
    coda_decay_s: float = 0.060

    seed: int = 42

    def __post_init__(self) -> None:
        if self.n_traces < 1:
            raise ValueError("n_traces must be >= 1.")
        if self.near_offset_m < 0.0 or self.receiver_spacing_m <= 0.0:
            raise ValueError("near_offset_m must be >= 0 and receiver_spacing_m must be > 0.")
        if self.sampling_rate_hz <= 0.0 or self.record_length_s <= 0.0:
            raise ValueError("sampling_rate_hz and record_length_s must be strictly positive.")
        if self.dominant_freq_hz <= 0.0 or self.dominant_freq_hz >= 0.45 * self.sampling_rate_hz:
            raise ValueError("dominant_freq_hz must be positive and well below Nyquist frequency.")
        if isinstance(self.snr_db, tuple):
            low, high = self.snr_db
            if low > high:
                raise ValueError(f"Invalid snr_db range: ({low}, {high}).")
        if self.mains_freq_hz <= 0.0 or self.mains_hum_ratio < 0.0:
            raise ValueError("mains_freq_hz must be > 0 and mains_hum_ratio must be >= 0.")
        if not (0.0 <= self.dead_trace_probability <= 1.0):
            raise ValueError("dead_trace_probability must be in [0, 1].")
        if not (0.0 <= self.corrupted_trace_probability <= 1.0):
            raise ValueError("corrupted_trace_probability must be in [0, 1].")
        if self.trigger_delay_s < 0.0:
            raise ValueError("trigger_delay_s must be >= 0.")
        if self.polarity not in (1, -1):
            raise ValueError("polarity must be 1 or -1.")
        if self.coda_amp_ratio < 0.0 or self.coda_decay_s <= 0.0:
            raise ValueError("coda_amp_ratio must be >= 0 and coda_decay_s must be > 0.")


@dataclass(frozen=True)
class SyntheticGather:
    """Generated synthetic gather paired with exact ground-truth first-arrival labels."""

    gather: SeismicGather
    clean_traces: NDArray[np.float64]
    first_breaks_s: NDArray[np.float64]
    first_break_samples: NDArray[np.int64]
    refractor_layers: NDArray[np.int64]
    target_snr_db: float
    realized_snr_db: NDArray[np.float64]
    dead_trace_indices: tuple[int, ...]
    corrupted_trace_indices: tuple[int, ...]
    wavelet_type: WaveletType
    config: SyntheticConfig


def compute_refraction_first_breaks(
    offsets_m: NDArray[np.float64],
    layer_model: LayerModel,
    trigger_delay_s: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Compute exact 1D horizontal multi-layer P-wave first-arrival times.

    For each offset `x`, computes the direct wave traveltime `x / V_1` and all valid
    head-wave traveltimes `t_k(x)` for refractors `k = 2..N` beyond their critical
    distances `x_{c,k}`, returning the exact minimum arrival time and 0-based layer index.
    """
    x = np.asarray(offsets_m, dtype=np.float64)
    velocities = layer_model.velocities_m_s
    thicknesses = layer_model.thicknesses_m

    # Layer 0: direct wave
    best_times = x / velocities[0]
    best_layers = np.zeros(x.shape, dtype=np.int64)

    for k in range(1, len(velocities)):
        vk = velocities[k]
        intercept_s = 0.0
        critical_dist_m = 0.0
        for j in range(k):
            vj = velocities[j]
            hj = thicknesses[j]
            rad = np.sqrt(vk * vk - vj * vj)
            intercept_s += (2.0 * hj * rad) / (vj * vk)
            critical_dist_m += (2.0 * hj * vj) / rad

        head_wave_time = (x / vk) + intercept_s
        valid_mask = x >= critical_dist_m
        earlier_mask = valid_mask & (head_wave_time < best_times)
        best_times = np.where(earlier_mask, head_wave_time, best_times)
        best_layers = np.where(earlier_mask, k, best_layers)

    return best_times + trigger_delay_s, best_layers


def make_ricker_wavelet(
    dominant_freq_hz: float,
    dt_s: float,
    *,
    duration_cycles: float = 2.5,
) -> NDArray[np.float64]:
    """Generate a unit-peak causal Ricker wavelet whose onset begins strictly at sample 0.

    The symmetric Ricker wavelet is shifted by `0.62 / f_0` so the leading side-lobe rises
    cleanly right from `t = 0` without a multi-millisecond near-zero Gaussian dead zone,
    preserving exact causal ground-truth first-break timing.
    """
    t_lead = 0.62 / dominant_freq_hz
    total_duration = max(duration_cycles / dominant_freq_hz, 2.5 * t_lead)
    n_samples = max(int(np.ceil(total_duration / dt_s)) + 1, 9)
    t = np.arange(n_samples, dtype=np.float64) * dt_s
    tau = t - t_lead

    pf = np.pi * dominant_freq_hz * tau
    pf2 = pf * pf
    wavelet: NDArray[np.float64] = (1.0 - 2.0 * pf2) * np.exp(-pf2)

    # Smooth short onset taper over the first 2-3 samples so sample 0 is exact 0.0
    ramp_samples = max(int(round(0.08 * t_lead / dt_s)), 2)
    ramp_samples = min(ramp_samples, n_samples // 6)
    ramp = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, ramp_samples)) ** 2
    wavelet[:ramp_samples] *= ramp
    wavelet[0] = 0.0

    peak = float(np.max(np.abs(wavelet)))
    if peak > 0.0:
        wavelet = wavelet / peak
    return wavelet


def make_minimum_phase_wavelet(
    dominant_freq_hz: float,
    dt_s: float,
    *,
    duration_cycles: float = 3.0,
) -> NDArray[np.float64]:
    """Generate a unit-peak causal minimum-phase Berlage wavelet starting sharply at sample 0.

    Models an impulsive near-surface seismic source (sledgehammer / weight-drop / explosive)
    with front-loaded energy immediately after `t = 0`:
    `w(t) = (t / t_0) * exp(-alpha * t) * sin(2 * pi * f_0 * t)` for `t >= 0`.
    """
    duration_s = duration_cycles / dominant_freq_hz
    n_out = max(int(np.ceil(duration_s / dt_s)) + 1, 16)
    t = np.arange(n_out, dtype=np.float64) * dt_s

    # Damping chosen for realistic near-surface impulse (front-loaded peak in ~0.25-0.35 cycles)
    alpha = 2.2 * dominant_freq_hz
    wavelet: NDArray[np.float64] = (t * dominant_freq_hz) * np.exp(-alpha * t) * np.sin(
        2.0 * np.pi * dominant_freq_hz * t
    )
    wavelet[0] = 0.0

    # Smooth fade-out on the last 10% of the truncated wavelet
    fade_len = max(n_out // 10, 2)
    fade = np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, fade_len)) ** 2
    wavelet[-fade_len:] *= fade

    peak = float(np.max(np.abs(wavelet)))
    if peak > 0.0:
        wavelet = wavelet / peak
    return wavelet


def make_wavelet(
    wavelet_type: WaveletType,
    dominant_freq_hz: float,
    dt_s: float,
) -> NDArray[np.float64]:
    """Dispatch wavelet creation by `wavelet_type`."""
    if wavelet_type == "ricker":
        return make_ricker_wavelet(dominant_freq_hz=dominant_freq_hz, dt_s=dt_s)
    if wavelet_type == "minimum_phase":
        return make_minimum_phase_wavelet(dominant_freq_hz=dominant_freq_hz, dt_s=dt_s)
    raise ValueError(f"Unsupported wavelet_type: {wavelet_type}")


def _embed_wavelet_subsample(
    n_samples: int,
    arrival_s: float,
    dt_s: float,
    wavelet: NDArray[np.float64],
    amplitude: float,
) -> NDArray[np.float64]:
    """Place a causal wavelet into a trace with linear sub-sample onset accuracy."""
    trace = np.zeros(n_samples, dtype=np.float64)
    if arrival_s >= (n_samples - 1) * dt_s:
        return trace

    exact_idx = arrival_s / dt_s
    start_idx = int(np.floor(exact_idx))
    frac = exact_idx - start_idx

    # Sub-sample fractional delay via linear interpolation of the causal wavelet
    if frac > 0.0:
        shifted = np.zeros(wavelet.size + 1, dtype=np.float64)
        shifted[:-1] += (1.0 - frac) * wavelet
        shifted[1:] += frac * wavelet
    else:
        shifted = wavelet

    end_idx = min(start_idx + shifted.size, n_samples)
    if end_idx > start_idx:
        copy_len = end_idx - start_idx
        trace[start_idx:end_idx] = amplitude * shifted[:copy_len]
    return trace


def _compute_attenuation_factors(
    offsets_m: NDArray[np.float64],
    *,
    apply_attenuation: bool,
    geometric_spreading_exp: float,
    anelastic_alpha_per_m: float,
) -> NDArray[np.float64]:
    """Compute offset-dependent amplitude decay factors (normalized to 1.0 at near offset)."""
    if not apply_attenuation:
        return np.ones_like(offsets_m, dtype=np.float64)

    x_ref = max(float(np.min(offsets_m)), 1.0)
    x_eff = np.maximum(offsets_m, x_ref)
    geom = (x_ref / x_eff) ** geometric_spreading_exp
    anelastic = np.exp(-anelastic_alpha_per_m * (x_eff - x_ref))
    factors: NDArray[np.float64] = geom * anelastic
    return factors


def _select_faulty_channels(
    n_traces: int,
    rng: np.random.Generator,
    dead_prob: float,
    corrupted_prob: float,
    explicit_dead: tuple[int, ...] | None,
    explicit_corrupted: tuple[int, ...] | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Select disjoint sets of dead and corrupted channel indices."""
    if explicit_dead is not None:
        dead_set = {i for i in explicit_dead if 0 <= i < n_traces}
    else:
        dead_set = {i for i in range(n_traces) if rng.random() < dead_prob}

    if explicit_corrupted is not None:
        corrupted_set = {i for i in explicit_corrupted if 0 <= i < n_traces} - dead_set
    else:
        corrupted_set = {
            i for i in range(n_traces) if i not in dead_set and rng.random() < corrupted_prob
        }

    # Ensure at least one healthy live trace remains when probabilistically sampled
    if explicit_dead is None and len(dead_set) == n_traces:
        dead_set.remove(0)

    return tuple(sorted(dead_set)), tuple(sorted(corrupted_set))


def generate_synthetic_gather(config: SyntheticConfig | None = None) -> SyntheticGather:
    """Generate a realistic synthetic near-surface seismic gather with ground-truth picks.

    Returns:
        `SyntheticGather` containing the degraded `SeismicGather`, noise-free clean reference
        traces, exact first-break arrival times (seconds & sample indices), realized per-trace
        SNR (dB), and indices of dead/corrupted channels.
    """
    cfg = config if config is not None else SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)

    dt_s = 1.0 / cfg.sampling_rate_hz
    n_samples = int(round(cfg.record_length_s * cfg.sampling_rate_hz)) + 1
    trace_indices = np.arange(cfg.n_traces, dtype=np.float64)
    offsets_m = cfg.near_offset_m + trace_indices * cfg.receiver_spacing_m

    first_breaks_s, refractor_layers = compute_refraction_first_breaks(
        offsets_m=offsets_m,
        layer_model=cfg.layer_model,
        trigger_delay_s=cfg.trigger_delay_s,
    )
    if float(np.max(first_breaks_s)) >= cfg.record_length_s * 0.9:
        raise ValueError(
            f"Maximum first-break time ({np.max(first_breaks_s):.4f} s) exceeds 90% of "
            f"record_length_s ({cfg.record_length_s:.4f} s). Increase record_length_s."
        )

    wavelet = make_wavelet(
        wavelet_type=cfg.wavelet_type,
        dominant_freq_hz=cfg.dominant_freq_hz,
        dt_s=dt_s,
    ) * float(cfg.polarity)
    attenuation = _compute_attenuation_factors(
        offsets_m=offsets_m,
        apply_attenuation=cfg.apply_far_offset_attenuation,
        geometric_spreading_exp=cfg.geometric_spreading_exp,
        anelastic_alpha_per_m=cfg.anelastic_alpha_per_m,
    )

    clean_traces = np.zeros((cfg.n_traces, n_samples), dtype=np.float64)
    signal_rms_per_trace = np.zeros(cfg.n_traces, dtype=np.float64)

    for i in range(cfg.n_traces):
        tr = _embed_wavelet_subsample(
            n_samples=n_samples,
            arrival_s=float(first_breaks_s[i]),
            dt_s=dt_s,
            wavelet=wavelet,
            amplitude=float(attenuation[i]),
        )
        clean_traces[i] = tr

        start_idx = int(np.floor(first_breaks_s[i] / dt_s))
        end_idx = min(start_idx + wavelet.size, n_samples)
        window = tr[start_idx:end_idx]
        signal_rms_per_trace[i] = float(np.sqrt(np.mean(window * window)))

    # Resolve target SNR (dB)
    if isinstance(cfg.snr_db, tuple):
        target_snr_db = float(rng.uniform(cfg.snr_db[0], cfg.snr_db[1]))
    else:
        target_snr_db = float(cfg.snr_db)

    # Calibrate stationary ambient noise level from median signal RMS so far-offset
    # attenuation naturally lowers effective SNR at distant receivers.
    ref_signal_rms = float(np.median(signal_rms_per_trace))
    ambient_noise_std = ref_signal_rms / (10.0 ** (target_snr_db / 20.0))

    # Band-limited colored + white seismic ambient noise
    raw_noise = rng.normal(loc=0.0, scale=1.0, size=(cfg.n_traces, n_samples))
    nyquist = 0.5 * cfg.sampling_rate_hz
    low_cut = min(5.0 / nyquist, 0.05)
    high_cut = min(250.0 / nyquist, 0.90)
    if high_cut > low_cut:
        sos = signal.butter(3, [low_cut, high_cut], btype="bandpass", output="sos")
        colored_noise = np.asarray(signal.sosfiltfilt(sos, raw_noise, axis=1), dtype=np.float64)
        # Blend 70% band-limited microtremor noise + 30% broadband sensor noise
        ambient_noise = 0.7 * colored_noise + 0.3 * raw_noise
    else:
        ambient_noise = raw_noise

    noise_stds = np.std(ambient_noise, axis=1, keepdims=True)
    noise_stds = np.where(noise_stds > 0.0, noise_stds, 1.0)
    ambient_noise = (ambient_noise / noise_stds) * ambient_noise_std

    degraded_traces = clean_traces + ambient_noise

    # Optional exponentially decaying post-arrival seismic coda (leaves onset sample untouched)
    time_axis = np.arange(n_samples, dtype=np.float64) * dt_s
    coda_traces = np.zeros_like(clean_traces)
    if cfg.add_coda and cfg.coda_amp_ratio > 0.0:
        coda_onset_delay = 0.5 / max(cfg.dominant_freq_hz, 5.0)
        lo_hz = max(4.0, 0.35 * cfg.dominant_freq_hz)
        hi_hz = min(0.45 * cfg.sampling_rate_hz, 1.8 * cfg.dominant_freq_hz)
        sos_coda = (
            signal.butter(
                3,
                [lo_hz, hi_hz],
                btype="bandpass",
                fs=cfg.sampling_rate_hz,
                output="sos",
            )
            if hi_hz > lo_hz + 1.0
            else None
        )
        for i in range(cfg.n_traces):
            fb_peak = float(np.max(np.abs(clean_traces[i])))
            if fb_peak <= 0.0:
                continue
            t_start = float(first_breaks_s[i]) + coda_onset_delay
            active = time_axis >= t_start
            if not np.any(active):
                continue
            dt_coda = np.maximum(time_axis - t_start, 0.0)
            ramp = np.clip(dt_coda / 0.004, 0.0, 1.0)
            coda_env = np.where(active, ramp * np.exp(-dt_coda / cfg.coda_decay_s), 0.0)
            raw_coda = rng.normal(0.0, 1.0, size=n_samples)
            if sos_coda is not None:
                raw_coda = signal.sosfilt(sos_coda, raw_coda)
            raw_peak = float(np.max(np.abs(raw_coda)))
            if raw_peak > 0.0:
                raw_coda = raw_coda / raw_peak
            coda_traces[i] = raw_coda * coda_env * (cfg.coda_amp_ratio * fb_peak)
            degraded_traces[i] += coda_traces[i]

    # Optional dispersive lower-frequency Rayleigh surface wave (ground roll)
    # arriving strictly after the first break with much higher amplitude on far offsets.
    if cfg.add_ground_roll and cfg.ground_roll_amp_ratio > 0.0:
        for i in range(cfg.n_traces):
            t_gr = max(
                float(first_breaks_s[i]) + 0.018,
                cfg.trigger_delay_s + float(offsets_m[i]) / max(cfg.ground_roll_velocity_m_s, 50.0),
            )
            if t_gr >= cfg.record_length_s * 0.92:
                continue
            # Dispersive packet widens with offset
            sigma_gr = 0.025 + 0.0008 * float(offsets_m[i])
            tau = time_axis - (t_gr + 1.5 * sigma_gr)
            env = np.exp(-0.5 * (tau / sigma_gr) ** 2)
            # Strictly zero prior to t_gr so first-break causality is preserved
            causal_mask = time_axis >= t_gr
            ramp_mask = (time_axis >= t_gr) & (time_axis < t_gr + 0.010)
            taper = np.where(causal_mask, 1.0, 0.0)
            taper = np.where(ramp_mask, (time_axis - t_gr) / 0.010, taper)
            phase_gr = float(rng.uniform(0.0, 2.0 * np.pi))
            # Mild frequency chirp simulating normal surface-wave dispersion
            chirp = np.clip(tau / (2.0 * sigma_gr), -0.5, 0.5)
            inst_freq = cfg.ground_roll_freq_hz * (1.0 + 0.25 * chirp)
            gr_wave = env * taper * np.sin(2.0 * np.pi * inst_freq * (time_axis - t_gr) + phase_gr)
            gr_peak = float(np.max(np.abs(gr_wave)))
            fb_peak = float(np.max(np.abs(clean_traces[i])))
            if gr_peak > 0.0 and fb_peak > 0.0:
                gr_gain = cfg.ground_roll_amp_ratio * float(rng.uniform(0.7, 1.3))
                degraded_traces[i] += (gr_wave / gr_peak) * (gr_gain * fb_peak)

    # Add 50 Hz mains power-line interference (fundamental + weak 3rd harmonic),
    # scaled relative to the median spread signal level so far-offset SNR stays realistic.
    if cfg.add_mains_hum and cfg.mains_hum_ratio > 0.0:
        med_peak = float(np.median(np.max(np.abs(clean_traces), axis=1)))
        ref_peak = med_peak if med_peak > 0.0 else 1.0
        hum_amp_base = cfg.mains_hum_ratio * ref_peak
        for i in range(cfg.n_traces):
            phase_1 = float(rng.uniform(0.0, 2.0 * np.pi))
            phase_3 = float(rng.uniform(0.0, 2.0 * np.pi))
            channel_gain = float(rng.uniform(0.8, 1.2))
            hum = channel_gain * hum_amp_base * (
                np.sin(2.0 * np.pi * cfg.mains_freq_hz * time_axis + phase_1)
                + 0.2 * np.sin(2.0 * np.pi * 3.0 * cfg.mains_freq_hz * time_axis + phase_3)
            )
            degraded_traces[i] += hum

    dead_indices, corrupted_indices = _select_faulty_channels(
        n_traces=cfg.n_traces,
        rng=rng,
        dead_prob=cfg.dead_trace_probability,
        corrupted_prob=cfg.corrupted_trace_probability,
        explicit_dead=cfg.dead_trace_indices,
        explicit_corrupted=cfg.corrupted_trace_indices,
    )

    # Apply corrupted channels (high-amplitude random spikes + loud noise burst)
    ref_scale = max(float(np.max(np.abs(clean_traces))), 1.0)
    for idx in corrupted_indices:
        corrupted = rng.normal(loc=0.0, scale=2.5 * ref_scale, size=n_samples)
        n_spikes = max(3, n_samples // 80)
        spike_positions = rng.integers(0, n_samples, size=n_spikes)
        spike_values = rng.choice([-1.0, 1.0], size=n_spikes) * rng.uniform(
            5.0 * ref_scale, 10.0 * ref_scale, size=n_spikes
        )
        corrupted[spike_positions] += spike_values
        degraded_traces[idx] = corrupted

    # Apply dead channels (exact flat zeros)
    for idx in dead_indices:
        degraded_traces[idx] = 0.0

    # Compute realized SNR per trace (excluding dead/corrupted channels -> NaN)
    dead_set = set(dead_indices)
    corrupted_set = set(corrupted_indices)
    realized_snr_db = np.full(cfg.n_traces, np.nan, dtype=np.float64)
    for i in range(cfg.n_traces):
        if i in dead_set or i in corrupted_set:
            continue
        noise_component = degraded_traces[i] - clean_traces[i] - coda_traces[i]
        noise_rms = float(np.sqrt(np.mean(noise_component * noise_component)))
        if noise_rms > 0.0 and signal_rms_per_trace[i] > 0.0:
            realized_snr_db[i] = 20.0 * float(np.log10(signal_rms_per_trace[i] / noise_rms))
        else:
            realized_snr_db[i] = float("inf")

    trace_metadata = tuple(
        TraceMetadata(
            channel_index=i,
            channel_number=i + 1,
            offset_m=float(offsets_m[i]),
            receiver_x_m=float(offsets_m[i]),
            source_x_m=0.0,
            delay_s=0.0,
            is_dead=i in dead_set,
        )
        for i in range(cfg.n_traces)
    )

    warnings_list: list[str] = []
    if dead_indices:
        warnings_list.append(f"Synthetic dead trace(s) injected at indices: {list(dead_indices)}.")
    if corrupted_indices:
        warnings_list.append(
            f"Synthetic corrupted trace(s) injected at indices: {list(corrupted_indices)}."
        )

    gather = SeismicGather(
        traces=degraded_traces,
        sampling_rate_hz=cfg.sampling_rate_hz,
        offsets_m=offsets_m,
        file_format="SYNTHETIC",
        source_path=None,
        trace_metadata=trace_metadata,
        warnings=tuple(warnings_list),
    )

    first_break_samples = np.rint(first_breaks_s * cfg.sampling_rate_hz).astype(np.int64)

    return SyntheticGather(
        gather=gather,
        clean_traces=clean_traces,
        first_breaks_s=first_breaks_s,
        first_break_samples=first_break_samples,
        refractor_layers=refractor_layers,
        target_snr_db=target_snr_db,
        realized_snr_db=realized_snr_db,
        dead_trace_indices=dead_indices,
        corrupted_trace_indices=corrupted_indices,
        wavelet_type=cfg.wavelet_type,
        config=cfg,
    )


def generate_synthetic_dataset(
    n_gathers: int,
    *,
    snr_range_db: tuple[float, float] = (2.0, 25.0),
    wavelet_types: tuple[WaveletType, ...] = ("ricker", "minimum_phase"),
    base_seed: int = 42,
) -> list[SyntheticGather]:
    """Generate a reproducible suite of synthetic gathers spanning the SNR range and wavelets."""
    if n_gathers < 1:
        raise ValueError("n_gathers must be >= 1.")

    rng = np.random.default_rng(base_seed)
    snr_targets = np.linspace(snr_range_db[0], snr_range_db[1], num=n_gathers)
    dataset: list[SyntheticGather] = []

    for idx in range(n_gathers):
        wavelet = wavelet_types[idx % len(wavelet_types)]
        v1 = float(rng.uniform(300.0, 600.0))
        v2 = float(rng.uniform(max(v1 + 400.0, 900.0), 1600.0))
        v3 = float(rng.uniform(max(v2 + 600.0, 2000.0), 3400.0))
        h1 = float(rng.uniform(2.5, 6.0))
        h2 = float(rng.uniform(6.0, 14.0))
        dom_freq = float(rng.uniform(45.0, 85.0))
        hum_ratio = float(rng.uniform(0.05, 0.25))

        cfg = SyntheticConfig(
            layer_model=LayerModel(velocities_m_s=(v1, v2, v3), thicknesses_m=(h1, h2)),
            wavelet_type=wavelet,
            dominant_freq_hz=dom_freq,
            snr_db=float(snr_targets[idx]),
            add_mains_hum=True,
            mains_hum_ratio=hum_ratio,
            apply_far_offset_attenuation=True,
            seed=int(base_seed + idx + 1),
        )
        dataset.append(generate_synthetic_gather(cfg))

    return dataset
