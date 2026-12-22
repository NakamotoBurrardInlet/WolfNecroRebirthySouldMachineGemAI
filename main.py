from __future__ import annotations

from collections import deque
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from scipy.fft import irfft, rfft, rfftfreq
import scipy.signal as sp_signal

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDial,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStatusBar,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

# SciPy >= 1.15 introduces freqz_sos; keep clean fallback for older builds
FREQZ_SOS = getattr(sp_signal, "freqz_sos", sp_signal.sosfreqz)
HAS_SHORT_TIME_FFT = hasattr(sp_signal, "ShortTimeFFT")

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None


# ---------------------------------------------------------------------------
# Constants & Single-Source-of-Truth Registries
# ---------------------------------------------------------------------------

DEFAULT_FS_HZ = 512.0
DEFAULT_NFFT = 1024
DT_SECONDS = 0.08  # 12.5 FPS refresh
SPECTROGRAM_FRAMES = 120  # 9.6 s rolling waterfall history
TREND_HISTORY_LEN = 120  # 9.6 s rolling telemetry trend
BODE_POINTS = 512

SAMPLE_RATE_OPTIONS = ("256", "512", "1024", "2048")
NFFT_OPTIONS = ("512", "1024", "2048", "4096")

WINDOW_SPECS: dict[str, str | tuple[str, float]] = {
    "Hann": "hann",
    "Hamming": "hamming",
    "Blackman-Harris": "blackmanharris",
    "Kaiser (β=8.6)": ("kaiser", 8.6),
    "Flat-Top": "flattop",
    "Tukey (α=0.25)": ("tukey", 0.25),
    "Rectangular": "boxcar",
}

FILTER_FAMILIES: dict[str, str] = {
    "Butterworth (IIR)": "butter",
    "Chebyshev I (IIR)": "cheby1",
    "Chebyshev II (IIR)": "cheby2",
    "Elliptic / Cauer (IIR)": "ellip",
    "Bessel / Thomson (IIR)": "bessel",
    "Linear-Phase FIR (Windowed)": "firwin",
}

WAVEFORM_MODES = (
    "Multi-Tone Harmonic",
    "Continuous Chirp",
    "AM Modulated",
    "FM Modulated",
    "Dual-Tone IMD",
    "Band-Limited Square",
    "Transient Burst (Ringing Test)",
    "BPSK Shaped Symbols",
)

NOISE_COLORS = ("White Gaussian", "1/f Pink", "1/f² Brown")

TOPOLOGIES = ("lowpass", "highpass", "bandpass", "bandstop")

AI_DIAGNOSIS_PRESETS: dict[str, str] = {
    "Full DSP Engineering Report": (
        "Cover: (1) window leakage/ENBW and filter group-delay/ringing tradeoffs, "
        "(2) SINAD/ENOB/noise-reduction/RMSE interpretation, "
        "(3) coherence/stability remarks, and (4) two concrete parameter adjustments to test."
    ),
    "Filter Stability & Ringing Audit": (
        "Focus specifically on pole-zero geometry, stability margin, group delay distortion "
        "vs linear-phase FIR / zero-phase filtering, step overshoot, and pre- or post-ringing."
    ),
    "Spectral Leakage & Resolution Guide": (
        "Focus on FFT bin resolution Δf, window coherent gain, ENBW, processing gain, "
        "scalloping loss tradeoffs, and how Welch PSD differs from the single-shot RFFT."
    ),
    "Custom Question (Use Prompt Box)": (
        "Answer the user's custom engineering question accurately using the live telemetry below."
    ),
}

AI_MODEL_DEFAULTS = (
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-4-carbon",
    "gemini-3.8-flash",
)

AI_API_MODES = (
    "Auto (Interactions → generate_content)",
    "Interactions API",
    "generate_content (Legacy)",
)

# Single registry driving BOTH UI creation and telemetry label updates
METRIC_SPECS: tuple[tuple[str, str], ...] = (
    ("rms", "Filtered RMS"),
    ("peak", "Filtered Peak"),
    ("crest_db", "Crest Factor"),
    ("dom_freq_hz", "Dom Freq (Interp)"),
    ("snr_in_db", "Input SNR"),
    ("sinad_db", "Output SINAD"),
    ("enob_bits", "ENOB"),
    ("noise_reduction_db", "Noise Reduction"),
    ("thd_pct", "THD (Harm 2-4)"),
    ("rmse_vs_clean", "RMSE vs Clean"),
    ("centroid_hz", "Spectral Centroid"),
    ("bandwidth_hz", "Spectral Spread"),
    ("rolloff85_hz", "Roll-Off (85%)"),
    ("flatness", "Wiener Flatness"),
    ("entropy_norm", "Norm Entropy"),
    ("skewness", "Residual Skew"),
    ("kurtosis_excess", "Excess Kurtosis"),
    ("enbw_bins", "ENBW / Coherent Gain"),
    ("proc_gain_db", "FFT Proc Gain"),
    ("step_overshoot_pct", "Step Overshoot"),
    ("stability_margin", "Stability Margin"),
    ("max_pole_radius", "Max |Pole|"),
)


# ---------------------------------------------------------------------------
# Typed Domain Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignalConfig:
    mode: str
    freq_hz: float
    amplitude: float
    dc_offset: float
    noise_std: float
    noise_color: str
    impulse_spikes: bool
    window_name: str


@dataclass(frozen=True)
class FilterConfig:
    family_label: str
    ftype: str
    topology: str
    order: int
    fir_taps: int
    cutoff_low_hz: float
    cutoff_high_hz: float
    ripple_db: float
    stopband_db: float
    zero_phase: bool
    window_name: str


@dataclass(frozen=True)
class FilterDesign:
    config: FilterConfig
    is_fir: bool
    sos: np.ndarray | None
    b_fir: np.ndarray | None
    w_hz: np.ndarray
    mag_db: np.ndarray
    phase_deg: np.ndarray
    group_delay_ms: np.ndarray
    zeros: np.ndarray
    poles: np.ndarray
    impulse_ms: np.ndarray
    impulse_resp: np.ndarray
    step_resp: np.ndarray
    step_overshoot_pct: float
    max_pole_radius: float
    stability_margin: float
    is_stable: bool
    passband_ripple_est_db: float


@dataclass(frozen=True)
class TelemetryMetrics:
    rms: float
    peak: float
    crest_db: float
    dom_freq_hz: float
    snr_in_db: float
    sinad_db: float
    enob_bits: float
    noise_reduction_db: float
    thd_pct: float
    rmse_vs_clean: float
    centroid_hz: float
    bandwidth_hz: float
    rolloff85_hz: float
    flatness: float
    entropy_norm: float
    skewness: float
    kurtosis_excess: float
    enbw_bins: float
    coherent_gain: float
    proc_gain_db: float
    step_overshoot_pct: float
    stability_margin: float
    max_pole_radius: float
    is_stable: bool
    aliasing_active: bool

    def to_display_map(self, sig_mode: str) -> dict[str, str]:
        snr_str = (
            "inf dB" if not np.isfinite(self.snr_in_db) else f"{self.snr_in_db:.1f} dB"
        )
        nr_str = (
            "inf dB"
            if not np.isfinite(self.noise_reduction_db)
            else f"{self.noise_reduction_db:+.2f} dB"
        )
        thd_str = (
            f"{self.thd_pct:.2f}%"
            if sig_mode in ("Multi-Tone Harmonic", "Band-Limited Square")
            else "—"
        )
        stab_tag = "OK" if self.is_stable else "UNSTABLE"
        return {
            "rms": f"{self.rms:.3f}",
            "peak": f"{self.peak:.3f}",
            "crest_db": f"{self.crest_db:.2f} dB",
            "dom_freq_hz": f"{self.dom_freq_hz:.2f} Hz",
            "snr_in_db": snr_str,
            "sinad_db": f"{self.sinad_db:.2f} dB",
            "enob_bits": f"{self.enob_bits:.2f} bits",
            "noise_reduction_db": nr_str,
            "thd_pct": thd_str,
            "rmse_vs_clean": f"{self.rmse_vs_clean:.4f}",
            "centroid_hz": f"{self.centroid_hz:.1f} Hz",
            "bandwidth_hz": f"{self.bandwidth_hz:.1f} Hz",
            "rolloff85_hz": f"{self.rolloff85_hz:.1f} Hz",
            "flatness": f"{self.flatness:.3f}",
            "entropy_norm": f"{self.entropy_norm:.3f}",
            "skewness": f"{self.skewness:+.3f}",
            "kurtosis_excess": f"{self.kurtosis_excess:+.3f}",
            "enbw_bins": f"{self.enbw_bins:.2f} / {self.coherent_gain:.2f}",
            "proc_gain_db": f"{self.proc_gain_db:.2f} dB",
            "step_overshoot_pct": f"{self.step_overshoot_pct:.1f}%",
            "stability_margin": f"{self.stability_margin:.4f}",
            "max_pole_radius": f"{self.max_pole_radius:.4f} ({stab_tag})",
        }


@dataclass(frozen=True)
class FrameResult:
    timestamp_utc: str
    fs_hz: float
    n_samples: int
    sig_cfg: SignalConfig
    flt_cfg: FilterConfig
    metrics: TelemetryMetrics
    t_axis: np.ndarray
    freqs: np.ndarray
    f_psd: np.ndarray
    raw: np.ndarray
    clean: np.ndarray
    filtered: np.ndarray
    residual: np.ndarray
    analytic: np.ndarray
    envelope: np.ndarray
    inst_freq_hz: np.ndarray
    spec_raw_db: np.ndarray
    spec_flt_db: np.ndarray
    spec_diff_db: np.ndarray
    psd_raw_db: np.ndarray
    psd_flt_db: np.ndarray
    coherence: np.ndarray
    h_est_mag_db: np.ndarray
    h_est_phase_deg: np.ndarray
    quef_ms: np.ndarray
    cepstrum: np.ndarray
    stft_db: np.ndarray
    stft_extent: tuple[float, float, float, float]
    autocorr_lags_ms: np.ndarray
    autocorr: np.ndarray
    design: FilterDesign
    compute_ms: float


# ---------------------------------------------------------------------------
# Headless DSP, Filter Theory & System Identification Engine
# ---------------------------------------------------------------------------


def _moment_stats(arr: np.ndarray) -> tuple[float, float, float, float]:
    """Return (mean, std, skewness, excess_kurtosis) with constant-array safety."""
    mu = float(np.mean(arr))
    sigma = float(np.std(arr))
    if sigma <= 1e-12:
        return mu, 0.0, 0.0, 0.0
    z = (arr - mu) / sigma
    skew = float(np.mean(z**3))
    kurt_excess = float(np.mean(z**4) - 3.0)
    return mu, sigma, skew, kurt_excess


def _normal_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    s = max(sigma, 1e-9)
    return (1.0 / (s * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x - mu) / s) ** 2)


def _estimate_step_overshoot_pct(step_resp: np.ndarray) -> float:
    if step_resp.size < 4:
        return 0.0
    tail_ref = float(np.mean(step_resp[-max(8, step_resp.size // 8) :]))
    peak_val = float(np.max(step_resp))
    if abs(tail_ref) > 0.1:
        return max(0.0, ((peak_val - tail_ref) / abs(tail_ref)) * 100.0)
    return max(0.0, (peak_val - 1.0) * 100.0)


class DSPEngine:
    """Stateless-config signal synthesis, IIR/FIR design, and spectral analyzer."""

    def __init__(self, fs: float, n_samples: int) -> None:
        self.rng = np.random.default_rng()
        self._win_cache: dict[str, tuple[np.ndarray, float, float, float, float]] = {}
        self._sft_cache: dict[str, object] = {}
        self.reconfigure(fs, n_samples)

    def reconfigure(self, fs: float, n_samples: int) -> None:
        self.fs = float(fs)
        self.n_samples = int(n_samples)
        self.nyquist = 0.5 * self.fs
        self.t_axis = np.linspace(
            0.0, self.n_samples / self.fs, self.n_samples, endpoint=False
        )
        self.freqs = rfftfreq(self.n_samples, d=1.0 / self.fs)
        self.df = float(self.freqs[1] - self.freqs[0])
        self.pink_weights = 1.0 / np.sqrt(np.maximum(self.freqs, self.df))
        self.brown_weights = 1.0 / np.maximum(self.freqs, self.df)
        self.nperseg = min(256, max(64, self.n_samples // 4))
        self._win_cache.clear()
        self._sft_cache.clear()

    def get_window_props(
        self, window_name: str
    ) -> tuple[np.ndarray, float, float, float, float]:
        """Return (window, amp_scale, coherent_gain, enbw_bins, proc_gain_db)."""
        if window_name not in self._win_cache:
            spec = WINDOW_SPECS[window_name]
            win = sp_signal.get_window(spec, self.n_samples, fftbins=True)
            win_sum = float(np.sum(win))
            win_sq_sum = float(np.sum(win**2))
            coherent_gain = win_sum / float(self.n_samples)
            amp_scale = 2.0 / max(win_sum, 1e-12)
            enbw_bins = float(self.n_samples) * win_sq_sum / max(win_sum**2, 1e-12)
            proc_gain_db = float(10.0 * np.log10(max(self.n_samples / enbw_bins, 1e-12)))
            self._win_cache[window_name] = (
                win,
                amp_scale,
                coherent_gain,
                enbw_bins,
                proc_gain_db,
            )
        return self._win_cache[window_name]

    def _compute_stft_frame(
        self, x: np.ndarray, window_name: str
    ) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        win_spec = WINDOW_SPECS[window_name]
        stft_nperseg = min(128, max(32, self.n_samples // 8))
        stft_noverlap = int(0.75 * stft_nperseg)
        if HAS_SHORT_TIME_FFT:
            if window_name not in self._sft_cache:
                self._sft_cache[window_name] = sp_signal.ShortTimeFFT.from_window(
                    win_spec,
                    fs=self.fs,
                    nperseg=stft_nperseg,
                    noverlap=stft_noverlap,
                    mfft=stft_nperseg * 2,
                    scale_to="magnitude",
                )
            sft = self._sft_cache[window_name]
            mag = np.abs(sft.stft(x))
            ext = sft.extent(x.size)
            extent = (float(ext[0]), float(ext[1]), float(ext[2]), float(ext[3]))
        else:
            f_s, t_s, zxx = sp_signal.stft(
                x,
                fs=self.fs,
                window=win_spec,
                nperseg=stft_nperseg,
                noverlap=stft_noverlap,
                nfft=stft_nperseg * 2,
            )
            mag = np.abs(zxx)
            extent = (float(t_s[0]), float(t_s[-1]), float(f_s[0]), float(f_s[-1]))
        mag_db = 20.0 * np.log10(np.maximum(mag, 1e-6))
        return mag_db, extent

    def design_filter(self, cfg: FilterConfig) -> FilterDesign:
        min_gap = max(1.0, 2.0 * self.df)
        is_band = cfg.topology in ("bandpass", "bandstop")

        if is_band:
            f1 = float(np.clip(cfg.cutoff_low_hz, 0.5, self.nyquist - min_gap - 1.0))
            f2 = float(np.clip(cfg.cutoff_high_hz, f1 + min_gap, self.nyquist - 0.5))
            wn: float | list[float] = [f1, f2]
            eff_cfg = FilterConfig(
                **{**asdict(cfg), "cutoff_low_hz": f1, "cutoff_high_hz": f2}
            )
        else:
            f1 = float(np.clip(cfg.cutoff_low_hz, 0.5, self.nyquist - 1.0))
            wn = f1
            eff_cfg = FilterConfig(**{**asdict(cfg), "cutoff_low_hz": f1})

        is_fir = cfg.ftype == "firwin"
        n_ir = min(256, self.n_samples)
        impulse_ms = (np.arange(n_ir, dtype=np.float64) / self.fs) * 1000.0

        if is_fir:
            numtaps = int(cfg.fir_taps)
            if numtaps % 2 == 0:
                numtaps += 1
            numtaps = max(15, min(151, numtaps))
            eff_cfg = FilterConfig(**{**asdict(eff_cfg), "fir_taps": numtaps})

            pass_zero_map = {
                "lowpass": True,
                "highpass": False,
                "bandpass": False,
                "bandstop": True,
            }
            win_spec = WINDOW_SPECS.get(cfg.window_name, "hann")
            b_fir = sp_signal.firwin(
                numtaps=numtaps,
                cutoff=wn,
                window=win_spec,
                pass_zero=pass_zero_map[cfg.topology],
                fs=self.fs,
            )
            sos = None
            w_hz, h = sp_signal.freqz(b_fir, worN=BODE_POINTS, fs=self.fs)

            # All poles of a causal FIR filter sit at z = 0 (always BIBO stable)
            poles = np.zeros(min(numtaps - 1, 16), dtype=np.complex128)
            if numtaps <= 65:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    zeros = np.roots(b_fir)
            else:
                zeros = np.array([], dtype=np.complex128)
            max_pole_radius = 0.0
            is_stable = True
            stability_margin = 1.0

            if cfg.zero_phase:
                mag_db = 20.0 * np.log10(np.maximum(np.abs(h) ** 2, 1e-12))
                phase_deg = np.zeros_like(w_hz)
                group_delay_ms = np.zeros_like(w_hz)
            else:
                mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
                phase_deg = np.rad2deg(np.unwrap(np.angle(h)))
                const_delay_ms = ((numtaps - 1) / (2.0 * self.fs)) * 1000.0
                group_delay_ms = np.full_like(w_hz, const_delay_ms)

            delta = np.zeros(n_ir, dtype=np.float64)
            step_in = np.ones(n_ir, dtype=np.float64)
            if cfg.zero_phase:
                delta[n_ir // 2] = 1.0
                step_in[: n_ir // 4] = 0.0
                try:
                    impulse_resp = sp_signal.filtfilt(b_fir, [1.0], delta)
                    step_resp = sp_signal.filtfilt(b_fir, [1.0], step_in)
                except ValueError:
                    impulse_resp = sp_signal.lfilter(b_fir, [1.0], delta)
                    step_resp = sp_signal.lfilter(b_fir, [1.0], step_in)
            else:
                delta[0] = 1.0
                impulse_resp = sp_signal.lfilter(b_fir, [1.0], delta)
                step_resp = sp_signal.lfilter(b_fir, [1.0], step_in)
        else:
            b_fir = None
            rp = cfg.ripple_db if cfg.ftype in ("cheby1", "ellip") else None
            rs = cfg.stopband_db if cfg.ftype in ("cheby2", "ellip") else None
            sos = sp_signal.iirfilter(
                N=cfg.order,
                Wn=wn,
                rp=rp,
                rs=rs,
                btype=cfg.topology,
                analog=False,
                ftype=cfg.ftype,
                output="sos",
                fs=self.fs,
            )
            if not np.all(np.isfinite(sos)):
                raise ValueError("IIR filter synthesis produced non-finite coefficients.")

            w_hz, h = FREQZ_SOS(sos, worN=BODE_POINTS, fs=self.fs)
            zeros, poles, _ = sp_signal.sos2zpk(sos)
            max_pole_radius = float(np.max(np.abs(poles))) if poles.size else 0.0
            stability_margin = float(1.0 - max_pole_radius)
            is_stable = bool(np.isfinite(max_pole_radius) and max_pole_radius < 1.0)

            if cfg.zero_phase:
                mag_db = 20.0 * np.log10(np.maximum(np.abs(h) ** 2, 1e-12))
                phase_deg = np.zeros_like(w_hz)
                group_delay_ms = np.zeros_like(w_hz)
            else:
                mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
                phase_deg = np.rad2deg(np.unwrap(np.angle(h)))
                gd_samples = np.zeros_like(w_hz, dtype=np.float64)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for section in sos:
                        _, gd_k = sp_signal.group_delay(
                            (section[:3], section[3:]), w=w_hz, fs=self.fs
                        )
                        gd_samples += np.nan_to_num(gd_k, nan=0.0, posinf=0.0, neginf=0.0)
                group_delay_ms = (gd_samples / self.fs) * 1000.0

            delta = np.zeros(n_ir, dtype=np.float64)
            step_in = np.ones(n_ir, dtype=np.float64)
            if cfg.zero_phase and is_stable:
                delta[n_ir // 2] = 1.0
                step_in[: n_ir // 4] = 0.0
                try:
                    impulse_resp = sp_signal.sosfiltfilt(sos, delta)
                    step_resp = sp_signal.sosfiltfilt(sos, step_in)
                except ValueError:
                    impulse_resp = sp_signal.sosfilt(sos, delta)
                    step_resp = sp_signal.sosfilt(sos, step_in)
            else:
                delta[0] = 1.0
                impulse_resp = sp_signal.sosfilt(sos, delta)
                step_resp = sp_signal.sosfilt(sos, step_in)

        impulse_resp = np.nan_to_num(impulse_resp, nan=0.0, posinf=0.0, neginf=0.0)
        step_resp = np.nan_to_num(step_resp, nan=0.0, posinf=0.0, neginf=0.0)
        overshoot_pct = _estimate_step_overshoot_pct(step_resp)

        # Rough passband peak-to-peak ripple estimate
        if cfg.topology == "lowpass":
            mask = w_hz <= 0.8 * eff_cfg.cutoff_low_hz
        elif cfg.topology == "highpass":
            mask = w_hz >= min(0.98 * self.nyquist, 1.2 * eff_cfg.cutoff_low_hz)
        elif cfg.topology == "bandpass":
            mid = 0.5 * (eff_cfg.cutoff_low_hz + eff_cfg.cutoff_high_hz)
            hw = 0.35 * (eff_cfg.cutoff_high_hz - eff_cfg.cutoff_low_hz)
            mask = (w_hz >= mid - hw) & (w_hz <= mid + hw)
        else:
            mask = w_hz <= 0.7 * eff_cfg.cutoff_low_hz
        pb_vals = mag_db[mask]
        pb_ripple = float(np.ptp(pb_vals)) if pb_vals.size > 1 else 0.0

        return FilterDesign(
            config=eff_cfg,
            is_fir=is_fir,
            sos=sos,
            b_fir=b_fir,
            w_hz=w_hz,
            mag_db=mag_db,
            phase_deg=phase_deg,
            group_delay_ms=group_delay_ms,
            zeros=zeros,
            poles=poles,
            impulse_ms=impulse_ms,
            impulse_resp=impulse_resp,
            step_resp=step_resp,
            step_overshoot_pct=overshoot_pct,
            max_pole_radius=max_pole_radius,
            stability_margin=stability_margin,
            is_stable=is_stable,
            passband_ripple_est_db=pb_ripple,
        )

    def apply_filter(self, design: FilterDesign, x: np.ndarray) -> np.ndarray:
        if design.is_fir and design.b_fir is not None:
            if design.config.zero_phase:
                try:
                    y = sp_signal.filtfilt(design.b_fir, [1.0], x)
                except ValueError:
                    y = sp_signal.lfilter(design.b_fir, [1.0], x)
            else:
                y = sp_signal.lfilter(design.b_fir, [1.0], x)
        elif design.sos is not None:
            if design.config.zero_phase and design.is_stable:
                try:
                    y = sp_signal.sosfiltfilt(design.sos, x)
                except ValueError:
                    y = sp_signal.sosfilt(design.sos, x)
            else:
                y = sp_signal.sosfilt(design.sos, x)
        else:
            y = x.copy()
        return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    def synthesize(
        self, cfg: SignalConfig, sim_time: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        t = sim_time + self.t_axis
        f0 = cfg.freq_hz
        amp = cfg.amplitude
        aliasing = False

        if cfg.mode == "Multi-Tone Harmonic":
            clean = (
                amp * np.sin(2.0 * np.pi * f0 * t)
                + 0.40 * amp * np.sin(2.0 * np.pi * (2.0 * f0) * t)
                + 0.25 * amp * np.sin(2.0 * np.pi * (3.0 * f0) * t)
            )
            aliasing = (3.0 * f0) >= self.nyquist
        elif cfg.mode == "Continuous Chirp":
            f_mod = 0.25
            sweep_bw = min(0.65 * f0, 0.4 * self.nyquist)
            phase = 2.0 * np.pi * (
                f0 * t
                - (sweep_bw / (2.0 * np.pi * f_mod)) * np.cos(2.0 * np.pi * f_mod * t)
            )
            clean = amp * np.sin(phase)
            aliasing = (f0 + sweep_bw) >= self.nyquist
        elif cfg.mode == "AM Modulated":
            f_mod = max(2.0, 0.15 * f0)
            env = 1.0 + 0.65 * np.sin(2.0 * np.pi * f_mod * t)
            clean = (amp / 1.65) * env * np.sin(2.0 * np.pi * f0 * t)
            aliasing = (f0 + f_mod) >= self.nyquist
        elif cfg.mode == "FM Modulated":
            f_mod = 4.0
            beta = 2.5
            clean = amp * np.sin(
                2.0 * np.pi * f0 * t + beta * np.sin(2.0 * np.pi * f_mod * t)
            )
            aliasing = (f0 + (beta + 1.0) * f_mod) >= self.nyquist
        elif cfg.mode == "Dual-Tone IMD":
            f2 = f0 + 11.0
            base = 0.65 * amp * (
                np.sin(2.0 * np.pi * f0 * t) + np.sin(2.0 * np.pi * f2 * t)
            )
            clean = base - 0.12 * (base**3)
            aliasing = (3.0 * f2) >= self.nyquist
        elif cfg.mode == "Band-Limited Square":
            clean = np.zeros_like(t)
            max_h = 11
            for k in range(1, max_h + 1, 2):
                if k * f0 < self.nyquist:
                    clean += (4.0 / (np.pi * k)) * amp * np.sin(2.0 * np.pi * k * f0 * t)
                else:
                    aliasing = True
        elif cfg.mode == "Transient Burst (Ringing Test)":
            period = 0.5
            local_t = np.mod(t, period)
            env = np.exp(-((local_t - 0.08) / 0.018) ** 2)
            # Periodic square gate edge + damped tone burst
            gate = ((local_t >= 0.25) & (local_t < 0.36)).astype(np.float64) * 0.7 * amp
            clean = amp * env * np.sin(2.0 * np.pi * f0 * t) + gate
            aliasing = True
        else:  # BPSK Shaped Symbols
            sym_rate = max(2.0, min(16.0, f0 * 0.25))
            sym_idx = np.floor(t * sym_rate).astype(np.int64)
            # Deterministic pseudo-random ±1 bit stream
            bits = np.where(((sym_idx * 2654435761) & 1) == 0, 1.0, -1.0)
            # Smooth bit transitions slightly with local cosine taper
            clean = amp * bits * np.sin(2.0 * np.pi * f0 * t)
            aliasing = (f0 + 2.0 * sym_rate) >= self.nyquist

        clean = clean + cfg.dc_offset

        if cfg.noise_std <= 1e-12:
            noise = np.zeros_like(clean)
        elif cfg.noise_color == "1/f Pink":
            white = self.rng.normal(0.0, 1.0, size=clean.size)
            shaped = irfft(rfft(white) * self.pink_weights, n=clean.size)
            shaped -= float(np.mean(shaped))
            noise = (shaped / max(float(np.std(shaped)), 1e-12)) * cfg.noise_std
        elif cfg.noise_color == "1/f² Brown":
            white = self.rng.normal(0.0, 1.0, size=clean.size)
            shaped = irfft(rfft(white) * self.brown_weights, n=clean.size)
            shaped -= float(np.mean(shaped))
            noise = (shaped / max(float(np.std(shaped)), 1e-12)) * cfg.noise_std
        else:
            noise = self.rng.normal(0.0, cfg.noise_std, size=clean.size)

        if cfg.impulse_spikes:
            n_spikes = max(1, clean.size // 220)
            idx = self.rng.integers(0, clean.size, size=n_spikes)
            signs = self.rng.choice([-1.0, 1.0], size=n_spikes)
            spike_amp = max(0.8, 1.5 * amp)
            noise = noise.copy()
            noise[idx] += signs * spike_amp

        return clean, noise, clean + noise, aliasing

    def _parabolic_peak_hz(self, mag_spectrum: np.ndarray) -> float:
        if mag_spectrum.size < 4:
            return 0.0
        k = int(np.argmax(mag_spectrum[1:-1])) + 1
        alpha = float(np.log(max(mag_spectrum[k - 1], 1e-15)))
        beta = float(np.log(max(mag_spectrum[k], 1e-15)))
        gamma = float(np.log(max(mag_spectrum[k + 1], 1e-15)))
        denom = alpha - 2.0 * beta + gamma
        delta = 0.5 * (alpha - gamma) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        return float(max(0.0, self.freqs[k] + delta * self.df))

    def process_frame(
        self, sig_cfg: SignalConfig, design: FilterDesign, sim_time: float
    ) -> FrameResult:
        t0 = time.perf_counter()
        win, amp_scale, cg, enbw_bins, proc_gain_db = self.get_window_props(
            sig_cfg.window_name
        )
        win_spec = WINDOW_SPECS[sig_cfg.window_name]

        clean, noise, raw, aliasing = self.synthesize(sig_cfg, sim_time)
        filtered = self.apply_filter(design, raw)
        residual = clean - filtered

        # Analytic signal via Hilbert transform
        analytic = sp_signal.hilbert(filtered)
        envelope = np.abs(analytic)
        inst_phase = np.unwrap(np.angle(analytic))
        inst_freq_hz = np.clip(
            np.gradient(inst_phase) * self.fs / (2.0 * np.pi), 0.0, self.nyquist
        )

        # Single-sided amplitude spectra
        spec_raw = np.abs(rfft(raw * win)) * amp_scale
        spec_flt = np.abs(rfft(filtered * win)) * amp_scale
        spec_raw[0] *= 0.5
        spec_flt[0] *= 0.5
        if self.n_samples % 2 == 0:
            spec_raw[-1] *= 0.5
            spec_flt[-1] *= 0.5

        spec_raw_db = 20.0 * np.log10(np.maximum(spec_raw, 1e-6))
        spec_flt_db = 20.0 * np.log10(np.maximum(spec_flt, 1e-6))
        spec_diff_db = spec_flt_db - spec_raw_db

        # Welch PSD, Cross-Spectral Density & Magnitude-Squared Coherence
        f_psd, psd_raw = sp_signal.welch(
            raw, fs=self.fs, window=win_spec, nperseg=self.nperseg, scaling="density"
        )
        _, psd_flt = sp_signal.welch(
            filtered,
            fs=self.fs,
            window=win_spec,
            nperseg=self.nperseg,
            scaling="density",
        )
        _, pxy = sp_signal.csd(
            raw,
            filtered,
            fs=self.fs,
            window=win_spec,
            nperseg=self.nperseg,
            scaling="density",
        )
        _, coh = sp_signal.coherence(
            raw,
            filtered,
            fs=self.fs,
            window=win_spec,
            nperseg=self.nperseg,
        )
        coh = np.clip(np.nan_to_num(coh, nan=0.0), 0.0, 1.0)
        h_est = pxy / np.maximum(psd_raw, 1e-18)
        h_est_mag_db = 20.0 * np.log10(np.maximum(np.abs(h_est), 1e-6))
        h_est_phase_deg = np.rad2deg(np.unwrap(np.angle(h_est)))

        psd_raw_db = 10.0 * np.log10(np.maximum(psd_raw, 1e-12))
        psd_flt_db = 10.0 * np.log10(np.maximum(psd_flt, 1e-12))

        # Real Cepstrum (log-magnitude IFFT) for harmonic spacing / pitch quefrency
        log_mag = np.log(np.maximum(np.abs(rfft(filtered * win)), 1e-9))
        ceps = np.abs(irfft(log_mag, n=self.n_samples))
        half_n = self.n_samples // 2
        quef_ms = (np.arange(half_n, dtype=np.float64) / self.fs) * 1000.0
        cepstrum = ceps[:half_n]

        # STFT spectrogram snapshot (uses ShortTimeFFT on modern SciPy)
        stft_db, stft_extent = self._compute_stft_frame(filtered, sig_cfg.window_name)

        # Normalized positive-lag autocorrelation
        y_zm = filtered - float(np.mean(filtered))
        ac_full = sp_signal.correlate(y_zm, y_zm, mode="full", method="fft")
        mid = ac_full.size // 2
        max_lag = min(256, self.n_samples // 2)
        lags_ms = (np.arange(max_lag, dtype=np.float64) / self.fs) * 1000.0
        denom = float(ac_full[mid]) if ac_full[mid] > 1e-18 else 1.0
        autocorr = ac_full[mid : mid + max_lag] / denom

        # IEEE-aligned telemetry
        rms = float(np.sqrt(np.mean(filtered**2)))
        peak = float(np.max(np.abs(filtered)))
        crest_db = float(20.0 * np.log10(max(peak, 1e-12) / max(rms, 1e-12)))
        rmse_vs_clean = float(np.sqrt(np.mean(residual**2)))
        dom_freq_hz = self._parabolic_peak_hz(spec_flt)

        sig_power = float(np.mean((clean - np.mean(clean)) ** 2))
        noise_power = float(np.mean(noise**2))
        res_power = float(np.mean(residual**2))

        snr_in_db = (
            float(10.0 * np.log10(max(sig_power, 1e-15) / noise_power))
            if noise_power > 1e-15
            else float("inf")
        )
        noise_reduction_db = (
            float(10.0 * np.log10(noise_power / max(res_power, 1e-15)))
            if noise_power > 1e-15
            else float("inf")
        )

        mag_ac = spec_flt[1:]
        f_ac = self.freqs[1:]
        pow_ac = np.maximum(mag_ac**2, 1e-24)
        pow_total = float(np.sum(pow_ac))

        k_fund = int(np.argmax(mag_ac)) + 1
        lo = max(1, k_fund - 3)
        hi = min(spec_flt.size, k_fund + 4)
        p_fund = float(np.sum(np.maximum(spec_flt[lo:hi] ** 2, 0.0)))
        p_nd = max(pow_total - p_fund, 1e-18)
        sinad_db = float(10.0 * np.log10(max(p_fund, 1e-18) / p_nd))
        enob_bits = float((sinad_db - 1.76) / 6.02)

        thd_pct = 0.0
        if (
            sig_cfg.mode in ("Multi-Tone Harmonic", "Band-Limited Square")
            and dom_freq_hz >= 1.0
            and p_fund > 1e-15
        ):
            harm_power = 0.0
            for h_idx in (2, 3, 4):
                f_h = dom_freq_hz * h_idx
                if f_h < (self.nyquist - 2.0 * self.df):
                    k_h = int(round(f_h / self.df))
                    h_lo = max(hi, k_h - 2)
                    h_hi = min(spec_flt.size, k_h + 3)
                    if h_lo < h_hi:
                        harm_power += float(np.sum(spec_flt[h_lo:h_hi] ** 2))
            thd_pct = float(100.0 * np.sqrt(harm_power / max(p_fund, 1e-18)))

        mag_sum = max(float(np.sum(mag_ac)), 1e-18)
        centroid_hz = float(np.sum(f_ac * mag_ac) / mag_sum)
        bandwidth_hz = float(
            np.sqrt(np.sum(((f_ac - centroid_hz) ** 2) * mag_ac) / mag_sum)
        )

        cum_pow = np.cumsum(pow_ac)
        r_idx = int(np.searchsorted(cum_pow, 0.85 * pow_total))
        rolloff85_hz = float(f_ac[min(r_idx, f_ac.size - 1)])

        arith_mean = max(float(np.mean(pow_ac)), 1e-24)
        geom_mean = float(np.exp(np.mean(np.log(pow_ac))))
        flatness = float(np.clip(geom_mean / arith_mean, 0.0, 1.0))

        p_norm = pow_ac / max(pow_total, 1e-24)
        entropy_norm = float(
            -np.sum(p_norm * np.log(np.maximum(p_norm, 1e-24)))
            / max(np.log(float(p_norm.size)), 1e-12)
        )

        _, _, skewness, kurtosis_excess = _moment_stats(residual)

        metrics = TelemetryMetrics(
            rms=rms,
            peak=peak,
            crest_db=crest_db,
            dom_freq_hz=dom_freq_hz,
            snr_in_db=snr_in_db,
            sinad_db=sinad_db,
            enob_bits=enob_bits,
            noise_reduction_db=noise_reduction_db,
            thd_pct=thd_pct,
            rmse_vs_clean=rmse_vs_clean,
            centroid_hz=centroid_hz,
            bandwidth_hz=bandwidth_hz,
            rolloff85_hz=rolloff85_hz,
            flatness=flatness,
            entropy_norm=entropy_norm,
            skewness=skewness,
            kurtosis_excess=kurtosis_excess,
            enbw_bins=enbw_bins,
            coherent_gain=cg,
            proc_gain_db=proc_gain_db,
            step_overshoot_pct=design.step_overshoot_pct,
            stability_margin=design.stability_margin,
            max_pole_radius=design.max_pole_radius,
            is_stable=design.is_stable,
            aliasing_active=aliasing,
        )

        compute_ms = (time.perf_counter() - t0) * 1000.0
        return FrameResult(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            fs_hz=self.fs,
            n_samples=self.n_samples,
            sig_cfg=sig_cfg,
            flt_cfg=design.config,
            metrics=metrics,
            t_axis=self.t_axis.copy(),
            freqs=self.freqs.copy(),
            f_psd=f_psd,
            raw=raw,
            clean=clean,
            filtered=filtered,
            residual=residual,
            analytic=analytic,
            envelope=envelope,
            inst_freq_hz=inst_freq_hz,
            spec_raw_db=spec_raw_db,
            spec_flt_db=spec_flt_db,
            spec_diff_db=spec_diff_db,
            psd_raw_db=psd_raw_db,
            psd_flt_db=psd_flt_db,
            coherence=coh,
            h_est_mag_db=h_est_mag_db,
            h_est_phase_deg=h_est_phase_deg,
            quef_ms=quef_ms,
            cepstrum=cepstrum,
            stft_db=stft_db,
            stft_extent=stft_extent,
            autocorr_lags_ms=lags_ms,
            autocorr=autocorr,
            design=design,
            compute_ms=compute_ms,
        )


def build_analysis_prompt(
    frame: FrameResult, focus_label: str, custom_question: str
) -> str:
    m = frame.metrics
    sig = frame.sig_cfg
    flt = frame.flt_cfg
    snr_text = f"{m.snr_in_db:.1f} dB" if np.isfinite(m.snr_in_db) else "inf (noiseless)"
    nr_text = (
        f"{m.noise_reduction_db:+.2f} dB"
        if np.isfinite(m.noise_reduction_db)
        else "inf"
    )
    cut_text = (
        f"{flt.cutoff_low_hz:.1f} Hz"
        if flt.topology in ("lowpass", "highpass")
        else f"[{flt.cutoff_low_hz:.1f}, {flt.cutoff_high_hz:.1f}] Hz"
    )
    flt_desc = (
        f"{flt.fir_taps}-tap windowed FIR ({flt.window_name})"
        if frame.design.is_fir
        else f"{flt.order}th-order {flt.family_label}"
    )
    phase_mode = "zero-phase (filtfilt)" if flt.zero_phase else "causal"
    focus_instruction = AI_DIAGNOSIS_PRESETS.get(
        focus_label, AI_DIAGNOSIS_PRESETS["Full DSP Engineering Report"]
    )
    mean_coh = float(np.mean(frame.coherence))
    custom_block = (
        f"\nUser's custom question: {custom_question.strip()}\n"
        if custom_question.strip()
        else ""
    )

    return (
        f"Provide a crisp, quantitative DSP diagnosis under 300 words.\n"
        f"Focus: {focus_instruction}{custom_block}\n"
        f"Live Workbench Snapshot:\n"
        f"- Acquisition: fs={frame.fs_hz:.0f} Hz, N={frame.n_samples}, "
        f"Δf={frame.fs_hz / frame.n_samples:.3f} Hz, aliasing={m.aliasing_active}\n"
        f"- Signal: {sig.mode}, f0={sig.freq_hz:.1f} Hz, A={sig.amplitude:.2f}, "
        f"DC={sig.dc_offset:+.2f}, noise={sig.noise_std:.2f} ({sig.noise_color}), "
        f"impulses={sig.impulse_spikes}\n"
        f"- Window: {sig.window_name} (CG={m.coherent_gain:.3f}, ENBW={m.enbw_bins:.2f} bins, "
        f"ProcGain={m.proc_gain_db:.2f} dB)\n"
        f"- Filter: {flt_desc}, {flt.topology}, cutoff={cut_text}, {phase_mode}, "
        f"max|pole|={m.max_pole_radius:.4f}, stability_margin={m.stability_margin:.4f}, "
        f"step_overshoot={m.step_overshoot_pct:.1f}%, "
        f"pb_ripple_est={frame.design.passband_ripple_est_db:.2f} dB\n"
        f"- Time/Residual: RMS={m.rms:.3f}, Peak={m.peak:.3f}, Crest={m.crest_db:.2f} dB, "
        f"RMSE={m.rmse_vs_clean:.4f}, NoiseRed={nr_text}, Skew={m.skewness:+.3f}, "
        f"ExcessKurt={m.kurtosis_excess:+.3f}\n"
        f"- Spectral: dom={m.dom_freq_hz:.2f} Hz, centroid={m.centroid_hz:.1f} Hz, "
        f"spread={m.bandwidth_hz:.1f} Hz, rolloff85={m.rolloff85_hz:.1f} Hz, "
        f"flatness={m.flatness:.3f}, entropy={m.entropy_norm:.3f}, mean_coh={mean_coh:.3f}\n"
        f"- Distortion: InputSNR={snr_text}, SINAD={m.sinad_db:.2f} dB, "
        f"ENOB={m.enob_bits:.2f} bits, THD={m.thd_pct:.2f}%"
    )


# ---------------------------------------------------------------------------
# Asynchronous Gemini API Worker (Interactions API + Legacy Fallback)
# ---------------------------------------------------------------------------


class GeminiWorker(QThread):
    finished_result = pyqtSignal(str, str)  # (response_text, meta_summary)
    failed_text = pyqtSignal(str)

    def __init__(
        self,
        api_key: str,
        model_id: str,
        prompt: str,
        api_mode: str,
        system_instruction: str,
    ) -> None:
        super().__init__()
        self.api_key = api_key
        self.model_id = model_id
        self.prompt = prompt
        self.api_mode = api_mode
        self.system_instruction = system_instruction

    def run(self) -> None:
        if genai is None:
            self.failed_text.emit(
                "The google-genai package is not installed.\n"
                "Install it with: pip install --upgrade google-genai"
            )
            return

        client = None
        t0 = time.perf_counter()
        try:
            client = genai.Client(api_key=self.api_key)
            has_interactions = hasattr(client, "interactions") and hasattr(
                client.interactions, "create"
            )

            use_interactions = (
                self.api_mode == "Interactions API"
                or (self.api_mode.startswith("Auto") and has_interactions)
            )

            if use_interactions:
                if not has_interactions:
                    raise RuntimeError(
                        "Installed google-genai SDK does not expose client.interactions. "
                        "Upgrade google-genai or select 'generate_content (Legacy)'."
                    )
                interaction = client.interactions.create(
                    model=self.model_id,
                    system_instruction=self.system_instruction,
                    input=self.prompt,
                )
                text = (getattr(interaction, "output_text", None) or "").strip()
                method_used = "interactions.create"
            else:
                config = None
                if genai_types is not None and self.system_instruction:
                    config = genai_types.GenerateContentConfig(
                        system_instruction=self.system_instruction
                    )
                response = client.models.generate_content(
                    model=self.model_id,
                    contents=self.prompt,
                    config=config,
                )
                text = (getattr(response, "text", None) or "").strip()
                method_used = "models.generate_content"

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            final_text = text or "API returned an empty text response."
            word_count = len(final_text.split())
            meta = f"{self.model_id} | {method_used} | {elapsed_ms:.0f} ms | {word_count} words"
            self.finished_result.emit(final_text, meta)
        except Exception as exc:
            self.failed_text.emit(f"API request failed: {exc}")
        finally:
            if client is not None and hasattr(client, "close"):
                try:
                    client.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Matplotlib Visualization Canvases (6 Tabs)
# ---------------------------------------------------------------------------


def _style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor("#141923")
    ax.set_title(title, color="#f1f5f9", fontsize=9.2, fontweight="bold")
    ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=7.8)
    ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=7.8)
    ax.tick_params(colors="#cbd5e1", labelsize=7.3)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, color="#242b3a", linestyle="--", linewidth=0.55)


def _style_legend(ax, ncol: int = 2, loc: str = "upper right") -> None:
    ax.legend(
        loc=loc,
        fontsize=7.0,
        facecolor="#121722",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        ncol=ncol,
    )


class SpectrumTabCanvas(FigureCanvasQTAgg):
    """Tab 1: Time waveform (+ Hilbert envelope), RFFT (+ peak-hold/EMA), Welch PSD."""

    def __init__(self, t_axis: np.ndarray, freqs: np.ndarray, fs: float) -> None:
        self.figure = Figure(figsize=(8.8, 6.6), facecolor="#0c1017", layout="constrained")
        super().__init__(self.figure)

        self.ax_time = self.figure.add_subplot(3, 1, 1)
        self.ax_fft = self.figure.add_subplot(3, 1, 2)
        self.ax_psd = self.figure.add_subplot(3, 1, 3)

        zeros_t = np.zeros_like(t_axis)
        floor_f = np.full_like(freqs, -100.0)

        _style_axes(
            self.ax_time,
            "Time-Domain Signal & Hilbert Analytic Envelope",
            "Window Time (s)",
            "Amplitude",
        )
        (self.line_raw,) = self.ax_time.plot(
            t_axis, zeros_t, color="#475569", lw=0.9, alpha=0.85, label="Raw"
        )
        (self.line_flt,) = self.ax_time.plot(
            t_axis, zeros_t, color="#22d3ee", lw=1.5, label="Filtered"
        )
        (self.line_env_pos,) = self.ax_time.plot(
            t_axis, zeros_t, color="#fbbf24", lw=1.0, ls="--", label="+|z(t)|"
        )
        (self.line_env_neg,) = self.ax_time.plot(
            t_axis, zeros_t, color="#fbbf24", lw=1.0, ls="--", label="-|z(t)|"
        )
        _style_legend(self.ax_time, ncol=4)

        _style_axes(
            self.ax_fft,
            "Windowed Single-Sided Amplitude Spectrum (dB)",
            "Frequency (Hz)",
            "Magnitude (dB)",
        )
        (self.line_fft_raw,) = self.ax_fft.plot(
            freqs, floor_f, color="#475569", lw=0.85, label="Raw FFT"
        )
        (self.line_fft_flt,) = self.ax_fft.plot(
            freqs, floor_f, color="#a3e635", lw=1.35, label="Filtered FFT"
        )
        (self.line_fft_ema,) = self.ax_fft.plot(
            freqs, floor_f, color="#38bdf8", lw=1.1, ls="-.", label="EMA Avg"
        )
        (self.line_fft_hold,) = self.ax_fft.plot(
            freqs, floor_f, color="#f472b6", lw=0.95, ls=":", alpha=0.9, label="Peak Hold"
        )
        self.cut_lo_fft = self.ax_fft.axvline(42.0, color="#f472b6", ls="--", lw=1.1)
        self.cut_hi_fft = self.ax_fft.axvline(110.0, color="#f472b6", ls=":", lw=1.1)
        self.cut_hi_fft.set_visible(False)
        self.ax_fft.set_ylim(-95.0, 12.0)
        _style_legend(self.ax_fft, ncol=4)

        _style_axes(
            self.ax_psd,
            "Welch Power Spectral Density Estimate (dB/Hz)",
            "Frequency (Hz)",
            "PSD (dB/Hz)",
        )
        (self.line_psd_raw,) = self.ax_psd.plot(
            freqs, floor_f, color="#475569", lw=0.9, label="Raw PSD"
        )
        (self.line_psd_flt,) = self.ax_psd.plot(
            freqs, floor_f, color="#38bdf8", lw=1.5, label="Filtered PSD"
        )
        self.ax_psd.set_ylim(-105.0, 8.0)
        _style_legend(self.ax_psd, ncol=2)

        self.reset_dimensions(t_axis, fs)

    def reset_dimensions(self, t_axis: np.ndarray, fs: float) -> None:
        self.ax_time.set_xlim(float(t_axis[0]), float(t_axis[-1]))
        self.ax_time.set_ylim(-3.5, 3.5)
        self.ax_fft.set_xlim(0.0, 0.5 * fs)
        self.ax_psd.set_xlim(0.0, 0.5 * fs)


class TimeFreqTabCanvas(FigureCanvasQTAgg):
    """Tab 2: Waterfall or ShortTimeFFT spectrogram, phase-space, instantaneous freq."""

    def __init__(self, t_axis: np.ndarray, fs: float, n_bins: int, n_frames: int) -> None:
        self.figure = Figure(figsize=(8.8, 6.6), facecolor="#0c1017", layout="constrained")
        super().__init__(self.figure)

        gs = self.figure.add_gridspec(2, 2, height_ratios=[1.35, 1.0])
        self.ax_spec = self.figure.add_subplot(gs[0, :])
        self.ax_phase = self.figure.add_subplot(gs[1, 0])
        self.ax_inst = self.figure.add_subplot(gs[1, 1])

        self.n_frames = n_frames
        self.spec_buffer = np.full((n_bins, n_frames), -90.0, dtype=np.float64)

        _style_axes(
            self.ax_spec,
            "Time-Frequency Spectrogram (dB)",
            "Time (s)",
            "Frequency (Hz)",
        )
        self.spec_img = self.ax_spec.imshow(
            self.spec_buffer,
            origin="lower",
            aspect="auto",
            extent=[-n_frames * DT_SECONDS, 0.0, 0.0, 0.5 * fs],
            cmap="inferno",
            vmin=-85.0,
            vmax=6.0,
            interpolation="nearest",
        )
        cbar = self.figure.colorbar(self.spec_img, ax=self.ax_spec, pad=0.015)
        cbar.set_label("dB", color="#cbd5e1", fontsize=8)
        cbar.ax.tick_params(colors="#cbd5e1", labelsize=7)

        _style_axes(
            self.ax_phase,
            "Analytic Phase-Space: Re[z(t)] vs Im[z(t)]",
            "In-Phase x(t)",
            "Quadrature H{x(t)}",
        )
        (self.line_phase,) = self.ax_phase.plot([], [], color="#22d3ee", lw=1.0, alpha=0.9)
        self.ax_phase.set_xlim(-2.8, 2.8)
        self.ax_phase.set_ylim(-2.8, 2.8)
        self.ax_phase.set_aspect("equal", adjustable="box")

        _style_axes(
            self.ax_inst,
            "Instantaneous Frequency (Hilbert Phase Derivative)",
            "Window Time (s)",
            "Frequency (Hz)",
        )
        (self.line_inst,) = self.ax_inst.plot(
            t_axis, np.zeros_like(t_axis), color="#a3e635", lw=1.2
        )
        self.reset_dimensions(t_axis, fs, n_bins)

    def reset_dimensions(self, t_axis: np.ndarray, fs: float, n_bins: int) -> None:
        self.spec_buffer = np.full((n_bins, self.n_frames), -90.0, dtype=np.float64)
        self.spec_img.set_data(self.spec_buffer)
        self.spec_img.set_extent([-self.n_frames * DT_SECONDS, 0.0, 0.0, 0.5 * fs])
        self.ax_spec.set_ylim(0.0, 0.5 * fs)
        self.ax_inst.set_xlim(float(t_axis[0]), float(t_axis[-1]))
        self.ax_inst.set_ylim(0.0, 0.5 * fs)


class FilterTheoryTabCanvas(FigureCanvasQTAgg):
    """Tab 3: Bode magnitude, unwrapped phase, group delay, Z-plane pole-zero plot."""

    def __init__(self, fs: float) -> None:
        self.figure = Figure(figsize=(8.8, 6.6), facecolor="#0c1017", layout="constrained")
        super().__init__(self.figure)

        gs = self.figure.add_gridspec(2, 2)
        self.ax_mag = self.figure.add_subplot(gs[0, 0])
        self.ax_phase = self.figure.add_subplot(gs[0, 1])
        self.ax_gd = self.figure.add_subplot(gs[1, 0])
        self.ax_z = self.figure.add_subplot(gs[1, 1])

        _style_axes(self.ax_mag, "Bode Magnitude Response", "Frequency (Hz)", "Gain (dB)")
        (self.line_mag,) = self.ax_mag.plot([], [], color="#a3e635", lw=1.6, label="|H(f)|")
        self.ax_mag.axhline(-3.0, color="#64748b", ls=":", lw=0.9, label="-3 dB")
        self.cut_lo_mag = self.ax_mag.axvline(42.0, color="#f472b6", ls="--", lw=1.0)
        self.cut_hi_mag = self.ax_mag.axvline(110.0, color="#f472b6", ls=":", lw=1.0)
        self.cut_hi_mag.set_visible(False)
        self.ax_mag.set_ylim(-95.0, 6.0)
        _style_legend(self.ax_mag, ncol=2)

        _style_axes(self.ax_phase, "Unwrapped Phase Response", "Frequency (Hz)", "Phase (deg)")
        (self.line_bode_phase,) = self.ax_phase.plot([], [], color="#22d3ee", lw=1.5)

        _style_axes(
            self.ax_gd,
            "Group Delay D(ω) = -dφ/dω",
            "Frequency (Hz)",
            "Delay (ms)",
        )
        (self.line_gd,) = self.ax_gd.plot([], [], color="#fbbf24", lw=1.5)
        self.cut_lo_gd = self.ax_gd.axvline(42.0, color="#f472b6", ls="--", lw=1.0)
        self.cut_hi_gd = self.ax_gd.axvline(110.0, color="#f472b6", ls=":", lw=1.0)
        self.cut_hi_gd.set_visible(False)

        _style_axes(self.ax_z, "Z-Plane Pole-Zero Constellation", "Real(z)", "Imag(z)")
        theta = np.linspace(0.0, 2.0 * np.pi, 360)
        self.ax_z.plot(
            np.cos(theta), np.sin(theta), color="#64748b", ls="--", lw=1.0, label="Unit Circle"
        )
        (self.zeros_line,) = self.ax_z.plot(
            [], [], ls="none", marker="o", ms=6.5, mfc="none", mec="#22d3ee", mew=1.4, label="Zeros"
        )
        (self.poles_line,) = self.ax_z.plot(
            [], [], ls="none", marker="x", ms=6.5, color="#f472b6", mew=1.6, label="Poles"
        )
        self.ax_z.set_aspect("equal", adjustable="box")
        self.ax_z.set_xlim(-1.45, 1.45)
        self.ax_z.set_ylim(-1.45, 1.45)
        _style_legend(self.ax_z, ncol=3)

        self.reset_dimensions(fs)

    def reset_dimensions(self, fs: float) -> None:
        nyq = 0.5 * fs
        self.ax_mag.set_xlim(0.0, nyq)
        self.ax_phase.set_xlim(0.0, nyq)
        self.ax_gd.set_xlim(0.0, nyq)


class DiagnosticsTabCanvas(FigureCanvasQTAgg):
    """Tab 4: Impulse response, step response, autocorrelation, and error residual."""

    def __init__(self) -> None:
        self.figure = Figure(figsize=(8.8, 6.6), facecolor="#0c1017", layout="constrained")
        super().__init__(self.figure)

        gs = self.figure.add_gridspec(2, 2)
        self.ax_imp = self.figure.add_subplot(gs[0, 0])
        self.ax_step = self.figure.add_subplot(gs[0, 1])
        self.ax_ac = self.figure.add_subplot(gs[1, 0])
        self.ax_err = self.figure.add_subplot(gs[1, 1])

        _style_axes(self.ax_imp, "Impulse Response h[n]", "Time (ms)", "Amplitude")
        (self.line_imp,) = self.ax_imp.plot([], [], color="#22d3ee", lw=1.4)
        self.ax_imp.axhline(0.0, color="#475569", lw=0.8)

        _style_axes(self.ax_step, "Step Response s[n]", "Time (ms)", "Amplitude")
        (self.line_step,) = self.ax_step.plot([], [], color="#a3e635", lw=1.4)
        self.ax_step.axhline(1.0, color="#64748b", ls=":", lw=0.9)

        _style_axes(self.ax_ac, "Normalized Autocorrelation Ryy[τ]", "Lag τ (ms)", "Ryy")
        (self.line_ac,) = self.ax_ac.plot([], [], color="#fbbf24", lw=1.3)
        self.ax_ac.set_ylim(-1.05, 1.05)
        self.ax_ac.axhline(0.0, color="#475569", lw=0.8)

        _style_axes(
            self.ax_err, "Error Residual: clean(t) - filtered(t)", "Window Time (s)", "Error"
        )
        (self.line_err,) = self.ax_err.plot([], [], color="#f472b6", lw=1.1)
        self.ax_err.axhline(0.0, color="#475569", lw=0.8)


class CrossSpectralTabCanvas(FigureCanvasQTAgg):
    """Tab 5: Coherence, Empirical vs Theoretical Transfer Function, Phase, Cepstrum."""

    def __init__(self, fs: float) -> None:
        self.figure = Figure(figsize=(8.8, 6.6), facecolor="#0c1017", layout="constrained")
        super().__init__(self.figure)

        gs = self.figure.add_gridspec(2, 2)
        self.ax_coh = self.figure.add_subplot(gs[0, 0])
        self.ax_tf = self.figure.add_subplot(gs[0, 1])
        self.ax_cphase = self.figure.add_subplot(gs[1, 0])
        self.ax_ceps = self.figure.add_subplot(gs[1, 1])

        _style_axes(
            self.ax_coh,
            "Magnitude-Squared Coherence γ²xy(f)",
            "Frequency (Hz)",
            "Coherence",
        )
        (self.line_coh,) = self.ax_coh.plot([], [], color="#22d3ee", lw=1.5)
        self.ax_coh.set_ylim(-0.05, 1.05)

        _style_axes(
            self.ax_tf,
            "Empirical |Pxy/Pxx| vs Theoretical |H(f)|",
            "Frequency (Hz)",
            "Gain (dB)",
        )
        (self.line_tf_emp,) = self.ax_tf.plot(
            [], [], color="#fbbf24", lw=1.3, alpha=0.9, label="Empirical H_est"
        )
        (self.line_tf_th,) = self.ax_tf.plot(
            [], [], color="#a3e635", lw=1.3, ls="--", label="Theoretical |H(f)|"
        )
        self.ax_tf.set_ylim(-85.0, 10.0)
        _style_legend(self.ax_tf, ncol=2)

        _style_axes(
            self.ax_cphase,
            "Cross-Spectral Phase arg[Pxy(f)]",
            "Frequency (Hz)",
            "Phase (deg)",
        )
        (self.line_cphase,) = self.ax_cphase.plot([], [], color="#38bdf8", lw=1.3)

        _style_axes(
            self.ax_ceps,
            "Real Cepstrum |IFFT(log|X(f)|)|",
            "Quefrency (ms)",
            "Amplitude",
        )
        (self.line_ceps,) = self.ax_ceps.plot([], [], color="#f472b6", lw=1.2)
        self.reset_dimensions(fs)

    def reset_dimensions(self, fs: float) -> None:
        nyq = 0.5 * fs
        for ax in (self.ax_coh, self.ax_tf, self.ax_cphase):
            ax.set_xlim(0.0, nyq)


class StatsTabCanvas(FigureCanvasQTAgg):
    """Tab 6: Amplitude PDF, Residual PDF, Spectral Gain Curve, Rolling Telemetry."""

    def __init__(self, fs: float) -> None:
        self.figure = Figure(figsize=(8.8, 6.6), facecolor="#0c1017", layout="constrained")
        super().__init__(self.figure)

        gs = self.figure.add_gridspec(2, 2)
        self.ax_hist = self.figure.add_subplot(gs[0, 0])
        self.ax_rhist = self.figure.add_subplot(gs[0, 1])
        self.ax_gain = self.figure.add_subplot(gs[1, 0])
        self.ax_trend = self.figure.add_subplot(gs[1, 1])

        _style_axes(self.ax_hist, "Filtered Amplitude Distribution", "Value", "Density")
        _style_axes(self.ax_rhist, "Residual Distribution vs Gaussian", "Error", "Density")

        _style_axes(
            self.ax_gain,
            "Measured Spectral Delta: Filtered − Raw (dB)",
            "Frequency (Hz)",
            "Δ Magnitude (dB)",
        )
        (self.line_gain,) = self.ax_gain.plot([], [], color="#22d3ee", lw=1.2)
        self.ax_gain.axhline(0.0, color="#64748b", ls=":", lw=0.9)
        self.ax_gain.set_ylim(-65.0, 20.0)

        _style_axes(
            self.ax_trend,
            "Rolling Telemetry History (Last ~9.6 s)",
            "Frame Index",
            "dB / RMSE×10",
        )
        (self.line_tr_snr,) = self.ax_trend.plot([], [], color="#fbbf24", lw=1.2, label="In SNR (dB)")
        (self.line_tr_sinad,) = self.ax_trend.plot([], [], color="#a3e635", lw=1.2, label="SINAD (dB)")
        (self.line_tr_rmse,) = self.ax_trend.plot([], [], color="#f472b6", lw=1.2, label="RMSE×10")
        _style_legend(self.ax_trend, ncol=3, loc="upper left")
        self.reset_dimensions(fs)

    def reset_dimensions(self, fs: float) -> None:
        self.ax_gain.set_xlim(0.0, 0.5 * fs)

    def update_histograms(self, filtered: np.ndarray, residual: np.ndarray) -> None:
        self.ax_hist.cla()
        _style_axes(self.ax_hist, "Filtered Amplitude Distribution", "Value", "Density")
        mu_y, sd_y, _, _ = _moment_stats(filtered)
        self.ax_hist.hist(
            filtered, bins=32, density=True, color="#22d3ee", alpha=0.55, edgecolor="#0c1017"
        )
        if sd_y > 1e-6:
            xs = np.linspace(mu_y - 3.5 * sd_y, mu_y + 3.5 * sd_y, 120)
            self.ax_hist.plot(xs, _normal_pdf(xs, mu_y, sd_y), color="#fbbf24", lw=1.4, label="Normal fit")
            _style_legend(self.ax_hist, ncol=1)

        self.ax_rhist.cla()
        mu_r, sd_r, skew_r, kurt_r = _moment_stats(residual)
        _style_axes(
            self.ax_rhist,
            f"Residual PDF (skew={skew_r:+.2f}, kurt={kurt_r:+.2f})",
            "Error",
            "Density",
        )
        self.ax_rhist.hist(
            residual, bins=32, density=True, color="#f472b6", alpha=0.55, edgecolor="#0c1017"
        )
        if sd_r > 1e-6:
            xr = np.linspace(mu_r - 3.5 * sd_r, mu_r + 3.5 * sd_r, 120)
            self.ax_rhist.plot(xr, _normal_pdf(xr, mu_r, sd_r), color="#a3e635", lw=1.4, label="Gaussian")
            _style_legend(self.ax_rhist, ncol=1)


# ---------------------------------------------------------------------------
# Main PyQt6 Workbench Window
# ---------------------------------------------------------------------------


class SignalWorkbenchWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("DSP, Linear Systems & System ID Workbench Pro")
        self.resize(1460, 900)

        self._ui_ready = False
        self._filter_dirty = True
        self._sim_time = 0.0
        self._design: FilterDesign | None = None
        self._last_frame: FrameResult | None = None
        self._worker: GeminiWorker | None = None

        self.engine = DSPEngine(DEFAULT_FS_HZ, DEFAULT_NFFT)
        self._peak_hold_db = np.full(self.engine.freqs.size, -120.0, dtype=np.float64)
        self._ema_spec_db: np.ndarray | None = None

        self._hist_snr: deque[float] = deque(maxlen=TREND_HISTORY_LEN)
        self._hist_sinad: deque[float] = deque(maxlen=TREND_HISTORY_LEN)
        self._hist_rmse10: deque[float] = deque(maxlen=TREND_HISTORY_LEN)

        self._apply_theme()
        self._build_ui()
        self._ui_ready = True

        self._on_controls_changed()
        self._mark_filter_dirty()
        self._update_filter_cache()

        self.timer = QTimer(self)
        self.timer.setInterval(int(DT_SECONDS * 1000))
        self.timer.timeout.connect(self._update_frame)
        self._update_frame()
        self.timer.start()

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0b0e14;
                color: #e2e8f0;
                font-family: sans-serif;
                font-size: 11px;
            }
            QGroupBox {
                border: 1px solid #263042;
                border-radius: 6px;
                margin-top: 9px;
                padding-top: 8px;
                font-weight: bold;
                color: #93c5fd;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
            QTabWidget::pane {
                border: 1px solid #263042;
                background-color: #0c1017;
            }
            QTabBar::tab {
                background-color: #141925;
                color: #94a3b8;
                padding: 7px 11px;
                border: 1px solid #263042;
                border-bottom: none;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: #1e293b;
                color: #22d3ee;
                font-weight: bold;
            }
            QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #131823;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 4px;
                color: #f1f5f9;
            }
            QPushButton {
                background-color: #1a2436;
                border: 1px solid #22d3ee;
                border-radius: 4px;
                padding: 5px 10px;
                color: #e0f2fe;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #0e3a52;
            }
            QPushButton:disabled {
                border-color: #475569;
                color: #64748b;
            }
            QStatusBar {
                background-color: #111622;
                color: #94a3b8;
            }
            """
        )

    def _build_dial(
        self, title: str, min_v: int, max_v: int, init_v: int
    ) -> tuple[QWidget, QDial, QLabel]:
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(2, 2, 2, 2)
        lbl = QLabel(title)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dial = QDial()
        dial.setRange(min_v, max_v)
        dial.setValue(init_v)
        dial.setNotchesVisible(True)
        dial.setFixedSize(62, 62)
        dial.valueChanged.connect(self._on_controls_changed)
        val = QLabel("--")
        val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        val.setFont(QFont("monospace", 8))
        layout.addWidget(lbl)
        layout.addWidget(dial, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(val)
        return box, dial, val

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # --- Left panel: 6-tab visualization suite + toolbar ---
        left_col = QVBoxLayout()
        self.tabs = QTabWidget()
        self.tab_spec = SpectrumTabCanvas(
            self.engine.t_axis, self.engine.freqs, self.engine.fs
        )
        self.tab_tf = TimeFreqTabCanvas(
            self.engine.t_axis, self.engine.fs, self.engine.freqs.size, SPECTROGRAM_FRAMES
        )
        self.tab_flt = FilterTheoryTabCanvas(self.engine.fs)
        self.tab_diag = DiagnosticsTabCanvas()
        self.tab_xspec = CrossSpectralTabCanvas(self.engine.fs)
        self.tab_stats = StatsTabCanvas(self.engine.fs)

        self.tabs.addTab(self.tab_spec, "Spectrum & PSD")
        self.tabs.addTab(self.tab_tf, "Spectrogram / STFT")
        self.tabs.addTab(self.tab_flt, "Filter Theory")
        self.tabs.addTab(self.tab_diag, "Impulse / Residual")
        self.tabs.addTab(self.tab_xspec, "Coherence / Sys ID")
        self.tabs.addTab(self.tab_stats, "PDF & Trends")
        left_col.addWidget(self.tabs, stretch=1)

        action_bar = QHBoxLayout()
        self.toggle_btn = QPushButton("Pause Stream")
        self.toggle_btn.clicked.connect(self._toggle_stream)
        self.clear_hold_btn = QPushButton("Clear Hold / EMA")
        self.clear_hold_btn.clicked.connect(self._clear_traces)
        self.reset_btn = QPushButton("Reset Defaults")
        self.reset_btn.clicked.connect(self._reset_defaults)
        self.export_csv_btn = QPushButton("Export CSV")
        self.export_csv_btn.clicked.connect(self._export_csv)
        self.export_json_btn = QPushButton("Export JSON")
        self.export_json_btn.clicked.connect(self._export_json)
        self.export_npz_btn = QPushButton("Export NPZ")
        self.export_npz_btn.clicked.connect(self._export_npz)

        action_bar.addWidget(self.toggle_btn)
        action_bar.addWidget(self.clear_hold_btn)
        action_bar.addWidget(self.reset_btn)
        action_bar.addStretch()
        action_bar.addWidget(self.export_csv_btn)
        action_bar.addWidget(self.export_json_btn)
        action_bar.addWidget(self.export_npz_btn)
        left_col.addLayout(action_bar)

        # --- Right panel: scrollable controls, 22-metric panel & Gemini assistant ---
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(445)
        right_inner = QWidget()
        right = QVBoxLayout(right_inner)
        right.setContentsMargins(6, 4, 6, 4)
        right.setSpacing(6)

        # 1. Gemini AI Assistant (prominent Enter Gemini API Key Here section)
        ai_group = QGroupBox("Gemini AI Assistant — Enter Gemini API Key Here")
        ai_layout = QVBoxLayout(ai_group)

        key_row = QHBoxLayout()
        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_input.setPlaceholderText(
            "Enter Gemini API key here (or set GEMINI_API_KEY env var)"
        )
        self.show_key_btn = QPushButton("Show")
        self.show_key_btn.setCheckable(True)
        self.show_key_btn.setFixedWidth(54)
        self.show_key_btn.toggled.connect(self._toggle_key_visibility)
        key_row.addWidget(self.api_key_input, stretch=1)
        key_row.addWidget(self.show_key_btn)

        ai_cfg_grid = QGridLayout()
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.addItems(AI_MODEL_DEFAULTS)

        self.api_mode_combo = QComboBox()
        self.api_mode_combo.addItems(AI_API_MODES)

        self.diag_preset_combo = QComboBox()
        self.diag_preset_combo.addItems(list(AI_DIAGNOSIS_PRESETS.keys()))

        ai_cfg_grid.addWidget(QLabel("Model ID:"), 0, 0)
        ai_cfg_grid.addWidget(self.model_combo, 0, 1)
        ai_cfg_grid.addWidget(QLabel("API Interface:"), 1, 0)
        ai_cfg_grid.addWidget(self.api_mode_combo, 1, 1)
        ai_cfg_grid.addWidget(QLabel("Analysis Focus:"), 2, 0)
        ai_cfg_grid.addWidget(self.diag_preset_combo, 2, 1)

        self.custom_prompt_edit = QPlainTextEdit()
        self.custom_prompt_edit.setFixedHeight(50)
        self.custom_prompt_edit.setPlaceholderText(
            "Optional custom engineering question about the live signal or filter..."
        )

        ai_btn_row = QHBoxLayout()
        self.analyze_btn = QPushButton("Analyze Live Snapshot")
        self.analyze_btn.clicked.connect(self._request_ai_analysis)
        self.test_key_btn = QPushButton("Test API Key")
        self.test_key_btn.clicked.connect(self._test_api_key)
        ai_btn_row.addWidget(self.analyze_btn, stretch=1)
        ai_btn_row.addWidget(self.test_key_btn)

        self.ai_meta_label = QLabel("API key is kept in memory only — never written to exports.")
        self.ai_meta_label.setStyleSheet("color: #94a3b8; font-size: 9.5px;")

        self.ai_output = QTextEdit()
        self.ai_output.setReadOnly(True)
        self.ai_output.setMinimumHeight(140)
        self.ai_output.setPlaceholderText(
            "Paste your Gemini API key above, pick a model ID, and click "
            "'Analyze Live Snapshot'. Runs in a background QThread."
        )

        ai_layout.addWidget(QLabel("Enter Gemini API Key Here:"))
        ai_layout.addLayout(key_row)
        ai_layout.addLayout(ai_cfg_grid)
        ai_layout.addWidget(self.custom_prompt_edit)
        ai_layout.addLayout(ai_btn_row)
        ai_layout.addWidget(self.ai_meta_label)
        ai_layout.addWidget(self.ai_output)
        right.addWidget(ai_group)

        # 2. Acquisition & Display controls
        acq_group = QGroupBox("Acquisition & Display")
        acq_grid = QGridLayout(acq_group)

        self.fs_combo = QComboBox()
        self.fs_combo.addItems(SAMPLE_RATE_OPTIONS)
        self.fs_combo.setCurrentText(str(int(DEFAULT_FS_HZ)))
        self.fs_combo.currentTextChanged.connect(self._on_acquisition_changed)

        self.nfft_combo = QComboBox()
        self.nfft_combo.addItems(NFFT_OPTIONS)
        self.nfft_combo.setCurrentText(str(DEFAULT_NFFT))
        self.nfft_combo.currentTextChanged.connect(self._on_acquisition_changed)

        self.spec_mode_combo = QComboBox()
        self.spec_mode_combo.addItems(["Rolling Waterfall (9.6s)", "Single-Frame ShortTimeFFT"])

        self.autoscale_check = QCheckBox("Auto-scale Time-Domain Y-axis")
        self.autoscale_check.setChecked(False)

        acq_grid.addWidget(QLabel("Sample Rate (Hz):"), 0, 0)
        acq_grid.addWidget(self.fs_combo, 0, 1)
        acq_grid.addWidget(QLabel("FFT Window N:"), 1, 0)
        acq_grid.addWidget(self.nfft_combo, 1, 1)
        acq_grid.addWidget(QLabel("Tab 2 View:"), 2, 0)
        acq_grid.addWidget(self.spec_mode_combo, 2, 1)
        acq_grid.addWidget(self.autoscale_check, 3, 0, 1, 2)
        right.addWidget(acq_group)

        # 3. Signal synthesis controls
        sig_group = QGroupBox("Signal & Noise Synthesis")
        sig_layout = QVBoxLayout(sig_group)

        mode_grid = QGridLayout()
        self.wave_combo = QComboBox()
        self.wave_combo.addItems(WAVEFORM_MODES)
        self.wave_combo.currentTextChanged.connect(self._on_controls_changed)

        self.win_combo = QComboBox()
        self.win_combo.addItems(list(WINDOW_SPECS.keys()))
        self.win_combo.currentTextChanged.connect(self._on_window_changed)

        self.noise_color_combo = QComboBox()
        self.noise_color_combo.addItems(NOISE_COLORS)

        self.dc_spin = QDoubleSpinBox()
        self.dc_spin.setRange(-1.5, 1.5)
        self.dc_spin.setSingleStep(0.05)
        self.dc_spin.setValue(0.0)

        mode_grid.addWidget(QLabel("Waveform:"), 0, 0)
        mode_grid.addWidget(self.wave_combo, 0, 1)
        mode_grid.addWidget(QLabel("Window:"), 1, 0)
        mode_grid.addWidget(self.win_combo, 1, 1)
        mode_grid.addWidget(QLabel("Noise Color:"), 2, 0)
        mode_grid.addWidget(self.noise_color_combo, 2, 1)
        mode_grid.addWidget(QLabel("DC Offset:"), 3, 0)
        mode_grid.addWidget(self.dc_spin, 3, 1)
        sig_layout.addLayout(mode_grid)

        dial_grid = QGridLayout()
        w_f, self.freq_dial, self.freq_lbl = self._build_dial("f0 (Hz)", 1, 220, 18)
        w_a, self.amp_dial, self.amp_lbl = self._build_dial("Amplitude", 10, 200, 100)
        w_n, self.noise_dial, self.noise_lbl = self._build_dial("Noise σ", 0, 150, 20)
        dial_grid.addWidget(w_f, 0, 0)
        dial_grid.addWidget(w_a, 0, 1)
        dial_grid.addWidget(w_n, 0, 2)
        sig_layout.addLayout(dial_grid)

        self.impulse_check = QCheckBox("Inject Random Impulse / Shot Noise Spikes")
        sig_layout.addWidget(self.impulse_check)
        right.addWidget(sig_group)

        # 4. IIR & Linear-Phase FIR synthesis controls
        flt_group = QGroupBox("IIR (SOS) & Linear-Phase FIR Synthesis")
        flt_grid = QGridLayout(flt_group)

        self.fam_combo = QComboBox()
        self.fam_combo.addItems(list(FILTER_FAMILIES.keys()))
        self.fam_combo.currentTextChanged.connect(self._mark_filter_dirty)

        self.topo_combo = QComboBox()
        self.topo_combo.addItems(TOPOLOGIES)
        self.topo_combo.currentTextChanged.connect(self._mark_filter_dirty)

        self.order_spin = QSpinBox()
        self.order_spin.setRange(1, 10)
        self.order_spin.setValue(4)
        self.order_spin.valueChanged.connect(self._mark_filter_dirty)

        self.fir_taps_spin = QSpinBox()
        self.fir_taps_spin.setRange(15, 151)
        self.fir_taps_spin.setSingleStep(2)
        self.fir_taps_spin.setValue(61)
        self.fir_taps_spin.setEnabled(False)
        self.fir_taps_spin.valueChanged.connect(self._mark_filter_dirty)

        self.cut1_spin = QDoubleSpinBox()
        self.cut1_spin.setRange(1.0, self.engine.nyquist - 2.0)
        self.cut1_spin.setValue(42.0)
        self.cut1_spin.setSuffix(" Hz")
        self.cut1_spin.valueChanged.connect(self._mark_filter_dirty)

        self.cut2_spin = QDoubleSpinBox()
        self.cut2_spin.setRange(3.0, self.engine.nyquist - 1.0)
        self.cut2_spin.setValue(110.0)
        self.cut2_spin.setSuffix(" Hz")
        self.cut2_spin.setEnabled(False)
        self.cut2_spin.valueChanged.connect(self._mark_filter_dirty)

        self.rp_spin = QDoubleSpinBox()
        self.rp_spin.setRange(0.1, 12.0)
        self.rp_spin.setSingleStep(0.1)
        self.rp_spin.setValue(1.0)
        self.rp_spin.setSuffix(" dB")
        self.rp_spin.valueChanged.connect(self._mark_filter_dirty)

        self.rs_spin = QDoubleSpinBox()
        self.rs_spin.setRange(10.0, 100.0)
        self.rs_spin.setSingleStep(2.0)
        self.rs_spin.setValue(45.0)
        self.rs_spin.setSuffix(" dB")
        self.rs_spin.valueChanged.connect(self._mark_filter_dirty)

        self.zero_phase_check = QCheckBox("Zero-Phase Forward-Backward (filtfilt)")
        self.zero_phase_check.toggled.connect(self._mark_filter_dirty)

        flt_grid.addWidget(QLabel("Family:"), 0, 0)
        flt_grid.addWidget(self.fam_combo, 0, 1)
        flt_grid.addWidget(QLabel("Topology:"), 1, 0)
        flt_grid.addWidget(self.topo_combo, 1, 1)
        flt_grid.addWidget(QLabel("IIR Order N:"), 2, 0)
        flt_grid.addWidget(self.order_spin, 2, 1)
        flt_grid.addWidget(QLabel("FIR Taps (odd):"), 3, 0)
        flt_grid.addWidget(self.fir_taps_spin, 3, 1)
        flt_grid.addWidget(QLabel("Cutoff 1:"), 4, 0)
        flt_grid.addWidget(self.cut1_spin, 4, 1)
        flt_grid.addWidget(QLabel("Cutoff 2:"), 5, 0)
        flt_grid.addWidget(self.cut2_spin, 5, 1)
        flt_grid.addWidget(QLabel("Pass Ripple rp:"), 6, 0)
        flt_grid.addWidget(self.rp_spin, 6, 1)
        flt_grid.addWidget(QLabel("Stop Atten rs:"), 7, 0)
        flt_grid.addWidget(self.rs_spin, 7, 1)
        flt_grid.addWidget(self.zero_phase_check, 8, 0, 1, 2)
        right.addWidget(flt_group)

        # 5. Telemetry readout driven by METRIC_SPECS
        met_group = QGroupBox("IEEE, Spectral & System Telemetry (22 Metrics)")
        met_grid = QGridLayout(met_group)
        mono = QFont("monospace", 8)
        self.metric_labels: dict[str, QLabel] = {}
        for idx, (key, title) in enumerate(METRIC_SPECS):
            val_lbl = QLabel("--")
            val_lbl.setFont(mono)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            self.metric_labels[key] = val_lbl
            met_grid.addWidget(QLabel(f"{title}:"), idx, 0)
            met_grid.addWidget(val_lbl, idx, 1)
        right.addWidget(met_group)
        right.addStretch()

        scroll.setWidget(right_inner)
        root.addLayout(left_col, stretch=1)
        root.addWidget(scroll)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

    # ------------------------------------------------------------------
    # State Helpers
    # ------------------------------------------------------------------

    def _toggle_key_visibility(self, checked: bool) -> None:
        self.api_key_input.setEchoMode(
            QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        )
        self.show_key_btn.setText("Hide" if checked else "Show")

    def _current_sig_cfg(self) -> SignalConfig:
        return SignalConfig(
            mode=self.wave_combo.currentText(),
            freq_hz=float(self.freq_dial.value()),
            amplitude=self.amp_dial.value() / 100.0,
            dc_offset=float(self.dc_spin.value()),
            noise_std=self.noise_dial.value() / 100.0,
            noise_color=self.noise_color_combo.currentText(),
            impulse_spikes=self.impulse_check.isChecked(),
            window_name=self.win_combo.currentText(),
        )

    def _current_flt_cfg(self) -> FilterConfig:
        label = self.fam_combo.currentText()
        return FilterConfig(
            family_label=label,
            ftype=FILTER_FAMILIES[label],
            topology=self.topo_combo.currentText(),
            order=int(self.order_spin.value()),
            fir_taps=int(self.fir_taps_spin.value()),
            cutoff_low_hz=float(self.cut1_spin.value()),
            cutoff_high_hz=float(self.cut2_spin.value()),
            ripple_db=float(self.rp_spin.value()),
            stopband_db=float(self.rs_spin.value()),
            zero_phase=self.zero_phase_check.isChecked(),
            window_name=self.win_combo.currentText(),
        )

    def _on_controls_changed(self) -> None:
        if not self._ui_ready:
            return
        self.freq_lbl.setText(f"{self.freq_dial.value()} Hz")
        self.amp_lbl.setText(f"{self.amp_dial.value() / 100.0:.2f}")
        self.noise_lbl.setText(f"{self.noise_dial.value() / 100.0:.2f}")

    def _on_window_changed(self) -> None:
        if not self._ui_ready:
            return
        if FILTER_FAMILIES[self.fam_combo.currentText()] == "firwin":
            self._filter_dirty = True

    def _on_acquisition_changed(self) -> None:
        if not self._ui_ready:
            return
        fs = float(self.fs_combo.currentText())
        nfft = int(self.nfft_combo.currentText())
        self.engine.reconfigure(fs, nfft)
        self._clear_traces()

        nyq = self.engine.nyquist
        self.freq_dial.blockSignals(True)
        self.freq_dial.setMaximum(max(30, int(0.45 * fs)))
        self.freq_dial.blockSignals(False)

        self.cut1_spin.blockSignals(True)
        self.cut2_spin.blockSignals(True)
        self.cut1_spin.setMaximum(nyq - 2.0)
        self.cut2_spin.setMaximum(nyq - 1.0)
        if self.cut1_spin.value() > nyq - 4.0:
            self.cut1_spin.setValue(max(1.0, 0.2 * nyq))
        if self.cut2_spin.value() > nyq - 1.0:
            self.cut2_spin.setValue(max(self.cut1_spin.value() + 4.0, 0.5 * nyq))
        self.cut1_spin.blockSignals(False)
        self.cut2_spin.blockSignals(False)

        self.tab_spec.reset_dimensions(self.engine.t_axis, fs)
        self.tab_tf.reset_dimensions(self.engine.t_axis, fs, self.engine.freqs.size)
        self.tab_flt.reset_dimensions(fs)
        self.tab_xspec.reset_dimensions(fs)
        self.tab_stats.reset_dimensions(fs)
        self._on_controls_changed()
        self._filter_dirty = True

    def _mark_filter_dirty(self) -> None:
        if not self._ui_ready:
            return
        topo = self.topo_combo.currentText()
        is_band = topo in ("bandpass", "bandstop")
        self.cut2_spin.setEnabled(is_band)
        if is_band and self.cut2_spin.value() <= self.cut1_spin.value() + 2.0:
            self.cut2_spin.blockSignals(True)
            self.cut2_spin.setValue(
                min(self.engine.nyquist - 1.0, self.cut1_spin.value() + 20.0)
            )
            self.cut2_spin.blockSignals(False)

        ftype = FILTER_FAMILIES[self.fam_combo.currentText()]
        is_fir = ftype == "firwin"
        self.order_spin.setEnabled(not is_fir)
        self.fir_taps_spin.setEnabled(is_fir)
        self.rp_spin.setEnabled(ftype in ("cheby1", "ellip"))
        self.rs_spin.setEnabled(ftype in ("cheby2", "ellip"))
        self._filter_dirty = True

    def _update_filter_cache(self) -> None:
        cfg = self._current_flt_cfg()
        try:
            design = self.engine.design_filter(cfg)
            self._design = design
            self._filter_dirty = False
            eff = design.config
            is_band = eff.topology in ("bandpass", "bandstop")

            # Sync Filter Theory tab
            self.tab_flt.line_mag.set_data(design.w_hz, design.mag_db)
            self.tab_flt.cut_lo_mag.set_xdata([eff.cutoff_low_hz, eff.cutoff_low_hz])
            self.tab_flt.cut_hi_mag.set_visible(is_band)
            if is_band:
                self.tab_flt.cut_hi_mag.set_xdata([eff.cutoff_high_hz, eff.cutoff_high_hz])

            self.tab_flt.line_bode_phase.set_data(design.w_hz, design.phase_deg)
            p_lo = float(np.min(design.phase_deg)) - 15.0
            p_hi = float(np.max(design.phase_deg)) + 15.0
            if abs(p_hi - p_lo) < 10.0:
                p_lo, p_hi = -15.0, 15.0
            self.tab_flt.ax_phase.set_ylim(p_lo, p_hi)

            self.tab_flt.line_gd.set_data(design.w_hz, design.group_delay_ms)
            self.tab_flt.cut_lo_gd.set_xdata([eff.cutoff_low_hz, eff.cutoff_low_hz])
            self.tab_flt.cut_hi_gd.set_visible(is_band)
            if is_band:
                self.tab_flt.cut_hi_gd.set_xdata([eff.cutoff_high_hz, eff.cutoff_high_hz])

            if eff.zero_phase:
                self.tab_flt.ax_gd.set_ylim(-5.0, 5.0)
            elif design.is_fir:
                d_val = float(design.group_delay_ms[0])
                self.tab_flt.ax_gd.set_ylim(0.0, max(5.0, d_val * 1.4))
            else:
                gd_lo = float(np.percentile(design.group_delay_ms, 2)) - 2.0
                gd_hi = float(np.percentile(design.group_delay_ms, 98)) + 5.0
                self.tab_flt.ax_gd.set_ylim(min(-2.0, gd_lo), max(10.0, gd_hi))

            self.tab_flt.zeros_line.set_data(
                np.real(design.zeros), np.imag(design.zeros)
            )
            self.tab_flt.poles_line.set_data(
                np.real(design.poles), np.imag(design.poles)
            )
            max_r = max(
                1.0,
                float(np.max(np.abs(design.zeros))) if design.zeros.size else 1.0,
                float(np.max(np.abs(design.poles))) if design.poles.size else 1.0,
            )
            lim = min(3.0, max(1.35, max_r * 1.15))
            self.tab_flt.ax_z.set_xlim(-lim, lim)
            self.tab_flt.ax_z.set_ylim(-lim, lim)
            self.tab_flt.draw_idle()

            # Sync cutoff markers on Spectrum tab
            self.tab_spec.cut_lo_fft.set_xdata([eff.cutoff_low_hz, eff.cutoff_low_hz])
            self.tab_spec.cut_hi_fft.set_visible(is_band)
            if is_band:
                self.tab_spec.cut_hi_fft.set_xdata([eff.cutoff_high_hz, eff.cutoff_high_hz])

            # Sync Impulse & Step curves on Diagnostics tab
            self.tab_diag.line_imp.set_data(design.impulse_ms, design.impulse_resp)
            self.tab_diag.ax_imp.set_xlim(0.0, float(design.impulse_ms[-1]))
            imp_max = max(0.05, float(np.max(np.abs(design.impulse_resp))) * 1.2)
            self.tab_diag.ax_imp.set_ylim(-imp_max, imp_max)

            self.tab_diag.line_step.set_data(design.impulse_ms, design.step_resp)
            self.tab_diag.ax_step.set_xlim(0.0, float(design.impulse_ms[-1]))
            s_lo = min(-0.2, float(np.min(design.step_resp)) - 0.1)
            s_hi = max(1.2, float(np.max(design.step_resp)) + 0.15)
            self.tab_diag.ax_step.set_ylim(s_lo, s_hi)
            self.tab_diag.ax_step.set_title(
                f"Step Response s[n] | Overshoot = {design.step_overshoot_pct:.1f}%",
                color="#f1f5f9",
                fontsize=9.2,
                fontweight="bold",
            )
            self.tab_diag.draw_idle()
        except ValueError as exc:
            self._filter_dirty = False
            self.status_bar.showMessage(f"Filter parameter error: {exc}")

    # ------------------------------------------------------------------
    # Real-Time Tick & Rendering
    # ------------------------------------------------------------------

    def _update_frame(self) -> None:
        if self._filter_dirty or self._design is None:
            self._update_filter_cache()
        if self._design is None:
            return

        sig_cfg = self._current_sig_cfg()
        frame = self.engine.process_frame(sig_cfg, self._design, self._sim_time)
        self._last_frame = frame

        # Continuous Peak Hold & Exponential Moving Average (EMA) spectrum
        if self._peak_hold_db.size != frame.spec_flt_db.size:
            self._peak_hold_db = frame.spec_flt_db.copy()
            self._ema_spec_db = frame.spec_flt_db.copy()
        else:
            self._peak_hold_db = np.maximum(self._peak_hold_db, frame.spec_flt_db)
            if self._ema_spec_db is None or self._ema_spec_db.size != frame.spec_flt_db.size:
                self._ema_spec_db = frame.spec_flt_db.copy()
            else:
                alpha = 0.18
                self._ema_spec_db = (
                    alpha * frame.spec_flt_db + (1.0 - alpha) * self._ema_spec_db
                )

        # Continuous rolling spectrogram & metric history
        self.tab_tf.spec_buffer = np.roll(self.tab_tf.spec_buffer, -1, axis=1)
        self.tab_tf.spec_buffer[:, -1] = frame.spec_flt_db

        snr_plot = frame.metrics.snr_in_db if np.isfinite(frame.metrics.snr_in_db) else 45.0
        self._hist_snr.append(float(np.clip(snr_plot, -20.0, 50.0)))
        self._hist_sinad.append(float(np.clip(frame.metrics.sinad_db, -20.0, 50.0)))
        self._hist_rmse10.append(float(np.clip(frame.metrics.rmse_vs_clean * 10.0, 0.0, 50.0)))

        # Active-tab gated rendering for smooth FPS
        active_idx = self.tabs.currentIndex()
        if active_idx == 0:
            self.tab_spec.line_raw.set_data(frame.t_axis, frame.raw)
            self.tab_spec.line_flt.set_data(frame.t_axis, frame.filtered)
            self.tab_spec.line_env_pos.set_data(frame.t_axis, frame.envelope)
            self.tab_spec.line_env_neg.set_data(frame.t_axis, -frame.envelope)
            if self.autoscale_check.isChecked():
                peak_any = max(
                    0.5,
                    float(np.max(np.abs(frame.raw))),
                    float(np.max(np.abs(frame.envelope))),
                )
                self.tab_spec.ax_time.set_ylim(-1.15 * peak_any, 1.15 * peak_any)
            else:
                self.tab_spec.ax_time.set_ylim(-3.5, 3.5)

            self.tab_spec.line_fft_raw.set_data(frame.freqs, frame.spec_raw_db)
            self.tab_spec.line_fft_flt.set_data(frame.freqs, frame.spec_flt_db)
            self.tab_spec.line_fft_ema.set_data(frame.freqs, self._ema_spec_db)
            self.tab_spec.line_fft_hold.set_data(frame.freqs, self._peak_hold_db)
            self.tab_spec.line_psd_raw.set_data(frame.f_psd, frame.psd_raw_db)
            self.tab_spec.line_psd_flt.set_data(frame.f_psd, frame.psd_flt_db)
            self.tab_spec.draw_idle()
        elif active_idx == 1:
            if self.spec_mode_combo.currentIndex() == 0:
                self.tab_tf.spec_img.set_data(self.tab_tf.spec_buffer)
                self.tab_tf.spec_img.set_extent(
                    [-SPECTROGRAM_FRAMES * DT_SECONDS, 0.0, 0.0, 0.5 * frame.fs_hz]
                )
                self.tab_tf.ax_spec.set_title(
                    "Rolling Spectrogram Waterfall (9.6 s History, dB)",
                    color="#f1f5f9",
                    fontsize=9.2,
                    fontweight="bold",
                )
                self.tab_tf.ax_spec.set_xlabel("Relative Time (s)", color="#cbd5e1", fontsize=7.8)
            else:
                self.tab_tf.spec_img.set_data(frame.stft_db)
                self.tab_tf.spec_img.set_extent(frame.stft_extent)
                self.tab_tf.ax_spec.set_title(
                    "Single-Frame ShortTimeFFT Spectrogram (dB)",
                    color="#f1f5f9",
                    fontsize=9.2,
                    fontweight="bold",
                )
                self.tab_tf.ax_spec.set_xlabel("Window Time (s)", color="#cbd5e1", fontsize=7.8)

            self.tab_tf.line_phase.set_data(
                np.real(frame.analytic), np.imag(frame.analytic)
            )
            self.tab_tf.line_inst.set_data(frame.t_axis, frame.inst_freq_hz)
            self.tab_tf.draw_idle()
        elif active_idx == 3:
            self.tab_diag.line_ac.set_data(frame.autocorr_lags_ms, frame.autocorr)
            self.tab_diag.ax_ac.set_xlim(0.0, float(frame.autocorr_lags_ms[-1]))
            self.tab_diag.line_err.set_data(frame.t_axis, frame.residual)
            self.tab_diag.ax_err.set_xlim(float(frame.t_axis[0]), float(frame.t_axis[-1]))
            err_lim = max(0.25, float(np.max(np.abs(frame.residual))) * 1.15)
            self.tab_diag.ax_err.set_ylim(-err_lim, err_lim)
            self.tab_diag.ax_err.set_title(
                f"Error Residual: clean(t) - filtered(t) | RMSE = {frame.metrics.rmse_vs_clean:.4f}",
                color="#f1f5f9",
                fontsize=9.2,
                fontweight="bold",
            )
            self.tab_diag.draw_idle()
        elif active_idx == 4:
            self.tab_xspec.line_coh.set_data(frame.f_psd, frame.coherence)
            self.tab_xspec.line_tf_emp.set_data(frame.f_psd, frame.h_est_mag_db)
            self.tab_xspec.line_tf_th.set_data(frame.design.w_hz, frame.design.mag_db)
            self.tab_xspec.line_cphase.set_data(frame.f_psd, frame.h_est_phase_deg)
            p_lo = float(np.min(frame.h_est_phase_deg)) - 15.0
            p_hi = float(np.max(frame.h_est_phase_deg)) + 15.0
            if abs(p_hi - p_lo) < 10.0:
                p_lo, p_hi = -15.0, 15.0
            self.tab_xspec.ax_cphase.set_ylim(p_lo, p_hi)

            # Skip quefrency 0..2 samples to make harmonic peaks visible
            q_start = 2
            self.tab_xspec.line_ceps.set_data(
                frame.quef_ms[q_start:], frame.cepstrum[q_start:]
            )
            self.tab_xspec.ax_ceps.set_xlim(
                float(frame.quef_ms[q_start]), float(min(150.0, frame.quef_ms[-1]))
            )
            c_max = max(0.1, float(np.max(frame.cepstrum[q_start:])) * 1.15)
            self.tab_xspec.ax_ceps.set_ylim(0.0, c_max)
            self.tab_xspec.draw_idle()
        elif active_idx == 5:
            self.tab_stats.update_histograms(frame.filtered, frame.residual)
            self.tab_stats.line_gain.set_data(frame.freqs, frame.spec_diff_db)
            idx_x = np.arange(len(self._hist_snr), dtype=np.float64)
            self.tab_stats.line_tr_snr.set_data(idx_x, list(self._hist_snr))
            self.tab_stats.line_tr_sinad.set_data(idx_x, list(self._hist_sinad))
            self.tab_stats.line_tr_rmse.set_data(idx_x, list(self._hist_rmse10))
            self.tab_stats.ax_trend.set_xlim(0.0, float(TREND_HISTORY_LEN))
            all_y = list(self._hist_snr) + list(self._hist_sinad) + list(self._hist_rmse10)
            if all_y:
                lo_y = min(-5.0, min(all_y) - 3.0)
                hi_y = max(25.0, max(all_y) + 5.0)
                self.tab_stats.ax_trend.set_ylim(lo_y, hi_y)
            self.tab_stats.draw_idle()

        # Guaranteed-matching telemetry update driven by METRIC_SPECS
        display_map = frame.metrics.to_display_map(sig_cfg.mode)
        for key, _ in METRIC_SPECS:
            self.metric_labels[key].setText(display_map.get(key, "--"))

        kind_txt = (
            f"FIR {frame.flt_cfg.fir_taps}-tap"
            if frame.design.is_fir
            else f"{frame.flt_cfg.family_label} N={frame.flt_cfg.order}"
        )
        if frame.metrics.aliasing_active:
            self.status_bar.showMessage(
                f"ALIASING WARNING (> {0.5 * frame.fs_hz:.0f} Hz) | {kind_txt} | "
                f"DSP {frame.compute_ms:.1f} ms"
            )
        else:
            self.status_bar.showMessage(
                f"fs={frame.fs_hz:.0f} Hz | N={frame.n_samples} | "
                f"Δf={frame.fs_hz / frame.n_samples:.2f} Hz | {kind_txt} "
                f"({frame.flt_cfg.topology}) | DSP {frame.compute_ms:.1f} ms"
            )

        self._sim_time += DT_SECONDS

    # ------------------------------------------------------------------
    # Actions & Reproducible Exports (API key NEVER exported)
    # ------------------------------------------------------------------

    def _toggle_stream(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.toggle_btn.setText("Resume Stream")
            self.status_bar.showMessage("Stream paused.")
        else:
            self.timer.start()
            self.toggle_btn.setText("Pause Stream")

    def _clear_traces(self) -> None:
        self._peak_hold_db = np.full(self.engine.freqs.size, -120.0, dtype=np.float64)
        self._ema_spec_db = None
        self._hist_snr.clear()
        self._hist_sinad.clear()
        self._hist_rmse10.clear()
        self.status_bar.showMessage("Peak hold, EMA average, and trend history cleared.")

    def _reset_defaults(self) -> None:
        self.fs_combo.setCurrentText(str(int(DEFAULT_FS_HZ)))
        self.nfft_combo.setCurrentText(str(DEFAULT_NFFT))
        self.wave_combo.setCurrentIndex(0)
        self.win_combo.setCurrentIndex(0)
        self.noise_color_combo.setCurrentIndex(0)
        self.dc_spin.setValue(0.0)
        self.impulse_check.setChecked(False)
        self.freq_dial.setValue(18)
        self.amp_dial.setValue(100)
        self.noise_dial.setValue(20)
        self.fam_combo.setCurrentIndex(0)
        self.topo_combo.setCurrentIndex(0)
        self.order_spin.setValue(4)
        self.fir_taps_spin.setValue(61)
        self.cut1_spin.setValue(42.0)
        self.cut2_spin.setValue(110.0)
        self.rp_spin.setValue(1.0)
        self.rs_spin.setValue(45.0)
        self.zero_phase_check.setChecked(False)
        self.autoscale_check.setChecked(False)
        self._clear_traces()
        self._mark_filter_dirty()
        self.status_bar.showMessage("Workbench reset to defaults.")

    def _export_csv(self) -> None:
        if self._last_frame is None:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Time-Series CSV", f"dsp_capture_{stamp}.csv", "CSV Files (*.csv)"
        )
        if not path:
            return
        fr = self._last_frame
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "time_s",
                    "raw",
                    "clean",
                    "filtered",
                    "residual",
                    "hilbert_envelope",
                    "inst_freq_hz",
                ]
            )
            for row in zip(
                fr.t_axis,
                fr.raw,
                fr.clean,
                fr.filtered,
                fr.residual,
                fr.envelope,
                fr.inst_freq_hz,
            ):
                writer.writerow([f"{float(v):.6f}" for v in row])
        self.status_bar.showMessage(f"Exported CSV snapshot to {Path(path).name}")

    def _export_json(self) -> None:
        if self._last_frame is None:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export JSON Telemetry Report",
            f"dsp_report_{stamp}.json",
            "JSON Files (*.json)",
        )
        if not path:
            return
        fr = self._last_frame

        def _json_safe(val: object) -> object:
            if isinstance(val, float) and not np.isfinite(val):
                return "inf" if val > 0 else ("-inf" if val < 0 else None)
            return val

        metrics_safe = {k: _json_safe(v) for k, v in asdict(fr.metrics).items()}
        payload = {
            "timestamp_utc": fr.timestamp_utc,
            "sample_rate_hz": fr.fs_hz,
            "n_samples": fr.n_samples,
            "signal_config": asdict(fr.sig_cfg),
            "filter_config": asdict(fr.flt_cfg),
            "metrics": metrics_safe,
            "is_fir": fr.design.is_fir,
            "sos_coefficients": (
                fr.design.sos.tolist() if fr.design.sos is not None else None
            ),
            "fir_taps": (
                fr.design.b_fir.tolist() if fr.design.b_fir is not None else None
            ),
            "zeros": [[float(np.real(z)), float(np.imag(z))] for z in fr.design.zeros],
            "poles": [[float(np.real(p)), float(np.imag(p))] for p in fr.design.poles],
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        self.status_bar.showMessage(f"Exported JSON report to {Path(path).name}")

    def _export_npz(self) -> None:
        if self._last_frame is None:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Compressed NumPy Archive",
            f"dsp_archive_{stamp}.npz",
            "NumPy Archive (*.npz)",
        )
        if not path:
            return
        fr = self._last_frame
        np.savez_compressed(
            path,
            t_axis=fr.t_axis,
            freqs=fr.freqs,
            f_psd=fr.f_psd,
            raw=fr.raw,
            clean=fr.clean,
            filtered=fr.filtered,
            residual=fr.residual,
            envelope=fr.envelope,
            inst_freq_hz=fr.inst_freq_hz,
            spec_raw_db=fr.spec_raw_db,
            spec_flt_db=fr.spec_flt_db,
            peak_hold_db=self._peak_hold_db,
            psd_raw_db=fr.psd_raw_db,
            psd_flt_db=fr.psd_flt_db,
            coherence=fr.coherence,
            h_est_mag_db=fr.h_est_mag_db,
            cepstrum=fr.cepstrum,
            impulse_ms=fr.design.impulse_ms,
            impulse_resp=fr.design.impulse_resp,
            step_resp=fr.design.step_resp,
            autocorr_lags_ms=fr.autocorr_lags_ms,
            autocorr=fr.autocorr,
            zeros=fr.design.zeros,
            poles=fr.design.poles,
        )
        self.status_bar.showMessage(f"Exported NPZ archive to {Path(path).name}")

    # ------------------------------------------------------------------
    # Gemini API Integration
    # ------------------------------------------------------------------

    def _resolve_api_key(self) -> str:
        return (
            self.api_key_input.text().strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
        )

    def _start_worker(self, prompt: str, system_instruction: str, status_msg: str) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.status_bar.showMessage("An API request is already running.")
            return

        api_key = self._resolve_api_key()
        model_id = self.model_combo.currentText().strip()
        if not api_key:
            self.ai_output.setPlainText(
                "No API key provided. Enter your Gemini API key in the password field "
                "above or set the GEMINI_API_KEY environment variable."
            )
            self.status_bar.showMessage("Missing Gemini API key.")
            return
        if not model_id:
            self.status_bar.showMessage("Select or type a valid Gemini model ID.")
            return

        self.analyze_btn.setEnabled(False)
        self.test_key_btn.setEnabled(False)
        self.ai_meta_label.setText(status_msg)
        self.ai_output.setPlainText("Contacting Gemini API...")
        self.status_bar.showMessage(status_msg)

        self._worker = GeminiWorker(
            api_key=api_key,
            model_id=model_id,
            prompt=prompt,
            api_mode=self.api_mode_combo.currentText(),
            system_instruction=system_instruction,
        )
        self._worker.finished_result.connect(self._on_ai_done)
        self._worker.failed_text.connect(self._on_ai_error)
        self._worker.start()

    def _request_ai_analysis(self) -> None:
        if self._last_frame is None:
            return
        focus = self.diag_preset_combo.currentText()
        custom_q = self.custom_prompt_edit.toPlainText()
        prompt = build_analysis_prompt(self._last_frame, focus, custom_q)
        self._start_worker(
            prompt=prompt,
            system_instruction=(
                "You are a senior digital signal processing and linear systems engineer. "
                "Be accurate, concise, and strictly quantitative using the telemetry given."
            ),
            status_msg=f"Querying {self.model_combo.currentText().strip()}...",
        )

    def _test_api_key(self) -> None:
        self._start_worker(
            prompt="Reply with exactly one concise sentence confirming connectivity.",
            system_instruction="Connectivity probe.",
            status_msg="Testing Gemini API key...",
        )

    def _on_ai_done(self, text: str, meta: str) -> None:
        self.ai_output.setPlainText(text)
        self.ai_meta_label.setText(meta)
        self.analyze_btn.setEnabled(True)
        self.test_key_btn.setEnabled(True)
        self.status_bar.showMessage("Gemini response received.")

    def _on_ai_error(self, msg: str) -> None:
        self.ai_output.setPlainText(msg)
        self.ai_meta_label.setText("Request failed — check key, model ID, or SDK version.")
        self.analyze_btn.setEnabled(True)
        self.test_key_btn.setEnabled(True)
        self.status_bar.showMessage("AI request failed.")

    def closeEvent(self, event) -> None:
        self.timer.stop()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(2500)
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    window = SignalWorkbenchWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
