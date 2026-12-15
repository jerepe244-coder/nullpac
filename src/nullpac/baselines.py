"""Baseline Phase-Amplitude Coupling (PAC) estimators for comparison."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from nullpac.core import _analytic_signal, _bandpass_zero_phase, nullpac_mi, tort_mi


def classical_tort_mi(
    sig: ArrayLike,
    fs: float,
    low_band: tuple[float, float],
    high_band: tuple[float, float],
    n_bins: int = 18,
) -> float:
    """Compute classical Tort et al. (2010) Modulation Index."""
    x = np.asarray(sig, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("Input signal must be a non-empty 1D array.")
    if float(np.std(x)) == 0.0:
        return 0.0

    hilb_pad = int(round(0.5 * fs))
    phi = np.unwrap(np.angle(_analytic_signal(_bandpass_zero_phase(x, fs, low_band), pad=hilb_pad)))
    amp = np.abs(_analytic_signal(_bandpass_zero_phase(x, fs, high_band), pad=hilb_pad))
    return tort_mi(phi, amp, n_bins=n_bins)


def static_nullpac_mi(
    sig: ArrayLike,
    fs: float,
    low_band: tuple[float, float],
    high_band: tuple[float, float],
    M_harm: int = 25,
    n_bins: int = 18,
) -> float:
    """Compute static harmonic nullspace projection MI (NullPAC with n_iter=0)."""
    mi_clean, _, _, _ = nullpac_mi(
        sig,
        fs=fs,
        low_band=low_band,
        high_band=high_band,
        M_harm=M_harm,
        K_spline=0,
        n_bins=n_bins,
        n_iter=0,
    )
    return float(mi_clean)


def dmi_finn(
    sig: ArrayLike,
    fs: float,
    low_band: tuple[float, float],
    high_band: tuple[float, float],
    n_bins: int = 18,
) -> float:
    """Compute FiNN-style direct Modulation Index (sinusoidal fit to phase-amp histogram).

    Fits P_hat(theta) = c_0 + c_1 cos(theta) + c_2 sin(theta) to the normalized
    phase-amplitude histogram across N_bins bin centers and computes the
    normalized Kullback-Leibler divergence relative to the uniform distribution.
    """
    if n_bins < 3:
        raise ValueError(f"n_bins must be >= 3 for sinusoidal fitting, got {n_bins}.")
    x = np.asarray(sig, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("Input signal must be a non-empty 1D array.")
    if float(np.std(x)) == 0.0:
        return 0.0

    hilb_pad = int(round(0.5 * fs))
    phi = np.angle(_analytic_signal(_bandpass_zero_phase(x, fs, low_band), pad=hilb_pad))
    amp = np.abs(_analytic_signal(_bandpass_zero_phase(x, fs, high_band), pad=hilb_pad))

    phase = np.mod(phi, 2.0 * np.pi)
    idx = np.clip((phase * (n_bins / (2.0 * np.pi))).astype(np.intp), 0, n_bins - 1)
    sums = np.bincount(idx, weights=amp, minlength=n_bins)
    counts = np.bincount(idx, minlength=n_bins)
    mean_amp = np.divide(sums, counts, out=np.zeros(n_bins, dtype=np.float64), where=counts > 0)

    total = float(mean_amp.sum())
    if total <= 0.0:
        return 0.0
    hist_prob = mean_amp / total

    centers = (2.0 * np.pi / n_bins) * (np.arange(n_bins, dtype=np.float64) + 0.5)
    design = np.column_stack([np.ones(n_bins), np.cos(centers), np.sin(centers)])
    coeffs, _, _, _ = np.linalg.lstsq(design, hist_prob, rcond=None)
    fitted = design @ coeffs

    fitted = np.maximum(fitted, 1e-12)
    fitted /= float(fitted.sum())

    kl = np.log(n_bins) + float(np.sum(fitted * np.log(fitted)))
    return float(max(0.0, kl / np.log(n_bins)))
