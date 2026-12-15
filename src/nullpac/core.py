"""Core Gauss-Newton harmonic nullspace projection for Phase-Amplitude Coupling."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import fft as sp_fft
from scipy import linalg as sp_linalg
from scipy import signal as sp_signal


def _bandpass_zero_phase(
    sig: NDArray[np.float64],
    fs: float,
    band: tuple[float, float],
    order: int = 4,
) -> NDArray[np.float64]:
    """Apply a zero-phase Butterworth bandpass filter using SOS."""
    low, high = float(band[0]), float(band[1])
    if fs <= 0:
        raise ValueError(f"Sampling rate fs must be positive, got {fs}.")
    if not (0.0 < low < high < 0.5 * fs):
        raise ValueError(
            f"Invalid bandpass {band} for fs={fs}; require 0 < low < high < fs/2."
        )
    sos = sp_signal.butter(order, (low, high), btype="bandpass", fs=fs, output="sos")
    padlen = min(len(sig) - 1, int(round(fs)))
    return np.asarray(sp_signal.sosfiltfilt(sos, sig, padlen=padlen), dtype=np.float64)


def _analytic_signal(x: NDArray[np.float64], pad: int | None = None) -> NDArray[np.complex128]:
    """Compute analytic signal via odd-reflect-padded Hilbert transform."""
    n = len(x)
    p = min(n - 1, n // 10 if pad is None else max(0, int(pad)))
    if p > 0:
        xp = np.pad(x, p, mode="reflect", reflect_type="odd")
        n_fast = sp_fft.next_fast_len(len(xp))
        return np.asarray(sp_signal.hilbert(xp, N=n_fast)[p : p + n], dtype=np.complex128)
    n_fast = sp_fft.next_fast_len(n)
    return np.asarray(sp_signal.hilbert(x, N=n_fast)[:n], dtype=np.complex128)


def tort_mi(phi: ArrayLike, amp: ArrayLike, n_bins: int = 18) -> float:
    """Compute Tort et al. (2010) Kullback-Leibler Modulation Index.

    Parameters
    ----------
    phi : array-like
        Instantaneous phase in radians.
    amp : array-like
        Instantaneous amplitude envelope (non-negative).
    n_bins : int, default=18
        Number of phase bins spanning [0, 2*pi).

    Returns
    -------
    float
        Normalized Modulation Index in [0, 1].
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")
    phi_arr = np.asarray(phi, dtype=np.float64)
    amp_arr = np.asarray(amp, dtype=np.float64)
    if phi_arr.ndim != 1 or amp_arr.ndim != 1 or len(phi_arr) != len(amp_arr):
        raise ValueError("phi and amp must be 1D arrays of equal length.")
    if len(phi_arr) == 0:
        raise ValueError("phi and amp must be non-empty.")

    phase = np.mod(phi_arr, 2.0 * np.pi)
    idx = np.clip((phase * (n_bins / (2.0 * np.pi))).astype(np.intp), 0, n_bins - 1)
    sums = np.bincount(idx, weights=amp_arr, minlength=n_bins)
    counts = np.bincount(idx, minlength=n_bins)
    mean_amp = np.divide(sums, counts, out=np.zeros(n_bins, dtype=np.float64), where=counts > 0)

    total = float(mean_amp.sum())
    if total <= 0.0:
        return 0.0

    p = mean_amp / total
    mask = p > 0.0
    kl = np.log(n_bins) + float(np.sum(p[mask] * np.log(p[mask])))
    return float(max(0.0, kl / np.log(n_bins)))


def _slow_drift_basis(n_samples: int, k_spline: int) -> NDArray[np.float64]:
    """Build orthonormal DCT-II low-frequency slow-drift basis S of shape (N, K)."""
    k_eff = min(int(k_spline), n_samples)
    u = (np.arange(n_samples, dtype=np.float64) + 0.5) / float(n_samples)
    k = np.arange(k_eff, dtype=np.float64)
    s_mat = np.cos(np.pi * u[:, None] * k[None, :])
    s_mat[:, 0] *= np.sqrt(1.0 / n_samples)
    if k_eff > 1:
        s_mat[:, 1:] *= np.sqrt(2.0 / n_samples)
    return s_mat


def _harmonic_basis(
    phi: NDArray[np.float64], m_harm: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Build harmonic design matrix B(phi) = [1, cos(m*phi), sin(m*phi)]."""
    n = len(phi)
    m = np.arange(1, m_harm + 1, dtype=np.float64)
    angles = phi[:, None] * m[None, :]
    cos_m = np.cos(angles)
    sin_m = np.sin(angles)

    basis = np.empty((n, 1 + 2 * m_harm), dtype=np.float64)
    basis[:, 0] = 1.0
    basis[:, 1 : 1 + m_harm] = cos_m
    basis[:, 1 + m_harm :] = sin_m
    return basis, cos_m, sin_m, m


def _solve_harmonic_ls(basis: NDArray[np.float64], target: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve least squares B * theta ~= target via fast Cholesky with lstsq fallback."""
    gram = basis.T @ basis
    rhs = basis.T @ target
    n_cols = gram.shape[0]
    gram_reg = gram + 1e-12 * np.eye(n_cols, dtype=np.float64)
    try:
        c_fac, lower = sp_linalg.cho_factor(gram_reg, lower=True, check_finite=False)
        return np.asarray(
            sp_linalg.cho_solve((c_fac, lower), rhs, check_finite=False),
            dtype=np.float64,
        )
    except sp_linalg.LinAlgError:
        theta, _, _, _ = np.linalg.lstsq(basis, target, rcond=None)
        return np.asarray(theta, dtype=np.float64)


def nullpac_mi(
    sig: ArrayLike,
    fs: float,
    low_band: tuple[float, float],
    high_band: tuple[float, float],
    M_harm: int = 25,
    K_spline: int = 40,
    n_bins: int = 18,
    n_iter: int = 3,
    eta: float = 0.8,
    ridge: float = 1e-4,
) -> tuple[float, float, NDArray[np.float64], NDArray[np.float64]]:
    """Compute Gauss-Newton Harmonic Nullspace Phase-Amplitude Coupling (NullPAC-GN).

    Jointly refines the slow phase trajectory via Gauss-Newton on a smooth DCT-II
    drift subspace and projects the signal onto the orthogonal complement of the
    harmonic manifold B(phi) before computing the Tort Modulation Index.

    Parameters
    ----------
    sig : array-like
        1D input time series.
    fs : float
        Sampling frequency in Hz.
    low_band : tuple of (float, float)
        Slow-wave frequency band (Hz).
    high_band : tuple of (float, float)
        Fast-oscillation frequency band (Hz).
    M_harm : int, default=25
        Number of harmonics in B(phi).
    K_spline : int, default=40
        Number of slow-drift DCT-II basis modes in S(t).
    n_bins : int, default=18
        Number of phase bins for the Tort Modulation Index.
    n_iter : int, default=3
        Number of Gauss-Newton phase refinement iterations.
    eta : float, default=0.8
        Gauss-Newton step damping factor.
    ridge : float, default=1e-4
        Tikhonov ridge regularization for (J^T J + ridge * I).

    Returns
    -------
    mi_clean : float
        Tort MI computed on the orthogonal residual and refined phase phi_gn.
    mi_raw : float
        Classical Tort MI computed on the raw signal and initial phase phi_0.
    phi_gn : ndarray
        Refined unwrapped phase trajectory (radians).
    resid : ndarray
        Harmonic-projected orthogonal residual signal x_perp.
    """
    x = np.asarray(sig, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"Input signal must be 1D, got shape {x.shape}.")
    if len(x) == 0:
        raise ValueError("Input signal must be non-empty.")
    if M_harm < 0 or K_spline < 0 or n_iter < 0:
        raise ValueError("M_harm, K_spline, and n_iter must be non-negative.")

    x_mean = float(np.mean(x))
    x_std = float(np.std(x))
    if x_std == 0.0:
        zeros = np.zeros_like(x, dtype=np.float64)
        return 0.0, 0.0, zeros.copy(), zeros

    hilb_pad = int(round(0.5 * fs))
    x_low = _bandpass_zero_phase(x, fs, low_band)
    phi_0 = np.unwrap(np.angle(_analytic_signal(x_low, pad=hilb_pad)))

    amp_raw = np.abs(_analytic_signal(_bandpass_zero_phase(x, fs, high_band), pad=hilb_pad))
    mi_raw = tort_mi(phi_0, amp_raw, n_bins=n_bins)

    x_work = (x - x_mean) / x_std
    phi = phi_0.copy()

    if n_iter > 0 and K_spline > 0 and M_harm > 0:
        s_basis = _slow_drift_basis(len(x), K_spline)
        eye_k = np.eye(s_basis.shape[1], dtype=np.float64)

        # Detrend and project phi_0 onto the smooth slow-drift subspace span(S)
        if len(x) > 1:
            u = np.linspace(-1.0, 1.0, len(x), dtype=np.float64)
            phi_mean = float(np.mean(phi_0))
            slope = float(np.dot(u, phi_0 - phi_mean) / np.dot(u, u))
            lin_trend = phi_mean + slope * u
            phi = lin_trend + s_basis @ (s_basis.T @ (phi_0 - lin_trend))

        for _ in range(n_iter):
            basis, cos_m, sin_m, m_vec = _harmonic_basis(phi, M_harm)
            theta = _solve_harmonic_ls(basis, x_work)
            resid_work = x_work - basis @ theta

            # B'(phi) * theta: derivative of a_m cos(m*phi) + b_m sin(m*phi)
            a_coef = theta[1 : 1 + M_harm]
            b_coef = theta[1 + M_harm :]
            d_wave_dphi = cos_m @ (m_vec * b_coef) - sin_m @ (m_vec * a_coef)

            jac = s_basis * d_wave_dphi[:, None]
            jtj = jac.T @ jac
            jtr = jac.T @ resid_work
            try:
                delta_alpha = sp_linalg.solve(
                    jtj + ridge * eye_k,
                    jtr,
                    assume_a="pos",
                    check_finite=False,
                )
            except sp_linalg.LinAlgError:
                delta_alpha, _, _, _ = np.linalg.lstsq(jtj + ridge * eye_k, jtr, rcond=None)

            phi = phi + eta * (s_basis @ delta_alpha)

    phi_gn = phi
    if M_harm > 0:
        b_final, _, _, _ = _harmonic_basis(phi_gn, M_harm)
        theta_final = _solve_harmonic_ls(b_final, x_work)
        resid = (x_work - b_final @ theta_final) * x_std
    else:
        resid = x - x_mean

    amp_clean = np.abs(_analytic_signal(_bandpass_zero_phase(resid, fs, high_band), pad=hilb_pad))
    mi_clean = tort_mi(phi_gn, amp_clean, n_bins=n_bins)

    return float(mi_clean), float(mi_raw), phi_gn, resid
