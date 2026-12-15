"""Unit tests for NullPAC-GN and baseline PAC estimators."""

from __future__ import annotations

import numpy as np
import pytest

from nullpac import (
    classical_tort_mi,
    dmi_finn,
    nullpac_mi,
    static_nullpac_mi,
    tort_mi,
)
from nullpac.core import _harmonic_basis


def _fm_phase(t: np.ndarray, f0: float = 6.0, df: float = 1.0, f_mod: float = 0.2) -> np.ndarray:
    return 2.0 * np.pi * (f0 * t + (df / (2.0 * np.pi * f_mod)) * (1.0 - np.cos(2.0 * np.pi * f_mod * t)))


def _sawtooth_fm(phi: np.ndarray, n_harm: int = 15) -> np.ndarray:
    m = np.arange(1, n_harm + 1, dtype=np.float64)
    return np.sum(np.sin(phi[:, None] * m[None, :]) / m[None, :], axis=1)


def _gamma_pac_burst(
    t: np.ndarray,
    phi: np.ndarray,
    f_gamma: float = 70.0,
    amp: float = 0.25,
    depth: float = 0.9,
    pref_phase: float = 0.0,
) -> np.ndarray:
    env = amp * 0.5 * (1.0 + depth * np.cos(phi - pref_phase))
    return env * np.sin(2.0 * np.pi * f_gamma * t)


def test_return_types_shapes_and_bounds() -> None:
    rng = np.random.default_rng(0)
    fs = 1000.0
    t = np.arange(5000) / fs
    sig = np.sin(2.0 * np.pi * 6.0 * t) + 0.05 * rng.normal(size=t.size)

    mi_clean, mi_raw, phi_gn, resid = nullpac_mi(sig, fs, (4.0, 9.0), (55.0, 90.0))

    assert isinstance(mi_clean, float)
    assert isinstance(mi_raw, float)
    assert np.isfinite(mi_clean) and 0.0 <= mi_clean <= 1.0
    assert np.isfinite(mi_raw) and 0.0 <= mi_raw <= 1.0
    assert phi_gn.shape == sig.shape
    assert resid.shape == sig.shape
    assert np.all(np.isfinite(phi_gn))
    assert np.all(np.isfinite(resid))


def test_orthogonal_projection_exactness() -> None:
    rng = np.random.default_rng(1)
    fs = 1000.0
    t = np.arange(4000) / fs
    phi = _fm_phase(t)
    sig = _sawtooth_fm(phi, n_harm=12) + 0.05 * rng.normal(size=t.size)

    _, _, phi_gn, resid = nullpac_mi(sig, fs, (4.0, 9.0), (55.0, 90.0), M_harm=25)
    basis, _, _, _ = _harmonic_basis(phi_gn, 25)
    proj_norm = np.linalg.norm(basis.T @ resid) / (np.linalg.norm(basis, ord="fro") * np.linalg.norm(resid) + 1e-12)
    assert proj_norm < 1e-8


def test_scale_invariance() -> None:
    rng = np.random.default_rng(2)
    fs = 1000.0
    t = np.arange(4000) / fs
    phi = _fm_phase(t)
    sig = np.sin(phi) + _gamma_pac_burst(t, phi) + 0.05 * rng.normal(size=t.size)

    mi_c1, mi_r1, phi1, res1 = nullpac_mi(sig, fs, (4.0, 9.0), (55.0, 90.0))
    mi_c2, mi_r2, phi2, res2 = nullpac_mi(sig * 1e-5, fs, (4.0, 9.0), (55.0, 90.0))
    mi_c3, mi_r3, phi3, res3 = nullpac_mi(sig * 1e4, fs, (4.0, 9.0), (55.0, 90.0))

    assert np.isclose(mi_c1, mi_c2, rtol=1e-10, atol=1e-12)
    assert np.isclose(mi_c1, mi_c3, rtol=1e-10, atol=1e-12)
    assert np.isclose(mi_r1, mi_r2, rtol=1e-10, atol=1e-12)
    assert np.allclose(phi1, phi2, rtol=1e-10, atol=1e-12)
    assert np.allclose(res1 * 1e4, res3, rtol=1e-8, atol=1e-8)


def test_constant_and_zero_signal_handling() -> None:
    fs = 1000.0
    zeros = np.zeros(2000)
    const = np.full(2000, 3.14)

    for arr in (zeros, const):
        mi_c, mi_r, phi_gn, resid = nullpac_mi(arr, fs, (4.0, 9.0), (55.0, 90.0))
        assert mi_c == 0.0
        assert mi_r == 0.0
        assert np.all(phi_gn == 0.0)
        assert np.all(resid == 0.0)
        assert classical_tort_mi(arr, fs, (4.0, 9.0), (55.0, 90.0)) == 0.0
        assert dmi_finn(arr, fs, (4.0, 9.0), (55.0, 90.0)) == 0.0


def test_static_nullpac_matches_zero_iter() -> None:
    rng = np.random.default_rng(3)
    fs = 1000.0
    t = np.arange(4000) / fs
    phi = _fm_phase(t)
    sig = _sawtooth_fm(phi) + 0.05 * rng.normal(size=t.size)

    mi_static = static_nullpac_mi(sig, fs, (4.0, 9.0), (55.0, 90.0), M_harm=25, n_bins=18)
    mi_zero_it, _, _, _ = nullpac_mi(
        sig, fs, (4.0, 9.0), (55.0, 90.0), M_harm=25, K_spline=40, n_bins=18, n_iter=0
    )
    assert np.isclose(mi_static, mi_zero_it, rtol=1e-12, atol=1e-12)


def test_gate1_sawtooth_false_positive_suppression() -> None:
    rng = np.random.default_rng(42)
    fs = 1000.0
    t = np.arange(int(10.0 * fs)) / fs
    phi = _fm_phase(t)
    sig = _sawtooth_fm(phi, n_harm=15) + rng.normal(0.0, 0.05, size=t.size)

    mi_clean, mi_raw, _, _ = nullpac_mi(sig, fs, (4.0, 9.0), (55.0, 90.0))
    attenuation = mi_raw / max(mi_clean, 1e-12)

    assert mi_raw > 0.05
    assert mi_clean < 0.002
    assert attenuation >= 200.0


def test_gate2_true_pac_preservation() -> None:
    rng = np.random.default_rng(42)
    fs = 1000.0
    t = np.arange(int(10.0 * fs)) / fs
    phi = _fm_phase(t)
    sig = np.sin(phi) + _gamma_pac_burst(t, phi) + rng.normal(0.0, 0.05, size=t.size)

    mi_clean, mi_raw, _, _ = nullpac_mi(sig, fs, (4.0, 9.0), (55.0, 90.0))
    preservation = mi_clean / mi_raw

    assert mi_raw > 0.02
    assert preservation >= 0.80


def test_baselines_consistency_and_validation() -> None:
    rng = np.random.default_rng(42)
    fs = 1000.0
    t = np.arange(int(10.0 * fs)) / fs
    phi = _fm_phase(t)
    sig_pac = np.sin(phi) + _gamma_pac_burst(t, phi) + rng.normal(0.0, 0.05, size=t.size)
    sig_noise = rng.normal(0.0, 0.05, size=t.size)

    mi_tort = classical_tort_mi(sig_pac, fs, (4.0, 9.0), (55.0, 90.0))
    _, mi_raw, _, _ = nullpac_mi(sig_pac, fs, (4.0, 9.0), (55.0, 90.0))
    assert np.isclose(mi_tort, mi_raw, rtol=1e-12, atol=1e-12)

    mi_dmi_pac = dmi_finn(sig_pac, fs, (4.0, 9.0), (55.0, 90.0))
    mi_dmi_noise = dmi_finn(sig_noise, fs, (4.0, 9.0), (55.0, 90.0))
    assert mi_dmi_pac > 0.01
    assert mi_dmi_noise < 0.002

    with pytest.raises(ValueError):
        tort_mi(np.array([0.0, 1.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        nullpac_mi(sig_noise, fs, (4.0, 9.0), (55.0, 600.0))
