"""Run NullPAC-GN Gates 1-3 benchmarks, CPU timings, and generate publication figures."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal

from nullpac import classical_tort_mi, dmi_finn, nullpac_mi, static_nullpac_mi
from nullpac.core import _analytic_signal, _bandpass_zero_phase

FS = 1000.0
DURATION = 10.0
N_SAMPLES = int(FS * DURATION)
LOW_BAND = (4.0, 9.0)
HIGH_BAND = (55.0, 90.0)
M_HARM = 25
K_SPLINE = 40
N_BINS = 18
N_ITER = 3
ETA = 0.8
RIDGE = 1e-4
SIGMA_BASE = 0.05


def fm_phase(t: np.ndarray, f0: float = 6.0, df: float = 1.0, f_mod: float = 0.2) -> np.ndarray:
    """Exact analytic integral of f_inst(t) = f0 + df * sin(2*pi*f_mod*t)."""
    return 2.0 * np.pi * (
        f0 * t + (df / (2.0 * np.pi * f_mod)) * (1.0 - np.cos(2.0 * np.pi * f_mod * t))
    )


def sawtooth_fm(phi: np.ndarray, n_harm: int = 15) -> np.ndarray:
    """Sharp sawtooth with n_harm harmonics: sum_{m=1}^M sin(m*phi)/m."""
    m = np.arange(1, n_harm + 1, dtype=np.float64)
    return np.sum(np.sin(phi[:, None] * m[None, :]) / m[None, :], axis=1)


def gamma_pac_burst(
    t: np.ndarray,
    phi: np.ndarray,
    f_gamma: float = 70.0,
    amp: float = 0.25,
    depth: float = 0.9,
    pref_phase: float = 0.0,
) -> np.ndarray:
    """Genuine 70 Hz gamma burst amplitude-modulated by slow phase."""
    env = amp * 0.5 * (1.0 + depth * np.cos(phi - pref_phase))
    return env * np.sin(2.0 * np.pi * f_gamma * t)


def evaluate_all_methods(sig: np.ndarray) -> dict[str, float]:
    """Evaluate Tort, dMI, static NullPAC, and NullPAC-GN on a single signal."""
    mi_gn, mi_raw, _, _ = nullpac_mi(
        sig,
        fs=FS,
        low_band=LOW_BAND,
        high_band=HIGH_BAND,
        M_harm=M_HARM,
        K_spline=K_SPLINE,
        n_bins=N_BINS,
        n_iter=N_ITER,
        eta=ETA,
        ridge=RIDGE,
    )
    mi_static = static_nullpac_mi(
        sig, fs=FS, low_band=LOW_BAND, high_band=HIGH_BAND, M_harm=M_HARM, n_bins=N_BINS
    )
    mi_dmi = dmi_finn(sig, fs=FS, low_band=LOW_BAND, high_band=HIGH_BAND, n_bins=N_BINS)
    return {
        "tort": float(mi_raw),
        "dmi": float(mi_dmi),
        "nullpac_static": float(mi_static),
        "nullpac_gn": float(mi_gn),
    }


def benchmark_cpu_ms(fn: Callable[[], float], n_warmup: int = 2, n_runs: int = 20) -> dict[str, float]:
    """Measure CPU wall-clock execution time in milliseconds."""
    for _ in range(n_warmup):
        fn()
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "std_ms": float(np.std(arr)),
    }


def make_fig1_mechanism(
    t: np.ndarray,
    sig_saw: np.ndarray,
    resid_gn: np.ndarray,
    resid_static: np.ndarray,
    out_path: Path,
) -> None:
    """Plot time-domain waveform/residual and Welch PSD before vs after NullPAC-GN."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    # Panel A: Time-domain zoom (3.0 s to 4.0 s) + high-band envelope
    mask = (t >= 3.0) & (t <= 4.0)
    t_zoom = t[mask]
    hilb_pad = int(round(0.5 * FS))
    env_raw = np.abs(_analytic_signal(_bandpass_zero_phase(sig_saw, FS, HIGH_BAND), pad=hilb_pad))
    env_gn = np.abs(_analytic_signal(_bandpass_zero_phase(resid_gn, FS, HIGH_BAND), pad=hilb_pad))

    ax1.plot(t_zoom, sig_saw[mask], color="#334155", lw=1.35, label="Sharp sawtooth (15 harmonics)")
    ax1.plot(t_zoom, resid_gn[mask], color="#0284c7", lw=1.1, alpha=0.92, label="NullPAC-GN orthogonal residual $x_\\perp$")
    ax1.plot(t_zoom, env_raw[mask] * 3.0, color="#dc2626", lw=1.2, ls="--", label="Raw 55–90 Hz envelope ($\\times 3$)")
    ax1.plot(t_zoom, env_gn[mask] * 3.0, color="#0d9488", lw=1.2, ls="-.", label="Residual 55–90 Hz envelope ($\\times 3$)")
    ax1.set_title("A. Sawtooth Nullspace Projection (1.0 s Window)", fontweight="bold", pad=10)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude (a.u.)")
    ax1.set_xlim(3.0, 4.0)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True, framealpha=0.92)

    # Panel B: Welch PSD (0-120 Hz)
    nperseg = 2048
    freqs, psd_raw = sp_signal.welch(sig_saw, fs=FS, nperseg=nperseg)
    _, psd_static = sp_signal.welch(resid_static, fs=FS, nperseg=nperseg)
    _, psd_gn = sp_signal.welch(resid_gn, fs=FS, nperseg=nperseg)

    f_mask = freqs <= 120.0
    eps = 1e-16
    ax2.axvspan(LOW_BAND[0], LOW_BAND[1], color="#f59e0b", alpha=0.14, label="Low band (4–9 Hz)")
    ax2.axvspan(HIGH_BAND[0], HIGH_BAND[1], color="#0d9488", alpha=0.12, label="High band (55–90 Hz)")
    ax2.plot(freqs[f_mask], 10.0 * np.log10(psd_raw[f_mask] + eps), color="#334155", lw=1.35, label="Raw sawtooth PSD")
    ax2.plot(freqs[f_mask], 10.0 * np.log10(psd_static[f_mask] + eps), color="#d97706", lw=1.1, alpha=0.85, label="Static NullPAC ($n_{\\mathrm{iter}}=0$)")
    ax2.plot(freqs[f_mask], 10.0 * np.log10(psd_gn[f_mask] + eps), color="#0284c7", lw=1.35, label="NullPAC-GN ($n_{\\mathrm{iter}}=3$)")

    noise_floor_db = 10.0 * np.log10((SIGMA_BASE**2) / (FS / 2.0) + eps)
    ax2.axhline(noise_floor_db, color="#64748b", lw=1.0, ls=":", label="White noise floor ($\\sigma=0.05$)")
    ax2.set_title("B. Power Spectral Density Before vs. After Projection", fontweight="bold", pad=10)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("PSD (dB/Hz)")
    ax2.set_xlim(0.0, 120.0)
    ax2.set_ylim(-95.0, 5.0)
    ax2.legend(loc="upper right", fontsize=8.0, ncol=2, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_gates(metrics: dict, out_path: Path) -> None:
    """Plot 2x2 summary across Gates 1-3 comparing Tort, dMI, static NullPAC, and NullPAC-GN."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    methods = ["tort", "dmi", "nullpac_static", "nullpac_gn"]
    labels = ["Tort MI", "dMI (FiNN)", "NullPAC Static", "NullPAC-GN"]
    colors = ["#64748b", "#f59e0b", "#d97706", "#0284c7"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=300)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Gate 1: False positive (log scale)
    g1 = metrics["gate1_false_positive"]
    vals1 = [max(g1["methods"][m], 1e-6) for m in methods]
    bars1 = ax1.bar(labels, vals1, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_yscale("log")
    ax1.axhline(0.002, color="#dc2626", ls="--", lw=1.2, label="Gate 1 ceiling (MI = 0.002)")
    ax1.set_ylim(1e-4, 0.5)
    ax1.set_ylabel("Modulation Index (log scale)")
    ax1.set_title(
        f"Gate 1: Sharp Sawtooth False Positive ({g1['attenuation_vs_tort']:.0f}x attenuation)",
        fontweight="bold",
        pad=10,
    )
    for bar, val in zip(bars1, [g1["methods"][m] for m in methods]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(val, 1e-4) * 1.25,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Gate 2: True PAC preservation + CPU time
    g2 = metrics["gate2_true_pac"]
    vals2 = [g2["methods"][m] for m in methods]
    timings = [g2["cpu_time_ms"][m]["median_ms"] for m in methods]
    bars2 = ax2.bar(labels, vals2, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.6)
    ax2.axhline(0.80 * g2["methods"]["tort"], color="#0d9488", ls="--", lw=1.2, label="80% Tort preservation floor")
    ax2.set_ylim(0.0, max(vals2) * 1.32)
    ax2.set_ylabel("Modulation Index")
    ax2.set_title(
        f"Gate 2: True 70 Hz PAC ({g2['preservation_pct']:.1f}% preserved, {g2['cpu_time_ms']['nullpac_gn']['median_ms']:.1f} ms)",
        fontweight="bold",
        pad=10,
    )
    for bar, val, ms in zip(bars2, vals2, timings):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.002,
            f"{val:.4f}\n({ms:.1f} ms)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Gate 3a: Mixed superposition vs clean ground-truth reference
    g3a = metrics["gate3_extreme_stress"]["mixed_superposition"]
    vals3 = [g3a["methods"][m] for m in methods]
    ref_mi = g3a["clean_reference_tort"]
    bars3 = ax3.bar(labels, vals3, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.6)
    ax3.axhline(ref_mi, color="#0d9488", ls="--", lw=1.4, label=f"Clean PAC reference ({ref_mi:.4f})")
    ax3.set_ylim(0.0, max(vals3) * 1.25)
    ax3.set_ylabel("Modulation Index")
    ax3.set_title(
        f"Gate 3a: Sawtooth + Gamma Superposition (ratio = {g3a['recovery_ratio_vs_clean']:.3f})",
        fontweight="bold",
        pad=10,
    )
    for bar, val in zip(bars3, vals3):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.002,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    ax3.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Gate 3b: Noise sweep sigma in [0.02, 0.25] + fast drift annotation
    sweep = metrics["gate3_extreme_stress"]["noise_sweep"]
    sigmas = [row["sigma"] for row in sweep]
    fp_tort = [row["fp_tort"] for row in sweep]
    fp_gn = [row["fp_nullpac_gn"] for row in sweep]
    pres_pct = [row["preservation_pct"] for row in sweep]

    ax4_r = ax4.twinx()
    ax4_r.spines["top"].set_visible(False)

    l1, = ax4.plot(sigmas, fp_tort, "o--", color="#64748b", lw=1.4, label="FP Tort MI")
    l2, = ax4.plot(sigmas, fp_gn, "s-", color="#0284c7", lw=1.8, label="FP NullPAC-GN MI")
    ax4.axhline(0.002, color="#dc2626", ls=":", lw=1.1, label="FP ceiling (0.002)")
    ax4.set_ylim(-0.005, max(fp_tort) * 1.18)
    ax4.set_xlabel("Additive White Noise $\\sigma$")
    ax4.set_ylabel("False-Positive MI")

    l3, = ax4_r.plot(sigmas, pres_pct, "^-", color="#0d9488", lw=1.6, label="True PAC preserved (%)")
    ax4_r.axhline(80.0, color="#0d9488", ls=":", lw=1.0, alpha=0.7)
    ax4_r.set_ylim(70.0, 112.0)
    ax4_r.set_ylabel("True PAC Preservation (%)", color="#0d9488")
    ax4_r.tick_params(axis="y", colors="#0d9488")

    fd = metrics["gate3_extreme_stress"]["fast_drift"]
    ax4.set_title(
        f"Gate 3b: Noise Sweep & Fast Drift (0.6 Hz: FP {fd['fp_attenuation_vs_tort']:.0f}x, {fd['pac_preservation_pct']:.1f}%)",
        fontweight="bold",
        pad=10,
    )
    lines = [l1, l2, l3]
    ax4.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.2, frameon=True)

    fig.tight_layout(h_pad=2.8, w_pad=2.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    t = np.arange(N_SAMPLES, dtype=np.float64) / FS
    phi_slow = fm_phase(t, f0=6.0, df=1.0, f_mod=0.2)
    saw = sawtooth_fm(phi_slow, n_harm=15)
    gamma = gamma_pac_burst(t, phi_slow, f_gamma=70.0, amp=0.25, depth=0.9, pref_phase=0.0)

    rng = np.random.default_rng(42)
    noise_g1 = rng.normal(0.0, SIGMA_BASE, size=N_SAMPLES)
    noise_g2 = rng.normal(0.0, SIGMA_BASE, size=N_SAMPLES)
    noise_g3 = rng.normal(0.0, SIGMA_BASE, size=N_SAMPLES)

    # Gate 1: False positive (sawtooth)
    sig_g1 = saw + noise_g1
    g1_methods = evaluate_all_methods(sig_g1)
    _, _, _, resid_gn_g1 = nullpac_mi(
        sig_g1, FS, LOW_BAND, HIGH_BAND, M_HARM, K_SPLINE, N_BINS, N_ITER, ETA, RIDGE
    )
    _, _, _, resid_st_g1 = nullpac_mi(
        sig_g1, FS, LOW_BAND, HIGH_BAND, M_HARM, 0, N_BINS, 0, ETA, RIDGE
    )
    g1_atten = g1_methods["tort"] / max(g1_methods["nullpac_gn"], 1e-12)
    g1_pass = bool(g1_atten >= 200.0 and g1_methods["nullpac_gn"] < 0.002)

    # Gate 2: True PAC + CPU wall-clock speed
    sig_g2 = np.sin(phi_slow) + gamma + noise_g2
    g2_methods = evaluate_all_methods(sig_g2)
    g2_pres_pct = 100.0 * g2_methods["nullpac_gn"] / g2_methods["tort"]
    cpu_timings = {
        "tort": benchmark_cpu_ms(lambda: classical_tort_mi(sig_g2, FS, LOW_BAND, HIGH_BAND, N_BINS)),
        "dmi": benchmark_cpu_ms(lambda: dmi_finn(sig_g2, FS, LOW_BAND, HIGH_BAND, N_BINS)),
        "nullpac_static": benchmark_cpu_ms(
            lambda: static_nullpac_mi(sig_g2, FS, LOW_BAND, HIGH_BAND, M_HARM, N_BINS)
        ),
        "nullpac_gn": benchmark_cpu_ms(
            lambda: nullpac_mi(sig_g2, FS, LOW_BAND, HIGH_BAND, M_HARM, K_SPLINE, N_BINS, N_ITER, ETA, RIDGE)[0]
        ),
    }
    g2_pass = bool(g2_pres_pct >= 80.0)

    # Gate 3a: Mixed superposition (sharp sawtooth + genuine 70 Hz PAC)
    sig_g3_mix = saw + gamma + noise_g3
    sig_g3_ref = np.sin(phi_slow) + gamma + noise_g3
    g3a_methods = evaluate_all_methods(sig_g3_mix)
    ref_tort = classical_tort_mi(sig_g3_ref, FS, LOW_BAND, HIGH_BAND, N_BINS)
    recovery_ratio = g3a_methods["nullpac_gn"] / ref_tort
    g3a_pass = bool(
        0.75 <= recovery_ratio <= 1.25
        and abs(g3a_methods["nullpac_gn"] - ref_tort) < abs(g3a_methods["tort"] - ref_tort)
    )

    # Gate 3b: Noise sweep + fast frequency drift
    sigmas = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25]
    noise_sweep = []
    for idx, sigma in enumerate(sigmas):
        n_fp = np.random.default_rng(100 + idx).normal(0.0, sigma, size=N_SAMPLES)
        n_pac = np.random.default_rng(200 + idx).normal(0.0, sigma, size=N_SAMPLES)
        res_fp = evaluate_all_methods(saw + n_fp)
        res_pac = evaluate_all_methods(np.sin(phi_slow) + gamma + n_pac)
        noise_sweep.append({
            "sigma": float(sigma),
            "fp_tort": res_fp["tort"],
            "fp_dmi": res_fp["dmi"],
            "fp_nullpac_static": res_fp["nullpac_static"],
            "fp_nullpac_gn": res_fp["nullpac_gn"],
            "fp_attenuation_vs_tort": res_fp["tort"] / max(res_fp["nullpac_gn"], 1e-12),
            "pac_tort": res_pac["tort"],
            "pac_nullpac_gn": res_pac["nullpac_gn"],
            "preservation_pct": 100.0 * res_pac["nullpac_gn"] / res_pac["tort"],
        })

    phi_fast = fm_phase(t, f0=6.0, df=1.5, f_mod=0.6)
    saw_fast = sawtooth_fm(phi_fast, n_harm=15)
    gamma_fast = gamma_pac_burst(t, phi_fast, f_gamma=70.0, amp=0.25, depth=0.9, pref_phase=0.0)
    noise_fd = np.random.default_rng(300).normal(0.0, SIGMA_BASE, size=N_SAMPLES)
    fd_fp = evaluate_all_methods(saw_fast + noise_fd)
    fd_pac = evaluate_all_methods(np.sin(phi_fast) + gamma_fast + noise_fd)
    fd_atten = fd_fp["tort"] / max(fd_fp["nullpac_gn"], 1e-12)
    fd_pres = 100.0 * fd_pac["nullpac_gn"] / fd_pac["tort"]

    g3b_pass = bool(
        all(row["fp_nullpac_gn"] < 0.002 and row["preservation_pct"] >= 80.0 for row in noise_sweep)
        and fd_fp["nullpac_gn"] < 0.002
        and fd_atten >= 200.0
        and fd_pres >= 80.0
    )
    g3_pass = bool(g3a_pass and g3b_pass)
    all_pass = bool(g1_pass and g2_pass and g3_pass)

    metrics = {
        "config": {
            "fs_hz": FS,
            "duration_s": DURATION,
            "low_band_hz": list(LOW_BAND),
            "high_band_hz": list(HIGH_BAND),
            "M_harm": M_HARM,
            "K_spline": K_SPLINE,
            "n_bins": N_BINS,
            "n_iter": N_ITER,
            "eta": ETA,
            "ridge": RIDGE,
            "sigma_base": SIGMA_BASE,
        },
        "gate1_false_positive": {
            "methods": g1_methods,
            "attenuation_vs_tort": float(g1_atten),
            "pass": g1_pass,
        },
        "gate2_true_pac": {
            "methods": g2_methods,
            "preservation_pct": float(g2_pres_pct),
            "cpu_time_ms": cpu_timings,
            "pass": g2_pass,
        },
        "gate3_extreme_stress": {
            "mixed_superposition": {
                "methods": g3a_methods,
                "clean_reference_tort": float(ref_tort),
                "recovery_ratio_vs_clean": float(recovery_ratio),
                "pass": g3a_pass,
            },
            "noise_sweep": noise_sweep,
            "fast_drift": {
                "f_inst_hz": "6.0 + 1.5*sin(2*pi*0.6*t)",
                "fp_methods": fd_fp,
                "fp_attenuation_vs_tort": float(fd_atten),
                "pac_methods": fd_pac,
                "pac_preservation_pct": float(fd_pres),
                "pass": g3b_pass,
            },
            "pass": g3_pass,
        },
        "GATES": {
            "GATE_1_FALSE_POSITIVE": {
                "PASS": g1_pass,
                "mi_tort": round(g1_methods["tort"], 6),
                "mi_dmi": round(g1_methods["dmi"], 6),
                "mi_nullpac_static": round(g1_methods["nullpac_static"], 6),
                "mi_nullpac_gn": round(g1_methods["nullpac_gn"], 6),
                "attenuation_vs_tort": round(g1_atten, 2),
                "criterion": "mi_nullpac_gn < 0.002 and attenuation >= 200x",
            },
            "GATE_2_TRUE_PAC_AND_SPEED": {
                "PASS": g2_pass,
                "mi_tort": round(g2_methods["tort"], 6),
                "mi_dmi": round(g2_methods["dmi"], 6),
                "mi_nullpac_static": round(g2_methods["nullpac_static"], 6),
                "mi_nullpac_gn": round(g2_methods["nullpac_gn"], 6),
                "preservation_pct": round(g2_pres_pct, 2),
                "cpu_median_ms": {k: round(v["median_ms"], 3) for k, v in cpu_timings.items()},
                "criterion": "preservation_pct >= 80.0%",
            },
            "GATE_3_EXTREME_STRESS": {
                "PASS": g3_pass,
                "mixed_recovery_ratio": round(recovery_ratio, 4),
                "noise_sweep_max_fp_gn": round(max(r["fp_nullpac_gn"] for r in noise_sweep), 6),
                "noise_sweep_min_preservation_pct": round(min(r["preservation_pct"] for r in noise_sweep), 2),
                "fast_drift_fp_gn": round(fd_fp["nullpac_gn"], 6),
                "fast_drift_attenuation_vs_tort": round(fd_atten, 2),
                "fast_drift_preservation_pct": round(fd_pres, 2),
                "criterion": "0.75 <= mixed_ratio <= 1.25, noise_sweep FP < 0.002 & pres >= 80%, fast_drift FP < 0.002 & atten >= 200x & pres >= 80%",
            },
            "ALL_PASS": all_pass,
        },
    }

    (out_dir / "benchmark_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    make_fig1_mechanism(t, sig_g1, resid_gn_g1, resid_st_g1, out_dir / "fig1_nullpac_mechanism.png")
    make_fig2_gates(metrics, out_dir / "fig2_nullpac_gates.png")

    print(json.dumps(metrics["GATES"], indent=2))
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
