# NullPAC-GN (`nullpac`)

**Gauss-Newton Harmonic Nullspace Projection for Artifact-Free Phase-Amplitude Coupling (PAC)** in pure NumPy/SciPy.

Nonsinusoidal slow oscillations (such as sawtooth, arc-shaped, or sharp-transient theta/delta waves) generate high-order phase-locked harmonics that leak into the fast oscillation band (`high_band`) and produce spurious Phase-Amplitude Coupling (PAC). Under realistic slow-wave frequency modulation (FM drift), static harmonic subtraction fails because bandpass + Hilbert phase estimates $\phi^{(0)}(t)$ suffer from passband harmonic ripple and filter/drift phase errors—leaving residual harmonic energy that multiplies at harmonic order $m$.

**NullPAC-GN** jointly refines the slow phase trajectory $\phi(t)$ on a smooth low-frequency trigonometric manifold $S(t)$ via damped Gauss-Newton steps and projects the signal onto the orthogonal complement of the harmonic manifold $B(\phi)$ prior to extracting the fast envelope and computing the Tort Modulation Index.

---

## Quickstart

```python
import numpy as np
from nullpac import nullpac_mi

mi_clean, mi_raw, phi_gn, resid = nullpac_mi(sig, fs=1000.0, low_band=(4, 9), high_band=(55, 90))
```

### Installation

```bash
git clone https://github.com/jerepe244-coder/nullpac.git
cd nullpac
pip install -e .
```

For benchmarks, plotting, and tests:

```bash
pip install -e ".[dev]"
pytest -v
python scripts/run_benchmarks.py
```

---

## Mathematical Formulation

1. **Zero-phase initialization & slow-drift projection:**
   Given a 1D signal $x \in \mathbb{R}^N$ sampled at $f_s$, extract the initial slow phase $\phi^{(0)}(t)$ via a zero-phase 4th-order Butterworth bandpass filter (`sosfiltfilt` with odd-reflection boundary padding) over `low_band` and an odd-reflect-padded Hilbert transform. Standardize the working signal $\tilde{x} = (x - \bar{x}) / \sigma_x$. Detrend $\phi^{(0)}$ linearly and project its nonlinear phase deviation onto the orthonormal DCT-II slow-drift trigonometric basis $S \in \mathbb{R}^{N \times K_{\text{spline}}}$ ($S^\top S = I_K$):

   $$\phi \leftarrow \ell(t) + S S^\top \bigl(\phi^{(0)} - \ell(t)\bigr)$$

2. **Harmonic design matrix and derivative:**
   At phase $\phi$, construct the $M_{\text{harm}}$-order harmonic basis $B(\phi) \in \mathbb{R}^{N \times (1 + 2M_{\text{harm}})}$ and its analytical phase derivative $B'(\phi)$:

   $$B(\phi) = \bigl[\mathbf{1},\; \cos\phi,\; \dots,\; \cos(M\phi),\; \sin\phi,\; \dots,\; \sin(M\phi)\bigr]$$

3. **Damped Gauss-Newton refinement ($n_{\text{iter}} = 3$):**
   In each iteration, solve the harmonic least-squares problem, form the residual $r$, compute the Jacobian $J$ with respect to slow-drift coefficients $\alpha \in \mathbb{R}^{K_{\text{spline}}}$, and update $\phi$:

   $$\hat{\theta} = B(\phi)^+ \tilde{x}, \qquad r = \tilde{x} - B(\phi)\hat{\theta}$$

   $$J = \operatorname{diag}\bigl(B'(\phi)\hat{\theta}\bigr) S, \qquad \phi \leftarrow \phi + \eta\, S\bigl(J^\top J + \lambda I\bigr)^{-1} J^\top r$$

4. **Orthogonal nullspace projection & Tort MI:**
   At the converged phase $\phi_{\text{GN}}$, project out all slow harmonics:

   $$x_\perp = \bigl(I - B(\phi_{\text{GN}}) B(\phi_{\text{GN}})^+\bigr)(x - \bar{x})$$

   Extract the `high_band` amplitude envelope $A_{\text{clean}}(t)$ of $x_\perp$ and evaluate the normalized Kullback-Leibler Modulation Index (Tort et al., 2010) across $N_{\text{bins}} = 18$ phase bins using $\phi_{\text{GN}}$.

---

## Mechanism & Benchmark Results (Gates 1–3)

Evaluated on 10 s signals at $f_s = 1000\text{ Hz}$ (`low_band=(4, 9)`, `high_band=(55, 90)`, $M_{\text{harm}}=25$, $K_{\text{spline}}=40$, $n_{\text{bins}}=18$, $n_{\text{iter}}=3$, $\eta=0.8$, $\lambda=10^{-4}$) with instantaneous slow-wave frequency $f_{\text{inst}}(t) = 6.0 + 1.0\sin(2\pi \cdot 0.2t)\text{ Hz}$, additive white noise $\sigma = 0.05$, and genuine 70 Hz gamma bursts.

![NullPAC-GN Mechanism](outputs/fig1_nullpac_mechanism.png)

### Summary Table (Gates 1–3 & CPU Wall-Clock Time)

| Benchmark / Metric | Tort MI | dMI (FiNN) | NullPAC Static ($n_{\text{iter}}=0$) | **NullPAC-GN ($n_{\text{iter}}=3$)** | Gate Criterion |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Gate 1 — Sharp Sawtooth FP** (15 harm., PAC = 0) | `0.166277` | `0.144441` | `0.014832` | **`0.000468`** (**355.26x** atten.) | `PASS` (`< 0.002`, $\ge 200\times$) |
| **Gate 2 — True 70 Hz Gamma PAC** | `0.074664` | `0.075217` | `0.075592` | **`0.075503`** (**101.12%** pres.) | `PASS` ($\ge 80\%$ preserved) |
| **Gate 2 — CPU Time (median ms, 10k samples)** | `14.909 ms` | `11.845 ms` | `44.673 ms` | **`160.279 ms`** | Reported (`mean 176.6 ms`) |
| **Gate 3a — Mixed Superposition** (Sawtooth + 70 Hz PAC; clean ref = `0.072080`) | `0.099707` | `0.110176` | `0.073386` | **`0.066723`** (ratio **`0.9257`**) | `PASS` ($0.75 \le \text{ratio} \le 1.25$) |
| **Gate 3b — Noise Sweep** ($\sigma \in [0.02, 0.25]$) | FP up to `0.1744` | FP up to `0.1495` | FP up to `0.0228` | **max FP `0.000761`**, **min pres `99.72%`** | `PASS` (FP `< 0.002`, pres $\ge 80\%$) |
| **Gate 3b — Fast Drift** ($6.0 + 1.5\sin(2\pi \cdot 0.6t)$ Hz) | FP `0.144351` | FP `0.135846` | FP `0.067632` | **FP `0.000602` (`239.62x`)**, **pres `101.14%`** | `PASS` (FP `< 0.002`, $\ge 200\times$, $\ge 80\%$) |

![Gates 1-3 Benchmark Summary](outputs/fig2_nullpac_gates.png)

---

## Real-World Validation (PhysioNet EEG)

Evaluated on public human EEG recordings from the **PhysioNet EEG Motor Movement/Imagery Dataset** (`eegmmidb v1.0.0`, Schalk et al., 2004; Subject `S001`, 64 channels at `fs = 160 Hz`): `S001R01.edf` (eyes open, 1.22 MB) and `S001R02.edf` (eyes closed, 1.22 MB). Reproduce with:

```bash
python scripts/run_real_validation.py
```

| Real EEG Recording / Window | Band Pair (Hz) | `M_harm` | Tort MI (`mi_raw`) | dMI (`FiNN`) | NullPAC Static | **NullPAC-GN** | Ratio / Preservation | CPU Median (GN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`S001R01` `O2..` `[30–40 s]`** (eyes open, 1,600 samples) | `2–6 → 16–45` | `12` | `0.004379` | `0.002708` | `0.004244` | **`0.001116`** | **3.92x** atten. (`25.48%`) | `18.874 ms` |
| **`S001R01` `T9..` `[0–60 s]`** (eyes open, 9,600 samples) | `1.5–5 → 15–45` | `12` | `0.001889` | `0.001553` | `0.001866` | **`0.000264`** | **7.16x** atten. (`13.98%`) | `84.821 ms` |
| **`S001R02` `Fpz.` `[0–30 s]`** (eyes closed, 4,800 samples) | `8–13 → 18–45` | `6` | `0.000705` | `0.000543` | `0.000706` | **`0.000239`** | **2.95x** atten. (`33.90%`) | `32.018 ms` |
| **`S001R02` `Oz..` `[10–20 s]`** (eyes closed alpha, 1,600 samples) | `8–13 → 18–45` | `6` | `0.000251` | `0.000059` | `0.000203` | **`0.000186`** | **1.35x** atten. (`74.00%`) | `17.061 ms` |
| **`S001R02` `Oz..` + 52 Hz PAC** (5 × 10 s real EEG windows mean) | `8–13 → 40–65` | `6` | `0.040912` | `0.041348` | `0.040553` | **`0.038668`** | **94.31%** preserved | `17.226 ms` |

![Real-World PhysioNet EEG Validation](outputs/fig3_nullpac_real_data.png)

---

## Honest Scope & Identifiability Limitation

NullPAC-GN removes **every waveform component that is a deterministic periodic function $h(\phi(t))$ of the slow phase** up to harmonic order $M_{\text{harm}}$. This is precisely what makes it eliminate nonsinusoidal sawtooth/arc harmonics cleanly without bandpass distortion.

However, **if a physiological signal contains fast spikes or transients that are 100% phase-locked to a fixed slow phase $\phi_0$ with zero cycle-to-cycle jitter or frequency mismatch** (e.g., an identical transient repeating at the exact same phase every cycle within the bandwidth $M_{\text{harm}} f_{\text{slow}}$), those transients belong to $\operatorname{span}(B(\phi))$ and **will be projected out alongside nonsinusoidal harmonics**. In contrast, genuine gamma/high-frequency bursts whose carrier frequency $f_{\text{fast}}$ is incommensurate with $f_{\text{slow}}$ (or exhibits cycle-to-cycle phase jitter / lies above $M_{\text{harm}} f_{\text{slow}}$) remain orthogonal to $B(\phi)$ and are preserved (~101% in Gate 2).

---

## License

MIT License — see [LICENSE](LICENSE).
