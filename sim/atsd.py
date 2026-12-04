# -*- coding: utf-8 -*-
"""ATSD: Adaptive Tap-Shrinkage DFT channel estimator (proposed method).

Pipeline
  1. blind noise variance from the taps beyond the CP            (no SNR prior)
  2. pilot cross-validation probe -> interpolation error eps_int  (new)
  3. shrinkage floor eps = k*gamma/(gamma+1), gamma = eps_int/sigma^2
     (when interpolation error dominates, shrinkage has nothing to give and the
      estimator returns to the CP-window estimate, which is the strongest
      structured baseline, instead of injecting bias)
  4. |h|^2 smoothed over neighbouring coarse taps -> lower-variance p_hat
  5. per-tap Wiener shrinkage inside the CP window, hard zero outside it,
     then interpolate to the full band

Step 5 is what makes the rule safe: the estimator spans [Wiener inside the CP
window, CP-window truncation], so eps = 1 reproduces DFT-LS exactly and no
setting of eps can put it below that baseline.  Shrinking toward the
unstructured LS estimate, as the first version of this file did, has no such
floor and is why the high-SNR points used to collapse.

Everything above uses only the received pilots and the known CP length.
"""
import numpy as np

from ofdm_link import cp_taps


def blind_noise_var(Hp, cp_len, n_sub, robust=True):
    """Noise variance from the coarse taps that lie beyond the CP.

    The MEAN is biased by sinc leakage of long-delay paths, which is fatal at
    high SNR: measured about 42x over-estimation on ETU at 30 dB (signal leakage sits
    far above the noise floor there).  For complex Gaussian noise |h|^2 is
    exponential, whose median is sigma^2 * ln 2, so the median gives an unbiased
    and outlier-robust estimate.

    A grid coarse enough to hold the whole CP in fewer taps exposes no
    noise-only tap at all; that case is rejected rather than patched with a
    fallback window that would average signal into the floor.
    """
    n_p = Hp.size
    win_cp = cp_taps(n_p, cp_len)
    h = np.fft.ifft(Hp)
    tail = np.abs(h[win_cp:]) ** 2
    if tail.size < 8:
        raise ValueError(
            "pilot grid too coarse: n_p=%d taps, CP window %d, only %d taps "
            "outside the window.  The estimator needs n_p > n_cp." %
            (n_p, win_cp, tail.size))
    if robust:
        est = np.median(tail) / np.log(2.0)
    else:
        est = np.mean(tail)
    return float(est * n_p), win_cp


def interp_error_probe(Hp, idx_p, n_sub, sigma2):
    """Cross-validate the pilots: interpolate even pilots onto odd ones.

    The noise term is 1.5*sigma^2, not 2*sigma^2: every scored odd pilot sits
    exactly midway between the two even pilots that bracket it, so the
    interpolated value averages two independent noise terms with weights 1/2
    and 1/2.  Its noise variance is sigma^2/2 and the difference therefore
    carries sigma^2 + sigma^2/2.  Measured on the simulator the coefficient is
    1.44-1.54 across channels and pilot spacings, as the theory requires.

    The estimator subtracts 2*sigma^2, i.e. half a sigma^2 MORE than the
    physics.  That half is a margin, not an error.  e_cv is a mean of 43-171
    strongly correlated terms, so it fluctuates by about 0.12*sigma^2 at low
    SNR; the rectifier max(.,0) converts half of that fluctuation into a mean
    excess of 0.037*sigma^2, which is enough to cost 0.5 dB of MSE at 0 dB
    because the noise-only taps then retain (0.037+0.963*1/8) instead of 1/8
    of their amplitude.  Subtracting 2*sigma^2 holds the floor at exactly zero
    there.  The price is paid where the true excess is small: at EPA, D=12,
    30 dB the excess is 0.14*sigma^2, the margin cancels it, and the floor does
    not engage (0.24 dB of MSE).  Both numbers are in run07/run11.
    Only in-range odd pilots are scored, to avoid extrapolation artefacts.
    """
    even, odd = idx_p[0::2], idx_p[1::2]
    pred = np.interp(odd, even, Hp[0::2].real) + 1j * np.interp(odd, even, Hp[0::2].imag)
    m = odd < even[-1]
    if m.sum() < 8:
        return 0.0
    e_cv = float(np.mean(np.abs(pred[m] - Hp[1::2][m]) ** 2))
    # 1.5 is the physics; 2.0 is the physics plus a margin against the
    # sampling fluctuation of e_cv (see the docstring).
    return max(e_cv - 2.0 * sigma2, 0.0)


def atsd_estimate(Hp, idx_p, n_sub, cp_len, smooth=7, k_eps=0.95,
                  sigma2_true=None, noise_mode="median", return_diag=False):
    """Return (H_full, diag). noise_mode='mean' is the naive (biased) variant,
    kept only for the ablation table."""
    s2, win_cp = blind_noise_var(Hp, cp_len, n_sub, robust=(noise_mode == "median"))
    if sigma2_true is not None:                 # ablation: oracle variance
        s2 = float(sigma2_true)

    eps_int = interp_error_probe(Hp, idx_p, n_sub, s2)
    gamma = eps_int / max(s2, 1e-30)
    eps = min(0.95, k_eps * gamma / (gamma + 1.0))

    h = np.fft.ifft(Hp)
    a = s2 / Hp.size
    v = np.abs(h) ** 2
    if smooth and smooth > 1:
        v = np.convolve(v, np.ones(smooth) / smooth, mode="same")
    p_hat = np.maximum(v - a, 0.0)
    window = np.zeros(h.size)
    window[:win_cp] = 1.0
    coef = window * (eps + (1.0 - eps) * (p_hat / (p_hat + a)))
    H_den = np.fft.fft(h * coef)

    k = np.arange(n_sub)
    H_full = np.interp(k, idx_p, H_den.real) + 1j * np.interp(k, idx_p, H_den.imag)

    if return_diag:
        return H_full, dict(sigma2_hat=s2, eps_int=eps_int, gamma=gamma, eps=eps,
                            win_cp=win_cp, s2_freq=a)
    return H_full
