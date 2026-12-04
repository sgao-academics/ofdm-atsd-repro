# -*- coding: utf-8 -*-
"""Effect of the edge convention in the 7-tap moving average of step 6.

Section 3.4 states the convention used (the window is truncated at the ends of
the coarse grid, out-of-range terms being zero) and gives two numbers:

  * wrapping instead of truncating costs up to 0.6 dB;
  * dividing by the number of in-range terms instead of seven changes the MSE
    by 0.02 dB.

This script measures both against the convention actually used by atsd.py, on
the same seeds and the same 300 symbols per point as run07.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS   # repo-relative results/
from ofdm_link import make_pdp, draw_channel, pilot_mask, qpsk_symbols
from atsd import blind_noise_var, interp_error_probe

N, CP, df = 1024, 128, 15e3
OUT = os.path.join(RESULTS, "run15_smoothing_edge.json")


def atsd_with_convention(Hp, idx_p, n_sub, cp_len, mode, smooth=7, k_eps=0.95):
    """atsd.atsd_estimate with the smoothing convolution made selectable."""
    s2, _ = blind_noise_var(Hp, cp_len, n_sub, robust=True)
    eps_int = interp_error_probe(Hp, idx_p, n_sub, s2)
    gamma = eps_int / max(s2, 1e-30)
    eps = min(0.95, k_eps * gamma / (gamma + 1.0))

    h = np.fft.ifft(Hp)
    a = s2 / Hp.size
    v = np.abs(h) ** 2
    w = np.ones(smooth) / smooth
    if mode == "trunc":                      # what np.convolve(..., 'same') does
        vbar = np.convolve(v, w, mode="same")
    elif mode == "wrap":
        pad = np.concatenate([v[-(smooth // 2):], v, v[:smooth // 2]])
        vbar = np.convolve(pad, w, mode="valid")
    elif mode == "inrange":                  # divide by the in-range count
        num = np.convolve(v, np.ones(smooth), mode="same")
        cnt = np.convolve(np.ones_like(v), np.ones(smooth), mode="same")
        vbar = num / cnt
    else:
        raise ValueError(mode)
    p_hat = np.maximum(vbar - a, 0.0)
    coef = eps + (1.0 - eps) * (p_hat / (p_hat + a))
    H_den = np.fft.fft(h * coef)
    k = np.arange(n_sub)
    return np.interp(k, idx_p, H_den.real) + 1j * np.interp(k, idx_p, H_den.imag)


MODES = ["trunc", "wrap", "inrange"]


def main():
    out = {}
    for ch in ("EPA", "EVA", "ETU"):
        delays, powers = make_pdp(ch)
        idx_p = np.flatnonzero(pilot_mask(N, 3))
        is_p = np.zeros(N, bool)
        is_p[idx_p] = True
        data = ~is_p
        nd = int(data.sum())
        out[ch] = {}
        for snr in (0, 10, 20, 30):
            s2 = 10 ** (-snr / 10.0)
            rng = np.random.default_rng(20261129 + snr)
            se = {m: 0.0 for m in MODES}
            for _ in range(300):
                H, _ = draw_channel(rng, delays, powers, N, df, CP)
                X = qpsk_symbols(rng, N)
                W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
                Hp = (H * X + W)[idx_p] / X[idx_p]
                for m in MODES:
                    He = atsd_with_convention(Hp, idx_p, N, CP, m)
                    se[m] += np.sum(np.abs(He[data] - H[data]) ** 2)
            r = {m: 10 * np.log10(se[m] / (300 * nd)) for m in MODES}
            out[ch][str(snr)] = r
            print("%-4s %2d dB  trunc %7.2f  wrap %7.2f (%+5.2f)  inrange %7.2f (%+5.2f)"
                  % (ch, snr, r["trunc"], r["wrap"], r["wrap"] - r["trunc"],
                     r["inrange"], r["inrange"] - r["trunc"]))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
