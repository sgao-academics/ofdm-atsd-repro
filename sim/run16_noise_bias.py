# -*- coding: utf-8 -*-
"""Bias of the mean- and median-based blind noise-variance estimators.

Produces the two numbers quoted in Section 3.2 and in the Introduction: the
ratio between the estimate and the true sigma^2 for the sample mean over the
taps beyond the CP and for the median of the same sample, on ETU at 30 dB.

The ratio is the one the paper quotes: the estimate averaged over the 300
symbols of a point, divided by the true sigma^2.  Both estimators are the ones
implemented in atsd.blind_noise_var (robust=True/False).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS
from ofdm_link import (make_pdp, draw_channel, pilot_mask, qpsk_symbols,
                       cp_taps)

N, CP, df = 1024, 128, 15e3
OUT = os.path.join(RESULTS, "run16_noise_bias.json")


def bias(ch, snr, D=3, n_sym=300):
    s2 = 10 ** (-snr / 10.0)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    n_p = idx_p.size
    win_cp = cp_taps(n_p, CP)
    delays, powers = make_pdp(ch)
    rng = np.random.default_rng(20261129 + snr)
    means, meds = [], []
    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Hp = (H * X + W)[idx_p] / X[idx_p]
        h = np.fft.ifft(Hp)
        tail = np.abs(h[win_cp:]) ** 2
        means.append(np.mean(tail) * n_p / s2)
        meds.append(np.median(tail) / np.log(2.0) * n_p / s2)
    return dict(mean_bias=float(np.mean(means)),
                median_bias=float(np.mean(meds)),
                mean_bias_symbol_median=float(np.median(means)),
                n_p=int(n_p), nu=int(win_cp))


def main():
    out = {}
    for D in (3, 6):
        out[str(D)] = {}
        print("\n=== D=%d ===" % D)
        for ch in ("EPA", "EVA", "ETU"):
            out[str(D)][ch] = {}
            for snr in (20, 25, 30):
                r = bias(ch, snr, D=D)
                out[str(D)][ch][str(snr)] = r
                print("%-4s %2d dB  mean x%8.2f  median x%6.3f  (n_p=%d, nu=%d)"
                      % (ch, snr, r["mean_bias"], r["median_bias"], r["n_p"], r["nu"]))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
