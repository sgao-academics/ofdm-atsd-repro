# -*- coding: utf-8 -*-
"""Holding the weights fixed, which reconstruction of the full band is best?

The manuscript denoises on the pilot grid and then lifts the pilot values to all
subcarriers with the piecewise-linear rule that DFT-LS uses.  A reviewer is
entitled to ask why: the weighted taps are already an impulse response, so the
full-band channel can be obtained from them by one transform.

Three reconstructions of the *same* weighted taps:

  interp    -- IDFT on the pilot grid, weight, DFT back, piecewise-linear to all
               subcarriers.  This is the manuscript's chain and DFT-LS's.
  padN      -- zero-pad the weighted taps to N and take one N-point FFT.
               Exact only if one tap is exactly one sample, which it is not:
               with N/n_p = 2.994 a tap is 0.9981 samples.
  padExact  -- one FFT of length n_p*D and the first N bins.  Tap u is delay
               u/(n_p*D) exactly, so this is the exact transform of the taps.

Why it matters: padN is 2-9 dB worse than interp at high SNR, which is what the
wrong delay scaling buys.  padExact is 0.2-7.2 dB better at 30 dB, and interp is
0.3-0.7 dB better at 0 dB, where smoothing beats bias.  Reported so that the
choice is a stated trade-off rather than an unexamined default.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, qpsk_symbols)          # noqa: E402
from atsd import blind_noise_var, interp_error_probe        # noqa: E402

N, CP, D, df = 1024, 128, 3, 15e3
NSYM = 300
SNRS = (0, 10, 20, 30)
OUT = os.path.join(RESULTS, "run25_reconstruction.json")


def weighted_taps(Hp, idx_p, cp_len, n_sub, smooth=7, k_eps=0.95):
    """The manuscript's weights applied to the pilot-domain taps."""
    s2, win_cp = blind_noise_var(Hp, cp_len, n_sub, robust=True)
    eps_int = interp_error_probe(Hp, idx_p, n_sub, s2)
    gamma = eps_int / max(s2, 1e-30)
    eps = min(0.95, k_eps * gamma / (gamma + 1.0))
    h = np.fft.ifft(Hp)
    a = s2 / Hp.size
    v = np.convolve(np.abs(h) ** 2, np.ones(smooth) / smooth, mode="same")
    p_hat = np.maximum(v - a, 0.0)
    window = np.zeros(h.size)
    window[:win_cp] = 1.0
    coef = window * (eps + (1.0 - eps) * (p_hat / (p_hat + a)))
    return h * coef


def run(ch, snr):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    data = np.ones(N, bool)
    data[idx_p] = False
    nd = int(data.sum())
    L = idx_p.size * D
    rng = np.random.default_rng(20261129 + snr)
    acc = {k: 0.0 for k in ("LS", "DFT-LS", "interp", "padN", "padExact")}
    for _ in range(NSYM):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Hp = (H * X + W)[idx_p] / X[idx_p]
        hd = weighted_taps(Hp, idx_p, CP, N)
        est = {
            "LS": interp_full_band(Hp, idx_p, N),
            "DFT-LS": dft_ls_pilot(Hp, idx_p, N, CP)[0],
            "interp": interp_full_band(np.fft.fft(hd), idx_p, N),
            "padN": np.fft.fft(np.concatenate([hd, np.zeros(N - hd.size)])),
            "padExact": np.fft.fft(np.concatenate([hd, np.zeros(L - hd.size)]))[:N],
        }
        for k, He in est.items():
            acc[k] += float(np.sum(np.abs(He[data] - H[data]) ** 2))
    out = {k: 10 * np.log10(v / (NSYM * nd)) for k, v in acc.items()}
    out["_tap_in_samples"] = round(N / L, 6)
    out["_fft_len_padExact"] = L
    out["_padExact_minus_interp"] = out["padExact"] - out["interp"]
    return out


def main():
    res = {}
    print("%-4s %4s | %8s %8s %8s | %s" % ("ch", "SNR", "interp", "padN", "padExact", "exact-interp"))
    for ch in ("EPA", "EVA", "ETU"):
        res[ch] = {}
        for snr in SNRS:
            r = run(ch, snr)
            res[ch][str(snr)] = r
            print("%-4s %4d | %8.2f %8.2f %8.2f | %+6.2f"
                  % (ch, snr, r["interp"], r["padN"], r["padExact"], r["_padExact_minus_interp"]))
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print("\nwritten:", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
