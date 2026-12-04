# -*- coding: utf-8 -*-
"""Variant sweep for the shrinkage rule.

Question: the current Wiener shrinkage (lam=1, eps=0) loses ~0.7 dB to the
CP-window DFT-LS below 22 dB.  Theory says it should WIN there, so the gap is
estimation noise in p_hat = max(|h|^2 - a, 0) when p ~ a, not a wrong formula.

Variants tested
  lam   : shrink more (>1) or less (<1) aggressively
  eps   : keep a floor of the observation (prevents over-suppression)
  smooth: average |h|^2 over neighbouring taps before subtracting (reduces the
          variance of p_hat; physically motivated because paths are clustered)
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS   # repo-relative results/
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       blind_noise_var, qpsk_symbols, qpsk_slice)

N, CP, D, df = 1024, 128, 3, 15e3


def atsd_variant(Hp, h, a, lam=1.0, eps=0.0, smooth=0):
    v = np.abs(h) ** 2
    if smooth:
        k = np.ones(smooth) / smooth
        v = np.convolve(v, k, mode="same")
    p = np.maximum(v - lam * a, 0.0)
    coef = eps + (1.0 - eps) * (p / (p + a))
    return h * coef


def evaluate(rng, delays, powers, snr, n_sym, variants):
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool); is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())
    se = {k: 0.0 for k in variants}

    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Y = H * X + W
        Hp = Y[idx_p] / X[idx_p]
        h = np.fft.ifft(Hp)
        s2_hat, _ = blind_noise_var(Hp, CP, N)
        a = s2_hat / Hp.size
        for name, (lam, eps, sm) in variants.items():
            hd = atsd_variant(Hp, h, a, lam, eps, sm)
            He = interp_full_band(np.fft.fft(hd), idx_p, N)
            se[name] += np.sum(np.abs(He[data] - H[data]) ** 2)
    return {k: 10 * np.log10(v / (n_sym * nd)) for k, v in se.items()}


def main():
    delays, powers = make_pdp("EPA")
    variants = {"lam1.0": (1.0, 0.0, 0)}
    for lam in (0.6, 0.8, 1.2, 1.5):
        variants[f"lam{lam}"] = (lam, 0.0, 0)
    for eps in (0.1, 0.2, 0.35):
        variants[f"eps{eps}"] = (1.0, eps, 0)
    for sm in (3, 5):
        variants[f"sm{sm}"] = (1.0, 0.0, sm)
    variants["lam0.8+sm3"] = (0.8, 0.0, 3)
    variants["lam0.8+eps0.1"] = (0.8, 0.1, 0)

    snrs = [0, 10, 20, 30]
    print(f"{'variant':>14} | " + " | ".join(f"{s:>6}dB" for s in snrs) + " |   worst  mean")
    print("-" * 78)
    res = {}
    for snr in snrs:
        rng = np.random.default_rng(20261129 + snr)
        r = evaluate(rng, delays, powers, snr, 300, variants)
        for k, v in r.items():
            res.setdefault(k, {})[snr] = v

    base = res["lam1.0"]
    rows = []
    for k, d in res.items():
        diffs = [d[s] - base[s] for s in snrs]
        rows.append((k, d, min(diffs), np.mean(diffs)))
    rows.sort(key=lambda x: -x[3])
    for k, d, worst, mean in rows:
        print(f"{k:>14} | " + " | ".join(f"{d[s]:6.2f}" for s in snrs)
              + f" | {worst:+6.2f} {mean:+6.2f}")

    out = os.path.join(RESULTS, "run03_variants_EPA.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({k: {str(s): v for s, v in d.items()} for k, d in res.items()},
                  f, indent=2)
    print("\nsaved", out)


if __name__ == "__main__":
    main()
