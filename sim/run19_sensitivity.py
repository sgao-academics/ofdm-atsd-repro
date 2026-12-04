# -*- coding: utf-8 -*-
"""Sensitivity of the two fixed constants: the smoothing length and k_eps.

Part A -- smoothing length.  The value 7 is used on all three profiles; the
question is how far it sits from the optimum and how flat the curve is.

Part B -- the floor.  eps = min(eps_max, k_eps * gamma/(gamma+1)) has two
constants that both happen to be 0.95.  Since gamma/(gamma+1) < 1 for every
finite gamma, eps < k_eps and the clamp only binds when k_eps >= 1: the two
numbers are not independent, and the sweep shows what k_eps actually buys.
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       qpsk_symbols)
from atsd import atsd_estimate, blind_noise_var, interp_error_probe

N, CP, df = 1024, 128, 15e3
from common_paths import RESULTS as CSV   # repo-relative results/
SMOOTHS = [1, 3, 5, 7, 9, 13, 19]
KEPS = [0.70, 0.80, 0.90, 0.95, 1.00]


def atsd_fixed(Hp, idx_p, nsub, cplen, smooth):
    """Full pipeline (median variance + probe + eps) at a given smoothing length."""
    s2, _ = blind_noise_var(Hp, cplen, nsub, robust=True)
    eps_int = interp_error_probe(Hp, idx_p, nsub, s2)
    gam = eps_int / max(s2, 1e-30)
    eps = min(0.95, 0.95 * gam / (gam + 1.0))
    h = np.fft.ifft(Hp)
    a = s2 / Hp.size
    v = np.abs(h) ** 2
    if smooth > 1:
        v = np.convolve(v, np.ones(smooth) / smooth, mode="same")
    p_hat = np.maximum(v - a, 0.0)
    coef = eps + (1.0 - eps) * (p_hat / (p_hat + a))
    return interp_full_band(np.fft.fft(h * coef), idx_p, nsub)


def run(rng, ch, D, snr, n_sym, which):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool); is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())

    if which == "smooth":
        keys = ["LS"] + [f"sm{s}" for s in SMOOTHS]
    else:
        keys = ["LS"] + [f"k{k:g}" for k in KEPS]
    se = {k: 0.0 for k in keys}

    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Y = H * X + W
        Hp = Y[idx_p] / X[idx_p]
        est = {"LS": interp_full_band(Hp, idx_p, N)}
        if which == "smooth":
            for sm in SMOOTHS:
                est[f"sm{sm}"] = atsd_fixed(Hp, idx_p, N, CP, sm)
        else:
            for k in KEPS:
                est[f"k{k:g}"] = atsd_estimate(Hp, idx_p, N, CP, k_eps=k)
        for m, He in est.items():
            se[m] += np.sum(np.abs(He[data] - H[data]) ** 2)
    return {k: 10 * np.log10(v / (n_sym * nd)) for k, v in se.items()}


def main():
    out = {"smooth": {}, "keps": {}}
    t0 = time.time()

    print("== A. smoothing length, D=3, 30 dB (MSE in dB, lower is better)")
    for ch in ("EPA", "EVA", "ETU"):
        rng = np.random.default_rng(20261129 + 30)
        r = run(rng, ch, 3, 30, 300, "smooth")
        out["smooth"][ch] = r
        best = min(SMOOTHS, key=lambda s: r[f"sm{s}"])
        print(f"  {ch}: " + " ".join(f"sm{s}={r[f'sm{s}']:.2f}" for s in SMOOTHS)
              + f"   | best sm={best}  (7 is {r['sm7'] - r[f'sm{best}']:+.2f} dB from it)"
              + f"  [{time.time()-t0:.0f}s]")

    print("\n== B. k_eps sweep at 30 dB")
    for D in (3, 12):
        for ch in ("EPA", "EVA", "ETU"):
            rng = np.random.default_rng(20261129 + 30)
            r = run(rng, ch, D, 30, 300, "keps")
            out["keps"][f"{ch}_D{D}"] = r
            print(f"  {ch} D={D:>2}: " + " ".join(f"k{k:g}={r[f'k{k:g}']:.2f}" for k in KEPS)
                  + f"  | worst k - LS {max(r[f'k{k:g}'] - r['LS'] for k in KEPS):+.2f}"
                  + f"  [{time.time()-t0:.0f}s]")

    p = os.path.join(CSV, "run19_sensitivity.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved", p)


if __name__ == "__main__":
    main()
