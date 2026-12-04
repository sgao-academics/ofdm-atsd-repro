# -*- coding: utf-8 -*-
"""Complexity accounting for the estimators, per OFDM symbol.

Two counts are reported because they answer different questions:
  * analytical: idealised complex-multiplication count, implementation-free
  * measured : wall time of THIS numpy implementation, which is dominated by
               interpreter overhead rather than by the arithmetic (so it must
               not be used to claim ATSD < LMMSE, only to show the ordering)

Counting conventions (N subcarriers, n_p pilots, L paths, s smoothing taps):
  LS       : n_p complex divisions + 2N real multiplies (linear interpolation)
  DFT-LS   : LS + 2 complex FFTs of size n_p  -> n_p*log2(n_p) complex mults
  ATSD     : DFT-LS + probe (n_p/2 interpolations) + smoothing (s*n_p real)
             + shrinkage (~4 n_p real mults)
  LMMSE    : basis build (L FFTs of size N) + L^2*N + 2*N*L + L^3
"""
import sys, os, time, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS   # repo-relative results/
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, lmmse, qpsk_symbols, channel_basis)
from atsd import atsd_estimate

N, CP, df = 1024, 128, 15e3


def analytic(D, L, s=7):
    n_p = int(np.count_nonzero(pilot_mask(N, D)))
    ls = n_p + 2 * N
    fft = n_p * np.log2(n_p)
    dftls = ls + 2 * fft                      # forward + inverse
    probe = 2 * (n_p / 2) * 4                 # coarse interpolation onto odd pilots
    atsd = dftls + probe + s * n_p + 4 * n_p
    lmm = 2 * N * L + (L ** 2) * N + L ** 3 + 2 * N * L
    return {"LS": ls, "DFT-LS": dftls, "ATSD": atsd, "LMMSE": lmm, "n_p": n_p}


def measured(D, L, n_rep=300):
    delays, powers = make_pdp("EPA")
    rng = np.random.default_rng(7)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    s2 = 1e-2
    H, _ = draw_channel(rng, delays, powers, N, df, CP)
    X = qpsk_symbols(rng, N)
    W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
    Y = H * X + W
    Hp = Y[idx_p] / X[idx_p]
    H_int = interp_full_band(Hp, idx_p, N)

    jobs = {
        "LS": lambda: interp_full_band(Hp, idx_p, N),
        "DFT-LS": lambda: dft_ls_pilot(Hp, idx_p, N, CP),
        "ATSD": lambda: atsd_estimate(Hp, idx_p, N, CP),
        "LMMSE": lambda: lmmse(H_int, delays, powers, s2, df, N, CP),
    }
    out = {}
    for k, f in jobs.items():
        f()                                    # warm up
        t0 = time.perf_counter()
        for _ in range(n_rep):
            f()
        out[k] = (time.perf_counter() - t0) / n_rep * 1e3     # ms per symbol
    return out


def main():
    L = 7
    rows = []
    for D in (3, 6, 12):
        a = analytic(D, L)
        m = measured(D, L)
        rows.append({"D": D, "analytic": a, "measured_ms": m})
        print(f"\n===== D={D}  (n_p={a['n_p']}, L={L}) =====")
        base = a["DFT-LS"]
        print(f"{'method':>8} | {'complex mults':>14} | {'x DFT-LS':>9} | {'ms/symbol':>10}")
        print("-" * 52)
        for k in ("LS", "DFT-LS", "ATSD", "LMMSE"):
            print(f"{k:>8} | {a[k]:>14.0f} | {a[k]/base:>9.2f} | {m[k]:>10.3f}")

    p = os.path.join(RESULTS, "run12_complexity.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
