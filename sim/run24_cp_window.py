# -*- coding: utf-8 -*-
"""Three questions about the window that anchors both baselines.

A. Window sweep.  Truncate the pilot-domain taps at nu and sweep nu.  If one
   pilot tap is one sample, the optimum is at nu = n_cp; the natural-looking
   scaling ceil(n_cp * n_p / n_sub) lands at 43 and is measured here.

B. Operating envelope.  The blind noise reference is the taps outside the
   window, so it survives only while n_p > n_cp.  D = 6 (171 taps) and D = 7
   (147 taps) are inside, D = 8 (128 taps) is exactly on the boundary.

C. CP mismatch.  The receiver may be told the wrong cyclic prefix.  Over-
   estimating nu keeps noise taps but the shrinkage suppresses them;
   under-estimating nu cuts real signal and nothing can recover it.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       qpsk_symbols, cp_taps)
from atsd import atsd_estimate

N, CP, D, df = 1024, 128, 3, 15e3
OUT = os.path.join(RESULTS, "run24_cp_window.json")


def mse(rng, ch, D, snr, n_sym, what, nu=None):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    data = np.ones(N, bool)
    data[idx_p] = False
    nd = int(data.sum())
    se = 0.0
    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Hp = (H * X + W)[idx_p] / X[idx_p]
        if what == "trunc":
            h = np.fft.ifft(Hp)
            h[nu:] = 0.0
            He = interp_full_band(np.fft.fft(h), idx_p, N)
        else:                                   # ATSD with an assumed CP
            He = atsd_estimate(Hp, idx_p, N, nu)
        se += float(np.sum(np.abs(He[data] - H[data]) ** 2))
    return 10 * np.log10(se / (n_sym * nd))


def main():
    out = {}

    print("== A. window sweep, 30 dB, truncation only (dB)")
    nu_natural = int(np.ceil(CP * len(np.flatnonzero(pilot_mask(N, D))) / N))
    print("   natural scaling gives nu = %d, one-sample reading gives %d"
          % (nu_natural, cp_taps(len(np.flatnonzero(pilot_mask(N, D))), CP)))
    NUS = [8, 16, 24, 32, 43, 64, 96, 112, 128, 144, 160, 192, 256]
    out["A_sweep"] = {"nu_natural": nu_natural, "rows": {}}
    print("   %-5s %8s %8s %8s" % ("nu", "EPA", "EVA", "ETU"))
    for nu in NUS:
        row = {}
        for ch in ("EPA", "EVA", "ETU"):
            rng = np.random.default_rng(20261129 + 30)
            row[ch] = mse(rng, ch, D, 30, 200, "trunc", nu)
        out["A_sweep"]["rows"][str(nu)] = row
        print("   %-5d %8.2f %8.2f %8.2f" % (nu, row["EPA"], row["EVA"], row["ETU"]))

    print("\n== B. envelope: spacing vs available noise-only taps, 20 dB")
    out["B_envelope"] = {}
    for Dd in (3, 4, 6, 7, 8):
        n_p = int(np.flatnonzero(pilot_mask(N, Dd)).size)
        tail = n_p - cp_taps(n_p, CP)
        rec = {"n_p": n_p, "tail": tail}
        if tail >= 8:
            for ch in ("EPA", "ETU"):
                rng = np.random.default_rng(20261129 + 20)
                rec[ch] = mse(rng, ch, Dd, 20, 100, "atsd", CP)
            print("   D=%d  n_p=%3d  noise-only taps %3d  EPA %7.2f  ETU %7.2f"
                  % (Dd, n_p, tail, rec["EPA"], rec["ETU"]))
        else:
            print("   D=%d  n_p=%3d  noise-only taps %3d  -> outside the envelope"
                  % (Dd, n_p, tail))
        out["B_envelope"][str(Dd)] = rec

    print("\n== C. assumed CP mismatch, D=3, ATSD vs truncation (dB)")
    out["C_mismatch"] = {}
    for factor in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        nu = int(round(factor * CP))
        row = {}
        for ch in ("EPA", "EVA", "ETU"):
            for snr in (10, 30):
                rng = np.random.default_rng(20261129 + snr)
                a = mse(rng, ch, D, snr, 200, "atsd", nu)
                rng = np.random.default_rng(20261129 + snr)
                t = mse(rng, ch, D, snr, 200, "trunc", nu)
                row["%s_%d" % (ch, snr)] = {"ATSD": a, "trunc": t}
        out["C_mismatch"][str(factor)] = {"nu": nu, "rows": row}
        print("   nu=%3d (%.2f x CP) | " % (nu, factor) + "  ".join(
            "%s %ddB ATSD %7.2f trunc %7.2f" % (ch, s, row["%s_%d" % (ch, s)]["ATSD"],
                                                row["%s_%d" % (ch, s)]["trunc"])
            for ch in ("EPA", "ETU") for s in (10, 30)))

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
