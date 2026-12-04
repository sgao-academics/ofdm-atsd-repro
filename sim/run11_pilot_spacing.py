# -*- coding: utf-8 -*-
"""Pilot-spacing sensitivity inside the estimator's operating envelope.

The envelope is a property of the pilot grid, not a choice: the blind noise
reference lives in the taps outside the CP window, so it exists only while the
grid supplies more taps than the CP is long, n_p > n_cp, i.e. D < n_sub/n_cp.
With 1024 subcarriers and a 128-sample CP that is D <= 7, so D = 8 is the
boundary and D = 12 falls outside it.  Spacings 2, 3, 4 and 6 are measured
here; the boundary itself is reported by run24.

Two things to watch:
  * larger D raises the interpolation error -> all methods degrade
  * the cross-validation probe should DETECT that and lift eps, so ATSD tracks
    the CP-window estimate instead of drifting away from it
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, qpsk_symbols, cp_taps)
from atsd import atsd_estimate

N, CP, df = 1024, 128, 15e3
METHODS = ["LS", "DFT-LS", "ATSD"]
SPACINGS = (2, 3, 4, 6)


def run(rng, ch, D, snr, n_sym):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool)
    is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())

    se = {m: 0.0 for m in METHODS}
    eps_l, gam_l = [], []

    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Hp = (H * X + W)[idx_p] / X[idx_p]

        H_ad, diag = atsd_estimate(Hp, idx_p, N, CP, return_diag=True)
        est = {
            "LS": interp_full_band(Hp, idx_p, N),
            "DFT-LS": dft_ls_pilot(Hp, idx_p, N, CP)[0],
            "ATSD": H_ad,
        }
        for m, He in est.items():
            se[m] += np.sum(np.abs(He[data] - H[data]) ** 2)
        eps_l.append(diag["eps"])
        gam_l.append(diag["gamma"])

    r = {m: 10 * np.log10(v / (n_sym * nd)) for m, v in se.items()}
    r["_eps"] = float(np.mean(eps_l))
    r["_gamma"] = float(np.median(gam_l))
    r["_n_p"] = int(idx_p.size)
    r["_win"] = cp_taps(idx_p.size, CP)
    return r


def main():
    snrs = [0, 10, 20, 30]
    out = {}
    for ch in ("EPA", "EVA", "ETU"):
        for D in SPACINGS:
            print("\n===== %s, D=%d =====" % (ch, D))
            print("%4s | %8s | %8s | %8s | %6s %7s  n_p" %
                  ("SNR", "LS", "DFT-LS", "ATSD", "eps", "gamma"))
            print("-" * 72)
            key = "%s_D%d" % (ch, D)
            out[key] = {}
            for snr in snrs:
                rng = np.random.default_rng(20261129 + snr)
                r = run(rng, ch, D, snr, 300)
                out[key][str(snr)] = r
                print("%4d | %8.2f | %8.2f | %8.2f | %6.3f %7.2f  %d" %
                      (snr, r["LS"], r["DFT-LS"], r["ATSD"], r["_eps"],
                       r["_gamma"], r["_n_p"]))

    p = os.path.join(RESULTS, "run11_pilot_spacing.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
