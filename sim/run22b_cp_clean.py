# -*- coding: utf-8 -*-
"""Cyclic-prefix sweep with the channel held fixed.

run22 varied CP by setting the module global, which also changed the length of
the simulated FIR, so the channel itself moved between arms and the comparison
was confounded.  Here the channel is always drawn on a 256-sample FIR -- longer
than every 3GPP profile used here and longer than any CP considered -- and only
the CP handed to the estimators varies.  LS cannot depend on CP at all, so its
constancy across arms is the check that the fix worked.

Reading: the fixed window nu = ceil(CP n_p / N) shrinks with CP, so DFT-LS keeps
fewer taps; the pilot-domain IDFT both removes noise and, because N/n_p is not
an integer, smears real energy over the whole coarse grid.  This measures where
those two effects cross, and whether the shrinkage rule keeps its advantage.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, lmmse, qpsk_symbols)
from atsd import atsd_estimate

N, df = 1024, 15e3
CH_LEN = 256          # channel FIR, independent of the CP under test
OUT = os.path.join(RESULTS, "run22b_cp_clean.json")


def run(rng, ch, D, snr, cp, n_sym=300):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    data = np.ones(N, bool)
    data[idx_p] = False
    nd = int(data.sum())
    se = {"LS": 0.0, "DFT-LS": 0.0, "ATSD": 0.0}
    eps = []
    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CH_LEN)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Hp = (H * X + W)[idx_p] / X[idx_p]
        Ha, diag = atsd_estimate(Hp, idx_p, N, cp, return_diag=True)
        est = {"LS": interp_full_band(Hp, idx_p, N),
               "DFT-LS": dft_ls_pilot(Hp, idx_p, N, cp)[0],
               "ATSD": Ha}
        for m, He in est.items():
            se[m] += float(np.sum(np.abs(He[data] - H[data]) ** 2))
        eps.append(diag["eps"])
    r = {m: 10 * np.log10(v / (n_sym * nd)) for m, v in se.items()}
    r["nu"] = int(np.ceil(cp * idx_p.size / N))
    r["eps"] = float(np.mean(eps))
    r["ATSD-LS"] = r["ATSD"] - r["LS"]
    r["DFT-LS-LS"] = r["DFT-LS"] - r["LS"]
    return r


def main():
    out = {}
    for cp in (72, 128, 160):
        out[str(cp)] = {}
        for ch in ("EPA", "EVA", "ETU"):
            for D in (3, 6):
                key = "%s_D%d" % (ch, D)
                out[str(cp)][key] = {}
                for snr in (10, 20, 30):
                    rng = np.random.default_rng(20261129 + snr)
                    r = run(rng, ch, D, snr, cp)
                    out[str(cp)][key][str(snr)] = r
                    print("  CP %3d nu %2d  %-8s %2d dB  LS %7.2f  "
                          "DFT-LS %+6.2f  ATSD %+6.2f  eps %.3f"
                          % (cp, r["nu"], key, snr, r["LS"],
                             r["DFT-LS-LS"], r["ATSD-LS"], r["eps"]))
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print("\nwritten:", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
