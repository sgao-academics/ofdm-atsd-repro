# -*- coding: utf-8 -*-
"""The whole grid against a canonical CP-window DFT-LS.

Canonical: interpolate the pilot LS estimates to the full band, N-point IDFT,
keep the first min(N_cp, n_p) taps, transform back.  One tap is one sample, so
the window is the cyclic prefix itself.  The grid stops at D = 6 because the
estimator needs n_p > N_cp to see any noise-only tail (D = 7 leaves 19 taps,
D = 8 none); D = 12 would give a canonical window shorter than the prefix and no
ATSD arm to compare with.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       qpsk_symbols)
from atsd import atsd_estimate

N, CP, df = 1024, 128, 15e3
OUT = os.path.join(RESULTS, "run23_canonical_grid.json")


def run(ch, D, snr, n_sym=300, seed=20261129):
    rng = np.random.default_rng(seed + snr)
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    data = np.ones(N, bool)
    data[idx_p] = False
    nd = int(data.sum())
    keep = int(min(CP, idx_p.size))
    acc = {"LS": 0.0, "DFT-CP": 0.0, "ATSD": 0.0}
    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Hp = (H * X + W)[idx_p] / X[idx_p]
        H_ls = interp_full_band(Hp, idx_p, N)
        h = np.fft.ifft(H_ls)
        h[keep:] = 0.0
        acc["LS"] += float(np.sum(np.abs(H_ls[data] - H[data]) ** 2))
        acc["DFT-CP"] += float(np.sum(np.abs(np.fft.fft(h)[data] - H[data]) ** 2))
        Ha, _ = atsd_estimate(Hp, idx_p, N, CP, return_diag=True)
        acc["ATSD"] += float(np.sum(np.abs(Ha[data] - H[data]) ** 2))
    r = {k: 10 * np.log10(v / (n_sym * nd)) for k, v in acc.items()}
    r["keep"] = keep
    r["ATSD-DFTCP"] = r["ATSD"] - r["DFT-CP"]
    r["DFTCP-LS"] = r["DFT-CP"] - r["LS"]
    r["ATSD-LS"] = r["ATSD"] - r["LS"]
    return r


def main():
    out = {}
    for ch in ("EPA", "EVA", "ETU"):
        for D in (3, 6):
            key = "%s_D%d" % (ch, D)
            out[key] = {}
            for snr in (0, 5, 10, 15, 20, 25, 30):
                r = run(ch, D, snr)
                out[key][str(snr)] = r
                print("  %-9s %2d dB  keep %3d | CP-window DFT-LS %+6.2f vs LS | "
                      "ATSD %+6.2f vs LS | ATSD - DFT %+6.2f"
                      % (key, snr, r["keep"], r["DFTCP-LS"], r["ATSD-LS"],
                         r["ATSD-DFTCP"]))
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print("\nwritten:", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
