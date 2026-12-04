# -*- coding: utf-8 -*-
"""BER on a 1 dB grid through the waterfall (15-20 dB), plus error counts.

The main BER figure uses a 5 dB grid, which leaves only three points between
1e-2 and 1e-3 -- the only place where the slope of the curve is the quantity
of interest.  This run resolves that window at 1 dB and records the raw error
counts, so the lowest rate that the sample can actually support is explicit
instead of implied.
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS as CSV   # repo-relative results/
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, qpsk_symbols, qpsk_slice)
from atsd import atsd_estimate

N, CP, D, df = 1024, 128, 3, 15e3
METHODS = ["LS", "DFT-LS", "ATSD"]


def run(rng, ch, snr, n_sym):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool); is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())
    err = {m: 0 for m in METHODS}
    bits = 0
    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Y = H * X + W
        Hp = Y[idx_p] / X[idx_p]
        est = {
            "LS": interp_full_band(Hp, idx_p, N),
            "DFT-LS": dft_ls_pilot(Hp, idx_p, N, CP)[0],
            "ATSD": atsd_estimate(Hp, idx_p, N, CP),
        }
        for m, He in est.items():
            S = qpsk_slice(Y[data] / He[data])
            Xd = X[data]
            err[m] += int(np.sum(np.sign(S.real) != np.sign(Xd.real))
                          + np.sum(np.sign(S.imag) != np.sign(Xd.imag)))
        bits += 2 * nd
    return {m: {"ber": err[m] / bits, "errors": err[m], "bits": bits}
            for m in METHODS}


def main():
    snrs = [15, 16, 17, 18, 19, 20]
    n_sym = 600
    out = {}
    for ch in ("EPA", "EVA", "ETU"):
        print(f"\n===== {ch} BER, 1 dB grid, {n_sym} symbols/point =====")
        ch_out = {}
        for snr in snrs:
            rng = np.random.default_rng(20261129 + snr)
            r = run(rng, ch, snr, n_sym)
            ch_out[str(snr)] = r
            print(f"{snr:>4} | " + " | ".join(
                f"{r[m]['ber']:.3e}({r[m]['errors']:>5d})" for m in METHODS))
        out[ch] = ch_out
    p = os.path.join(CSV, "run20_ber_fine.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved", p)


if __name__ == "__main__":
    main()
