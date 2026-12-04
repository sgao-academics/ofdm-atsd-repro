# -*- coding: utf-8 -*-
"""BER vs SNR for LS / DFT-LS / ATSD on EPA / EVA / ETU (QPSK, D=3).

MSE alone will not convince a reviewer: the whole point of removing the error
floor is that it shows up as a BER floor.  Bit errors are counted per QPSK
branch (I and Q carry one bit each).
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS   # repo-relative results/
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, lmmse, qpsk_symbols, qpsk_slice)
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
        H_int = interp_full_band(Hp, idx_p, N)

        est = {
            "LS": H_int,
            "DFT-LS": dft_ls_pilot(Hp, idx_p, N, CP)[0],
            "ATSD": atsd_estimate(Hp, idx_p, N, CP),
        }
        for m, He in est.items():
            S = qpsk_slice(Y[data] / He[data])
            Xd = X[data]
            err[m] += int(np.sum(np.sign(S.real) != np.sign(Xd.real))
                          + np.sum(np.sign(S.imag) != np.sign(Xd.imag)))
        bits += 2 * nd

    return {m: err[m] / bits for m in METHODS}, bits


def main():
    snrs = [0, 5, 10, 15, 20, 25, 30]
    n_sym = 600
    out = {}
    for ch in ("EPA", "EVA", "ETU"):
        print(f"\n===== {ch} BER (QPSK, D=3, {n_sym} symbols/point) =====")
        print(f"{'SNR':>4} | " + " | ".join(f"{m:>12}" for m in METHODS) + " |     bits")
        print("-" * 60)
        ch_out = {}
        for snr in snrs:
            rng = np.random.default_rng(20261129 + snr)
            b, nb = run(rng, ch, snr, n_sym)
            ch_out[str(snr)] = b
            print(f"{snr:>4} | " + " | ".join(f"{b[m]:>12.3e}" for m in METHODS)
                  + f" | {nb:>8}")
        out[ch] = ch_out

    p = os.path.join(RESULTS, "run09_ber.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
