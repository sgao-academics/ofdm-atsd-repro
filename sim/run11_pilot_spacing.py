# -*- coding: utf-8 -*-
"""Pilot-spacing sensitivity: D = 3 / 6 / 12.

Two things to watch:
  * larger D raises the interpolation error -> all methods degrade
  * the cross-validation probe should DETECT that and push eps up, so ATSD
    degrades gracefully towards LS instead of blowing up like the CP window.

D=12 leaves only 86 pilots, i.e. 43 per parity set for the probe: this is the
real stress test of the adaptive mechanism, not D=3.
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS   # repo-relative results/
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, qpsk_symbols)
from atsd import atsd_estimate

N, CP, df = 1024, 128, 15e3
METHODS = ["LS", "DFT-LS", "ATSD"]


def run(rng, ch, D, snr, n_sym):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool); is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())

    se = {m: 0.0 for m in METHODS}
    eps_l, gam_l = [], []

    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Y = H * X + W
        Hp = Y[idx_p] / X[idx_p]

        H_ad, diag = atsd_estimate(Hp, idx_p, N, CP, return_diag=True)
        est = {
            "LS": interp_full_band(Hp, idx_p, N),
            "DFT-LS": dft_ls_pilot(Hp, idx_p, N, CP)[0],
            "ATSD": H_ad,
        }
        for m, He in est.items():
            se[m] += np.sum(np.abs(He[data] - H[data]) ** 2)
        eps_l.append(diag["eps"]); gam_l.append(diag["gamma"])

    r = {m: 10 * np.log10(v / (n_sym * nd)) for m, v in se.items()}
    r["_eps"] = float(np.mean(eps_l))
    r["_gamma"] = float(np.median(gam_l))
    r["_n_p"] = int(idx_p.size)
    return r


def main():
    snrs = [0, 10, 20, 30]
    out = {}
    for ch in ("EPA", "EVA", "ETU"):
        for D in (3, 6, 12):
            print(f"\n===== {ch}, D={D} =====")
            print(f"{'SNR':>4} | {'LS':>8} | {'DFT-LS':>8} | {'ATSD':>8} | {'eps':>6} {'gamma':>7}  n_p")
            print("-" * 72)
            key = f"{ch}_D{D}"
            out[key] = {}
            for snr in snrs:
                rng = np.random.default_rng(20261129 + snr)
                r = run(rng, ch, D, snr, 300)
                out[key][str(snr)] = r
                print(f"{snr:>4} | {r['LS']:>8.2f} | {r['DFT-LS']:>8.2f} | "
                      f"{r['ATSD']:>8.2f} | {r['_eps']:6.3f} {r['_gamma']:7.2f}  {r['_n_p']}")

    p = os.path.join(RESULTS, "run11_pilot_spacing.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
