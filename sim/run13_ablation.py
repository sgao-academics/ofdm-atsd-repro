# -*- coding: utf-8 -*-
"""Ablation table: remove one module at a time and see what breaks.

Rows
  Full ATSD               : the proposed pipeline
  w/o smoothing           : |h|^2 not averaged (smooth=1)
  w/o adaptive eps        : eps forced to 0 (pure shrinkage everywhere)
  w/ oracle sigma^2       : true noise variance (upper bound for step 2)
  w/ mean-based sigma^2   : the naive estimator that the median replaces
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS   # repo-relative results/
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, qpsk_symbols)
from atsd import atsd_estimate

N, CP, D, df = 1024, 128, 3, 15e3
VARIANTS = ["LS", "DFT-LS", "Full ATSD", "w/o smoothing", "w/o adaptive eps",
            "w/ oracle sigma2", "w/ mean sigma2"]


def run(rng, ch, snr, n_sym):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool); is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())
    se = {v: 0.0 for v in VARIANTS}

    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Y = H * X + W
        Hp = Y[idx_p] / X[idx_p]

        est = {
            "LS": interp_full_band(Hp, idx_p, N),
            "DFT-LS": dft_ls_pilot(Hp, idx_p, N, CP)[0],
            "Full ATSD": atsd_estimate(Hp, idx_p, N, CP),
            "w/o smoothing": atsd_estimate(Hp, idx_p, N, CP, smooth=1),
            "w/o adaptive eps": atsd_estimate(Hp, idx_p, N, CP, k_eps=0.0),
            "w/ oracle sigma2": atsd_estimate(Hp, idx_p, N, CP, sigma2_true=s2),
            "w/ mean sigma2": atsd_estimate(Hp, idx_p, N, CP, noise_mode="mean"),
        }
        for k, He in est.items():
            se[k] += np.sum(np.abs(He[data] - H[data]) ** 2)

    return {k: 10 * np.log10(v / (n_sym * nd)) for k, v in se.items()}


def main():
    snrs = [0, 10, 20, 30]
    out = {}
    for ch in ("EPA", "EVA", "ETU"):
        print(f"\n===== ablation, {ch}, D=3 =====")
        print(f"{'variant':>18} | " + " | ".join(f"{s:>6}dB" for s in snrs) + " |   mean")
        print("-" * 60)
        res = {}
        for snr in snrs:
            rng = np.random.default_rng(20261129 + snr)
            r = run(rng, ch, snr, 300)
            for k, v in r.items():
                res.setdefault(k, {})[snr] = v
        out[ch] = {k: {str(s): v for s, v in d.items()} for k, d in res.items()}
        for k in VARIANTS:
            print(f"{k:>18} | " + " | ".join(f"{res[k][s]:6.2f}" for s in snrs)
                  + f" | {np.mean([res[k][s] for s in snrs]):6.2f}")

    p = os.path.join(RESULTS, "run13_ablation.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
