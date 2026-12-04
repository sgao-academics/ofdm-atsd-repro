# -*- coding: utf-8 -*-
"""Can the receiver measure how much of its error is interpolation, not noise?

Split the pilots into even/odd sets, interpolate from one set onto the other,
and compare.  The cross-validation error contains two noise terms plus the
interpolation error, so

    eps_int ~= e_cv - 1.5*sigma^2   (midpoint interpolation: see atsd.py)
    and the estimator subtracts 2*sigma^2, a margin against the sampling noise

If eps_int/sigma^2 tracks the optimal shrinkage floor eps_opt found in run05,
this ratio can drive the adaptation with no prior knowledge of the channel.
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       blind_noise_var, qpsk_symbols)

N, CP, D, df = 1024, 128, 3, 15e3


def probe(Hp, idx_p, s2, n_sub):
    even, odd = idx_p[0::2], idx_p[1::2]
    pred = interp_full_band(Hp[0::2], even, n_sub)[odd]
    e_cv = float(np.mean(np.abs(pred - Hp[1::2]) ** 2))
    eps_int = max(e_cv - 2.0 * s2, 0.0)
    return e_cv, eps_int


def main():
    snrs = [0, 10, 20, 30]
    out = {}
    print(f"{'ch':>4} {'SNR':>4} | {'e_cv/s2':>8} {'eps_int/s2':>11} "
          f"{'tau_rms[Ts]':>12}")
    print("-" * 48)
    for ch in ("EPA", "EVA", "ETU"):
        delays, powers = make_pdp(ch)
        fs = N * df
        u = delays * fs
        tau_mean = np.sum(powers * u) / powers.sum()
        tau_rms = np.sqrt(np.sum(powers * (u - tau_mean) ** 2) / powers.sum())
        for snr in snrs:
            s2 = 10 ** (-snr / 10)
            rng = np.random.default_rng(20261129 + snr)
            idx_p = np.flatnonzero(pilot_mask(N, D))
            e_cv, e_int = [], []
            for _ in range(200):
                H, _ = draw_channel(rng, delays, powers, N, df, CP)
                X = qpsk_symbols(rng, N)
                W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
                Hp = (H * X + W)[idx_p] / X[idx_p]
                a, b = probe(Hp, idx_p, s2, N)
                e_cv.append(a); e_int.append(b)
            rec = dict(e_cv_over_s2=float(np.mean(e_cv) / s2),
                       eps_int_over_s2=float(np.mean(e_int) / s2),
                       tau_rms_ts=float(tau_rms))
            out.setdefault(ch, {})[str(snr)] = rec
            print(f"{ch:>4} {snr:>4} | {rec['e_cv_over_s2']:8.2f} "
                  f"{rec['eps_int_over_s2']:11.2f} {tau_rms:12.2f}")

    p = os.path.join(RESULTS, "run06_interp_probe.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
