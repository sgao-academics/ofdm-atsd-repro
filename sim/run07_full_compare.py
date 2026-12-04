# -*- coding: utf-8 -*-
"""Full comparison: LS / DFT-LS / ATSD (fixed) / ATSD (adaptive) / LMMSE-bounds,
on EPA / EVA / ETU.  Also records the eps the adaptation chooses, which is the
evidence that step 3 of the pipeline does its job.
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS   # repo-relative results/
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, lmmse, qpsk_symbols)
from atsd import atsd_estimate

N, CP, D, df = 1024, 128, 3, 15e3
METHODS = ["LS", "DFT-LS", "ATSD-fixed", "ATSD-adaptive", "LMMSE"]


def run(rng, ch, snr, n_sym):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool); is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())
    se = {m: 0.0 for m in METHODS}
    eps_used, gam_used = [], []

    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Y = H * X + W
        Hp = Y[idx_p] / X[idx_p]
        H_int = interp_full_band(Hp, idx_p, N)

        H_ad, diag = atsd_estimate(Hp, idx_p, N, CP, return_diag=True)
        H_fx, _ = atsd_estimate(Hp, idx_p, N, CP, k_eps=0.0, return_diag=True)
        eps_used.append(diag["eps"]); gam_used.append(diag["gamma"])

        est = {
            "LS": H_int,
            "DFT-LS": dft_ls_pilot(Hp, idx_p, N, CP)[0],
            "ATSD-fixed": H_fx,
            "ATSD-adaptive": H_ad,
            "LMMSE": lmmse(H_int, delays, powers, s2, df, N, CP),
        }
        for m, He in est.items():
            se[m] += np.sum(np.abs(He[data] - H[data]) ** 2)

    res = {m: 10 * np.log10(v / (n_sym * nd)) for m, v in se.items()}
    res["_eps_mean"] = float(np.mean(eps_used))
    res["_gamma_median"] = float(np.median(gam_used))
    return res


def main():
    snrs = [0, 5, 10, 15, 20, 25, 30]
    allout = {}
    for ch in ("EPA", "EVA", "ETU"):
        print(f"\n===== {ch} (D=3, CP=128, {len(snrs)} SNR points) =====")
        print(f"{'SNR':>4} | " + " | ".join(f"{m:>13}" for m in METHODS)
              + " |    eps   gamma")
        print("-" * 92)
        ch_out = {}
        for snr in snrs:
            rng = np.random.default_rng(20261129 + snr)
            r = run(rng, ch, snr, 300)
            ch_out[str(snr)] = r
            print(f"{snr:>4} | " + " | ".join(f"{r[m]:>13.2f}" for m in METHODS)
                  + f" | {r['_eps_mean']:6.3f} {r['_gamma_median']:7.2f}")
        allout[ch] = ch_out

        # verdict lines
        ad = [ch_out[str(s)]["ATSD-adaptive"] for s in snrs]
        ls = [ch_out[str(s)]["LS"] for s in snrs]
        df = [ch_out[str(s)]["DFT-LS"] for s in snrs]
        worse = [(s, a - l) for s, a, l in zip(snrs, ad, ls) if a > l]
        print(f"  vs LS   : worst regression {max([a - l for a, l in zip(ad, ls)]):+.2f} dB"
              f"  | mean gain {np.mean([l - a for a, l in zip(ad, ls)]):+.2f} dB")
        print(f"  vs DFT-LS: mean gain {np.mean([d - a for d, a in zip(df, ad)]):+.2f} dB"
              f"  | max gain {max([d - a for d, a in zip(df, ad)]):+.2f} dB")
        if worse:
            print("  !! still worse than LS at:", [(s, round(d, 2)) for s, d in worse])

    p = os.path.join(RESULTS, "run07_full_compare.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(allout, f, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
