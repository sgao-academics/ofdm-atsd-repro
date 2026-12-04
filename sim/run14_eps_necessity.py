# -*- coding: utf-8 -*-
"""Is the adaptive eps still needed once the noise estimate is median-based?

D=3 says no (pure shrinkage is 0.23 dB better on ETU).  But large pilot spacing
is where shrinkage should hurt most, because the interpolation error dominates.
If pure shrinkage falls clearly below LS at D=12, eps earns its place; if it
stays at/above LS everywhere, eps should be dropped from the paper.
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS   # repo-relative results/
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       qpsk_symbols)
from atsd import atsd_estimate

N, CP, df = 1024, 128, 15e3


def run(rng, ch, D, snr, n_sym):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool); is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())
    keys = ["LS", "pure", "adaptive"]
    se = {k: 0.0 for k in keys}
    eps_l = []

    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Y = H * X + W
        Hp = Y[idx_p] / X[idx_p]

        H_pure = atsd_estimate(Hp, idx_p, N, CP, k_eps=0.0)
        H_ad, dg = atsd_estimate(Hp, idx_p, N, CP, return_diag=True)
        eps_l.append(dg["eps"])
        est = {
            "LS": interp_full_band(Hp, idx_p, N),
            "pure": H_pure,
            "adaptive": H_ad,
        }
        for k, He in est.items():
            se[k] += np.sum(np.abs(He[data] - H[data]) ** 2)

    r = {k: 10 * np.log10(v / (n_sym * nd)) for k, v in se.items()}
    r["_eps"] = float(np.mean(eps_l))
    return r


def main():
    snrs = [10, 20, 30]
    out = {}
    verdict = []
    for ch in ("EVA", "ETU"):
        for D in (6, 12):
            print(f"\n===== {ch}, D={D} =====")
            print(f"{'SNR':>4} | {'LS':>8} | {'pure':>8} | {'adaptive':>8} | {'eps':>6} | pure-LS  ad-LS")
            print("-" * 74)
            key = f"{ch}_D{D}"
            out[key] = {}
            for snr in snrs:
                rng = np.random.default_rng(20261129 + snr)
                r = run(rng, ch, D, snr, 300)
                out[key][str(snr)] = r
                verdict.append((key, snr, r["LS"], r["pure"], r["adaptive"]))
                print(f"{snr:>4} | {r['LS']:>8.2f} | {r['pure']:>8.2f} | "
                      f"{r['adaptive']:>8.2f} | {r['_eps']:6.3f} | "
                      f"{r['pure']-r['LS']:>+7.2f}  {r['adaptive']-r['LS']:>+6.2f}")

    worst_p = max(v[3] - v[2] for v in verdict)
    worst_a = max(v[4] - v[2] for v in verdict)
    print(f"\nworst regression vs LS:  pure {worst_p:+.2f} dB | adaptive {worst_a:+.2f} dB")

    p = os.path.join(RESULTS, "run14_eps_necessity.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved", p)


if __name__ == "__main__":
    main()
