# -*- coding: utf-8 -*-
"""Repeatability of the decisive differences.

Every number in the manuscript comes from a single 300-symbol realisation.
The claims that rest on 0.04-0.25 dB therefore need an error bar, or they
cannot be told apart from common random numbers doing their job.

Seeds are nested: seed index 0 is the seed used by run07/run11, so the point
estimates quoted in the text are the first member of each sample and the
spread is measured around that same estimator, not around a different one.
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, channel_basis, qpsk_symbols)
from atsd import atsd_estimate
from run17_implementable import est_pdp_from_pilots, lmmse_basis

N, CP, df = 1024, 128, 15e3
from common_paths import RESULTS as CSV   # repo-relative results/
BASE = 20261129
NSEEDS = 10


def one(rng, ch, D, snr, n_sym):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool); is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())
    delays_int = np.arange(CP) / (N * df)
    A_int = channel_basis(delays_int, CP, N, df)

    keys = ["LS", "DFT-LS", "ATSD", "pure", "LMMSE-est"]
    se = {k: 0.0 for k in keys}
    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Y = H * X + W
        Hp = Y[idx_p] / X[idx_p]
        H_int = interp_full_band(Hp, idx_p, N)
        H_ad, _ = atsd_estimate(Hp, idx_p, N, CP, return_diag=True)
        H_pu = atsd_estimate(Hp, idx_p, N, CP, k_eps=0.0)
        p_f, s2_hat = est_pdp_from_pilots(Hp, CP, N)

        est = {
            "LS": H_int,
            "DFT-LS": dft_ls_pilot(Hp, idx_p, N, CP)[0],
            "ATSD": H_ad,
            "pure": H_pu,
            "LMMSE-est": lmmse_basis(H_int, A_int, p_f[:CP], s2_hat),
        }
        for m, He in est.items():
            se[m] += np.sum(np.abs(He[data] - H[data]) ** 2)

    return {m: 10 * np.log10(v / (n_sym * nd)) for m, v in se.items()}


def main():
    cfgs = [(ch, D, 30) for ch in ("EPA", "EVA", "ETU") for D in (3, 6, 12)]
    cfgs.append(("EVA", 3, 15))
    out = {}
    t0 = time.time()
    for ch, D, snr in cfgs:
        key = f"{ch}_D{D}_{snr}"
        runs = []
        for k in range(NSEEDS):
            # k=0 reproduces the seed used by run07/run11
            rng = np.random.default_rng(BASE + 1000 * k + snr)
            runs.append(one(rng, ch, D, snr, 300))
        arr = {m: np.array([r[m] for r in runs]) for m in runs[0]}
        res = {"_raw": {m: [round(float(x), 4) for x in v] for m, v in arr.items()}}
        for m in arr:
            res[m] = {"mean": float(arr[m].mean()), "sd": float(arr[m].std(ddof=1))}
        for a, b in (("ATSD", "LS"), ("pure", "LS"), ("ATSD", "DFT-LS"),
                     ("LMMSE-est", "ATSD"), ("pure", "ATSD")):
            g = arr[a] - arr[b]
            res[f"{a}-{b}"] = {"mean": float(g.mean()), "sd": float(g.std(ddof=1)),
                               "min": float(g.min()), "max": float(g.max())}
        out[key] = res
        d = res["ATSD-LS"]
        print(f"{key:>14} | ATSD-LS {d['mean']:+.3f} +- {d['sd']:.3f}  "
              f"pure-LS {res['pure-LS']['mean']:+.3f} +- {res['pure-LS']['sd']:.3f}"
              f"  pure-ATSD {res['pure-ATSD']['mean']:+.3f} +- {res['pure-ATSD']['sd']:.3f}"
              f"   [{time.time()-t0:.0f}s]")

    p = os.path.join(CSV, "run18_multiseed.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved", p)

    # seed-0 check against the single-run files
    for fname, ch_key, method in (("run07_full_compare.json", None, None),):
        ref = os.path.join(CSV, fname)
        if not os.path.exists(ref):
            continue
        d = json.load(open(ref, encoding="utf-8"))
        worst = 0.0
        for ch in ("EPA", "EVA", "ETU"):
            r = out[f"{ch}_D3_30"]
            worst = max(worst, abs(r["LS"]["mean"] * 0 + r["_raw"]["LS"][0] - d[ch]["30"]["LS"]))
            worst = max(worst, abs(r["_raw"]["ATSD"][0] - d[ch]["30"]["ATSD-adaptive"]))
        print(f"seed-0 vs run07: max |diff| = {worst:.1e} dB",
              "OK" if worst < 1e-9 else "MISMATCH")


if __name__ == "__main__":
    main()
