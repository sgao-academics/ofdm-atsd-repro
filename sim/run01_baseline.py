# -*- coding: utf-8 -*-
"""Baseline + proposed estimators, EPA / D=3.

Expected signatures
  * LS  MSE (dB) ~= -SNR shifted by the interpolation factor (about -2.5 dB)
  * DFT-LS with the CP-mapped window beats LS at low SNR but hits a floor
    at high SNR, because the CP window keeps far more taps than the channel
    actually occupies
  * ATSD (soft shrinkage, blind sigma^2) tracks the oracle-variance variant,
    i.e. the blind noise estimate costs almost nothing
  * LMMSE is the upper bound (it knows the true delay profile)
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS   # repo-relative results/
from ofdm_link import run_point, METHODS

OUT = RESULTS
os.makedirs(OUT, exist_ok=True)


def main():
    cfg = dict(N=1024, CP=128, df=15e3, pilot_spacing=3,
               channel="EPA", delay_offset_ts=0.0)
    snrs = [0, 10, 20, 30]
    n_sym = 200
    rng = np.random.default_rng(20261129)

    hdr = " | ".join(f"{m:>15}" for m in METHODS)
    print(f"config: {cfg}  n_sym={n_sym}  seed=20261129")
    print(f"{'SNR':>4} | {hdr}")
    print("-" * (7 + 18 * len(METHODS)))

    rows = []
    for snr in snrs:
        t0 = time.time()
        r = run_point(rng, cfg, snr, n_sym)
        rows.append({"snr_db": snr,
                     "mse_db": {m: r[m]["mse_db"] for m in METHODS},
                     "ber": {m: r[m]["ber"] for m in METHODS}})
        print(f"{snr:>4} | " + " | ".join(f"{r[m]['mse_db']:>15.2f}" for m in METHODS)
              + f"   ({time.time() - t0:.1f}s)")

    print("\nBER")
    print(f"{'SNR':>4} | {hdr}")
    for row in rows:
        print(f"{row['snr_db']:>4} | " + " | ".join(
            f"{row['ber'][m]:>15.2e}" for m in METHODS))

    lp = os.path.join(OUT, "run01_baseline_EPA_D3.json")
    with open(lp, "w", encoding="utf-8") as f:
        json.dump({"cfg": cfg, "n_sym": n_sym, "seed": 20261129, "rows": rows},
                  f, indent=2, ensure_ascii=False)
    print(f"\nsaved {lp}")


if __name__ == "__main__":
    main()
