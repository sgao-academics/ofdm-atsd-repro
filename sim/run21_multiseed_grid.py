# -*- coding: utf-8 -*-
"""Ten seeds on every operating point of the manuscript, not only at 30 dB.

The main curves are one 300-symbol realisation per point with a seed shared by
all estimators, which makes each comparison paired but leaves the reader with a
single sample.  This script repeats the whole grid so that the standard
deviation of every quoted difference is available, and so that the total number
of independent channel realisations behind the paper can be stated: 45 points
x 10 seeds x 300 symbols.

It reuses run07 (D=3) and run11 (D=2, 4, 6) rather than re-implementing them,
so nothing here can drift from the numbers in the manuscript.  Every spacing
used here is inside the estimator's envelope n_p > n_cp.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS
import run07_full_compare as R7
import run11_pilot_spacing as R11

OUT = os.path.join(RESULTS, "run21_multiseed_grid.json")
SNR7 = [0, 5, 10, 15, 20, 25, 30]
SNR4 = [0, 10, 20, 30]
NSEED = 10
NSYM = 300


def seed_of(k, snr):
    # k = 0 reproduces the seed used for the figures in the manuscript
    return 20261129 + 1000 * k + snr


def main():
    out = {}
    total = 0
    for ch in ("EPA", "EVA", "ETU"):
        for D in (2, 3, 4, 6):
            snrs = SNR7 if D in (3, 6) else SNR4
            key = "%s_D%d" % (ch, D)
            out[key] = {}
            for snr in snrs:
                runs = []
                for k in range(NSEED):
                    rng = np.random.default_rng(seed_of(k, snr))
                    r = (R7.run(rng, ch, snr, NSYM) if D == 3
                         else R11.run(rng, ch, D, snr, NSYM))
                    runs.append({m: float(v) for m, v in r.items()
                                 if not m.startswith("_")})
                    total += NSYM
                out[key][str(snr)] = runs
                a = [x["ATSD-adaptive"] if D == 3 else x["ATSD"] for x in runs]
                ls = [x["LS"] for x in runs]
                d = [b - c for b, c in zip(a, ls)]
                m = sum(d) / len(d)
                sd = (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5
                print("  %-9s %2d dB  ATSD-LS %+.3f +- %.3f  (seed0 %+.3f)"
                      % (key, snr, m, sd, d[0]))
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print("\n%d points, %d seeds, %d symbols  ->  %d channel realisations"
          % (sum(len(v) for v in out.values()), NSEED, NSYM, total))
    print("written:", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
