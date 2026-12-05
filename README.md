# Inside the CP window: per-tap shrinkage for statistics-free OFDM channel estimation

Reference implementation and simulation data for a pilot-aided OFDM channel
estimator that decides, from the received pilots alone, how much of each
delay-domain tap to keep.

The truncation window of DFT-LS is **kept**; only the weights inside it are
changed. The window is dimensioned for the worst delay spread the standard
permits, so on a shorter channel it keeps every tap that carries energy and
every tap that carries none. What it costs is therefore a fixed fraction of the
noise, `nu / n_p`, and the loss is taken at every operating point rather than
appearing as a high-SNR floor. The estimator replaces the binary keep/discard
decision inside the window with a per-tap Wiener weight whose two inputs are
measured from the pilots:

1. **Blind noise variance.** With the window at the CP, the coarse taps beyond
   it contain noise only, and their *median* (rescaled by `ln 2`) gives
   `sigma^2` without an SNR prior and without extra pilots. The median is
   unbiased here; it is used rather than the sample mean because it stays usable
   if the window is not at the CP or the channel reaches the end of the prefix,
   where leakage contaminates the tail. On the configurations of the manuscript
   the two statistics agree to 0.01 dB, so the robustness costs nothing.
2. **Interpolation-error probe.** A cross-validation step interpolates the even
   pilots onto the odd ones, which measures the interpolation error that no
   amount of tap shrinkage can remove. Its ratio to the noise variance sets a
   floor on the shrinkage; the weights are confined to `[eps, 1]` and `eps = 1`
   reproduces the CP window exactly, so the estimator spans the interval between
   the Wiener weight and the window and cannot fall below the window.

Between them sits a per-tap Wiener shrinkage with `|h|^2` smoothed over
neighbouring coarse taps.

## Two structural facts the code depends on

- One coarse tap is **one sample period**: the pilot-domain IDFT peaks at the
  tap equal to the path delay, so `nu = min(N_cp, n_p)`. The CP is a maximum of
  the MSE curve, not merely an upper bound on the support (`run24`).
- Because the noise reference is the tail beyond the CP, the method requires
  `n_p > N_cp`, i.e. `D < N / N_cp = 8` for this system. At `D = 8` the tail is
  empty and there is no noise estimate; `D = 7` leaves 19 taps (`run24`).

## Contents

| path | contents |
|:--|:--|
| `sim/ofdm_link.py` | Link-level simulator: 3GPP TS 36.101 EPA/EVA/ETU profiles, finite-length FIR channel with sub-sample path placement, QPSK, and the LS / DFT-LS / LMMSE baselines |
| `sim/atsd.py` | The proposed estimator (`atsd_estimate`), plus the two building blocks it exposes for ablation |
| `sim/run*.py` | One script per experiment; each prints a table and writes one JSON file |
| `results/*.json` | The numbers those scripts produced, exactly as shipped |
| `refs/REFERENCES.md` | DOIs of the cited literature |

**Not included, by design:** the manuscript source, every figure, and every
plotting script. Figures are reproducible from `results/` alone; this
repository ships the data layer, not the typesetting layer. Third-party
article PDFs are not redistributed — `refs/REFERENCES.md` gives DOIs instead.

## A note on the window definition

Commits before 2026-12-04 used the decimated length
`nu = ceil(N_cp * n_p / N) = 43` for the truncation. That is wrong: the
`n_p`-point transform of the pilot grid has **one tap per sample period**, so the
window is `min(N_cp, n_p) = 128`, and 43 taps amount to 2.8 us of delay against a
CP of 8.3 us. Two scripts here settle it — `run23` compares the pilot-domain
truncation against the textbook `N`-point IDFT truncated to `N_cp` samples, and
`run24` sweeps `nu` and finds the MSE minimum at 128 on all three channels. Every
file in `results/` reflects the corrected window.

## Requirements

```
python >= 3.9
numpy  >= 1.24
```

No scipy, no matplotlib, no GPU, no compiled extensions. The shipped results
were produced with Python 3.11 and numpy 2.4.3; run `sim/check_env.py` first
and quote its output if you are comparing against them.

## Reproducing

```bash
cd sim
python check_env.py
python run07_full_compare.py     # -> ../results/run07_full_compare.json
```

Every script is self-contained, writes into `../results/`, and prints its own
table to stdout. Paths are resolved relative to the script, so the clone can
live anywhere.

| script | result file | establishes |
|:--|:--|:--|
| `run01_baseline.py` | `run01_baseline_EPA_D3.json` | Sanity floor: LS tracks `-SNR - 2.5 dB`, ATSD tracks its oracle-variance variant, LMMSE bounds both |
| `run03_variants.py` | `run03_variants_EPA.json` | Hard-window vs soft-shrinkage variants of the same tap rule |
| `run04_smooth_across_channels.py` | `run04_smooth_channels.json` | Optimal smoothing length per channel profile |
| `run05_eps_by_channel.py` | `run05_eps_channels.json` | The shrinkage floor as a function of the interpolation-limited regime |
| `run06_interp_error_probe.py` | `run06_interp_probe.json` | Accuracy of the cross-validation probe against the true interpolation error |
| `run07_full_compare.py` | `run07_full_compare.json` | Main MSE comparison, all channels, all SNRs, `D = 3` |
| `run09_ber.py` | `run09_ber.json` | BER at the detector output, same configurations |
| `run11_pilot_spacing.py` | `run11_pilot_spacing.json` | Sensitivity to pilot spacing `D = 2, 3, 4, 6` |
| `run12_complexity.py` | `run12_complexity.json` | Operation counts per symbol, against LMMSE |
| `run13_ablation.py` | `run13_ablation.json` | Leave-one-module-out ablation, including the floor |
| `run15_smoothing_edge.py` | `run15_smoothing_edge.json` | Cost of the boundary convention in the tap smoothing |
| `run16_noise_bias.py` | `run16_noise_bias.json` | Mean-vs-median bias of the blind variance estimate, with the window at the CP |
| `run17_implementable.py` | `run17_implementable.json` | Head-to-head against the two estimators that need no more information than ATSD: an LMMSE fed a profile estimated from the pilots, and a threshold rule on the same taps (fixed `kappa`, and `kappa` tuned per SNR) |
| `run18_multiseed.py` | `run18_multiseed.json` | Repeatability: ten seeds for the nine 30 dB configurations, with the floor kept and removed |
| `run19_sensitivity.py` | `run19_sensitivity.json` | Sweeps of the smoothing length and of `k_eps` |
| `run20_ber_fine.py` | `run20_ber_fine.json` | BER on a 1 dB grid through the waterfall, with raw error counts |
| `run21_multiseed_grid.py` | `run21_multiseed_grid.json` | The full grid at ten seeds: 12 channel/spacing combinations x 4 SNRs x 10 realisations, the basis of the repeatability table |
| `run22b_cp_clean.py` | `run22b_cp_clean.json` | Estimator CP sensitivity with the channel FIR held fixed, so the arms see the same channel |
| `run23_canonical_grid.py` | `run23_canonical_grid.json` | The textbook check: `N`-point IDFT truncated to CP samples vs pilot-domain truncation to `nu` taps, which is what identifies one tap as one sample |
| `run24_cp_window.py` | `run24_cp_window.json` | Where the window belongs (sweep of `nu`), the pilot-spacing envelope, and the cost of a misreported CP |
| `run25_reconstruction.py` | `run25_reconstruction.json` | The same weighted taps lifted to the band by three rules, which is what prices the piecewise-linear reconstruction: worth 0.16 and 0.50 dB on EPA and EVA at 30 dB, 7.2 dB on ETU, and a cost of 0.3--0.7 dB at 0 dB where the linear rule regularises |
| `run27_four_row.py` | `run27_four_row.json` | Four estimators on one axis at identical settings, so the 4.25 dB gap to an LMMSE with the true profile and the 7.2 dB that an exact reconstruction returns are read as one accounting instead of two contradictory numbers |

## Conventions shared by every experiment

- `N = 1024` subcarriers, `CP = 128`, subcarrier spacing `15 kHz`, QPSK.
- Pilot spacing `D = 3` unless a script varies it (`n_p = 342`).
- Signal power normalised to unity, so `sigma^2 = 10^(-SNR/10)`.
- `MSE` and `BER` are evaluated on the `N - n_p = 682` **data** subcarriers
  only. The pilot positions, where the estimate is exact by construction,
  would otherwise dilute the comparison.
- Path delays that are not multiples of the sampling period are placed by
  band-limited interpolation, which is what produces the leakage that a fixed
  truncation has to absorb. Rounding delays to the sampling grid would make
  the channel exactly sparse and would flatter DFT-LS.
- Every script fixes its seed with `numpy.random.default_rng(...)`; the value
  is written at the top of the script and the number of Monte-Carlo symbols is
  in the argument to `run(...)`.

## Verification status

All twenty-two scripts were re-run from inside this repository and their output
compared field-by-field against the shipped JSON:

| file | result |
|:--|:--|
| 19 of 22 | every value identical |
| `run12_complexity.json` | `analytic` identical; only `measured_ms` (wall clock) differs |
| `run17_implementable.json` | identical except `_sec` (wall clock) and a few `LMMSE-est` entries that differ in the 14th–15th significant digit (<1e-13 relative, BLAS summation order) |
| `run18_multiseed.json` | same as above: `_sec`-free, but the `LMMSE-est` means differ in the 13th digit |

Compare values rather than bytes: `.gitattributes` normalises line endings to LF,
so a Windows run and a clone differ in carriage returns while agreeing on every
number. No shipped file quotes a wall clock; the manuscript uses the `analytic`
counts of `run12` only.

## Citation

If you use this code or these results, please cite the repository:

> Gao, S. (2026). *Inside the CP window: per-tap shrinkage for statistics-free
> OFDM channel estimation — reference simulator, experiments and simulation
> results* [Computer software]. GitHub.
> https://github.com/sgao-academics/ofdm-atsd-repro

Author ORCID: [0009-0004-5641-3581](https://orcid.org/0009-0004-5641-3581).
No archival DOI has been minted yet; the URL above is the identifier to quote.

## Licence

Code under the MIT licence (`LICENSE`); the JSON files under CC BY 4.0.
