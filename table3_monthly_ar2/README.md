# Table 3 and Supplementary Section B.4

## Reproduce the monthly reference

From the repository root, with the check requirements installed:

```sh
python reproduce.py table3
```

The command fits the monthly model and simulates the search from the frozen daily WTI file. It compares the resulting counts, probabilities and winners with `expected.json` and checks the daily column against the saved simulation bank. The command prints the location of the results in `runs/`.

For just the monthly calculation, run `python table3_monthly_ar2/monthly_search_check.py`. An optional argument accepts the extracted `extension/` directory, the original Habibnia companion ZIP, the replication appendix ZIP or either journal submission ZIP.

## Map the table to its numerical sources

The daily GARCH results are in checks/search_profile/search_winners.json in this repository. Running the root quick command reconstructs them from the saved simulation bank. In the new monthly output, use fresh_larger_run for the primary Table 3 results and same_seed_reproduction for the smaller, separately seeded sensitivity discussed in Supplementary Section B.4.

| Test in manuscript Table 3 | Daily GARCH p | Monthly log-index AR(2) p | Monthly result key under fresh_larger_run |
| --- | ---: | ---: | --- |
| Focal 3–4.5-year band treated as fixed | 0.0195 | 0.0561 | fixed_3_to_4_5_years |
| Focal band adjusted for the 87-band search | 0.2060 | 0.48445 | focal_adjusted_87_bands |
| Strongest band among the 87, global test | 0.0370 | 0.1503 | global_87_bands |
| Focal specification adjusted across 2,175 choices | 0.3485 | Not evaluated | — |
| Strongest specification among 2,175, global test | 0.0405 | Not evaluated | — |

For the first three rows, the WTI window begins in January 2000 and ends in September 2026. The four monthly index values from March through June 2020 are linearly interpolated. The focal share is 0.37024744. The winning band among the 87 is 2.75–3.75 years under daily GARCH and 3–4 years under monthly AR(2). The 2,175-choice GARCH winner is a separate comparison across bands, five start years and five treatments of the 2020 observations.

## Monthly simulation

The frozen daily input is extension/data/wti_daily_FRED_DCOILWTICO.csv in the Habibnia companion. The script differences successive observed daily WTI prices and calculates the monthly mean of their absolute dollar changes. It reproduces all observed shares against extension/results/search_specifications.csv. All 87 candidate bands have widths of 1, 1.5 or 2 years; their lower endpoints run in quarter-year steps starting at 1.5 years, with no upper endpoint above 10 years. Each share is normalized by total power at 1–12 years after linear detrending and a periodic Hann taper.

For the monthly reference, autoregressions of orders 1–12 are fitted to the log of the interpolated index on the common lag-selection sample. The Bayesian information criterion selects two lags. Each simulated path resamples centered residuals with replacement; the fitted coefficients are held fixed. After 1,000 burn-in months, the simulated log series is exponentiated and the same four-month interpolation is applied. Calibration records provide a mean and standard deviation for each candidate band. Each evaluation record is searched over all 87 bands. The fixed test compares raw focal shares; the two search tests compare the focal or highest observed standardized share with the maximum standardized share in each evaluation record. Each upper-tail probability is (exceedances + 1)/(evaluation paths + 1).

The primary run uses 9,999 calibration paths (seed 821673) and 19,999 independent evaluation paths (seed 587004). Its fixed, focal-adjusted and global exceedance counts are respectively 1,121, 9,688 and 3,005. The smaller run uses seed 121126 for 1,999 calibration and 9,999 separate evaluation paths; its global probability is 0.1821 (1,820 exceedances). The winner is the same 3–4-year band in both monthly runs. The JSON also includes an auxiliary check pairing the smaller run’s calibration with the primary evaluation sample.
