# Replication package: A three-to-four-year rhythm in WTI crude oil price volatility since 2000

Version 1.0, October 2026

**Repository edition.** This is the documentation for Gourdie’s original distribution. The October preprint PDF listed below is omitted here. It is not a computational input. The original distribution checksums, including those of the PDF and this README as distributed, are preserved in `SHA256SUMS.txt`. Use the repository-root `python reproduce.py verify` for the files in this edition.

Robert G. Gourdie, Fralin Biomedical Research Institute, Virginia Tech, Roanoke, Virginia, USA. Contact: gourdier@vtc.vt.edu

Earlier work on this topic was published under the pen name Tom Therramus.

This package reproduces every number, table and figure in the preprint "A three-to-four-year rhythm in WTI crude oil price volatility since 2000: spectral and wavelet evidence against permutation, red-noise and GARCH null models" (`docs/WTI_volatility_rhythm_arXiv_preprint.pdf`). It also reproduces the figures and statistics quoted in the general articles "The Clock Under the Headlines", "Does Oil Price Volatility Keep a Beat?" (IAEE Energy Forum) and "Oil Has a Pulse".

**Correction, October 2026.** Earlier drafts computed the degrees of freedom for the scale-averaged wavelet test (Torrence and Compo eq. 28) with the decorrelation factor 0.6 in place of the midpoint scale S_mid. This made the 95% band threshold too low. The corrected test is in this version: for the author's index the 3 to 4.5 year band is significant in 26.9% of reliable months since 2000 (previously reported as 50.4%) and in none before. Wavelet figures quoted in the general articles predate the correction. No other result is affected.

## Quick start

```
pip install -r requirements.txt
cd code
python analysis_main.py        # about 3 minutes; writes outputs/
python figures.py              # figures F1 and F9 (F8 optional, see below)
python check_reproduction.py   # compares the fresh run with reference/results_published.json
python brent_check.py          # Appendix A (Brent); about 2 minutes. Rerun check_reproduction.py to check it too
python brent_spectra.py        # Appendix A Figures A1-A2 and Table A2; about 2 minutes. check_reproduction.py checks it too
python price_preserving_null.py  # Section 4.6 price-preserving nulls (last two rows of Table 4); about 1 minute. check_reproduction.py checks it too
```

All random generators are seeded (NumPy 2026; arch Student-t 20261; 2027 and 20271 in `price_preserving_null.py`). With the package versions in `requirements.txt`, every value reproduces exactly and `check_reproduction.py` reports no differences. With other versions, p-values and GARCH percentiles may move by Monte Carlo noise only, about 0.005 at p = 0.02.

## Contents

| Path | What it is |
|---|---|
| `data/wti_daily_FRED_DCOILWTICO.csv` | Daily WTI Cushing spot price, $/bbl, 1986-01-02 to 2026-09-29. FRED series DCOILWTICO (source: U.S. Energy Information Administration), downloaded October 2026. Identical, day for day, to EIA file RWTCd.xls. |
| `data/cpi_monthly_FRED_CPIAUCSL.csv` | CPI-U, all items, seasonally adjusted, monthly to 2026-08. FRED series CPIAUCSL (source: U.S. Bureau of Labor Statistics), October 2026 vintage. Used only for the inflation-adjusted variant. |
| `data/brent_daily_FRED_DCOILBRENTEU.csv` | Daily Europe Brent spot price, $/bbl, 1987-05-20 to 2026-09-29. FRED series DCOILBRENTEU (source: U.S. Energy Information Administration), downloaded October 2026. Used only in Appendix A. |
| `data/event_values_cited.csv` | The nine OVX and Brent values quoted in the general articles, with sources. They are not used in any statistical test. |
| `code/analysis_main.py` | The complete analysis. It builds the index, applies the COVID mask, computes the periodogram and band share, and runs the shuffle, AR(1) and GARCH nulls, the index variants, the robustness checks, the peaks and projection, and the wavelet. It writes `outputs/results.json`, the intermediate CSVs and figures F2 to F7. |
| `code/figures.py` | Figures F1 and F9, plus F8 if the optional event data are present. |
| `code/check_reproduction.py` | Compares a fresh `outputs/results.json` (and `outputs/brent_results.json`, if present) with the published values. |
| `code/brent_check.py` | Appendix A: the main tests and the burst chronology on Brent spot, with the same functions, settings and seeds. Writes `outputs/brent_results.json`, `outputs/brent_monthly_index.csv` and `outputs/FA3_brent_chronology.png`. |
| `code/brent_spectra.py` | Brent frequency spectra as companions to Figures 4 and 6: pre- and post-2000 nominal spectra, and four index versions for 2000 to 2026, all without the COVID mask, against GARCH 95th percentiles. Adds inflation-adjusted, level-normalized and percentage variants (GARCH 500 replicates). It reproduces the Table A1 nominal rows exactly and checks this. Writes `outputs/brent_spectra_results.json`, `outputs/brent_spectra.csv`, `outputs/FA1_brent_prepost.png` and `outputs/FA2_brent_variants.png`. |
| `code/price_preserving_null.py` | Section 4.6: nulls that keep the observed price path and randomize only the proportional moves (simulated daily dollar move = previous day's observed price x \|exp(s) - 1\|, with s from the fitted GARCH model or the observed returns permuted). Run for WTI 2000 to 2026 (masked) and 1986 to 1999, and Brent 2000 to 2026 and 1987 to 1999 (unmasked), 1,000 replicates each. Also reports the band share of the monthly price level. Writes `outputs/price_preserving_results.json` and `outputs/price_preserving_null_shares.csv`. |
| `code/shuffle_more_reps.py` | The supplementary permutation test in the note to Table 2: 3,000 permutations under each of three further seeds. |
| `code/fetch_event_data.py` | Optional. Downloads OVX (FRED OVXCLS) and Brent spot (FRED DCOILBRENTEU) for figure F8. |
| `outputs/` | The published outputs (see below). |
| `reference/results_published.json` | A frozen copy of the published `results.json`. |
| `reference/brent_results_published.json` | A frozen copy of the published `brent_results.json`. |
| `r_check/` | An independent reimplementation in R and its output (see below). |
| `docs/METHODS_SPECIFICATION.md` | A step-by-step specification, enough to reimplement the analysis without this code. |
| `docs/WTI_volatility_rhythm_arXiv_preprint.pdf` | The preprint. |
| `SHA256SUMS.txt` | Checksums for every file. |

The files in `outputs/` are:

- `results.json`: every reported statistic.
- `monthly_indexes.csv`: all four index versions, raw and COVID-masked, and the six-month centered mean.
- `spectra.csv`: periodograms and the pointwise GARCH 95th percentile.
- `null_band_shares.csv`: the band share for every simulated history behind the main p-values.
- `wavelet_band_power.csv`: monthly 3 to 4.5 year band power relative to its 95% threshold.
- `brent_results.json` and `brent_monthly_index.csv`: Appendix A.
- `price_preserving_results.json` and `price_preserving_null_shares.csv`: the price-preserving nulls of Section 4.6.
- `F1` to `F9` and `FA1` to `FA3` PNG figures, plus `run_log.txt`, `check_log.txt`, `brent_log.txt` and `brent_spectra_log.txt`.

## Preprint figures and tables

| Preprint | Package file | Source in `results.json` |
|---|---|---|
| Figure 1 (three panels: daily price, daily first derivative, monthly index) | `outputs/F1_preprint.png` | `peaks` |
| Single-panel index chart used in the general articles | `outputs/F1_index.png` | `peaks` |
| Figure 2 | `outputs/F2_spectrum.png` | `main[0]`, `main[1]`; `spectra.csv` |
| Figure 3 | `outputs/F3_nulls.png` | `main[0]`; `null_band_shares.csv` |
| Figure 4 | `outputs/F4_prepost.png` | `main[0]`, `main[2]` |
| Figure 5 | `outputs/F5_wavelet.png` | `wavelet`; `wavelet_band_power.csv`. The log₂ viridis presentation was adapted from a blind GPT 6.1 Sol reimplementation; the computation is unchanged. |
| Figure 6 | `outputs/F6_variants.png` | `variants` |
| Figure 7 | `outputs/F7_robust.png` | `robust` (start years) |
| Figure 8 | `outputs/F9_clock.png` | `clock` |
| Table 1 | | `peaks`, `clock` |
| Table 2 | | `main` |
| Table 3 | | `variants` |
| Table 4 | | `robust`; last two rows from `price_preserving_results.json` |
| Table 5 | | `wavelet` |
| Table 6 | | `clock` |
| Table A1 | | `brent_results.json`: `main` |
| Figure A1 | `outputs/FA1_brent_prepost.png` | `brent_spectra_results.json`: `nominal` (same values as `brent_results.json`) |
| Table A2, Figure A2 | `outputs/FA2_brent_variants.png` | `brent_spectra_results.json`: `variants` |
| Figure A3 | `outputs/FA3_brent_chronology.png` | `brent_results.json`: `peaks_unmasked`, `clock_unmasked`, `clock_masked` |

The preprint uses the same figures with the titles removed. `F8_events.png`, the Brent and OVX event timing, appears only in "The Clock Under the Headlines".

## Key definitions

- **Index:** the monthly mean of |P(d) - P(d-1)|, the absolute daily change in the WTI spot price in $/bbl. This is the author's "first derivative" of the daily price.
- **COVID mask:** the monthly values for March to June 2020 are replaced by linear interpolation. The rule was fixed before testing, and unmasked results are reported alongside.
- **Band share S:** periodogram power at periods of 3 to 4.5 years divided by power at 1 to 12 years. The series is linearly detrended and standardized, with a Hann taper and nfft 4096.
- **p-value:** (k + 1)/(n + 1), where k is the number of the n simulated histories with S at or above the observed value.
- **GARCH null:** a GARCH(1,1) model with Student-t errors, fitted to daily log returns in the window. Simulated returns are rebuilt into price paths, and the index is recomputed from them exactly as for the real data.

## Independent reimplementation in R

`r_check/crosscheck.R` is the analysis rewritten in R. It uses a different GARCH estimator (fGarch), its own simulator, periodogram, peak finder and Torrence-Compo wavelet, and different seeds. Tested with R 4.5.2 and fGarch 4052.93.

```
cd r_check
Rscript crosscheck.R   # writes r_log.txt and two CSVs
```

Every non-random quantity matches the Python results exactly: the dominant periods, band shares, peak and onset dates, projection and primary-index wavelet intervals. The p-values agree within Monte Carlo error. `r_check/brent_crosscheck.R` runs the same R code on Brent for Appendix A (`Rscript brent_crosscheck.R > brent_r_log.txt`; writes `brent_r_results.csv`). It matches every non-random Brent value exactly. For 1987 to 1999 the fGarch estimate has alpha + beta = 1.0012, so the script reduces beta to give 0.999 before simulating, and says so in the log. `r_check/shuffle_more_reps.R` repeats the main permutation test with 3 x 3,000 permutations, giving p = 0.005 to 0.007.

## Optional: figure F8

The published F8 uses the OVX index and ICE Brent front-month futures, which are third-party data and are not redistributed here. (The Brent spot series in `data/` is the EIA assessment used in Appendix A.) To redraw F8, run `python fetch_event_data.py` and then `python figures.py`:

- The OVX values from FRED are identical to those used.
- The Brent line will be FRED's spot series, not the ICE front-month futures in the published figure. Its level differs slightly; its timing does not.

## Software

Python 3.14.3 with numpy 2.5.3, pandas 3.0.6, scipy 1.18.1, matplotlib 3.11.2 and arch 8.0.0. Optional: R 4.5.2 with fGarch.

## Citation

If you use this package, please cite the preprint and this package (see `CITATION.cff`).

## Licence

- **Code:** MIT (see `LICENSE`).
- **Documentation, figures and derived outputs:** CC BY 4.0.
- **Input data:** the WTI, Brent spot and CPI series are U.S. government works (EIA and BLS) obtained through FRED, and FRED's terms of use apply.
