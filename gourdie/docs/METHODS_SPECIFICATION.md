# Methods specification

This document specifies every step of the analysis in "A three-to-four-year rhythm in WTI crude oil price volatility since 2000" (R. G. Gourdie, 2026), precisely enough to reimplement it from the raw data without the code in this package. The R reimplementation in `r_check/` follows the same specification.

Two things are required of a faithful reimplementation:

- Non-random quantities should reproduce exactly: dominant periods, band shares, peak and onset dates, the clock fit and the wavelet runs.
- Simulated p-values should agree within Monte Carlo error.

## Step 1. Data

1. **WTI daily spot price**, Cushing, Oklahoma, in dollars per barrel. Either source gives identical values:
   - the EIA spreadsheet RWTCd.xls (https://www.eia.gov/dnav/pet/hist/RWTCD.htm). Use sheet "Data 1"; the first two rows are headers, then Date and Price columns.
   - FRED series DCOILWTICO (https://fred.stlouisfed.org/series/DCOILWTICO), CSV.

   If you are given a different Excel file, identify the date and price columns and confirm they hold daily WTI spot prices.
2. **CPI-U monthly**, FRED series CPIAUCSL (https://fred.stlouisfed.org/series/CPIAUCSL), seasonally adjusted, using the latest available vintage.

Loading rules:

- Parse dates.
- Coerce prices to numbers and drop missing values. FRED marks holidays with blanks or ".".
- Keep 1986-01-02 to 2026-09-30 inclusive.
- Sort by date.
- Do not fill or interpolate missing days.

Check these four values before going further: the number of daily observations, the first and last dates, and the minimum price with its date. If the minimum is not a negative value in April 2020, stop and check the data.

## Step 2. Daily series

Let p_t be the daily price, in trading-day order.

- **Nominal index (primary):** dP_t = |p_t - p_(t-1)|, in dollars. The first value is undefined and dropped.
- **Inflation-adjusted:** real_t = p_t × CPI_last / CPI_(month of t). CPI is forward-filled to daily dates. CPI_last is the last CPI value in the file. Then dR_t = |real_t - real_(t-1)|.
- **Level-normalized:**
  - L_t is the centered rolling mean of p over a 1,260-trading-day window: days t-630 to t+629 inclusive, with partial windows at the ends.
  - L_t is defined only where the window holds at least 252 observations.
  - dN_t = |p_t - p_(t-1)| / L_t.
- **Percentage (log-return) index:**
  - r_t = ln(p_t) - ln(p_(t-1)), only where both p_t > 0 and p_(t-1) > 0. Otherwise r_t is missing.
  - The percentage index is |r_t|.

Daily differences always use the previous trading day in the full series, even when a later step selects a window. The first day in a window keeps its difference from the day before the window.

## Step 3. Monthly index and COVID mask

- **Monthly index:** the mean of the daily values within each calendar month, labelled by month.
- **COVID mask:**
  - Set the monthly values for 2020-03, 2020-04, 2020-05 and 2020-06 to missing.
  - Fill them by linear interpolation between 2020-02 and 2020-07.
  - The masking window must not be chosen by looking at results; it is fixed here.

## Step 4. Spectral statistic

For any monthly series x of length N:

1. Remove a least-squares linear trend.
2. Standardize to mean 0 and population standard deviation 1 (divide by N, not N-1).
3. Apply a periodic Hann taper, w_n = 0.5 - 0.5·cos(2πn/N) for n = 0 to N-1. This is scipy's `get_window('hann', N)`.
4. Zero-pad to 4,096 points and compute the periodogram |FFT|². The sampling rate is 12 per year, so the frequency of FFT bin k is k·12/4096 cycles per year. Drop the zero-frequency bin. Constant scale factors do not matter, because only ratios are used. scipy's `signal.periodogram(x, fs=12, window='hann', nfft=4096, detrend=False)` after steps 1 and 2 is exactly right.
5. Convert each frequency to a period in years: period = 1/frequency.
6. **Band share S:** the summed power at periods from 3.0 to 4.5 years inclusive, divided by the summed power at periods from 1 to 12 years inclusive.
7. **Dominant period:** the period, between 1 and 12 years, with the largest power. Report it to 2 decimals.

## Step 5. Null models

For each null, compute S on every simulated series with exactly the procedure in Step 4.

- **One-sided p-value:** p = (number of simulated S ≥ observed S, plus 1) / (number of simulations, plus 1).
- **GARCH 95th percentile:** also report the 95th percentile of the simulated S values for the GARCH null.

**(a) Permutation (shuffle) null**

1. Take the daily values of the index within the analysis window, with missing values dropped.
2. Randomly permute the values while keeping the dates.
3. Recompute the monthly means.
4. Apply the COVID mask if the analysis uses it.
5. Compute S.

**(b) AR(1) red-noise null**

1. Detrend and standardize the observed monthly series as in Step 4.
2. Estimate a1 as the lag-1 Pearson correlation.
3. Simulate an AR(1) series y_t = a1·y_(t-1) + e_t, with e_t standard normal, of the same length. Use a burn-in of 200 points that you discard.
4. Compute S.

**(c) GARCH(1,1) Student-t null, rebuilt into price paths**

1. Take the log returns r_t (Step 2) within the window, multiply by 100, and drop missing values.
2. Winsorize at the 0.05th and 99.95th percentiles of the window's returns (linear-interpolation quantiles).
3. Fit a constant-mean GARCH(1,1) model with Student-t errors by maximum likelihood. In Python's `arch` this is `arch_model(x, vol='GARCH', p=1, q=1, dist='t')`; in R, `fGarch::garchFit(~garch(1,1), cond.dist='std')`.
4. For each replicate:
   - Simulate a return series of the same length as the fitted returns from the fitted parameters (mean, omega, alpha, beta, degrees of freedom). Use a 500-observation burn-in that you discard.
   - Divide by 100 and subtract the series mean, so there is no drift.
   - Build a price path. Let P0 be the window's first price (the real price for the inflation-adjusted index). Then P_k = P0·exp(cumulative sum of the simulated returns), and the full path is [P0, P_1, ..., P_n].
   - Build the simulated daily index the same way as the real one, and assign its values to the dates of the fitted returns:
     - Nominal and inflation-adjusted: |P_k - P_(k-1)|.
     - Level-normalized: |P_k - P_(k-1)| divided by the 1,260-day centered rolling mean of the simulated path, with at least 252 observations, computed on P_1 to P_n.
     - Percentage: |simulated return|.
   - Take monthly means, apply the COVID mask if the analysis uses it, drop any missing months, and compute S.

## Step 6. Main analyses (nominal index)

Run Steps 4 and 5 for four windows. The analysis windows are:

- W1: 2000-01-01 to 2026-09-30, COVID masked (primary test)
- W2: 2000-01-01 to 2026-09-30, not masked
- W3: 1986-01-01 to 1999-12-31, not masked (pre-2000 control)
- W4: 2000-01-01 to 2019-12-31, not masked (pre-COVID subsample)

Replicates:

- W1, W2 and W3: 1,000 replicates for each of the three nulls.
- W4: 1,000 for the shuffle and AR(1) nulls, 500 for GARCH.

For each window, report:

- the dominant period
- S
- the shuffle, AR(1) and GARCH p-values
- the GARCH 95th percentile of S
- the fitted AR(1) a1

## Step 7. Index variants

Use the inflation-adjusted, level-normalized and percentage indexes. Run each on three windows: 1986 to 1999 (not masked), 2000 to 2026 (masked) and 2000 to 2019 (not masked).

- Nulls: AR(1) with 1,000 replicates and GARCH with 500 replicates. No shuffle null.
- The GARCH null for each variant must rebuild that variant, as described in Step 5(c).

For each run, report the dominant period, S, and the AR(1) and GARCH p-values.

## Step 8. Robustness checks (nominal index)

1. **Start year.**
   - Windows start on 1 January of 1996, 1998, 2000, 2002 and 2004, and all end on 2026-09-30, with the COVID mask.
   - Nulls: AR(1) with 1,000 replicates, GARCH with 300.
   - Report the dominant period, S and both p-values.
2. **Masking window.** For the 2000 to 2026 monthly index, mask and interpolate each of these month ranges in place of the standard mask:
   - 2020-04 only
   - 2020-03 to 2020-05
   - 2020-03 to 2020-06
   - 2020-02 to 2020-07

   Report the dominant period, S and the AR(1) p-value (1,000 replicates).
3. **Winsorizing instead of masking.**
   - Within 2000 to 2026, cap the daily nominal values at their 99.5th percentile.
   - Take monthly means, with no mask.
   - Report the dominant period, S and the AR(1) p-value.
4. **Band.** On the masked W1 monthly series, replace the 3.0 to 4.5 year band with each of these, for both the observed S and the AR(1) null:
   - 2.5 to 5.0 years
   - 3.0 to 4.0 years
   - 3.0 to 4.5 years
   - 3.5 to 4.5 years

   Report the dominant period, S and the AR(1) p-value.
5. **Price-preserving nulls.** These test whether the rhythm comes from the path of the price level rather than the timing of volatility.
   - Fit the GARCH(1,1) Student-t model of Step 5 to the window's daily log returns.
   - Each replicate: simulate a demeaned return series s of the same length. The simulated daily dollar move on day d is P(d-1) x |exp(s_d) - 1|, where P is the observed price. Take monthly means, apply the same mask as the observed index, and compute S.
   - Permutation version: the same, with s the observed daily log returns in random order.
   - Windows: WTI 2000 to 2026 (masked) and 1986 to 1999; Brent 2000 to 2026 and 1987-06 to 1999 (unmasked). 1,000 replicates each. Seeds: NumPy 2027, arch Student-t 20271.
   - Also report S and the dominant period of the monthly mean price itself.
   - Expected non-random values: price level S = 0.137 (WTI 2000 to 2026, dominant period 11.77 years). Published p-values (GARCH, permutation): WTI 2000 to 2026 0.018, 0.001; WTI 1986 to 1999 0.419, 0.038; Brent 2000 to 2026 0.027, 0.001; Brent 1987 to 1999 0.314, 0.035.

## Step 9. Burst peaks, onsets and projection

Use the full nominal monthly index, January 1986 to September 2026, with the COVID mask. Call it m.

1. **Smoothing.** The smoothed series is a 6-month centered rolling mean of m. The window for month i is months i-3 to i+2, and at least 3 values are required. This is pandas `rolling(6, center=True, min_periods=3)`.
2. **Peaks.**
   - Find local maxima of the smoothed series that are at least 24 months apart, with topographic prominence at least 0.5 × the sample standard deviation of the smoothed series (N-1 denominator).
   - This is scipy `find_peaks(smoothed, distance=24, prominence=0.5*sd)`. When peaks are closer than 24 months, keep the higher one.
3. **Onset.**
   - The baseline for month i is the median of m over the preceding 24 months, excluding month i itself, with at least 12 months required.
   - The onset is the first month, from 18 months before the peak up to the peak month, in which m exceeds 1.5 × that baseline.
   - The lead is the number of months from onset to peak.
4. **Intervals.**
   - Use only peaks from 2000 onward.
   - Convert each to a decimal year: year + (month - 0.5)/12.
   - Report the intervals between successive peaks, and their mean and standard deviation (N-1 denominator).
5. **Clock fit.**
   - Number the post-2000 peaks k = 0, 1, 2, and so on.
   - Regress the decimal year on k by ordinary least squares.
   - Report the slope, the intercept, R², and the residual SD s (n-2 denominator).
6. **Projection.**
   - Predict the next peak at k = (number of post-2000 peaks).
   - The prediction standard error is se = sqrt(s² + x0'·[s²(X'X)⁻¹]·x0), where X is the design matrix and x0 = (1, k_next).
   - 68% interval: prediction ± 1.00 × se.
   - 95% interval: prediction ± 2.45 × se (t with 6 degrees of freedom).
   - Convert decimal years to months with month = round((fraction × 12) + 0.5), limited to 1 to 12.
7. **Median lead:** the median onset-to-peak lead across post-2000 peaks.

## Step 10. Wavelet analysis

Follow Torrence and Compo (1998, Bulletin of the American Meteorological Society 79:61-78). Apply it to the full masked monthly series, January 1986 to September 2026, for three indexes: nominal, level-normalized and percentage.

1. **Prepare the series.** Detrend linearly, then standardize with the population SD.
2. **Wavelet settings.**
   - Morlet wavelet with ω0 = 6.
   - dt = 1/12 year; smallest scale s0 = 2·dt; scale spacing dj = 1/12.
   - Number of scales J = floor(log2(N·dt/s0)/dj); scales s_j = s0·2^(j·dj) for j = 0 to J.
   - Fourier period = scale × 4π/(ω0 + sqrt(2 + ω0²)).
3. **Transform.**
   - Zero-pad to twice the next power of two at or above N.
   - Compute the transform in Fourier space with the normalized daughter wavelet sqrt(2π·s/dt)·π^(-1/4)·exp(-(s·ω - ω0)²/2) for ω > 0.
   - Power = |W|².
4. **Background spectrum.** Use the AR(1) red noise, with a1 the lag-1 autocorrelation of the prepared series: P_k = (1 - a1²)/(1 + a1² - 2·a1·cos(2π·dt/period)).
5. **Scale-averaged power over the 3.0 to 4.5 year band.** Select the scales whose Fourier period lies in the band; n_a is how many there are.
   - Band power: (dj·dt/C_δ)·Σ(power_j/s_j) over the band, with C_δ = 0.776 (Torrence and Compo eq. 24).
   - S_avg = 1/Σ(1/s_j) over the band.
   - P_avg = S_avg·Σ(P_k/s_j) over the band.
   - S_mid = the geometric midpoint of the band scales, sqrt(s_first·s_last).
   - Degrees of freedom: dof = 2·n_a·(S_avg/S_mid)·sqrt(1 + (n_a·dj/0.6)²) (eq. 28; 0.6 is the Morlet decorrelation factor δj0).
   - 95% threshold: (dj·dt/(C_δ·S_avg))·P_avg·χ²_0.95(dof)/dof (eq. 26 and 27).
6. **Cone of influence.** coi_t = (Fourier factor/√2)·dt·[1, 2, ..., ceil(N/2), floor(N/2), ..., 1], truncated to N. A month is reliable for this band if coi_t ≥ 3.75 years.
7. **Report for each index:**
   - the runs of consecutive months in which band power exceeds its threshold, given as start and end months
   - the percentage of reliable months that are significant, within 1986 to 1999 and within 2000 to 2026

## Step 11. Figures

Make these eight figures, with clear axis labels, at 200 dpi or more.

1. **Figure 1. Index.**
   - Raw monthly nominal index, January 1986 to September 2026, in light grey.
   - The masked version.
   - The 6-month smoothed series, with post-2000 peaks labelled YYYY-MM.
   - y-axis in $/bbl per day, capped near 6, with a note that raw April 2020 is off scale.
   - A dotted vertical line at 2000.
2. **Figure 2. Spectrum, 2000 to 2026.**
   - The periodogram with the mask and without it.
   - The pointwise 95th percentile of the 1,000 masked GARCH replicate spectra, dotted.
   - The 3 to 4.5 year band shaded.
   - Period axis logarithmic, from 1 to 14 years.
3. **Figure 3. Null distributions, W1.** Three histograms of the simulated S values (shuffle, AR(1), GARCH), each with the observed S and its p-value marked.
4. **Figure 4. Pre/post control.** Two panels, 1986 to 1999 and 2000 to 2026 (masked). Each shows its periodogram, its own GARCH 95th percentile and the shaded band.
5. **Figure 5. Wavelet.**
   - Top panel: wavelet power of the nominal index, with the 95% contour against red noise, the cone of influence hatched, and the 3 to 4.5 year band shaded. Period axis from 0.5 to 16 years, on a log2 scale.
   - Bottom panel: band power divided by its threshold for the three indexes, with a line at 1.
6. **Figure 6. Variants.** Four panels, one each for nominal, inflation-adjusted, level-normalized and percentage, 2000 to 2026 masked. Each shows the periodogram and its own GARCH 95th percentile.
7. **Figure 7. Start-year robustness.** Two panels: the dominant period by start year, and the AR(1) and GARCH p-values by start year with a line at 0.05.
8. **Figure 8. Clock.**
   - Post-2000 peak year against burst number, with the least-squares line.
   - The projected next peak, with its 68% interval.

## Step 12. What to report

For an independent replication, report results in this order.

1. Software and versions, and the random seeds used.
2. Data checks (Step 1).
3. **Table 1.** For each detected peak, including any before 2000:
   - the peak month
   - the smoothed level
   - the onset month
   - the lead in months
   - the interval from the previous post-2000 peak

   Below the table, give the mean and SD of the intervals.
4. **Table 2.** Main results for W1 to W4. Columns: window, masked (yes/no), dominant period, S, shuffle p, AR(1) p, GARCH p, GARCH 95th percentile, a1.
5. **Table 3.** Index variants, all 12 rows, including the nominal rows from Table 2. Columns: index, window, dominant period, S, AR(1) p, GARCH p.
6. **Table 4.** Robustness, 14 rows. Columns: check, dominant period, S, AR(1) p, GARCH p (or "n/a").
7. **Table 5.** Wavelet results for the three indexes: significant runs, % significant in 1986 to 1999, % significant in 2000 to 2026.
8. **Table 6.** Projection:
   - slope
   - intercept
   - R²
   - residual SD
   - the mean interval and its SD
   - the projected next peak, as a decimal year and as a month
   - the 68% and 95% intervals, as decimal years and as months
   - the median lead
9. The eight figures.
10. The complete script.
11. Any deviations from these instructions, ambiguities you resolved, or failures.

Values to report:

- Report S to 3 decimals, periods to 2 and p-values to 3.
- Non-random quantities should be exactly reproducible from this specification. These are the dominant periods, S, the peak and onset dates, the clock fit and the wavelet runs.
- Monte Carlo p-values and percentiles will differ between independent runs by random variation (about 0.005 at p = 0.02 with 1,000 replicates).

## Step 13. Appendix A: Brent as an unmasked check

Use the daily Europe Brent spot price, FRED series DCOILBRENTEU (`data/brent_daily_FRED_DCOILBRENTEU.csv`), 1987-05-20 to 2026-09-30, after removing missing values (9,097 days). Brent never trades below zero, so every price is used.

1. Build the nominal index exactly as in Steps 2 and 3: the absolute daily change in dollars, averaged by calendar month.
2. Run the main tests (Steps 4 to 6, nominal index only) for four windows:
   - 2000-01 to 2026-09, no mask
   - 2000-01 to 2026-09, March to June 2020 masked
   - 1987-06 to 1999-12, no mask (June 1987 is the first full month)
   - 2000-01 to 2019-12, no mask (500 GARCH replicates)
3. For each window, report the dominant period over 1 to 12 years, the highest point within the 3 to 4.5 year band, S, the three p-values and the GARCH 95th percentile (Table A1).
4. Apply the peak, onset and linear-fit rules of Step 9 to the unmasked monthly index, then repeat with the March to June 2020 mask. Report the post-2000 peaks, the slope and the residual SD for both.
5. Index variants (Table A2, Figure A2). Build the inflation-adjusted, level-normalized and percentage versions of the Brent index exactly as in Step 7, using the same CPI file. Run the AR(1) and GARCH tests (500 GARCH replicates, no permutation test) for 1987-06 to 1999-12 and 2000-01 to 2026-09, with no mask. Report the dominant period, the within-band peak, S, both p-values and the GARCH 95th percentile.
6. Figures A1 and A2 follow Figures 4 and 6: the periodogram over 1 to 12 years with the pointwise 95th percentile of the GARCH spectra for the same window. Figure A1 shows the nominal index for 1987 to 1999 and 2000 to 2026, unmasked. Figure A2 shows the four index versions for 2000 to 2026, unmasked. Figure A3 shows the monthly index, its six-month centered mean and the detected peaks.
7. If the fitted GARCH has alpha + beta at or above 1, note it. The Python fit for 1987 to 1999 sits at the boundary (1.00). The R script reduces beta so that alpha + beta = 0.999 before simulating.

Expected non-random values: S = 0.366 (2000 to 2026 unmasked), 0.398 (masked), 0.210 (1987 to 1999) and 0.319 (2000 to 2019). Dominant periods are 11.77, 11.77, 5.89 and 11.77 years; the within-band peaks are 3.48, 3.45, 3.16 and 3.45 years. Unmasked post-2000 peaks are 2000-11, 2008-08, 2011-08, 2015-01, 2020-04, 2022-06 and 2026-06, with a slope of 4.04 years and a residual SD of 1.40.

Expected non-random values for Table A2, 2000 to 2026 unmasked: inflation-adjusted S = 0.367 (within-band peak 3.48 years), level-normalized S = 0.379 (3.48 years, also the dominant period), percentage S = 0.256 (3.67 years). For 1987 to 1999 the values are 0.209 (3.19 years), 0.203 (4.49 years) and 0.319 (3.75 years).
