# Verification record

## Journal versions, 11 December 2026

The repository checks reproduced all daily GARCH probabilities in Table 3 from the archived simulation bank. Starting from the frozen WTI observations, the matched monthly simulation reproduced the expected JSON, including 3,005 global exceedances in 19,999 evaluation paths (p = 0.1503).

The eleven-stage extension refit started with the frozen input data and an empty results area. All 58 generated numerical and figure files matched their archived counterparts byte for byte: 25 first-pass outputs, 26 revision outputs and seven figures. The ancillary OVX sensitivity requires a separately sourced input and was excluded. All seven archived forecast files, including the 13,200 predictions, also matched in a separate forecast-only run.

The December diagnostics reproduced the conditional peak-spacing count (2,644 of 6,853 records with eight peaks), both exposure tables and matched CPI results. The Figure B.1 PNG matched the archived figure byte for byte.

At the 12-month horizon, the training-selected model raised absolute-change squared log error by 0.8% for WTI and reduced it by 3.1% for Brent relative to HAR. For the squared-change WTI target, fixed-period QLIKE loss was 40.1% above HAR across 200 months and 22.3% below HAR across the 188 months remaining after excluding 2020 from scoring. The exclusion was retrospective.

A four-script replay of Gourdie’s original Python analysis under the extension environment matched 586 of 610 fields in Habibnia’s archived rerun and 583 in the original references. Both Brent outputs matched throughout. The nine WTI GARCH probabilities that differed from the archived rerun changed by at most 0.004 and the 15 simulated 95th percentiles by at most 0.005. The raw and interpolated WTI headline probabilities were reproduced, and none of the differences crossed 0.05. [Field-level comparison and software versions](baseline_comparison.json).

## Archived checks, 2 December 2026

The packaged checks were exercised with Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and Matplotlib 3.10.8. The original numerical archive records Python 3.12.14. A new invocation writes its results and completion report to its own directory under `runs/`.

| Check performed in preparing this release | Result |
|---|---|
| Table 2 | Recovered 36 probabilities from saved counts. All 36 agree with the revised manuscript at its displayed precision, including the entry printed as <0.001. |
| Table 3 | Recounted the saved 1,999 evaluation paths and recovered the five unrounded probabilities 0.0195, 0.206, 0.3485, 0.037 and 0.0405. |
| Forecasts | Recomputed mean squared log error and mean QLIKE for each market, target, horizon and model from 13,200 archived predictions. Checked duplicates, positive predictions, information cutoffs and the same 200 dates in each group. Results agree with the archived loss summaries. |
| December numerical checks | Re-executed all eight checks. This includes the 20,000-path peak-spacing experiment (2,644 of 6,853 records with eight peaks), both dollar-movement tables and the 9,999-path matched-CPI exercise for each market (WTI 0.0196, Brent 0.0231). The runner compares reported numbers to the archive, allowing small floating-point differences. |
| Figure B.1 | Regenerated the figure from the 87-band profile. Its PNG matched the archived PNG byte for byte in the test environment. Other Matplotlib builds may render differently. |
| Archived FIGARCH cross-check | Recovered the maximum discrepancy of 1.4921397450962104e−13 across the stored checks with identical innovations. A fresh recursion-versus-arch comparison runs in the full refit. |
| Original reproduction records | Read both members of all four reference/rerun JSON pairs and compared their contents. The WTI, Brent and Brent-spectra JSONs agree throughout. In the price-preserving results, two Monte Carlo p-values differ (0.419 vs 0.415 and 0.314 vs 0.315), and one reported 95th percentile differs (0.325 vs 0.324). The archived comparison records all three differences. |

The extended simulations and rolling model estimation are supplied as a runnable, pinned pipeline with the historical outputs and stage logs. The 2 December check covered the numerical diagnostics and archived results. The 11 December runs described above also replayed the original Python analyses and refitted the eleven-stage extension. The exact membership of a jointly simulated search family, the detector settings and the forecasting target matter when interpreting these checks.
