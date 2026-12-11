# Authorship, inputs and numerical provenance

Robert G. Gourdie conceived the study, constructed the volatility index and carried out the initial spectral and wavelet analyses. Ali Habibnia replicated the principal results and designed and performed the extended tests of volatility persistence, specification search, detection power and forecast performance. Both authors interpreted the results and wrote the manuscripts. Gourdie’s v1.0 code and R reimplementation are in `gourdie/`. The extensions, archived replays of the original Python analyses and December checks are in the other directories. The manuscripts also describe a separate independent methods-based reimplementation.

## Frozen data

| Inputs in `extension/data/` | Role |
|---|---|
| `wti_daily_FRED_DCOILWTICO.csv`, `brent_daily_FRED_DCOILBRENTEU.csv` | Original frozen WTI (Cushing) and Europe Brent spot prices from EIA via FRED, ending 29 September 2026. The daily files are byte-identical to Gourdie’s v1.0 snapshots. |
| `cpi_monthly_FRED_CPIAUCSL.csv` | Original monthly CPI-U, seasonally adjusted, from BLS via FRED. Last month August 2026. Used in the matched-CPI check. |
| `DCOILWTICO_verified.csv`, `DCOILBRENTEU.csv`, `CPIAUCSL.csv` | Independently collected snapshots. Scripts select the intended vintage and endpoint for each analysis. |
| `DGASNYH.csv`, `DHOILNYH.csv`, `DPROPANEMBTX.csv`, `DHHNGSP.csv` | Related-market EIA series via FRED. |
| `provenance.json`, `oil_snapshot_comparison.json` | Source URLs, acquisition timestamps and reference hashes for the independently collected snapshots, plus the original-series comparison. The optional Cboe OVX snapshot is identified here for researchers who supply it separately. |

The primary post-2000 spectral sample ends in September 2026. September is partial in the main frozen data. The forecast evaluation uses the 200 common months from January 2010 through August 2026. The original and independently downloaded files have different formats and in some cases different final dates. The archived programs select them by filename.

## Upstream and release boundaries

The original v1.0 input archive had SHA-256 `91dfbd4035beab54aef6d65f6923bd6cc6837d896386d8915b7bf61047ba328d`. Gourdie’s [original notice](../upstream/GOURDIE_LICENSE.txt) is included for the upstream software and materials. His wavelet function is extracted from the exact archived source used by the extension. The original simulated null-share CSV supports the single-ordinate check. In `extension/original_reproduction/`, files ending in `_published.json` contain original references, while their paired JSON and log files document Habibnia’s runs. The original distribution is credited in [Gourdie’s citation metadata](../gourdie/CITATION.cff). The historical October preprint PDF and operating-system metadata have been omitted. The source files, original data, figures and recorded results are included. The original v1.0 checksums in `gourdie/SHA256SUMS.txt` describe that distribution as received. A separately identified source-and-run record for the independent GPT-6.1 Sol implementation is outside this release.

This distribution retains both numerical protocols, key parameter files, saved results, historical logs and environment records. The source numerical extension ZIP had SHA-256 `cefca98208032f0ab4c6fa6bd345aad98df91a6a67978e841f1323945afdb04d`. The combined checks ZIP had SHA-256 `df58b2062e1ee3bdc756599552c407cedc5c77fc84dc37f560dde0c6d9a0e793`. These are identifiers for the input archives. The distributed files have their own manifest in the repository root.

The extension programs retain their original numerical routines. In `additional_checks.py` the loader points to the attributed wavelet function in `upstream/`, and the ancillary OVX block runs when the optional frozen series is supplied. The December scripts retain their original ZIP-reading interfaces. The Table 3 monthly search can also read the extracted extension data and reference grid. The runner assembles a deterministic input ZIP from the three frozen data series and one upstream numerical reference. Its hash differs from that of the complete v1.0 ZIP. The matched-CPI check compares all numerical result rows separately from archive hashes and environment metadata. Superseded exploratory scripts, private working notes and publication drafting files are outside the release. The runner uses Gourdie’s bundled directory for an original replay and skips the optional manuscript-building stage when its source is absent.

## Computational assistance

Habibnia used OpenAI and Claude (Anthropic) for assistance with code for the extensions, numerical checks and language editing. Gourdie’s original Python and R work used Perplexity. The manuscripts describe the independent GPT-6.1 Sol replication separately. The authors designed, verified and interpreted the analyses. The figures are plots from data and numerical output.
