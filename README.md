# Multiyear oil-price volatility

Data and code for Robert G. Gourdie and Ali Habibnia’s study of multiyear variation in daily WTI and Brent crude oil price changes. The analysis compares the concentration of volatility across time scales, tests how often persistence produces comparable patterns, and evaluates forecasts of the size of future price changes.

## Explore the results

[Run the notebook in Google Colab](https://colab.research.google.com/github/AliHabibnia/Multiyear-Oil-Price-Volatility/blob/main/notebooks/Oil_Price_Volatility.ipynb) · [View the notebook and saved figures on GitHub](notebooks/Oil_Price_Volatility.ipynb)

Change the market or the treatment of spring 2020 to see how the measurement affects the results. The notebook rebuilds the descriptive figures from frozen WTI and Brent spot prices and compares the two reference models using the archived Table 3 simulation counts.

[![Preview of the oil-price volatility results](notebooks/preview.png)](notebooks/Oil_Price_Volatility.ipynb)

For Brent, the 3–4.5-year band accounts for 36.6% of the power at periods of 1–12 years in mean absolute daily changes, compared with 19.9% in absolute month-end changes. For raw WTI the shares are 30.2% and 30.7%. In a search across 87 bands for WTI with March–June 2020 interpolated, the global *p* is 0.0370 under daily GARCH and 0.1503 under monthly persistence.

Gourdie developed the index and original spectral and wavelet analyses. Habibnia replicated the principal results and conducted the extended persistence, specification-search, power and forecasting analyses. [Exhibit guide](docs/EXHIBITS.md) · [Data sources and attribution](docs/PROVENANCE.md) · [Verification record](docs/VERIFICATION.md)

## Reproduce the main results

Run the following from the repository root using Python 3.12:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-checks.txt
python reproduce.py quick
python reproduce.py table3
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. After dependency installation, these commands use only the files in the repository. Each prints the location of its outputs in a fresh directory under `runs/`. To choose another location, add `--output-parent PATH`.

| Command | What it checks or produces |
| --- | --- |
| `python reproduce.py verify` | Checks packaged file fingerprints using the Python standard library. |
| `python reproduce.py quick` | Reconstructs 36 Table 2 probabilities and the five Table 3 daily GARCH results from archived simulations. Recalculates losses from 13,200 archived forecasts. |
| `python reproduce.py table3` | Recounts the daily GARCH search and reruns the matched monthly AR(2) search from the frozen WTI observations. Writes the counts and probabilities for both models. |
| `python reproduce.py december` | Runs the quick checks plus eight numerical diagnostics, including conditional peak spacing, matched CPI, endpoints and exposure measures. Regenerates supplementary Figure B.1. |

For Table 3, the strongest of 87 bands in interpolated WTI gives a global probability of 0.0370 under daily GARCH and 0.1503 under monthly persistence. The monthly calculation runs 9,999 calibration paths and 19,999 independent evaluation paths. See the [Table 3 guide](table3_monthly_ar2/README.md) for the fixed-band results and the distinction between the 87-band and 2,175-specification searches.

## Refit the models

```sh
python -m pip install -r extension/requirements.txt
python reproduce.py baseline
python reproduce.py full
```

The baseline command replays four of Gourdie's Python analyses and compares the outputs with the original reference and Habibnia's archived rerun. The full command refits the extension's models from the frozen inputs and repeats the search, power simulations, forecasts and diagnostics in an isolated directory. These two commands are substantially more demanding than the numerical checks. The archived environments and outputs are included for comparison. To rerun the ancillary OVX sensitivity, supply the separately obtained OVXCLS file using `--ovx PATH` with `full`. The runner checks its fingerprint.

| Directory | Contents |
| --- | --- |
| [gourdie/](gourdie/) | Gourdie's original Python analysis, frozen inputs, R reimplementation, outputs, methods, citation and license. See the component README for its Python and R environments. Run its direct commands in a working copy because they write into the component’s original output directories. |
| [extension/](extension/) | Habibnia's frozen inputs, programs, numerical protocols, two rounds of results, figures and replays of the original analyses. |
| [checks/](checks/) and [table3_monthly_ar2/](table3_monthly_ar2/) | Targeted checks and the matched monthly persistence simulation. |
| [reporting/](reporting/) and [upstream/](upstream/) | Readers for numerical results and attributed dependencies used by the extension. |

The manuscripts also describe a separate methods-only reimplementation. Its distinct source and run log are unavailable in this release. The exhibit guide identifies which original graphics are supplied and where final manuscript layouts were assembled separately. Source-specific data conditions and the original software and materials license are recorded in [Gourdie's license](gourdie/LICENSE) and the [data provenance notes](docs/PROVENANCE.md).
