"""Compares a fresh run (outputs/results.json) with the published results (reference/results_published.json).
Run after analysis_main.py. Every value should match exactly with the package versions in requirements.txt."""
import json
a = json.load(open("../outputs/results.json")); b = json.load(open("../reference/results_published.json"))
diffs = []
def walk(x, y, path):
    if isinstance(x, dict):
        for k in set(x) | set(y): walk(x.get(k), y.get(k), path + "/" + str(k))
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i, (u, v) in enumerate(zip(x, y)): walk(u, v, f"{path}[{i}]")
    elif x != y: diffs.append((path, x, y))
walk(a, b, "")
if diffs:
    print(f"{len(diffs)} values differ (fresh vs published):")
    for d in diffs[:50]: print(" ", *d)
    print("Differences in p-values or GARCH percentiles only usually mean different package versions (Monte Carlo noise).")
else:
    print("All values in results.json match the published results exactly.")

# Appendix A (Brent), if brent_check.py has been run
import os
if os.path.exists("../outputs/brent_results.json"):
    diffs = []
    walk(json.load(open("../outputs/brent_results.json")), json.load(open("../reference/brent_results_published.json")), "")
    print("Appendix A (Brent):", "all values match the published results exactly." if not diffs else f"{len(diffs)} values differ: {diffs[:10]}")

# Appendix A Brent spectra and index variants (Table A2), if brent_spectra.py has been run
if os.path.exists("../outputs/brent_spectra_results.json"):
    diffs = []
    walk(json.load(open("../outputs/brent_spectra_results.json")), json.load(open("../reference/brent_spectra_results_published.json")), "")
    print("Appendix A (Brent spectra, Table A2):", "all values match the published results exactly." if not diffs else f"{len(diffs)} values differ: {diffs[:10]}")

# Price-preserving nulls (Section 4.6, Table 4), if price_preserving_null.py has been run
if os.path.exists("../outputs/price_preserving_results.json"):
    diffs = []
    walk(json.load(open("../outputs/price_preserving_results.json")), json.load(open("../reference/price_preserving_results_published.json")), "")
    print("Price-preserving nulls (Section 4.6):", "all values match the published results exactly." if not diffs else f"{len(diffs)} values differ: {diffs[:10]}")
