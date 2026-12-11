"""Assemble Table 2 and audit archived replication pairs and FIGARCH error records."""
import json

import pandas as pd

def read(path):
    return json.loads(path.read_text())

def validate(condition, reason):
    if not condition:
        raise ValueError(reason)

def table_two(ext, destination):
    ref = pd.read_csv(ext / "results_v2/all_additional_nulls.csv")
    ref = ref.loc[ref.window.eq("2000-2026")].copy()
    spline = pd.DataFrame(read(ext / "results_v2/spline_model_nulls.json"))
    ar = pd.DataFrame(read(ext / "results/monthly_sieve.json") +
                      [read(ext / "results_v2/Brent_masked_monthly_sieve.json")])
    models = [
        ("GARCH-t, own path", ref, "GARCH", "own-price-path", None),
        ("GJR-GARCH-t, own path", ref, "GJR", "own-price-path", None),
        ("EGARCH-t, own path", ref, "EGARCH", "own-price-path", None),
        ("Block 504, price-weighted", ref, "Block 504", "price-weighted", None),
        ("FIGARCH-t, 1,000 weights", ref, "FIGARCH-t", "price-weighted", 1000),
        ("FIGARCH-t, 2,000 weights", ref, "FIGARCH-t", "price-weighted", 2000),
        ("Markov, price-weighted", ref, "Gaussian Markov switching", "price-weighted", None),
        ("Spline-scale GARCH, weighted", spline, "Multiplicative spline-scale GARCH-t", "price-weighted", None),
        ("Monthly log-index AR", ar, None, None, None),
    ]
    rows = []
    for name, frame, model, construction, truncation in models:
        selected = frame
        if model is not None:
            selected = selected[(selected.model == model) & (selected.construction == construction)]
        if truncation is not None:
            selected = selected[selected.truncation == truncation]
        row = {"Reference": name}
        for asset in ["WTI", "Brent"]:
            for treatment, label in [("raw", "raw"), ("mar_jun", "interp.")]:
                q = selected[(selected.asset == asset) & (selected.treatment == treatment)]
                validate(len(q) == 1, f"Expected one archive record for {name}, {asset} {label}")
                r = q.iloc[0]
                p = (int(r.exceedances) + 1) / (int(r.replicates) + 1)
                validate(abs(p - r.p) < 1e-12, f"{name}: add-one p-value mismatch")
                row[f"{asset} {label}"] = p
        rows.append(row)
    pd.DataFrame(rows).to_csv(destination / "table_2_unrounded.csv", index=False)

def compare_pairs(ext):
    base = ext / "original_reproduction"
    # Compare parsed values. The archive uses slash-delimited JSON paths.
    def differences(a, b, prefix=""):
        if isinstance(a, dict) and isinstance(b, dict):
            validate(a.keys()==b.keys(), f"Upstream dictionary schema change at {prefix}")
            for k in a:
                yield from differences(a[k], b[k], f"{prefix}/{k}")
        elif isinstance(a, list) and isinstance(b, list):
            validate(len(a)==len(b), f"Upstream list length changed at {prefix}")
            for i, (x,y) in enumerate(zip(a,b)):
                yield from differences(x,y,f"{prefix}/{i}")
        elif a != b:
            yield dict(path=prefix, published=a, rerun=b)
    archived = read(base / "comparison.json")
    for pair in archived:
        filename = pair["file"]
        published = read(base / filename.replace(".json","_published.json"))
        rerun = read(base / filename)
        actual = list(differences(published, rerun))
        validate(sorted(actual, key=lambda d: d["path"]) == sorted(pair["differences"], key=lambda d: d["path"]) and (not actual)==pair["exact_json_match"],
                 f"Replication comparison differs for {filename}")
    return archived

def run_checks(ext, out):
    table_two(ext, out)
    pairs = compare_pairs(ext)
    params = read(ext / "results_v2/persistent_null_parameters.json")
    error = max(float(item["implementation_check_max_error"])
                for p in params for item in p.get("simulation_checks", []))
    validate(error == read(ext / "results_v2/revision_validation.json")["FIGARCH_implementation_max_error"],
             "Maximum archived FIGARCH implementation discrepancy differs")
    return {"table_2_probabilities_recovered":36, "archived_figarch_max_error":error,
            "original_reproduction_comparison":pairs}
