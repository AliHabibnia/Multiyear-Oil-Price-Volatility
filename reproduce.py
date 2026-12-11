"""Reproduce the WTI and Brent manuscript results."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from zipfile import ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
EXT = ROOT / "extension"
CHECKS = ROOT / "checks"
JOBS = [
    ("exposure_measures/reproduce.py", "shares.csv"),
    ("power_components/band_power_components.py", "band_power_components.csv"),
    ("timing_and_paths/endpoints.py", "endpoints.txt"),
    ("episodes/episode_checks.py", "episode_checks.txt"),
    ("timing_and_paths/peak_spacing.py", "peak_spacing.txt"),
    ("timing_and_paths/price_paths.py", "price_paths.txt"),
    ("peak_rules_and_ordinate/verify_chronology_ordinate.py", "verification.txt"),
    ("matched_cpi/cpi_matched.py", "cpi_matched_results.json"),
]

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    manifest = ROOT / "SHA256SUMS"
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(digest(ROOT / name) == expected, "Checksum mismatch: " + name)
    print(f"Verified {len(manifest.read_text().splitlines())} tracked files.", flush=True)

def run(script, args, cwd, stdout=None):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, str(script), *map(str, args)], cwd=cwd, env=env, stdout=stdout, check=True)

def packed_inputs(out):
    # The December scripts retain their archived ZIP interface and match members by suffix.
    names = ["wti_daily_FRED_DCOILWTICO.csv", "brent_daily_FRED_DCOILBRENTEU.csv", "cpi_monthly_FRED_CPIAUCSL.csv"]
    sources = [(f"v1/data/{n}", EXT / "data" / n) for n in names]
    sources.append(("v1/outputs/null_band_shares.csv", ROOT / "upstream/null_band_shares.csv"))
    archive = out / "frozen_inputs.zip"
    with ZipFile(archive, "w", ZIP_STORED) as z:
        for name, path in sources:
            z.writestr(ZipInfo(name), path.read_bytes())
    return archive

def forecasts(out):
    import numpy as np
    import pandas as pd
    df = pd.read_csv(EXT / "results/forecast_predictions.csv")
    keys = ["asset","target","horizon","model"]
    require(len(df)==13200 and not df.duplicated(keys+["date"]).any(), "Prediction count or duplicate dates")
    require((df.train_last_target<=df.origin).all() and (df.origin<df.date).all(), "Forecast origin failure")
    require((df.actual>0).all() and (df.prediction>0).all(), "Nonpositive target or prediction")
    require(np.isfinite(df[["actual","prediction","log_prediction"]]).all().all(), "Nonfinite value")
    # Archive predictions are strictly positive on the raw scale; log_prediction is the
    # direct log forecast. The two forecasts differ by the training smearing adjustment.
    df["logMSE"]=(np.log(df.actual)-df.log_prediction)**2
    ratio=df.actual/df.prediction
    df["QLIKE"]=ratio-np.log(ratio)-1
    grouped=df.groupby(keys)
    expected=pd.read_csv(EXT / "results/forecast_summary.csv").set_index(keys).sort_index()
    losses=grouped[["logMSE","QLIKE"]].mean().sort_index()
    dates=set(pd.date_range("2010-01-31", "2026-08-31", freq="ME").strftime("%Y-%m-%d"))
    require(all(set(g.date)==dates for _,g in grouped),"Unexpected evaluation months")
    require(losses.index.equals(expected.index), "Model coverage differs from the archive")
    np.testing.assert_allclose(losses.values,expected[losses.columns].values,rtol=1e-11,atol=1e-12)
    losses.to_csv(out / "forecast_losses.csv")
    gains=[]
    for asset in ["WTI","Brent"]:
        for target,loss in [("Absolute","logMSE"),("Squared","QLIKE")]:
            s=losses.loc[(asset,target,12),loss]
            base_names=["HAR","AR1","Historical"]+(["GARCH"] if target=="Squared" else [])
            best=s[base_names].idxmin()
            for model in ["HAR42","HARselected"]:
                gains.append(dict(asset=asset,target=target,loss=loss,model=model,
                    best_listed=best,gain_vs_HAR_pct=100*(1-s[model]/s["HAR"]),
                    gain_vs_best_pct=100*(1-s[model]/s[best])))
    pd.DataFrame(gains).to_csv(out / "forecast_gains_h12.csv",index=False)
    return gains

def quick(out):
    run(CHECKS / "search_profile/extract_search.py", [EXT,out], out)
    for name in ["search_winners.json","focal_band_profile.csv"]:
        require((out / name).read_text()==(CHECKS / "search_profile" / name).read_text(),"Search result differs: "+name)
    from reporting.archived_checks import run_checks
    checks=run_checks(EXT,out)
    gains=forecasts(out)
    s=json.loads((out/"search_winners.json").read_text())
    vals={k:s[k]["p"] for k in ["fixed","focal_adjusted_87","focal_adjusted_2175","global_87","global_2175"]}
    for key in vals: require(s[key]["n"]==1999,"Unexpected search bank length")
    return {**checks,"Table_3_unrounded":vals,"forecast_rows":13200,"forecast_gains_h12":gains}

NUMBER=re.compile(r"(?<![a-zA-Z_])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")

def numeric_text_match(actual, expected):
    # Keep labels and ordering. Permit floating-point print differences only.
    def split(t):
        t=" ".join(t.split())
        return NUMBER.sub("#",t),[float(m.group()) for m in NUMBER.finditer(t)]
    sa,a=split(actual); sb,b=split(expected)
    return sa==sb and len(a)==len(b) and all(math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-10) for x,y in zip(a,b))

def december(out):
    result=quick(out)
    data=packed_inputs(out)
    for script,name in JOBS:
        print(f"Running {script}",flush=True)
        src=CHECKS / script
        target=out/name
        archived=src.parent/name
        if name.endswith(".json"):
            run(src,[data,"--output",target],out)
            a=json.loads(target.read_text()); b=json.loads(archived.read_text())
            # The input ZIP in this repo contains just the four required files.
            require(a["input_sha256"]==digest(data),"Unexpected CPI input hash")
            import numpy as np
            def compare(x,y):
                if isinstance(x,dict):
                    require(x.keys()==y.keys(),"CPI result fields changed")
                    for k in x: compare(x[k],y[k])
                elif isinstance(x,list):
                    require(len(x)==len(y),"CPI result length changed")
                    for i,j in zip(x,y): compare(i,j)
                elif isinstance(y,float): np.testing.assert_allclose(x,y,rtol=1e-8,atol=1e-10)
                else: require(x==y,"CPI result differs")
            compare(a["rows"],b["rows"])
        else:
            with target.open("w") as stream: run(src,[data],out,stream)
            require(numeric_text_match(target.read_text(),archived.read_text()),"Numeric output differs: "+name)
    image=out/"Figure_B1.png"
    run(CHECKS / "search_profile/plot_search.py",[EXT/"results/search_specifications.csv",image],out)
    result.update(december_checks_passed=len(JOBS),figure_B1_byte_match=digest(image)==digest(CHECKS/"search_profile/Figure_B1.png"))
    return result

def table3(out):
    """Recount the archived daily search and refit the monthly reference model."""
    run(CHECKS / "search_profile/extract_search.py", [EXT, out], out)
    daily = json.loads((out / "search_winners.json").read_text())
    require(daily == json.loads((CHECKS / "search_profile/search_winners.json").read_text()),
            "Daily search differs from the archived results.")
    directory = ROOT / "table3_monthly_ar2"
    output = out / "monthly_search.json"
    with output.open("w") as stream:
        run(directory / "monthly_search_check.py", [EXT], out, stream)
    monthly = json.loads(output.read_text())
    require(monthly == json.loads((directory / "expected.json").read_text()),
            "Monthly search differs from the archived results.")
    return {"daily": daily, "monthly": monthly}


def baseline(out, upstream):
    """Replay Habibnia's original-pipeline comparison in an isolated working directory."""
    hashes=json.loads((ROOT/"upstream/baseline_source_hashes.json").read_text())
    work=out/"baseline"
    for name, expected in hashes.items():
        src=upstream/name
        require(src.is_file() and digest(src)==expected, f"Expected Gourdie v1.0 file: {name}")
        (work/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,work/name)
    for name in ["wti_daily_FRED_DCOILWTICO.csv","brent_daily_FRED_DCOILBRENTEU.csv","cpi_monthly_FRED_CPIAUCSL.csv"]:
        shutil.copyfile(EXT/"data"/name,work/"data"/name)
    (work/"outputs").mkdir()
    comparisons={}
    for script, product in [("analysis_main", "results"),("brent_check", "brent_results"),
                            ("brent_spectra","brent_spectra_results"),("price_preserving_null","price_preserving_results")]:
        print("Running original script:",script,flush=True)
        with (out/(script+".log")).open("w") as f:
            run(work/"code"/(script+".py"),[],work/"code",f)
        fresh=json.loads((work/"outputs"/(product+".json")).read_text())
        folder=EXT/"original_reproduction"
        comparisons[product]={label:fresh==json.loads((folder/(product+suffix+".json")).read_text())
                              for label,suffix in [("matches_archived_rerun",""),("matches_original_reference","_published")]}
    return {"baseline_comparisons":comparisons}

def full(out, ovx):
    work=out/"extension"
    for pkg in ["arch","statsmodels","numba","llvmlite","python-docx","patsy"]:
        importlib.metadata.version(pkg)
    shutil.copytree(EXT/"data",work/"data")
    shutil.copytree(EXT/"code",work/"code")
    shutil.copytree(ROOT/"upstream",out/"upstream")
    if ovx:
        entry=next(row for row in json.loads((work/"data/provenance.json").read_text()) if row["series"]=="OVXCLS")
        require(digest(ovx)==entry["sha256"],"Optional OVX file differs from the frozen research vintage")
        shutil.copyfile(ovx,work/"data/OVXCLS.csv")
    run(work/"code/run_revision.py",["--full","--skip-documents"],work)
    return {"completed":"Four original extension stages and seven revision stages", "optional_OVX":bool(ovx)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["verify","quick","table3","december","full","baseline"],nargs="?",default="quick")
    p.add_argument("--output-parent",type=Path,default=ROOT/"runs")
    p.add_argument("--ovx",type=Path,help="Optional licensed OVX CSV of the archived vintage, for full mode")
    p.add_argument("--upstream-dir",type=Path,help="Alternate Gourdie v1.0 directory for the baseline replay (default: gourdie/)")
    a=p.parse_args()
    if a.upstream_dir and a.mode != "baseline": p.error("--upstream-dir is used with baseline only")
    if a.ovx and a.mode!="full":p.error("--ovx is used with full only")
    verify()
    if a.mode=="verify":return
    a.output_parent.mkdir(parents=True,exist_ok=True)
    out=Path(mkdtemp(prefix=a.mode+"-",dir=a.output_parent)).resolve()
    print("Output directory:",out,flush=True)
    if a.mode=="baseline":
        result=baseline(out,a.upstream_dir or ROOT / "gourdie")
    elif a.mode=="full":
        result=full(out,a.ovx)
    elif a.mode=="table3":
        result=table3(out)
    elif a.mode=="quick":
        result=quick(out)
    else:
        result=december(out)
    result.update(python=platform.python_version(),mode=a.mode)
    (out/"run_report.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Completed.",out/"run_report.json",flush=True)

if __name__=="__main__":
    main()
