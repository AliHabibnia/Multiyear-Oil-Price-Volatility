"""Reproduce revision 2; --full also rebuilds the first-pass forecast inputs."""
from pathlib import Path
import argparse,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser()
ap.add_argument('--full',action='store_true')
ap.add_argument('--skip-documents',action='store_true')
args=ap.parse_args()
base=['spectral_extensions','forecast_extensions','additional_checks','validate_and_plot'] if args.full else []
stages=['revision_diagnostics','revision_nulls','revision_power','revision_cross_components','revision_spline','revision_missing_windows','revision_validate']
if not args.skip_documents and (ROOT/'code/build_revision_documents.py').is_file():
    stages.append('build_revision_documents')
env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1';env.setdefault('NUMBA_NUM_THREADS','4')
for stage in base+stages:
    out=ROOT/('results' if stage in base else 'results_v2');out.mkdir(exist_ok=True)
    log=out/(stage+'_run.log');print('Running '+stage,flush=True)
    with log.open('w') as stream:
        r=subprocess.run([sys.executable,str(ROOT/'code'/(stage+'.py'))],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if r.returncode:
        print(log.read_text()[-6000:]);raise SystemExit(r.returncode)
print('Revision 2 complete.',flush=True)
