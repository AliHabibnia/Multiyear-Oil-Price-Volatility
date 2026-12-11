"""Substantive checks and concise table inputs for revision 2."""
from revision_common import *
import importlib.metadata as md
import platform

def read(n):return json.loads((OUT/n).read_text())
checks={}
pred=pd.read_csv(OLD/'forecast_predictions.csv')
for c in ['origin','date','train_last_target']:pred[c]=pd.to_datetime(pred[c])
assert (pred.train_last_target<=pred.origin).all() and (pred.origin<pred.date).all()
assert len(pred)==13200 and (pred.prediction>0).all()
checks['forecast_information_cutoff_and_positive_predictions']=True
rebased=pd.read_csv(OUT/'forecast_rebased.csv')
assert np.allclose(rebased.gain_pct,100*(1-rebased.model_loss/rebased.baseline_loss))
checks['all_forecast_gains_recomputed']=True
inf=pd.read_csv(OUT/'forecast_inference_with_CW.csv')
assert inf.loc[inf.loss!='logSE','CW_Holm_fixed_12'].isna().all()
checks['Clark_West_attached_only_to_log_squared_error']=True
search=read('search_clarification.json');null=np.load(OLD/'search_null_statistics.npz')
assert mc(null['max_band'],search['original_adjusted_full_family']['statistic'])['p']==.206
checks['original_band_adjustment_recomputed_from_null_maxima']=True
for r in read('AR2_root_audit.json'):
    assert not r['complex_pair'] and r['theoretical_spectral_max_cycles_per_month']==0
checks['three_original_AR2_fits_have_real_roots_and_zero_frequency_maximum']=True
price=load('wti_daily_FRED_DCOILWTICO.csv');rr=np.log(price.where(price>0)).diff().dropna().loc['2000':]
z=np.random.default_rng(8891).normal(0,.02,(30,len(rr)))
safe,dates=pp_index(z,price,rr.index)
direct,_=agg(abs(np.expm1(z))*price.shift().reindex(rr.index).values,rr.index)
err=float(max(abs(band(safe)-band(direct))))
assert err<1e-12;checks['price_weighted_log_scaling_band_error']=err
ps=read('persistent_null_parameters.json')
assert all(p['converged'] for p in ps)
checks['FIGARCH_implementation_max_error']=max(c['implementation_check_max_error'] for p in ps for c in p.get('simulation_checks',[]))
assert checks['FIGARCH_implementation_max_error']<1e-10
assert all(p['converged'] and p['recursion_check_error']<1e-10 for p in read('spline_model_parameters.json'))
checks['all_persistent_and_spline_fits_converged']=True
def walk(x):
    if isinstance(x,dict):
        if 'replicates' in x and 'p' in x:
            assert x['p']==(x['exceedances']+1)/(x['replicates']+1)
            assert 0<x['p']<=1
        for y in x.values():walk(y)
    elif isinstance(x,list):
        for y in x:walk(y)
for fn in OUT.glob('*.json'):walk(json.loads(fn.read_text()))
checks['Monte_Carlo_add_one_and_probability_checks']=True
checks['limitations']=['Plug-in parameters; no refit for each simulated path.',
    'Pre-2000 WTI FIGARCH fit is at d=1 boundary and is diagnostic only.',
    'Historical design and data vintage were selected retrospectively.',
    'The graphs are descriptive, not formal Giacomini-Rossi tests.']
dump('revision_validation.json',checks)
env=dict(python=platform.python_version(),packages={p:md.version(p) for p in ['numpy','pandas','scipy','arch','statsmodels','numba','llvmlite','matplotlib','python-docx']})
(ROOT/'environment_v2.json').write_text(json.dumps(env,indent=2))

# Common six-series descriptive multiplicity sensitivity; the gas row explicitly
# uses a finite initialization at the integrated-variance boundary.
raw=[]
win=read('window_nulls.json');cross=read('cross_asset_windows.json')
for asset in ['WTI','Brent']:
    r=next(v for v in win if v['asset']==asset and v['window']=='2000-2026' and v['model']=='GARCH' and v['treatment']=='raw')
    raw.append(dict(asset=asset,S=r['S'],p=r['p'],scope='GARCH-t own-price-path'))
for asset in ['Heating oil','Gasoline','Propane']:
    r=next(v for v in cross if v['asset']==asset and v['window']=='2000-2026' and v['treatment']=='raw')
    raw.append(dict(asset=asset,S=r['S'],p=r['p'],scope='GARCH-t own-price-path'))
gas=next(v for v in read('natural_gas_reconciliation.json')['boundary_simulations'] if v['initialization']=='omega' and v['burn']==2000 and v['treatment']=='raw')
raw.append(dict(asset='Natural gas',S=gas['S'],p=gas['p'],scope='Boundary GARCH, finite omega initialization'))
for r,p in zip(raw,holm([r['p'] for r in raw])):r['holm_six']=float(p)
dump('cross_asset_holm_v2.json',raw)
print(json.dumps(checks,indent=2))
