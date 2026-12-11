from common import *
import common as original_common
OLD=ROOT/'results'
OUT=ROOT/'results_v2'; FIG=ROOT/'figures_v2'
OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
original_common.OUT=OUT
NREP=1999
def readold(name):return json.loads((OLD/name).read_text())
def fit_at(price,start='2000-01-01',end=END,model='GARCH'):
    return fit(price.loc[:end],start,model)
def monthly_observed(price,start='2000-01-01',end=END):
    return price.diff().abs().dropna().loc[start:end].resample('ME').mean().interpolate()
def pp_index(ret,price,idx):
    # A path-wide scale cancels from the band-share statistic. Work in logs so
    # extreme finite log-return simulations cannot overflow the dollar index.
    ret=np.asarray(ret);logmove=np.empty_like(ret);large=ret>40
    logmove[large]=ret[large]+np.log1p(-np.exp(-ret[large]))
    with np.errstate(divide='ignore'):
        logmove[~large]=np.log(abs(np.expm1(ret[~large])))
    logmove+=np.log(price.shift().reindex(idx).values)
    logmove-=logmove.max(axis=-1,keepdims=True)
    moves=np.exp(logmove)
    assert np.isfinite(moves).all()
    return agg(moves,idx)
_mc=mc
def mc(sim,obs):
    assert np.isfinite(sim).all() and np.isfinite(obs), 'Nonfinite simulation statistic'
    return _mc(sim,obs)
