"""Joint fitted slow spline scale and unit-mean GARCH Student-t component.

This is an explicitly defined conditional spline-scale surrogate. It is not a
macroeconomic GARCH-MIDAS implementation or a causal model of low frequencies.
"""
from revision_common import *
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import expit,logit,gammaln
from numba import njit
import time
T=time.time()
@njit
def conditional_g(x,tau,alpha,beta):
    n=len(x);g=np.ones(n)
    for t in range(1,n):g[t]=1-alpha-beta+alpha*x[t-1]**2/tau[t-1]+beta*g[t-1]
    return g

@njit
def simulate_spline(z,tau,alpha,beta,burn):
    B,N=z.shape;g=np.ones(B);eps=np.zeros(B);out=np.empty((B,N-burn))
    for t in range(N):
        g=1-alpha-beta+alpha*eps**2+beta*g
        eps=np.sqrt(g)*z[:,t]
        if t>=burn:out[:,t-burn]=np.sqrt(tau[t-burn])*eps/100
    return out

def unpack(par,k):
    rho=.9995*expit(par[k]);fraction=expit(par[k+1])
    return par[:k],rho*fraction,rho*(1-fraction),2+np.exp(par[k+2])

fits=[];rows=[]
for ai,(asset,fn) in enumerate([('WTI','wti_daily_FRED_DCOILWTICO.csv'),('Brent','brent_daily_FRED_DCOILBRENTEU.csv')]):
    price=load(fn);res,idx,meta=fit(price);rr=np.log(price.where(price>0)).diff().dropna().loc['2000':]*100
    xx=rr.clip(rr.quantile(.0005),rr.quantile(.9995));mean=float(xx.mean());x=xx.values-mean
    t=np.asarray((idx-idx[0]).days/365.2425);last=float(t[-1]);interior=np.arange(5,last,5)
    knots=np.r_[np.zeros(4),interior,np.repeat(last,4)]
    basis=BSpline.design_matrix(t,knots,3).toarray();k=basis.shape[1]
    assert np.allclose(basis.sum(1),1)
    def objective(par):
        delta,a,b,nu=unpack(par,k);tau=np.exp(basis@delta);g=conditional_g(x,tau,a,b);v=tau*g
        c=gammaln((nu+1)/2)-gammaln(nu/2)-.5*np.log((nu-2)*np.pi)
        return float(np.sum(-c+.5*np.log(v)+(nu+1)/2*np.log1p(x*x/((nu-2)*v))))
    attempts=[]
    for a,b,nu in [(float(res.params['alpha[1]']),float(res.params['beta[1]']),float(res.params['nu'])),(.10,.80,8.)]:
        p0=np.r_[np.repeat(np.log(np.var(x)),k),logit(min((a+b)/.9995,.999)),logit(a/(a+b)),np.log(nu-2)]
        opt=minimize(objective,p0,method='L-BFGS-B',bounds=[(-8,10)]*k+[(-8,8),(-8,8),(np.log(.05),np.log(78))],
            options=dict(maxiter=2000,ftol=1e-11,gtol=1e-6,maxls=40))
        attempts.append(opt)
    opt=min(attempts,key=lambda z:z.fun);delta,a,b,nu=unpack(opt.x,k);tau=np.exp(basis@delta)
    assert opt.success and np.isfinite(tau).all() and a+b<1
    # Independent scalar recursion audit on the fitted conditional variance.
    ref=np.ones(len(x))
    for j in range(1,len(x)):ref[j]=1-a-b+a*x[j-1]**2/tau[j-1]+b*ref[j-1]
    err=float(np.max(abs(ref-conditional_g(x,tau,a,b))));assert err<1e-10
    fits.append(dict(asset=asset,mean_fixed_at_sample_mean=mean,alpha=a,beta=b,persistence=a+b,nu=nu,
        spline_coefficients=delta.tolist(),knots_years_since_start=knots.tolist(),n_spline_coefficients=k,
        nll=float(opt.fun),converged=bool(opt.success),gradient_max=float(np.max(abs(opt.jac))),
        optimizer_attempts=[dict(success=bool(v.success),nll=float(v.fun),message=str(v.message)) for v in attempts],
        recursion_check_error=err,
        scope='Full-sample estimated slow scale is held fixed across simulations; conditional fitted-envelope sensitivity.'))
    pd.DataFrame(dict(date=idx,tau=tau,short_component=ref)).to_csv(OUT/f'{asset}_spline_components.csv',index=False)
    rng=np.random.default_rng(710001+ai);z=rng.standard_t(nu,(NREP,len(idx)+2000))*np.sqrt((nu-2)/nu)
    ret=simulate_spline(z,tau,a,b,2000);ret-=ret.mean(1,keepdims=True)
    mm,dates=pp_index(ret,price,idx);own,_=agg(own_moves(ret),idx);m=monthly_observed(price)
    for tr in ['raw','mar_jun']:
        so=float(band(mask(m.values,m.index,tr)))
        for construction,y in [('price-weighted',mm),('own-price-path',own)]:
            rows.append(dict(asset=asset,treatment=tr,construction=construction,S=so,
                model='Multiplicative spline-scale GARCH-t',**mc(band(mask(y,dates,tr)),so)))
    dump('spline_model_parameters.json',fits);dump('spline_model_nulls.json',rows)
    print(round(time.time()-T,1),asset,'spline fit and simulation complete',flush=True)
