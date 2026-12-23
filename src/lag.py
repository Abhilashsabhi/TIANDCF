import numpy as np,glob,sys,pickle
import config
from lead import radar_lead
from multiprocessing import Pool
R=config.R
TAUS=np.arange(-0.30,0.301,0.05)
S={ (s['city'],s['bag']):s for s in pickle.load(open(R+'stage1_lead.pkl','rb')) if s['radar_sensor']==24}
def run(k):
    s=S[k]; z=np.load(R+f'raw_extract/{k[0]}/{k[1]}.npz')
    ok=np.isfinite(s['d_rob'])&np.isfinite(s['dt_scan'])
    # moving segments only: range change >0.5 m/s over +-0.5s
    t=s['t']; d=s['d_rob']
    dd=np.gradient(d,t); mov=ok&(np.abs(dd)>0.5)&(np.abs(dd)<15)
    if mov.sum()<40: return None
    tl=(t+s['dt_scan'])[mov]; out=[]
    for tau in TAUS:
        rd,_=radar_lead(z,tl+tau,24)
        e=rd-d[mov]; e=e[np.isfinite(e)]
        out.append((np.median(np.abs(e-np.median(e))) if len(e)>20 else np.nan, len(e)))
    return out
if __name__=='__main__':
    ks=list(S)
    with Pool(6) as p: res=p.map(run,ks,chunksize=4)
    res=[r for r in res if r]
    M=np.array([[a for a,_ in r] for r in res]); print('bags used',len(M))
    for tau,c in zip(TAUS,np.nanmedian(M,0)): print('tau %+.2f  median-of-bag MAD %.3f'%(tau,c))
    best=TAUS[np.nanargmin(M,1)]; print('per-bag best tau: median %.2f IQR %.2f..%.2f'%(np.median(best),*np.percentile(best,[25,75])))
