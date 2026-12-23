"""Stage 2: lead series -> 10 Hz car-following scenes (v2 dataset)."""
import config
import numpy as np, pickle, csv, sys
from scipy.signal import savgol_filter
R=config.R
MIN_DUR=15.0; MAX_GAP=0.5; MIN_VEGO=5.0; TRACK_JUMP=2.0; DT=0.1
VREL_MAX=30.0; VLEAD_MAX=45.0

def segments(s):
    ok=np.isfinite(s['d_rob'])&np.isfinite(s['v_ego'])
    t,d,tr,v=s['t'][ok],s['d_rob'][ok],s['track'][ok],s['v_ego'][ok]
    idx=np.where(ok)[0]
    if len(t)<10: return []
    # reject isolated range outliers vs running median (window 7 frames)
    med=np.array([np.median(d[max(0,i-3):i+4]) for i in range(len(d))])
    good=np.abs(d-med)<2.0
    t,d,tr,v,idx=t[good],d[good],tr[good],v[good],idx[good]
    cut=np.zeros(len(t),bool); cut[0]=True
    cut[1:]|=np.diff(t)>MAX_GAP
    cut[1:]|=(np.diff(tr)!=0)&(np.abs(np.diff(d))>TRACK_JUMP)
    cut|=v<MIN_VEGO
    starts=np.where(cut)[0]; ends=np.r_[starts[1:],len(t)]
    out=[]
    for a,b in zip(starts,ends):
        if v[a]<MIN_VEGO: a+=1          # low-speed frame itself is dropped, not part of any scene
        if b-a>=10 and t[b-1]-t[a]>=MIN_DUR: out.append(idx[a:b])
    return out

def build(s,ix):
    t=s['t'][ix]; g=np.arange(t[0],t[-1],DT)
    f=lambda x: np.interp(g,t,x[ix])
    d=f(s['d_rob']); ve=f(s['v_ego'])
    w=11
    ds=savgol_filter(d,w,2); vrel=savgol_filter(d,w,2,deriv=1,delta=DT)
    ve_s=savgol_filter(ve,w,2); a_ego=savgol_filter(ve,w,2,deriv=1,delta=DT)
    vl=ve_s+vrel
    rd=s['radar_d'][ix]; rv=s['radar_va'][ix]
    def nanint(x):
        m=np.isfinite(x)
        if m.sum()<2: return np.full(len(g),np.nan)
        y=np.interp(g,t[m],x[m]); near=np.interp(g,t,m.astype(float))>0.99   # only where radar present around
        y[~near]=np.nan; return y
    tr=s['track'][ix]; cls=s['cls'][ix]
    sc=dict(t=g,spacing=ds,v_ego=ve_s,v_rel=vrel,v_lead=vl,a_ego=a_ego,radar_d=nanint(rd),radar_va=nanint(rv),
            city=s['city'],bag=s['bag'],radar_sensor=s['radar_sensor'],track=int(np.bincount(tr-tr.min()).argmax()+tr.min()),
            n_tracks=len(np.unique(tr)),cls=int(np.bincount(cls).argmax()))
    bad=(np.abs(vrel)>VREL_MAX)|(vl<-0.5)|(vl>VLEAD_MAX)
    sc['frac_implausible']=float(bad.mean())
    return sc

if __name__=='__main__':
    S=pickle.load(open(R+'stage1_lead.pkl','rb')); scenes=[]
    for s in S:
        for ix in segments(s):
            sc=build(s,ix)
            bad=(np.abs(sc['v_rel'])>VREL_MAX)|(sc['v_lead']<-0.5)|(sc['v_lead']>VLEAD_MAX)
            if bad.any():                      # trim bad edge frames; drop if bad frames are interior
                good=np.where(~bad)[0]; a,b=good[0],good[-1]+1
                if bad[a:b].any(): continue
                for k,v in list(sc.items()):
                    if isinstance(v,np.ndarray) and len(v)==len(bad): sc[k]=v[a:b]
                if len(sc['t'])*DT<MIN_DUR: continue
            scenes.append(sc)
    for i,sc in enumerate(scenes): sc['id']=i
    pickle.dump(scenes,open(R+'scenes_v2.pkl','wb'))
    dur=np.array([len(c['t'])*DT for c in scenes])
    print('scenes',len(scenes),'total min %.1f'%(dur.sum()/60),'median dur %.1f s'%np.median(dur),'max %.0f'%dur.max())
    for c in sorted(set(x['city'] for x in scenes)):
        k=[x for x in scenes if x['city']==c]; print(' ',c,len(k),'%.1f min'%(sum(len(x['t']) for x in k)*DT/60))
    A=lambda k: np.concatenate([x[k] for x in scenes])
    for k in ('spacing','v_ego','v_rel','v_lead','a_ego'): a=A(k); print(k,'min %.1f p1 %.1f med %.1f p99 %.1f max %.1f'%(a.min(),*np.percentile(a,[1,50,99]),a.max()))
    print('frac |a_ego|>5: %.4f'%np.mean(np.abs(A('a_ego'))>5))
    print('scenes with radar24:',sum(x['radar_sensor']==24 for x in scenes))
