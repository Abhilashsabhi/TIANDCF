import numpy as np, pickle, sys, json
import config
from lead import radar_lead
from multiprocessing import Pool
R=config.R
ST={(s['city'],s['bag']):s for s in pickle.load(open(R+'stage1_lead.pkl','rb')) if s['radar_sensor']==24}
CFG=[(1.8,0.5),(1.2,0.5),(2.5,0.5),(1.8,0.3),(1.8,0.7)]
def run(k):
    s=ST[k]; z=np.load(R+f'raw_extract/{k[0]}/{k[1]}.npz'); out={}
    for g,sc in CFG:
        rd=s['radar_d'] if (g,sc)==(1.8,0.5) else radar_lead(z,s['t'],24,g,sc)[0]
        for est in ('d_rob','d_med'):
            m=np.isfinite(s[est])&np.isfinite(rd)
            if m.sum()<30: continue
            e=(rd-s[est])[m]; off=np.median(e); out[(g,sc,est)]=(off,(np.abs(e-off)<1).sum(),m.sum(),np.median(np.abs(e-off)),(np.abs(e-off)<2).sum())
    # per-frame table for base config
    m=np.isfinite(s['d_rob'])&np.isfinite(s['radar_d'])&np.isfinite(s['d_med'])
    fr=np.c_[s['d_rob'][m],s['radar_d'][m]-s['d_rob'][m],s['radar_d'][m]-s['d_med'][m],s['cls'][m],s['bw'][m]] if m.sum()>=30 else np.zeros((0,5))
    return k,out,fr
if __name__=='__main__':
    with Pool(24) as p: res=p.map(run,list(ST),chunksize=2)
    summ={}
    for g,sc in CFG:
        for est in ('d_rob','d_med'):
            rows=[r[1][(g,sc,est)] for r in res if (g,sc,est) in r[1]]
            n=sum(x[2] for x in rows); summ[f'{g}/{sc}/{est}']=dict(recordings=len(rows),within1=sum(x[1] for x in rows)/n,within2=sum(x[4] for x in rows)/n,mad_med=float(np.median([x[3] for x in rows])),offset_med=float(np.median([x[0] for x in rows])),offset_iqr=[float(a) for a in np.percentile([x[0] for x in rows],[25,75])])
    print(json.dumps(summ,indent=1))
    # per recording offset removal then by class / range / width using base config
    F=[];O=[]
    for k,out,fr in res:
        if len(fr)==0 or ('1.8','0.5') and (1.8,0.5,'d_rob') not in out: continue
        off=out[(1.8,0.5,'d_rob')][0]; offm=out[(1.8,0.5,'d_med')][0]
        F.append(np.c_[fr[:,0],fr[:,1]-off,fr[:,2]-offm,fr[:,3],fr[:,4]])
    F=np.concatenate(F); print('frames',len(F))
    def line(mask,name):
        e=F[mask,1]; em=F[mask,2]; print('%-14s n=%7d  d_rob within1 %.3f MAD %.2f | d_med within1 %.3f MAD %.2f'%(name,mask.sum(),(abs(e)<1).mean(),np.median(abs(e)),(abs(em)<1).mean(),np.median(abs(em))))
    for c,n in ((2,'car'),(5,'bus'),(7,'truck')): line(F[:,3]==c,n)
    for a,b in ((0,10),(10,20),(20,30),(30,50),(50,80)): line((F[:,0]>=a)&(F[:,0]<b),f'range {a}-{b}')
    q=np.percentile(F[:,4],[25,50,75]); 
    for lo,hi,n in ((0,q[0],'width Q1'),(q[0],q[1],'width Q2'),(q[1],q[2],'width Q3'),(q[2],9e9,'width Q4')): line((F[:,4]>=lo)&(F[:,4]<hi),n)
    line(np.ones(len(F),bool),'ALL')
    # offset by dominant class per recording
    off_cls={2:[],5:[],7:[]}
    for k,out,fr in res:
        if len(fr)==0 or (1.8,0.5,'d_rob') not in out: continue
        c=int(np.bincount(fr[:,3].astype(int)).argmax())
        if c in off_cls: off_cls[c].append(out[(1.8,0.5,'d_rob')][0])
    for c,v in off_cls.items(): print('class',c,'recordings',len(v),'offset median %.2f IQR %.2f..%.2f'%(np.median(v),*np.percentile(v,[25,75])))
    json.dump(summ,open(R+'sensing_summary.json','w'),indent=1)
