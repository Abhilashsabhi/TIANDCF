import numpy as np,glob,sys,os,pickle
import config
from lead import lead_series
from multiprocessing import Pool
R=config.R
def run(f):
    z=np.load(f); city=f.split('/')[-2]; name=os.path.basename(f)[:-4]
    r=z['radar']; has24=(r[:,2]==24).any() if len(r) else False
    s=lead_series(z,24 if has24 else 3)
    if s is None: return None
    s.update(city=city,bag=name,radar_sensor=24 if has24 else 3,n_frames=len(z['frames']),dur=float(z['frames'][-1,0]-z['frames'][0,0]))
    return s
if __name__=='__main__':
    fs=sorted(glob.glob(R+'raw_extract/*/*.npz'))
    with Pool(6) as p: res=p.map(run,fs,chunksize=4)
    print('bags',len(fs),'with lead',sum(r is not None for r in res))
    pickle.dump([r for r in res if r],open(R+'stage1_lead.pkl','wb'))
